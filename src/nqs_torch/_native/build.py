"""Build optional CUDA operators against the current PyTorch installation."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _FAMILIES, _OPERATOR_ABI, _SCHEMA, _abi, _sha256

_CHECKOUT = Path(__file__).resolve().parents[3]
_CUDA_FLAGS = ["-O3"]
_SOURCES = {
    "csrc/cuda/models": (
        "spatial_projection_bindings.cpp",
        "spatial_projection.cu",
        "spatial_projection.h",
    ),
    "csrc/cuda/local_energy": ("packed_unique_bindings.cpp", "packed_unique.cu", "packed_unique.h"),
    "csrc/cuda/linalg": (
        "batched_lu_bindings.cpp",
        "syrk_bindings.cpp",
        "batched_lu.cu",
        "cublas_lu.cu",
        "panel_slogdet.cu",
        "batched_lu.h",
        "subwarp_lu.h",
    ),
}


def _operator_sources(directory, names):
    """Resolve source files from an editable checkout or installed wheel metadata."""
    checkout = _CHECKOUT / directory
    files = tuple(checkout / name for name in names)
    if all(path.is_file() for path in files):
        return files
    installed = distribution("nqs-torch")
    record = next(
        (
            file
            for file in installed.files or ()
            if file.as_posix().endswith(f"share/nqs-torch/{directory}/{names[0]}")
        ),
        None,
    )
    if record is not None:
        folder = Path(str(record.locate())).parent
        files = tuple(folder / name for name in names)
        if all(path.is_file() for path in files):
            return files
    raise FileNotFoundError(f"CUDA sources for {directory} are missing from this installation")


def _sources(family):
    files = [
        path for folder, names in _SOURCES.items() for path in _operator_sources(folder, names)
    ]
    if family == "modern":
        files.extend(_operator_sources("csrc/cuda/models", ("tree_attention.cu",)))
        files.extend(
            _operator_sources(
                "csrc/cuda/linalg",
                (
                    "cholesky_bindings.cpp",
                    "cholesky_panel.cu",
                    "column_cg.cu",
                    "tyler.cu",
                    "weighted_cofactors.cu",
                ),
            )
        )
    return files


def build_cuda_library(output, *, extra_sources=()):
    """Write a shared library loadable with torch.ops.load_library."""
    from torch.utils.cpp_extension import load

    sources = [path for path in _sources("legacy") if path.suffix != ".h"]
    with TemporaryDirectory(prefix="nqs-cuda-simt-") as build:
        library = load(
            name="nqs_torch_simt",
            sources=[str(path) for path in (*sources, *extra_sources)],
            extra_cuda_cflags=_CUDA_FLAGS,
            extra_ldflags=["-lcublas"],
            build_directory=build,
            is_python_module=False,
        )
        assert isinstance(library, str)
        shutil.copyfile(library, output)


def _output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def _build_setup(config):
    """Entry point for the generated setuptools project in a build-only subprocess."""
    from setuptools import setup
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

    if CUDA_HOME is None:
        raise RuntimeError("Building native wheels requires a CUDA toolkit")
    cuda_home = Path(CUDA_HOME)
    family = config["family"]
    libraries = ["cublas"]
    if family == "modern":
        libraries.extend(("torch_cuda_linalg", "cusolver"))
    arches = _FAMILIES[family]
    package = f"nqs_torch_kernels_{family}"
    namespace = f"nqs_torch_simt_{family}"
    config_flags = [f"-DNQS_SIMT_NAMESPACE={namespace}"]
    flags = {
        "cxx": [*config_flags, "-fvisibility=hidden"],
        "nvcc": [*_CUDA_FLAGS, *config_flags, "-Xcompiler=-fvisibility=hidden"],
    }
    if len(arches) > 1:
        flags["nvcc"].append("--threads=2")
    targets = [f"-gencode=arch=compute_{arch},code=sm_{arch}" for arch in arches]

    class WheelExtension(BuildExtension):
        def run(self):
            super().run()
            library = Path(self.get_ext_fullpath(f"{package}._operators"))
            cuobjdump = str(cuda_home / "bin/cuobjdump")
            images = _output(cuobjdump, "--list-elf", str(library))
            cubins = sorted(set(re.findall(r"\.sm_(\d+)\.cubin", images)))
            ptx = subprocess.run(
                [cuobjdump, "--list-ptx", str(library)], capture_output=True, text=True
            )
            if (
                cubins != list(arches)
                or ".ptx" in ptx.stdout
                or (ptx.returncode and "does not contain device code" not in ptx.stderr.lower())
            ):
                raise RuntimeError(f"Unexpected CUDA images in {library}: {images}\n{ptx.stderr}")
            elf = _output("readelf", "-hWdV", str(library))
            if re.search(r"\b(?:RPATH|RUNPATH)\b", elf):
                raise RuntimeError("Native wheel must resolve libraries from the installed runtime")
            machine = re.search(r"Machine:\s*(.+)", elf)
            if machine is None:
                raise RuntimeError(f"Cannot identify ELF architecture in {library}")
            manifest = {
                "schema": _SCHEMA,
                "operator_abi": _OPERATOR_ABI,
                "family": family,
                "namespace": namespace,
                "core": config["core"],
                "revision": config["revision"],
                "sources": config["sources"],
                "abi": _abi(),
                "compiler": {
                    "nvcc": _output(str(cuda_home / "bin/nvcc"), "--version"),
                    "cxx": _output(*shlex.split(os.getenv("CXX") or "c++"), "--version"),
                },
                "flags": {**flags, "gencode": targets, "libraries": libraries},
                "cubins": cubins,
                "ptx": [],
                "elf": {
                    "machine": machine[1],
                    "needed": re.findall(r"\(NEEDED\).*?\[(.*?)\]", elf),
                    "symbol_versions": sorted(
                        set(re.findall(r"\b(?:GLIBCXX|GLIBC|CXXABI)_[\d.]+\b", elf))
                    ),
                },
                "library_sha256": _sha256(library),
            }
            library.with_name("manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )

    setup(
        packages=[],
        ext_modules=[
            CUDAExtension(
                f"{package}._operators",
                config["translation_units"],
                libraries=libraries.copy(),
                extra_compile_args=flags,
            )
        ],
        cmdclass={"build_ext": WheelExtension},
    )


def build_native_wheel(output, family):
    """Build a platform wheel without importing the output library or needing a GPU."""
    import torch

    if family not in _FAMILIES:
        raise ValueError(f"Unknown native family {family!r}")
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 12)
        or sysconfig.get_platform() != "linux-x86_64"
        or torch.__version__ != "2.14.1+cu126"
    ):
        raise RuntimeError(
            "Native wheels require Linux x86-64, CPython 3.12 and torch 2.14.1+cu126"
        )

    paths = _sources(family)
    checkout = (_CHECKOUT / "pyproject.toml").is_file()
    if checkout:
        core = tomllib.loads((_CHECKOUT / "pyproject.toml").read_text())["project"]["version"]
        license_path = _CHECKOUT / "LICENSE"
    else:
        dist = distribution("nqs-torch")
        core = dist.version
        license_path = next(path.locate() for path in dist.files or () if path.name == "LICENSE")
    revision = os.getenv("NQS_SOURCE_REVISION")
    if revision is None and (_CHECKOUT / ".git").exists():
        revision = _output("git", "-C", str(_CHECKOUT), "rev-parse", "HEAD")
    config = {
        "family": family,
        "core": core,
        "revision": revision,
        "sources": {path.name: _sha256(path) for path in paths},
        "translation_units": [f"src/{path.name}" for path in paths if path.suffix != ".h"],
    }
    with TemporaryDirectory(prefix=f"nqs-{family}-") as directory:
        staging = Path(directory)
        (staging / "src").mkdir()
        for path in paths:
            shutil.copyfile(path, staging / "src" / path.name)
        shutil.copyfile(license_path, staging / "LICENSE")
        (staging / "pyproject.toml").write_text(
            "[build-system]\nrequires = ['setuptools>=77']\n"
            "build-backend = 'setuptools.build_meta'\n\n"
            f"[project]\nname = 'nqs-torch-kernels-{family}'\nversion = '{core}'\n"
            "requires-python = '>=3.12,<3.13'\nlicense = 'LGPL-3.0-or-later'\n"
            "license-files = ['LICENSE']\n"
            f"dependencies = ['nqs-torch=={core}', 'torch=={torch.__version__}']\n"
        )
        (staging / "setup.py").write_text(
            f"from nqs_torch._native.build import _build_setup\n_build_setup({config!r})\n"
        )
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TORCH_CUDA_ARCH_LIST": " ".join(f"{a[0]}.{a[1]}" for a in _FAMILIES[family]),
            "CUDA_VISIBLE_DEVICES": "",
        }
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from setuptools.build_meta import build_wheel; import sys; build_wheel(sys.argv[1])",
                str(Path(output).resolve()),
            ],
            cwd=staging,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination library or wheel directory")
    parser.add_argument("--wheel", choices=_FAMILIES, help="build this native wheel family")
    args = parser.parse_args()
    if args.wheel:
        build_native_wheel(args.output, args.wheel)
    else:
        build_cuda_library(args.output)
