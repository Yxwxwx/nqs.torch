"""Build optional accelerator operators against the current PyTorch installation."""

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

_CUDA = {
    "csrc/cuda/local_energy": ("packed_unique_bindings.cpp", "packed_unique.cu", "packed_unique.h"),
    "csrc/cuda/linalg": (
        "batched_lu_bindings.cpp",
        "batched_lu.cu",
        "cublas_lu.cu",
        "batched_lu.h",
    ),
}


_MUSA = {
    "csrc/musa/local_energy": ("packed_unique_bindings.cpp", "packed_unique.mu", "packed_unique.h"),
    "csrc/musa/linalg": ("batched_lu_bindings.cpp", "batched_lu.mu", "batched_lu.h"),
}


def _operator_sources(directory, names):
    """Resolve source files from an editable checkout or installed wheel metadata."""
    checkout = Path(__file__).resolve().parents[3] / directory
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
        files = tuple(record.locate().parent / name for name in names)
        if all(path.is_file() for path in files):
            return files
    raise FileNotFoundError(f"Native sources for {directory} are missing from this installation")


def build_cuda_library(output, *, extra_sources=()):
    """Write a shared library loadable with torch.ops.load_library."""
    from torch.utils.cpp_extension import load

    _build(
        output,
        _CUDA,
        load,
        "nqs_torch_simt",
        extra_sources,
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-lcublas"],
    )


def build_musa_library(output):
    """Build PrivateUse1 operators with the installed vendor mcc and muBLAS."""
    from torch_musa.utils.musa_extension import load

    _build(
        output,
        _MUSA,
        load,
        "nqs_torch_musa_ops",
        (),
        extra_musa_cflags=["-O3"],
        extra_ldflags=["-lmublas"],
    )


def _build(output, groups, load, name, extra_sources, **flags):
    sources = [
        path
        for directory, names in groups.items()
        for path in _operator_sources(directory, names)
        if path.suffix != ".h"
    ]
    with TemporaryDirectory(prefix=f"{name}-") as build:
        library = load(
            name=name,
            sources=[str(path) for path in (*sources, *extra_sources)],
            **flags,
            build_directory=build,
            is_python_module=False,
        )
        shutil.copyfile(library, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination shared library")
    parser.add_argument("--backend", choices=("cuda", "musa"), default="cuda")
    args = parser.parse_args()
    (build_musa_library if args.backend == "musa" else build_cuda_library)(args.output)
