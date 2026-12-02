"""Build optional CUDA operators against the current PyTorch installation."""

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

_SOURCES = {
    "csrc/cuda/local_energy": ("packed_unique_bindings.cpp", "packed_unique.cu", "packed_unique.h"),
    "csrc/cuda/linalg": (
        "batched_lu_bindings.cpp",
        "batched_lu.cu",
        "cublas_lu.cu",
        "batched_lu.h",
    ),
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
    raise FileNotFoundError(f"CUDA sources for {directory} are missing from this installation")


def build_cuda_library(output, *, extra_sources=()):
    """Write a shared library loadable with torch.ops.load_library."""
    from torch.utils.cpp_extension import load

    sources = [
        path
        for directory, names in _SOURCES.items()
        for path in _operator_sources(directory, names)
        if path.suffix != ".h"
    ]
    with TemporaryDirectory(prefix="nqs-cuda-simt-") as build:
        library = load(
            name="nqs_torch_simt",
            sources=[str(path) for path in (*sources, *extra_sources)],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublas"],
            build_directory=build,
            is_python_module=False,
        )
        shutil.copyfile(library, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination shared library")
    build_cuda_library(parser.parse_args().output)
