"""Build the optional CUDA hash operators against the current PyTorch installation."""

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

_SOURCE_DIR = "csrc/cuda/local_energy"
_SOURCES = ("packed_unique_bindings.cpp", "packed_unique.cu", "packed_unique.h")


def _packed_sources():
    """Resolve source files from an editable checkout or installed wheel metadata."""
    checkout = Path(__file__).resolve().parents[3] / _SOURCE_DIR
    files = tuple(checkout / name for name in _SOURCES)
    if all(path.is_file() for path in files):
        return files
    installed = distribution("nqs-torch")
    record = next(
        (
            file
            for file in installed.files or ()
            if file.as_posix().endswith(f"share/nqs-torch/{_SOURCE_DIR}/packed_unique.cu")
        ),
        None,
    )
    if record is not None:
        files = tuple(record.locate().parent / name for name in _SOURCES)
        if all(path.is_file() for path in files):
            return files
    raise FileNotFoundError("packed CUDA sources are missing from this nqs-torch installation")


def build_cuda_library(output, *, extra_sources=()):
    """Write a shared library loadable with torch.ops.load_library."""
    from torch.utils.cpp_extension import load

    binding, kernel, _ = _packed_sources()
    with TemporaryDirectory(prefix="nqs-cuda-simt-") as build:
        library = load(
            name="nqs_torch_simt",
            sources=[str(path) for path in (binding, kernel, *extra_sources)],
            extra_cuda_cflags=["-O3"],
            build_directory=build,
            is_python_module=False,
        )
        shutil.copyfile(library, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination shared library")
    build_cuda_library(parser.parse_args().output)
