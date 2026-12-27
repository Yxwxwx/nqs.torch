"""Resolve optional native operators for the caller's device without import-time CUDA work."""

import hashlib
import json
import os
import sysconfig
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from threading import Lock

import torch

from nqs_torch._backend import nvidia_arch

_SCHEMA = 1
_OPERATOR_ABI = 1
_FAMILIES = {"legacy": ("70",), "modern": ("80", "89")}
_FAMILY_BY_ARCH: dict[tuple[int, int] | None, str] = {
    (int(arch[0]), int(arch[1])): family for family, arches in _FAMILIES.items() for arch in arches
}
_LOCK = Lock()
_LOADED = {}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _abi():
    return {
        "platform": sysconfig.get_platform(),
        "python": sysconfig.get_config_var("SOABI"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cxx11": torch.compiled_with_cxx11_abi(),
    }


def _manifest_path(family):
    package = f"nqs_torch_kernels_{family}"
    dist = distribution(package.replace("_", "-"))
    return Path(str(dist.locate_file(f"{package}/manifest.json")))


def _compatible(family, manifest):
    expected = {
        "schema": _SCHEMA,
        "operator_abi": _OPERATOR_ABI,
        "family": family,
        "namespace": f"nqs_torch_simt_{family}",
        "core": version("nqs-torch"),
        "abi": _abi(),
        "cubins": list(_FAMILIES[family]),
        "ptx": [],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            return f"{family} native manifest {key} mismatch: expected {value!r}"
    elf = manifest.get("elf")
    symbols = elf.get("symbol_versions") if isinstance(elf, dict) else None
    if not isinstance(symbols, list) or not all(isinstance(symbol, str) for symbol in symbols):
        return f"invalid {family} native ELF metadata"
    glibc_symbols = [symbol[6:].split(".") for symbol in symbols if symbol.startswith("GLIBC_")]
    required = [tuple(map(int, parts)) for parts in glibc_symbols if all(map(str.isdigit, parts))]
    if required:
        libc = os.confstr("CS_GNU_LIBC_VERSION")
        minimum = max(required)
        if libc is None or tuple(map(int, libc.split()[-1].split("."))) < minimum:
            minimum_text = ".".join(map(str, minimum))
            return f"{family} native library requires glibc {minimum_text} or newer"
    return None


def _load(family, device):
    """Return (operator namespace, status) after verifying metadata and the library."""
    try:
        manifest_path = _manifest_path(family)
    except PackageNotFoundError:
        return None, "not installed"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as error:
        return None, f"cannot read {family} native manifest: {error}"
    if not isinstance(manifest, dict):
        return None, f"invalid {family} native manifest"
    if reason := _compatible(family, manifest):
        return None, reason
    from .build import _sources

    try:
        sources = {path.name: _sha256(path) for path in _sources(family)}
    except OSError as error:
        return None, f"cannot verify {family} native sources: {error}"
    if manifest.get("sources") != sources:
        return None, f"{family} native library sources differ from the core release"
    library = manifest_path.with_name(f"_operators{sysconfig.get_config_var('EXT_SUFFIX')}")
    if not library.is_file() or _sha256(library) != manifest.get("library_sha256"):
        return None, f"{family} native library missing or checksum mismatch"
    digest = manifest["library_sha256"]
    with _LOCK:
        previous = _LOADED.get(family)
        if previous is not None and previous != digest:
            raise RuntimeError(f"A different {family} native library is already loaded")
        if previous is None:
            if device is not None:
                with torch.cuda.device(device):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Load native operators before CUDA Graph capture")
            if family == "modern":
                # PyTorch ships its solver handle in a separate, lazily loaded library.
                torch.ops.load_library(
                    str(Path(torch.__file__).parent / "lib/libtorch_cuda_linalg.so")
                )
            torch.ops.load_library(str(library))
            _LOADED[family] = digest
    return getattr(torch.ops, manifest["namespace"]), "loaded"


def load_native_family(family, *, device=None):
    """Explicitly load a wheel, optionally checking a CUDA device's image first."""
    if family not in _FAMILIES:
        raise ValueError(f"Unknown native family {family!r}")
    if device is not None and _FAMILY_BY_ARCH.get(nvidia_arch(torch.device(device))) != family:
        raise RuntimeError(f"{family} native library does not cover device {device}")
    ops, reason = _load(family, device)
    if ops is None:
        raise RuntimeError(f"Cannot load {family} native operators: {reason}")
    return ops


@cache
def _operators(device, family):
    return _load(family, device)


def native_operator(device, name):
    """Look up one operator after the caller's dispatch policy has qualified it."""
    family = _FAMILY_BY_ARCH.get(nvidia_arch(device))
    if family is None:
        return None
    ops, status = _operators(device, family)
    if status == "not installed":
        # Old source builds register this namespace only after an explicit load_library.
        ops = torch.ops.nqs_torch_simt
    return getattr(ops, name, None)


def native_status(device):
    """Return the wheel resolver's status for a concrete tensor device."""
    family = _FAMILY_BY_ARCH.get(nvidia_arch(device))
    return _operators(device, family)[1] if family else "no native wheel target"
