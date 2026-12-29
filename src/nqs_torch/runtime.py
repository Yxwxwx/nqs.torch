"""Opt-in device and optional kernel availability checks."""

from importlib.metadata import PackageNotFoundError, version
from typing import TypedDict

import torch

from ._backend import has_triton, nvidia_arch

__all__ = ["RuntimeInfo", "runtime_info"]


class RuntimeInfo(TypedDict):
    """JSON-compatible installation and device metadata for one worker."""

    device: str
    nqs_torch: str | None
    torch: str
    cuda: str | None
    capability: tuple[int, int] | None
    triton_available: bool
    triton: str | None
    native_family: str | None
    native_status: str


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def runtime_info(device: torch.device | str = "cpu") -> RuntimeInfo:
    """Verify the optional wheel for this device, outside any CUDA graph capture.

    Call after choosing the worker's CUDA device. A loaded wheel makes native
    operators available. Individual workloads still dispatch by dtype, shape
    and precision policy. CPU queries do not initialize CUDA.
    """
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    arch = nvidia_arch(target)
    family, status = None, "no native wheel target"
    if arch is not None:
        from ._native import _FAMILY_BY_ARCH, native_status

        family, status = _FAMILY_BY_ARCH.get(arch), native_status(target)
    return RuntimeInfo(
        device=str(target),
        nqs_torch=_version("nqs-torch"),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        capability=arch,
        triton_available=has_triton(),
        triton=_version("triton"),
        native_family=family,
        native_status=status,
    )
