"""PyTorch device discovery and optional runtime capabilities."""

from functools import cache
from importlib.util import find_spec

import torch


@cache
def has_triton():
    return find_spec("triton") is not None


def is_nvidia(device):
    # PyTorch also uses the cuda device type for HIP/ROCm.
    return device.type == "cuda" and torch.version.cuda is not None and torch.version.hip is None


@cache
def _cuda_capability(index):
    return torch.cuda.get_device_capability(index)


def nvidia_arch(device):
    """Return the actual NVIDIA compute capability for a tensor's device."""
    if is_nvidia(device):
        index = device.index if device.index is not None else torch.cuda.current_device()
        return _cuda_capability(index)


def is_volta(device):
    return nvidia_arch(device) == (7, 0)


def resolve_device(device, dtype):
    """Resolve an actual PyTorch device and check precision on nonstandard accelerators."""
    device = torch.device(device)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/HIP ED requested but the PyTorch accelerator is unavailable")
        if device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device
    if device.type == "meta":
        raise ValueError("ED requires a device that stores real tensor data")

    # Some accelerator runtimes accept float64 but can lower it to single precision.
    value = 1.0 + 2.0**-40
    expected = complex(value, -value) if dtype == torch.complex128 else value
    try:
        probe = torch.tensor(expected, dtype=dtype, device=device)
        exact = probe.item() == expected
    except (RuntimeError, NotImplementedError, TypeError) as error:
        raise RuntimeError(
            f"PyTorch device {device} cannot execute with {dtype}: {error}"
        ) from error
    if not exact:
        raise RuntimeError(f"PyTorch device {device} did not preserve required precision {dtype}")
    return probe.device


def available_memory(device, requested):
    """Preserve the caller's budget on devices without a common memory-query API."""
    if device.type == "cuda":
        return min(requested, torch.cuda.mem_get_info(device)[0])
    return requested
