"""PyTorch device discovery and optional runtime capabilities."""

from contextlib import contextmanager, nullcontext
from functools import cache, wraps
from importlib import import_module
from importlib.util import find_spec
from os import getenv

import torch


@cache
def has_triton():
    return find_spec("triton") is not None


def is_nvidia(device):
    # PyTorch also uses the cuda device type for HIP/ROCm.
    return device.type == "cuda" and torch.version.cuda is not None and torch.version.hip is None


def torch_device(device):
    """Register an explicitly requested MUSA device before PyTorch parses its name."""
    if (
        isinstance(device, str)
        and device.partition(":")[0] == "musa"
        and not hasattr(torch, "musa")
    ):
        try:
            import_module("torch_musa")
        except ModuleNotFoundError as error:
            if error.name != "torch_musa":
                raise
            raise RuntimeError("a MUSA device requires the matching torch_musa runtime") from error
    return torch.device(device)


def device_scope(device):
    """Run ordinary user PyTorch code with this device's scientific tensor operations.

    The context is thread-local and nestable. CPU and CUDA use PyTorch directly.
    """
    device = torch_device(device)
    if device.type != "musa":
        return nullcontext()
    device = resolve_device(device, torch.float64)
    from ._kernels.torch.musa import MusaPrecision, active

    precision = nullcontext() if active() else MusaPrecision()
    if accelerator_module(device).current_device() == device.index:
        return precision
    return _on_device(device, precision)


@contextmanager
def _on_device(device, precision):
    with accelerator_module(device).device(device), precision:
        yield


@cache
def has_mp22_triton(device):
    """Match the compiler to the requested accelerator before selecting a verified kernel."""
    if device.type != "musa" or not has_triton():
        return False
    from triton.runtime import driver

    with accelerator_module(device).device(device):
        target = driver.active.get_current_target()
        return target.backend == "musa" and target.arch == 22 and target.warp_size == 128


def on_requested_device(function):
    """Apply a calculation's keyword-only device to its complete tensor operation."""

    @wraps(function)
    def run(*args, **kwargs):
        with device_scope(kwargs.get("device", "cpu")):
            return function(*args, **kwargs)

    return run


def on_configurations(function):
    """Use the configuration tensor's device for an independently callable row or proposal."""

    @wraps(function)
    def run(self, x, *args, **kwargs):
        with device_scope(getattr(x, "device", "cpu")):
            return function(self, x, *args, **kwargs)

    return run


def accelerator_module(device):
    """Return the runtime with device, stream, memory and RNG APIs used by this package."""
    return torch.get_device_module(device) if device.type in ("cuda", "musa") else None


def resolve_device(device, dtype):
    """Resolve an actual PyTorch device and check precision on nonstandard accelerators."""
    device = torch_device(device)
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
    if device.type == "musa":
        runtime = accelerator_module(device)
        if not runtime.is_available():
            raise RuntimeError("MUSA requested but the PyTorch accelerator is unavailable")
        device = torch.device(
            "musa", runtime.current_device() if device.index is None else device.index
        )
        if getenv("TORCH_USE_MUSA_DOUBLE_CAST") in {"ON", "1", "on", "true"}:
            raise RuntimeError("disable TORCH_USE_MUSA_DOUBLE_CAST for scientific precision")
        return _musa_precision(device, dtype)
    return _check_precision(device, dtype)


def _check_precision(device, dtype):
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


# The MUSA caller resolves the current ordinal before caching a scalar transfer.
_musa_precision = cache(_check_precision)


def available_memory(device, requested):
    """Preserve the caller's budget on devices without a common memory-query API."""
    runtime = accelerator_module(device)
    if runtime is not None:
        return min(requested, runtime.mem_get_info(device)[0])
    return requested
