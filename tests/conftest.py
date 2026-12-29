"""Shared process group for tests launched together by torchrun."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


def _worker_device() -> torch.device:
    device = torch.device(os.getenv("NQS_TEST_DIST_DEVICE") or os.getenv("VMC_TEST_DEVICE", "cpu"))
    if device.type == "cuda" and "LOCAL_RANK" in os.environ:
        return torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    return device


def pytest_configure(config: pytest.Config) -> None:
    """Bind torchrun workers before collection probes the default GPU."""
    if "LOCAL_RANK" not in os.environ or config.option.collectonly:
        return
    device = _worker_device()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print(f"pytest local_rank={os.environ['LOCAL_RANK']} cuda={torch.cuda.current_device()}")


@pytest.fixture
def native_namespace():
    from nqs_torch._native import load_native_family, native_status

    library = os.getenv("NQS_TEST_CUDA_SIMT_LIBRARY")
    if library:
        torch.ops.load_library(library)
        return torch.ops.nqs_torch_simt
    device = torch.device("cuda", torch.cuda.current_device())
    family = {(7, 0): "legacy", (8, 0): "modern", (8, 9): "modern"}.get(
        torch.cuda.get_device_capability(device)
    )
    if family and native_status(device) == "loaded":
        return load_native_family(family, device=device)
    return None


@pytest.fixture(scope="session")
def distributed_device():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("launch distributed tests with at least two torchrun workers")
    device = _worker_device()
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(seconds=75),
        device_id=device if device.type == "cuda" else None,
    )
    try:
        yield device
    finally:
        dist.destroy_process_group()
