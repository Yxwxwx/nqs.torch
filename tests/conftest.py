"""Shared process group for tests launched together by torchrun."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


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
    device = torch.device(os.getenv("NQS_TEST_DIST_DEVICE") or os.getenv("VMC_TEST_DEVICE", "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(seconds=75),
        device_id=device if device.type == "cuda" else None,
    )
    try:
        yield device
    finally:
        dist.destroy_process_group()
