"""Shared process group for tests launched together by torchrun."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from nqs_torch._backend import accelerator_module, device_scope, resolve_device, torch_device


@pytest.fixture
def gpu_device():
    """Use the accelerator selected by the test launcher, including its current rank."""
    device = resolve_device(os.getenv("VMC_TEST_DEVICE", "cuda"), torch.float64)
    with device_scope(device):
        yield device


@pytest.fixture(scope="session")
def distributed_device():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("launch distributed tests with at least two torchrun workers")
    device = torch_device(os.getenv("NQS_TEST_DIST_DEVICE") or os.getenv("VMC_TEST_DEVICE", "cpu"))
    runtime = accelerator_module(device)
    if runtime is not None:
        device = torch.device(device.type, int(os.environ["LOCAL_RANK"]))
        runtime.set_device(device)
    dist.init_process_group(
        {"cuda": "nccl", "musa": "mccl", "cpu": "gloo"}[device.type],
        timeout=timedelta(seconds=75),
        device_id=device if device.type == "cuda" else None,
    )
    try:
        yield device
    finally:
        dist.destroy_process_group()
