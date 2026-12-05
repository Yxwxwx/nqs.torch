"""Check GPU visibility, Triton arithmetic, NCCL and optionally shard GPU tests."""

import argparse
import json
import os
import platform
import socket
import tomllib
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.cuda import nccl


@triton.jit
def _add(src, dst, n_elements, increment: tl.constexpr, block_size: tl.constexpr):
    idx = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = idx < n_elements
    value = tl.load(src + idx, mask=valid, other=0.0)
    tl.store(dst + idx, value + increment, mask=valid)


def _require_volta_reference(settings, lock):
    versions = {package["name"]: package["version"] for package in lock["package"]}
    required = {
        "python": "3.12.16",
        "torch": versions["torch"],
        "triton": versions["triton"],
        "nccl": tuple(map(int, versions["nvidia-nccl-cu12"].split("."))),
    }
    mismatches = {
        key: (settings[key], version)
        for key, version in required.items()
        if settings[key] != version
    }
    if mismatches:
        raise RuntimeError(f"Volta reference environment mismatch: {mismatches}")
    if len(settings["devices"]) != 4 or any(
        device["capability"] != (7, 0) for device in settings["devices"]
    ):
        raise RuntimeError("Volta qualification requires four SM70 GPUs on one node")


def check_visibility(expected: int, *, volta_reference: bool = False) -> None:
    """Check the job step's GPU grant and visible devices, then report local ordinals."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this check inside a Slurm GPU allocation.")
    count_from_slurm = os.environ.get("SLURM_GPUS_ON_NODE", "")
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if count_from_slurm.isdecimal() and int(count_from_slurm) != expected:
        raise RuntimeError(f"Requested {expected} workers; Slurm reports {count_from_slurm} GPUs.")
    if not (count_from_slurm or visibility or os.environ.get("SLURM_STEP_GPUS")):
        raise RuntimeError("No GPU allocation evidence in Slurm job-step environment.")
    actual = torch.cuda.device_count()
    if actual != expected or not torch.cuda.is_available():
        raise RuntimeError(f"Expected {expected} visible CUDA GPUs, found {actual}.")
    devices = [torch.cuda.get_device_properties(i) for i in range(actual)]
    if len({str(device.uuid) for device in devices}) != expected:
        raise RuntimeError("Expected a distinct GPU UUID for every worker.")
    settings = {
        "job": os.environ["SLURM_JOB_ID"],
        "node": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_architectures": torch.cuda.get_arch_list(),
        "nccl": nccl.version(),
        "triton": triton.__version__,
        "CUDA_VISIBLE_DEVICES": visibility,
        "devices": [
            {
                "local_ordinal": i,
                "name": device.name,
                "capability": (device.major, device.minor),
                "uuid": str(device.uuid),
                "memory_bytes": device.total_memory,
            }
            for i, device in enumerate(devices)
        ],
    }
    if volta_reference:
        lock = Path(__file__).resolve().parents[1] / "uv.lock"
        _require_volta_reference(settings, tomllib.loads(lock.read_text()))
    print(json.dumps(settings), flush=True)


def exercise(expected: int, run_tests: bool) -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != expected or local_rank != rank or not 0 <= local_rank < expected:
        raise RuntimeError(f"Unexpected launcher state: {world=}, {expected=}, {local_rank=}.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # The tail deliberately straddles a tile. The expected answer comes from the CPU.
    block_size = 128
    for dtype, start, increment in (
        (torch.float32, 0, 1.0),
        (torch.float64, 0, 2.0**-40),
        (torch.int64, 2**62, 1),
    ):
        x_cpu = torch.arange(257, dtype=dtype) + start
        x = x_cpu.to(device)
        result = torch.empty_like(x)
        _add[(triton.cdiv(x.numel(), block_size),)](x, result, x.numel(), increment, block_size)  # pyright: ignore[reportArgumentType]
        torch.testing.assert_close(result.cpu(), x_cpu + increment, rtol=0, atol=0)

    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=120))
        try:
            for dtype in (torch.int64, torch.float64, torch.complex128):
                unit = 1 + 2j if dtype == torch.complex128 else 1
                value = torch.tensor(unit * (rank + 1), device=device, dtype=dtype)
                dist.all_reduce(value)
                assert value.item() == unit * (world * (world + 1) // 2)
        finally:
            dist.destroy_process_group()
    print(
        f"PASS rank={rank} device={device} triton=ok nccl={'ok' if world > 1 else 'unused'}",
        flush=True,
    )
    if run_tests:
        import pytest

        class RankShard:
            @pytest.hookimpl(wrapper=True)
            def pytest_collection_modifyitems(self, config, items):
                yield
                selected = items[rank::world]
                dropped = [item for i, item in enumerate(items) if i % world != rank]
                config.hook.pytest_deselected(items=dropped)
                items[:] = selected

        raise SystemExit(
            pytest.main(
                ["-q", "-m", "gpu and not distributed", "-p", "no:cacheprovider"],
                plugins=[RankShard()],
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visibility-only", action="store_true")
    mode.add_argument("--pytest", action="store_true", help="run one shard of the GPU suite")
    parser.add_argument(
        "--volta-reference", action="store_true", help="require the locked SM70 stack"
    )
    args = parser.parse_args()
    expected = int(os.environ["NQS_EXPECTED_RANKS"])
    if args.visibility_only:
        check_visibility(expected, volta_reference=args.volta_reference)
    else:
        if args.volta_reference and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            check_visibility(expected, volta_reference=True)
        exercise(expected, args.pytest)


if __name__ == "__main__":
    main()
