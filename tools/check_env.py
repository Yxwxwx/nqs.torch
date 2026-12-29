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
    if any(device["capability"] != (7, 0) for device in settings["devices"]):
        raise RuntimeError("Volta qualification requires SM70 on every visible GPU")


def _gpu_ids(value: str) -> set[int]:
    """Expand the global GPU IDs Slurm reports for a job or step."""
    ids = set()
    for field in filter(None, value.split(",")):
        first, _, last = field.partition("-")
        start = int(first)
        ids.update(range(start, int(last or first) + 1))
    return ids


def check_visibility(expected: int, *, volta_reference: bool = False) -> None:
    """Check the job step's GPU grant and visible devices, then report local ordinals."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this check inside a Slurm GPU allocation.")
    job_gpus = _gpu_ids(os.environ.get("SLURM_JOB_GPUS", ""))
    step_gpus = _gpu_ids(os.environ.get("SLURM_STEP_GPUS", ""))
    allocation = os.environ.get("NQS_JOB_GPU_COUNT", "")
    allocated = len(job_gpus) or (int(allocation) if allocation.isdecimal() else None)
    step_count = os.environ.get("SLURM_GPUS_ON_NODE", "")
    granted = len(step_gpus) or (int(step_count) if step_count.isdecimal() else None)
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not (granted or job_gpus or visibility):
        raise RuntimeError("No GPU allocation evidence in Slurm job-step environment.")
    if job_gpus and not step_gpus.issubset(job_gpus):
        raise RuntimeError("Slurm step GPUs must belong to the job allocation.")
    actual = torch.cuda.device_count()
    allow_subset = os.environ.get("NQS_ALLOW_VISIBLE_SUBSET") == "1"
    if (
        actual < expected
        or (actual != expected and not allow_subset)
        or (granted is not None and granted != actual)
        or (allocated is not None and allocated < actual)
        or not torch.cuda.is_available()
    ):
        raise RuntimeError(f"Expected {expected} visible CUDA GPUs, found {actual}.")
    devices = [torch.cuda.get_device_properties(i) for i in range(actual)]
    if len({str(device.uuid) for device in devices}) != actual:
        raise RuntimeError("Expected a distinct UUID for every visible GPU.")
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
        "allocated_gpus": allocated,
        "visible_gpus": actual,
        "active_ranks": expected,
        "step_gpu_ids": sorted(step_gpus),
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
        if actual != expected or (allocated is not None and allocated != expected):
            raise RuntimeError("Volta qualification requires one rank per allocated GPU.")
        lock = Path(__file__).resolve().parents[1] / "uv.lock"
        _require_volta_reference(settings, tomllib.loads(lock.read_text()))
    print(json.dumps(settings), flush=True)


def exercise(
    expected: int, run_tests: bool, *, fp64_only: bool = False, require_native: bool = False
) -> None:
    from nqs_torch.runtime import runtime_info

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != expected or local_rank != rank or not 0 <= local_rank < expected:
        raise RuntimeError(f"Unexpected launcher state: {world=}, {expected=}, {local_rank=}.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    report = runtime_info(device)
    print(json.dumps({"rank": rank, "runtime": report}), flush=True)
    if require_native and report["native_status"] != "loaded":
        raise RuntimeError(f"Native wheel required on {device}. {report['native_status']}")

    # The tail deliberately straddles a tile. The expected answer comes from the CPU.
    block_size = 128
    cases = (
        (torch.float64, 0, 2.0**-40),
        (torch.int64, 2**62, 1),
    )
    if not fp64_only:
        cases = ((torch.float32, 0, 1.0), *cases)
    for dtype, start, increment in cases:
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
        f"PASS rank={rank} device={device} "
        f"uuid={torch.cuda.get_device_properties(device).uuid} "
        f"cpus={sorted(os.sched_getaffinity(0))} fp64_only={fp64_only} "
        f"triton=ok nccl={'ok' if world > 1 else 'unused'}",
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
                ["-q", "-rs", "tests", "-m", "gpu and not distributed", "-p", "no:cacheprovider"],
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
    parser.add_argument(
        "--require-native", action="store_true", help="verify the optional wheel on each worker"
    )
    parser.add_argument(
        "--fp64-only",
        action="store_true",
        help="limit smoke arithmetic to FP64/complex128 and integers",
    )
    args = parser.parse_args()
    if args.visibility_only and args.require_native:
        parser.error("--require-native needs a worker on each device")
    if args.fp64_only and args.pytest:
        parser.error("--fp64-only is a smoke option; the GPU test suite includes other dtypes")
    expected = int(os.environ["NQS_EXPECTED_RANKS"])
    if args.visibility_only:
        check_visibility(expected, volta_reference=args.volta_reference)
    else:
        if args.volta_reference and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            check_visibility(expected, volta_reference=True)
        exercise(
            expected, args.pytest, fp64_only=args.fp64_only, require_native=args.require_native
        )


if __name__ == "__main__":
    main()
