"""Check the allocated GPU(s), compile a Triton kernel and verify NCCL on two ranks."""

import argparse
import json
import os
import platform
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _add_one(src, dst, n_elements, block_size: tl.constexpr):
    idx = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = idx < n_elements
    value = tl.load(src + idx, mask=valid, other=0.0)
    tl.store(dst + idx, value + 1.0, mask=valid)


def check_visibility(expected: int) -> None:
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
    print(
        json.dumps(
            {
                "job": os.environ["SLURM_JOB_ID"],
                "node": socket.gethostname(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "triton": triton.__version__,
                "CUDA_VISIBLE_DEVICES": visibility,
                "devices": [
                    {
                        "local_ordinal": i,
                        "name": torch.cuda.get_device_name(i),
                        "capability": torch.cuda.get_device_capability(i),
                    }
                    for i in range(actual)
                ],
            }
        ),
        flush=True,
    )


def exercise(expected: int) -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != expected or not 0 <= local_rank < expected:
        raise RuntimeError(f"Unexpected launcher state: {world=}, {expected=}, {local_rank=}.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # The tail deliberately straddles a tile. The expected answer comes from the CPU.
    x_cpu = torch.arange(257, dtype=torch.float32)
    x = x_cpu.to(device)
    result = torch.empty_like(x)
    block_size = 128
    _add_one[(triton.cdiv(x.numel(), block_size),)](x, result, x.numel(), block_size)
    torch.testing.assert_close(result.cpu(), x_cpu + 1, rtol=0, atol=0)

    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=120))
        try:
            value = torch.tensor([rank + 1.0], device=device)
            dist.all_reduce(value)
            torch.testing.assert_close(
                value.cpu(), torch.tensor([world * (world + 1) / 2]), rtol=0, atol=0
            )
        finally:
            dist.destroy_process_group()
    print(
        f"PASS rank={rank} device={device} triton=ok nccl={'ok' if world > 1 else 'unused'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visibility-only", action="store_true")
    args = parser.parse_args()
    expected = int(os.environ["NQS_EXPECTED_RANKS"])
    if args.visibility_only:
        check_visibility(expected)
    else:
        exercise(expected)


if __name__ == "__main__":
    main()
