"""Check the installed MUSA runtime and FP64 precision, or a torchrun MCCL group."""

import argparse
import json
import os
from datetime import timedelta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="single-process device index")
    parser.add_argument("--distributed", action="store_true", help="use torchrun's LOCAL_RANK")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch_musa

    from nqs_torch._backend import resolve_device

    rank = int(os.environ["LOCAL_RANK"]) if args.distributed else args.device
    device = resolve_device(torch.device("musa", rank), torch.float64)
    torch.musa.set_device(device)
    record = {
        "device": str(device),
        "name": torch.musa.get_device_name(device),
        "torch": torch.__version__,
        "torch_musa": torch_musa.__version__,
    }
    if args.distributed:
        dist.init_process_group("mccl", timeout=timedelta(seconds=75))
        try:
            rank, size = dist.get_rank(), dist.get_world_size()
            if size < 2:
                raise RuntimeError("MCCL check requires at least two ranks")
            # The low bits distinguish a real FP64 reduction from a float32 transport.
            unit = 2.0**-40
            for dtype in (torch.float64, torch.int64):
                offset = unit if dtype == torch.float64 else 2**55
                x = torch.tensor([rank + 1 + offset], device=device, dtype=dtype)
                dist.all_reduce(x)
                expected = size * (size + 1) // 2 + size * offset
                if x.item() != expected:
                    raise ArithmeticError(
                        f"{dtype} MCCL SUM returned {x.item()}, expected {expected}"
                    )
            record.update(backend=dist.get_backend(), rank=rank, world_size=size)
        finally:
            dist.destroy_process_group()
    else:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        if target.backend != "musa":
            raise RuntimeError(f"expected a MUSA Triton target, got {target}")
        record["triton_target"] = str(target)
        for dtype in (torch.float64, torch.complex128):
            value = 1 + 2**-40
            if dtype.is_complex:
                value = complex(value, -value)
            cpu = torch.tensor([value, 1], dtype=dtype)
            x = cpu.to(device)
            actual = x[0] - x[1]
            if actual.device != device:
                raise RuntimeError(f"arithmetic returned a result on {actual.device}")
            torch.testing.assert_close(actual.cpu(), cpu[0] - cpu[1], rtol=0, atol=0)
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
