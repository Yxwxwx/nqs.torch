"""Independent long-chain physical remeasurement of sealed SA-NNBF candidates."""

import argparse
import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import shifted_verification as v
import torch
from _st11_balance import balanced

from nqs_torch.checkpoint import _hdf5, load_model_state, load_tuple_configurations


def starts(path, device):
    """Restore configurations alone, without reusing the old probabilities or RNG."""
    with h5py.File(path, "r") as f:
        if "ranks/0/chains" not in f:
            return None
        obj = _hdf5.read(f["ranks/0/chains"])
    if obj is None or "configurations" not in obj:
        return None
    x = obj["configurations"]
    return x.reshape(-1, x.shape[-1]).to(device)


@torch.no_grad()
def evaluate(h, model, bank, seed, output, digest, *, device="cuda", chains=8, sweeps=16, burn=128):
    output.mkdir(exist_ok=True, parents=True)
    for i in range(2):
        path = output / f"pilot-{i}.npz"
        key = seed + i * 100
        if path.exists():
            with np.load(path) as p:
                if (
                    str(p["sha"]) != digest
                    or int(p["seed"]) != key
                    or (int(p["chains"]), int(p["sweeps"]), int(p["burn"]))
                    != (chains, sweeps, burn)
                ):
                    raise ValueError("stale remeasurement")
            continue
        start = time.perf_counter()
        raw = balanced(h, model, key, bank, chains=chains, burn=burn, sweeps=sweeps, device=device)
        data, work = v.action(h, model, raw["x"])
        payload: dict[str, Any] = {
            k: np.asarray(t.cpu() if isinstance(t, torch.Tensor) else t) for k, t in raw.items()
        }
        payload.update({k: np.asarray(t) for k, t in work.items()})
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            **payload,
            data=data,
            sha=digest,
            seconds=time.perf_counter() - start,
            job=os.environ["SLURM_JOB_ID"],
        )
        tmp.replace(path)
        print(output, i, work, raw["pilot_ess"], time.perf_counter() - start, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("--step", type=int, default=4000)
    p.add_argument("--history", type=Path)
    p.add_argument("--cpu-smoke", action="store_true")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    device = "cpu" if a.cpu_smoke else "cuda"
    h, model, cfg, seal = v.restore(a.inputs, a.source, a.step, device)
    if a.history:
        model.load_state_dict(load_model_state(a.history))
        bank = load_tuple_configurations(a.history).flatten(0, 1).to(device)
        digest = v.train.sha(a.history)
    else:
        digest = seal["checkpoint_sha"]
        bank = starts(a.source / f"state-{a.step}.chk", device) if cfg["arm"] != v.train.B else None
    if bank is not None:
        h.space.check(bank)
    if a.cpu_smoke:
        raw = balanced(h, model, a.seed, bank, chains=2, burn=2, sweeps=2, device=device)
        print(torch.as_tensor(raw["x"]).shape, raw["pilot_ess"])
    else:
        evaluate(h, model, bank, a.seed, a.output, digest)


if __name__ == "__main__":
    main()
