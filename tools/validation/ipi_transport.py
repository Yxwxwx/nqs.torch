"""Stage-wise scalar IPI validation. Save samples and coefficients without ED access."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from ipi_spin import AuthorIPI, SpinChains, TransportRBM, spin_action

from nqs_torch.driver import ExcitedVMC
from nqs_torch.hilbert import Q, Space
from nqs_torch.optimizer import IPISolver
from nqs_torch.vqs import MultiState


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


@torch.no_grad()
def estimate(net, sampler, rng, lam, initial=False):
    x = sampler.sample(net, rng, initial=initial)
    n = x.shape[1]
    flips = x[:, None] * (1 - 2 * torch.eye(n, device=x.device))
    log = net.initial if initial else net
    diag = spin_action(x, lam)
    off = torch.cat([log(batch) for batch in flips.flatten(0, 1).split(4096)])
    local = diag - (off.reshape(-1, n) - log(x)[:, None]).exp().sum(1)
    return float(local.mean().real), float(local.var(correction=0))


def run(root, request, device, *, debug=False):
    start = time.perf_counter()
    chain = request == "R1-02"
    i = int(request[-2:]) - 1
    tag = "chain" if chain else ["gs", "k00", "k10", "k11", "k21", "k22"][i]
    n = 10 if chain else 16
    init = root / ("R1-init.npz" if chain else request + "-init.npz")
    seed = 42
    if not chain:
        with np.load(init) as data:
            seed = int(data["key"][0]) << 32 | int(data["key"][1])
    net = TransportRBM(init, tag).to(device).eval()
    sampler = SpinChains(n)
    state = MultiState(
        Space([(Q(), Q())] * n),
        model=net,
        sampling=sampler,
        n_samples=sampler.chains * sampler.draws,
        memory=None,
        seed=seed,
    )
    optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
    solver = IPISolver(method="author", rcond=1e-5, acond=1e-7)
    grid = (
        [(1 - math.exp(-3 * j / 19)) / (1 - math.exp(-3)) for j in range(20)]
        if chain
        else [0.329 * j / 25 for j in range(26)]
    )
    output = root / (("smoke-" if debug else "") + request)
    output.mkdir(exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    fp = sha(init.read_bytes())
    restart = output / "restart.pt"
    if (output / "sealed.json").exists():
        raise FileExistsError(output)
    offset = 0.0
    j = 1
    k = 0
    variances = []
    shift = None
    rng = state.sampler_rng
    metadata = {
        "run_id": request,
        "tag": tag,
        "seed": 42,
        "folded_seed": seed,
        "initial_sha": fp,
        "grid": grid,
        "source": revision,
        "job": job,
        "sampler": [sampler.chains, sampler.draws],
        "dtype": "complex128",
        "n_params": sum(p.numel() for p in net.parameters()),
    }
    if restart.exists():
        data = torch.load(restart, map_location="cpu", weights_only=True)
        if fp != data["initial_sha"] or data["run_id"] != request:
            raise ValueError("incompatible restart")
        net.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        rng.set_state(data["rng"])
        j, k, shift, energy, variances, offset = (
            data[a] for a in ("j", "k", "shift", "energy", "variances", "elapsed")
        )
    else:
        energy, var = estimate(net, sampler, rng, 0.0, initial=chain)
        torch.save(
            dict(metadata, model=net.state_dict(), energy=energy, variance=var),
            output / "segment-00.pt",
        )
    print(metadata, flush=True)

    def elapsed():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return offset + time.perf_counter() - start

    def dump(payload, path):
        torch.save(payload, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    while j < len(grid):
        lam = grid[j]
        if k == 0:
            x = sampler.sample(net, rng, initial=chain and j == 1)
            shift = energy + (lam - grid[j - 1]) * float(spin_action(x, 1.0).mean())
        vmc = ExcitedVMC(
            lam, state=state, objective=AuthorIPI(shift), preconditioner=solver, optimizer=optimizer
        )
        while k < 100:
            k += 1
            high, low, period = (0.2, 0.001, 90) if chain else (0.02, 0.0005, 100)
            rate = low + (high - low) * math.cos(0.5 * math.pi * min(1, k / period)) ** 2
            optimizer.param_groups[0]["lr"] = rate
            result = vmc.step(monitor_update=True)
            info = dict(result.diagnostics)
            rows = info.pop("centers")
            spectrum = info.pop("spectrum")
            variances.append(result.loss)
            stop = k == 100 or (
                k >= 10 and float(np.std(variances[-10:])) / 10 <= 1e-4
                if chain
                else result.loss < 5e-5
            )
            if debug:
                stop = k >= 2
            step_key = f"{j:02d}-{k:03d}"
            params = torch.cat([p.detach().flatten() for p in net.parameters()]).cpu().numpy()
            np.savez(
                output / f"step-{step_key}.npz",
                parameters=params,
                spins=np.packbits((rows < 0).cpu().numpy(), axis=1, bitorder="little"),
                singular=spectrum.cpu().numpy(),
            )
            rec = dict(
                info,
                run_id=request,
                job=job,
                seed=42,
                source=revision,
                segment=j,
                attempt=k,
                lam=lam,
                shift=shift,
                theta_sha=sha(params.tobytes()),
                elapsed=elapsed(),
                step_s=result.seconds,
                stages=result.stage_seconds,
                rate=rate,
                variance=result.loss,
                energy=result.physical_energy,
                energy_imag=result.energy_imag,
                peak_bytes=result.peak_gpu_bytes,
                accepted=True,
            )
            with (output / "steps.jsonl").open("a") as file:
                print(json.dumps(rec, default=float, allow_nan=False), file=file)
            if stop:
                energy, var = estimate(net, sampler, rng, lam)
                dump(
                    dict(
                        metadata,
                        model=net.state_dict(),
                        record=rec,
                        energy=energy,
                        variance=var,
                        elapsed=elapsed(),
                    ),
                    output / f"segment-{j:02d}.pt",
                )
                print(j, lam, k, shift, energy, var, elapsed(), flush=True)
                k, variances, j = 0, [], j + 1
            dump(
                dict(
                    metadata,
                    j=j,
                    k=k,
                    shift=shift,
                    energy=energy,
                    variances=variances,
                    rng=rng.get_state(),
                    model=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    elapsed=elapsed(),
                ),
                restart,
            )
            if stop:
                break
        if debug:
            break
    (output / "sealed.json").write_text(
        json.dumps(
            dict(
                metadata,
                elapsed=elapsed(),
                debug=debug,
                checkpoints={f.name: sha(f.read_bytes()) for f in output.glob("segment-*.pt")},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    run(
        Path(os.environ["IPI_RUN"]),
        args.case,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        debug=args.debug,
    )
