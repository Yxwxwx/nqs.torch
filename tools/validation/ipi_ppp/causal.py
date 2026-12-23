"""Common archived inputs and independent physical measurements for PPP controls."""

import json
import os
from pathlib import Path
from typing import Any

import torch

from nqs_torch.estimator._product_guard import _core_moments
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.ground_charge import ChargeEnvelope
from tools.validation.ipi_ppp.ground_probe import paired, stats
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.trial import clock

ROOT = Path("runs/ipi_ppp_repair5")
OUT = Path("out")


def protocol():
    torch.use_deterministic_algorithms(True)
    return json.loads((ROOT / "manifest.json").read_bytes())


def initial(checks, arm) -> tuple[dict[str, Any], float]:
    t = clock()
    return dict(
        job=os.environ["SLURM_JOB_ID"],
        arm=arm,
        manifest=digest(ROOT / "manifest.json"),
        parents=checks["parents"],
        events=[],
        held=[],
    ), t


def save(log, t):
    log.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated())
    tmp = OUT / "tmp.json"
    tmp.write_text(json.dumps(log, allow_nan=False))
    tmp.replace(OUT / "log.json")


def ground(checks):
    op, m, old, _, _ = restore("gs", 0)
    assert op.n == 30 and op.levels == 3
    path = ROOT / "inputs/saved/vmc24.pt"
    assert digest(path) == checks["parents"]["ground"]
    m.source.theta.copy_(torch.load(path, map_location="cuda", weights_only=True)["theta"])
    path = ROOT / "inputs/3874532/charge.pt"
    assert digest(path) == checks["parents"]["shared"]
    cp = torch.load(path, map_location="cuda", weights_only=True)
    assert cp["seed"] == checks["ground"]["train"] and cp["cursor"] == 12
    return op, m.source, m.profiles.new.y, old, cp


def panels(old, seed, count=8192):
    return ProductPanels(old.electronic, old.vibration, count, seed)


def draws(old, key, parts=4):
    p = panels(old, key)
    data = [p.pools() for _ in range(parts)]
    return tuple(
        tuple(torch.cat(a) for a in zip(*side, strict=True)) for side in zip(*data, strict=True)
    )


def evaluate(op, m, core, streams, step, baseline=None, tau=1.0):
    start = clock()
    a, b = _core_moments(op, m, tau, streams[0], core, None, 512)
    e = paired(a, b)
    c, d = _core_moments(op, m, tau, streams[1], core, e[0], 512)
    r = paired(c, d).sqrt()
    path = OUT / f"held{step}.pt"
    torch.save((a, b, c, d), path)
    norm, rms = stats(e), stats(r)
    sq, err = stats(r.square())
    ess = [float(w.sum().square() / w.square().sum()) for w in (b, c)]
    obs = dict(
        step=step,
        energy=norm,
        rho=rms,
        rho2_site=sq / op.n,
        upper=(sq + 3 * err) ** 0.5,
        ess=ess,
        sha=digest(path),
        seconds=clock() - start,
    )
    if baseline is not None:
        obs.update(delta=stats(e - baseline[0]), delta_rho=stats(r - baseline[1]))
    return obs, (e, r)


def shared_state(base, cp):
    model = ChargeEnvelope(base)
    model.weight.copy_(cp["weight"])
    return model


def snapshot(filename, **data: Any):
    path = OUT / filename
    torch.save(data, path)
    return digest(path)
