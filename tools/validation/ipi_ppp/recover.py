"""Read-only decoding of the Phase VI PPP development snapshots."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.validation.ipi_phase6.seal import digest


def read_legacy(path):
    # The archived trial gauge includes a NumPy array alongside the tensors.
    reconstruct = getattr(import_module("numpy._core.multiarray"), "_reconstruct")
    with torch.serialization.safe_globals(
        [
            reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.complex128)),
        ]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


def restore(case, inner, device="cuda"):
    sys.path.insert(0, str(Path("runs/ipi_ppp_repair/legacy").resolve()))
    load = import_module("restart").load
    rebind = import_module("restart").rebind

    job, idx, prior = {"gs": ("3865452", 1, "3862179"), "opt": ("3865456", 0, "3862182")}[case]
    root = Path("snapshot")
    folder = root / job / "out"
    ref = json.loads((folder / f"case-{idx}.json").read_bytes())
    events = root / prior / "out/events.jsonl"
    assert ref["parent"] == prior and ref["log"] == digest(events)
    event = json.loads(events.read_bytes().splitlines()[idx])
    parent = json.loads((root / prior / "out/summary.json").read_bytes())["parent"]
    cfg, _, op, m, guide, p = load(root, parent, device)
    path = folder / f"case-{idx}-{inner}.pt"
    data = read_legacy(path)
    rebind(m, data["beta"].to(device), data["states"]["zero"].to(device))
    assert data["indices"].tolist() == event["steps"][inner]["directions"]
    meta: dict[str, Any] = dict(
        src=digest(path),
        job=job,
        inner=inner,
        tau=event["end"],
        nparam=m.theta.numel(),
        target=cfg["target"],
        rtol=cfg["gram_rtol"],
    )
    return op, m, p, meta, data["indices"].to(device)


def factors(m, panels, n, seed):
    def draw(law, key):
        x = law.draw(n, torch.Generator(device=m.theta.device).manual_seed(key))
        return x, (-law.log_prob(x)).exp() / n

    d, we = draw(panels.electronic, seed)
    y, w = draw(panels.vibration, seed + 1)
    core = m.profiles.new.y
    take = y.sum(1) > 2
    z, ix = torch.unique(y[take], dim=0, return_inverse=True)
    shell = torch.cat((core, z))
    wv = torch.cat((w.new_ones(len(core)), w.new_zeros(len(z)).index_add_(0, ix, w[take])))
    return d, shell, we, wv


def action(op, m, d, y, tau):
    u, v, el, vib = m.factor_values(d, y)
    psi = u @ v.T
    h = torch.zeros_like(psi)
    ep = torch.zeros_like(psi)
    for j, (weight, a, b) in enumerate(op.factor_actions(d, y, u, v, el, vib, tau)):
        if j < op.n - 1:
            ep.addmm_(a, b.T, alpha=weight)
        else:
            h.addmm_(a, b.T, alpha=weight)
    return psi, h + ep, ep, u, v
