"""Archive sufficient panel statistics with explicit, frozen SR coordinates."""

import sys

import torch

from nqs_torch.estimator._product_guard import residual_pilot
from nqs_torch.sampler.vibronic import PilotMixture
from tools.validation.ipi_ppp.causal import (
    ground,
    initial,
    panels,
    protocol,
    save,
    shared_state,
    snapshot,
)
from tools.validation.ipi_ppp.causal_forms import centered, moments, whiten
from tools.validation.ipi_ppp.split import energy_sr
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def run(case, stage):
    assert case == "gs"
    cfg = protocol()
    log, t = initial(cfg, "audit" + stage)
    op, base, _, old, cp = ground(cfg)
    m = shared_state(base, cp)
    if stage == "0":
        m.weight.zero_()
    seed = 1887421200 if stage == "0" else cfg["audit"]["solve"]
    p = panels(old, seed)
    rows, mass, chart = residual_pilot(op, base, 1.0, p, width=144)
    n = base.n_electronic
    p.electronic = PilotMixture(p.electronic, rows[:, :n], mass)
    p.vibration = PilotMixture(p.vibration, rows[:, n:], mass)
    idx = chart.indices
    log.update(seed=seed, indices=idx.tolist(), start=stage)
    log["model"] = snapshot(
        "start.pt", idx=idx, theta=base.theta, weight=m.weight, pilot=rows, mass=mass
    )
    for j in range(10):
        tick = clock()
        ps = (
            p
            if j < 8
            else panels(old, cfg["audit"]["calibration" if j == 8 else "test"] + 100 * int(stage))
        )
        if j >= 8:
            ps.electronic = p.electronic
            ps.vibration = p.vibration
        pools = ps.pools()
        data = moments(op, m, idx, pools)
        g, h = data["gram"], data["h"]
        s, force, e = centered(g, h)
        k = data["k"]
        rec = {}
        width = len(k)
        historical = energy_sr(g[:width, :width], k, rec)
        data.update(
            s=s,
            force=force,
            energy=e,
            ray=historical,
            pools=pools,
            coulomb=op.electronic_diagonal(data["rows"]),
        )
        for name, sl in [
            ("old", slice(0, width - 1)),
            ("charge", slice(width - 1, None)),
            ("joint", slice(None)),
        ]:
            frame, eig = whiten(s[sl, sl])
            data[name] = dict(frame=frame, eig=eig, raw=-frame @ (frame.T @ force[sl]))
        key = snapshot(f"panel{j}.pt", **data)
        info = dict(index=j, sha=key, old=rec, ess=float(data["ess"]), seconds=clock() - tick)
        print(info, flush=True)
        log["events"].append(info)
        save(log, t)


if __name__ == "__main__":
    run(*sys.argv[1:])
