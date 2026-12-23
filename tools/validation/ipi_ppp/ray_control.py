"""Matched diagnostic only. The fitted minimum-residual ray cannot promote a path."""

import json
import sys

import torch

from nqs_torch.gradient._product_fit import retract
from tools.validation.ipi_ppp.causal import OUT, ROOT, initial, panels, protocol, save, snapshot
from tools.validation.ipi_ppp.factorial import indices, load_parent
from tools.validation.ipi_ppp.factorial_run import judge


@torch.no_grad()
def run(case, arm):
    assert case == "opt"
    cfg = protocol()
    log, t = initial(cfg, "MR" + arm)
    _, op, m, old = load_parent(cfg)
    ix = indices(m, arm)
    cp = json.loads((ROOT / "rays.json").read_bytes())[arm]
    target = m.theta.new_tensor(cp["mr_coeff"])
    tau = cfg["physics"]["trial"]
    seed = cfg["optical"]["train"] + 50000
    p = panels(old, seed)
    fit, dist = retract(m, m.chart(ix), target, p.joint(), p.joint())
    log.update(
        tau=tau,
        fit=fit,
        distance=dist,
        seed=seed,
        sha=snapshot("mr.pt", theta=m.theta, coeff=target),
    )
    m.theta.copy_(torch.load(OUT / "mr.pt", weights_only=True, map_location="cuda")["theta"])
    rec = judge(op, m, tau, panels(old, cfg["optical"]["held"] + 100), "eval1")
    log["held"].append(rec)
    print(rec, flush=True)
    save(log, t)


if __name__ == "__main__":
    run(*sys.argv[1:])
