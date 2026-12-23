"""One prespecified larger optical panel. No state promotion or training."""

import json
import sys

import torch

from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.causal import ROOT, initial, panels, protocol, save
from tools.validation.ipi_ppp.factorial import load_parent
from tools.validation.ipi_ppp.factorial_run import judge


@torch.no_grad()
def run(case, job):
    assert case == "opt"
    cfg = protocol()
    log, t = initial(cfg, "confirm")
    _, op, m, old = load_parent(cfg)
    folder = ROOT / job
    prior = json.loads((folder / "log.json").read_bytes())
    path = folder / "candidate12.pt"
    assert prior["events"][-1]["sha"] == digest(path)
    assert prior["parents"] == cfg["parents"] and prior["job"] == job
    cp = torch.load(path, map_location="cuda", weights_only=True)
    tau = cfg["physics"]["trial"]
    assert cp["tau"] == tau
    m.theta.copy_(cp["theta"])
    seed = cfg["optical"]["repeat"]
    log.update(parent_job=job, input=digest(path), seed=seed, tau=tau)
    rec = judge(op, m, tau, panels(old, seed, 32768), "confirm")
    log["held"].append(rec)
    save(log, t)
    print(rec, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
