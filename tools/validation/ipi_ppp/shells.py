"""Compare projected residuals by oscillator shell and actual Schmidt support."""

import json
import os
import sys
from pathlib import Path

import torch

from nqs_torch.estimator._schmidt import SchmidtFrame, weighted_pair
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.continuation import latest
from tools.validation.ipi_ppp.ground_charge import ChargeEnvelope
from tools.validation.ipi_ppp.lift import resume
from tools.validation.ipi_ppp.recover import action, factors, restore
from tools.validation.ipi_ppp.trial import clock


def endpoints(case, parent):
    if case == "opt":
        _, op, m, _, p, _, origin = latest(case)
        base, state, origin = resume(m, origin, parent)
        base.share_features = True
        return op, p, base, state["tau"], [("fixed", base, origin["sha"])]
    root = Path("runs/ipi_ppp_repair4")
    op, m, p, _, _ = restore("gs", 0)
    model = m.source
    path = root / "saved/vmc24.pt"
    assert digest(path) == json.loads((root / "saved/log.json").read_bytes())["checks"][-1]["sha"]
    model.theta.copy_(torch.load(path, map_location="cuda", weights_only=True)["theta"])
    dressed = ChargeEnvelope(model)
    learned = root / parent / "charge.pt"
    rec = json.loads((root / parent / "log.json").read_bytes())
    assert rec["initial"] == digest(path) and rec["seal"] == digest(learned)
    dressed.weight.copy_(torch.load(learned, map_location="cuda", weights_only=True)["weight"])
    return op, p, m, 1.0, [("old", model, digest(path)), ("shared", dressed, digest(learned))]


@torch.no_grad()
def run(case, parent):
    t = clock()
    op, p, source, tau, models = endpoints(case, parent)
    data = []
    for j in range(4):
        seed = 1888111200 + 10000 * int(case == "opt") + 2 * j
        d, y, we, wv = factors(source, p, 2048, seed)
        mult = y.sum(1).clamp_max(5)
        for label, m, sha in models:
            psi, h, ep, u, _ = action(op, m, d, y, tau)
            q, r, e = weighted_pair(psi, h, we, wv)
            q2, r2 = q.square(), r.square()
            norm = r2.sum()
            frame = SchmidtFrame.decompose(q.cpu())
            blocks = []
            for tol in (1e-6, 1e-10, 1e-12):
                f = frame.truncate(tol)
                fractions = [float(z.square().sum() / norm.cpu()) for z in f.blocks(r.cpu())]
                if abs(sum(fractions) - 1) > 1e-8:
                    raise ArithmeticError("lost residual")
                blocks.append(dict(tol=tol, rank=len(f.values), fractions=fractions))
            mass = r2.sum(0)
            bins = torch.nn.functional.one_hot(mult, 6).double()
            item = dict(
                seed=seed,
                label=label,
                sha=sha,
                width=u.shape[1],
                energy=float(e),
                rho=float(norm.sqrt()),
                psi=(q2.sum(0) @ bins).tolist(),
                shell=(mass @ bins / norm).tolist(),
                blocks=blocks,
                peak_word=float(mass.max() / norm),
                electron_ess=float(norm.square() / r2.sum(1).square().sum()),
            )
            data.append(item)
            print(j, label, item["rho"], item["shell"], flush=True)
            out = dict(
                job=os.environ["SLURM_JOB_ID"],
                source_job=parent,
                tau=tau,
                samples=data,
                elapsed=clock() - t,
                peak=torch.cuda.max_memory_allocated(),
            )
            Path("out/log.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
