"""Independent two-pool residual and numerical Schmidt diagnostics."""

import json
import os
import sys
import time
from pathlib import Path

import torch

from nqs_torch.estimator._schmidt import SchmidtFrame, weighted_pair
from tools.validation.ipi_ppp.recover import action, factors, restore


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(case):
    start = clock()
    for j in (2, 0):
        op, m, p, meta, indices = restore(case, j)
        print(meta, flush=True)
        for i in range(4):
            seed = 732100000 + 10000 * int(case == "opt") + j * 100 + i * 2
            d, y, we, wv = factors(m, p, 2048, seed)
            psi, h, ep, u, v = action(op, m, d, y, meta["tau"])
            q, r, e = weighted_pair(psi, h, we, wv)
            scale = we.sqrt()[:, None] * wv.sqrt()
            ep = ep * scale / (psi * scale).norm()
            frame = SchmidtFrame.decompose(q.cpu())
            stats = []
            for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
                b = frame.truncate(tol)
                parts = b.blocks(r.cpu())
                norms = [float(z.square().sum()) for z in parts]
                torch.testing.assert_close(
                    sum(norms), float(r.square().sum()), rtol=1e-9, atol=1e-17
                )
                cross = b.blocks(ep.cpu())[-1]
                stats.append(
                    dict(
                        tol=tol,
                        rank=len(b.values),
                        blocks=norms,
                        eta=norms[-1] / sum(norms),
                        coupling_defect=float((parts[-1] - cross).norm()),
                        omitted=float(frame.values[len(b.values) :].norm()),
                    )
                )
            a = r.square().sum(1)
            record = dict(
                **meta,
                trial=os.environ["SLURM_JOB_ID"],
                seed=seed,
                panel=i,
                n=len(d),
                ny=len(y),
                raw_width=u.shape[1],
                electron_ess=float(a.sum().square() / a.square().sum()),
                peak_mass=float(a.max() / a.sum()),
                rho=float(r.norm()),
                energy=float(e),
                spectrum=frame.values.tolist(),
                stats=stats,
                elapsed=clock() - start,
                peak=torch.cuda.max_memory_allocated(),
            )
            with Path("out/data.jsonl").open("a") as fp:
                print(json.dumps(record, allow_nan=False), file=fp)
            print(j, i, len(y), stats[1], record["elapsed"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
