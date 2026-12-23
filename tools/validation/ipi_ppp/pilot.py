"""Freeze the nonlinear wavefunction and train a two-coordinate response bank."""

import json
import os
import sys
import time
from pathlib import Path

import torch

from tools.validation.ipi_ppp.directions import Bank
from tools.validation.ipi_ppp.recover import restore


@torch.no_grad()
def main(case):
    start = time.perf_counter()
    op, m, p, meta, ix = restore(case, 2)
    b = Bank(m, op)
    seed = 733100000 + 10000 * int(case == "opt")
    info = b.train(op, m, p, meta["tau"], seed)
    names = ["rows", "rbf", "coef", "mix_e", "mix_v", "arms"]
    torch.save({k: getattr(b, k) for k in names}, "out/bank.pt")
    torch.cuda.synchronize()
    report = dict(
        **meta,
        source_job=os.environ["SLURM_JOB_ID"],
        bank=info,
        elapsed=time.perf_counter() - start,
        peak=torch.cuda.max_memory_allocated(),
        seed=seed,
    )
    Path("out/pilot.json").write_text(json.dumps(report, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
