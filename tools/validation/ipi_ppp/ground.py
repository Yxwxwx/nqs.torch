"""Energy-only VMC at fixed physical coupling. No inverse iteration or excited-state input."""

import json
import os
import sys
from pathlib import Path

import torch

from nqs_torch.estimator._product_guard import observe
from nqs_torch.sampler.vibronic import ProductPanels
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp.recheck import symmetry
from tools.validation.ipi_ppp.recover import restore
from tools.validation.ipi_ppp.split import advance
from tools.validation.ipi_ppp.trial import clock


@torch.no_grad()
def main(case, parent, total):
    t = clock()
    folder = Path("runs/ipi_ppp_repair/validation") / parent
    log = json.loads((folder / "log.json").read_bytes())
    assert log["job"] == parent and log["mode"] == "sr" and case == "gs"
    assert all(abc == [1.0] * 3 for abc in log["path"])
    assert all(not leg.get("rejected") for leg in log["legs"])
    op, template, old, meta, _ = restore(case, 0)
    assert log["meta"] == meta
    m = template.source
    path = folder / "leg1.pt"
    assert digest(path) == log["legs"][-1]["sha"]
    state = torch.load(path, map_location="cuda", weights_only=True)
    m.theta = torch.nn.Parameter(state["theta"].clone())
    seed = log["seed"]

    def draw(offset):
        return ProductPanels(old.electronic, old.vibration, 8192, seed + offset)

    p = draw(0)
    p.cursor = state["cursor"]
    n = sum(len(leg["steps"]) for leg in log["legs"])
    assert n == 6 and n < int(total) < 1000
    steps, checks = [], []
    record: dict[str, object] = dict(
        job=os.environ["SLURM_JOB_ID"],
        mode="energy_sr",
        parent=parent,
        initial=digest(path),
        previous_seconds=log["elapsed"],
        seed=seed,
        initial_cursor=p.cursor,
        start=n,
        coupling=[1.0] * 3,
        width=log["width"],
        steps=steps,
        checks=checks,
    )
    core = template.profiles.new.y

    def write():
        record.update(elapsed=clock() - t, peak=torch.cuda.max_memory_allocated(), completed=n)
        Path("out/log.json").write_text(json.dumps(record, allow_nan=False))

    while n < int(total):
        theta = m.theta.detach().clone()
        try:
            advance(op, m, p, steps, None, log["width"], "sr")
            if not torch.isfinite(m.theta).all():
                raise ArithmeticError("invalid VMC state")
        except ArithmeticError as exc:
            m.theta.copy_(theta)
            record["failure"] = str(exc)
            break
        n += 1
        if n % 6 == 0 or n == int(total):
            obs = observe(op, m, 1.0, draw(25000 + n), core=core)
            path = Path(f"out/vmc{n}.pt")
            torch.save(dict(theta=m.theta.detach(), cursor=p.cursor, seed=seed, step=n), path)
            checks.append(dict(step=n, cursor=p.cursor, sha=digest(path), **obs))
            print(n, obs, flush=True)
            write()

    path = Path("out/sealed.pt")
    torch.save(dict(theta=m.theta.detach(), cursor=p.cursor, seed=seed, step=n), path)
    record["seal"] = digest(path)
    record["train_seconds"] = clock() - t
    write()
    independent = draw(50000)
    record["symmetry"] = symmetry(op, m, independent, 1.0, 1)
    record["independent"] = observe(op, m, 1.0, independent, core=core)
    write()
    print("held", record["independent"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
