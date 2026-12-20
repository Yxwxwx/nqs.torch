"""No training. Separate subspace geometry, tangent prediction and finite displacement."""

import os
from pathlib import Path

import torch
from common import dev_case, restore_theta, save
from replay import Full, defects

from nqs_torch.gradient._ipi import restore_rows
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


@torch.no_grad()
def inspect(suite, seed):
    folder = Path(os.environ["IPI_RUN"]) / "frozen" / f"{suite}-{seed}"
    support, _, driver = dev_case(suite, seed, second=False)
    solver = driver.preconditioner
    assert isinstance(solver, IPISolver)
    model = driver.state.model
    results = []
    points = [("start", 0.25), ("first", 0.25), ("late", 0.75), ("final", 1.0)]
    if suite == "DI":
        points.insert(0, ("start", 1.0 / 16))
    for tag, lam in points:
        restore_theta(model, folder / (tag + ".npy"))
        h = support.path(lam)
        full = Full(h, model)
        op = BlockIPI().evaluate(h, MultiState(h.space, model=model, sampling=ExactSum()))
        eq = op.ipi
        assert eq is not None
        sol = solver.solve(eq)
        d = -sol.direction
        force, err, norm, pred = defects(eq, d)
        q = eq.basis
        assert q is not None
        delta = restore_rows(eq.t @ d, q)
        assert torch.equal(op.measure.configurations, full.x)
        assert torch.allclose(full.initial.norm, full.frame(q).norm, atol=1e-9)
        record: dict = dict(
            suite=suite,
            seed=seed,
            point=tag,
            lam=lam,
            pre=float(full.initial.norm),
            force=force,
            err=err,
            eta_hor=pred / norm,
            negative=int(sol.diagnostics["negative_curvatures"]),
            rank=sol.diagnostics["effective_rank"],
            delta_norm=float(delta.norm()),
            step_norm=float(d.norm()),
            trials=[],
        )
        alphas = [1.0, 0.5, 0.25]
        linear = full.linear([alpha * d for alpha in alphas])
        for a, raw in zip(alphas, linear, strict=True):
            horizontal = full.frame(q + a * delta)
            real = full.at(a * d)
            item: dict = dict(alpha=a)
            for name, test in [("horizontal", horizontal), ("raw", raw), ("actual", real)]:
                item[name] = dict(norm=float(test.norm), keep=full.initial.retained(test))
            record["trials"].append(item)
        print(
            suite,
            seed,
            tag,
            lam,
            record["rank"],
            round(record["eta_hor"], 6),
            round(record["delta_norm"], 6),
            round(norm, 6),
            record["trials"][-1],
        )
        results.append(record)
    save(folder / f"ideal-{os.environ['SLURM_JOB_ID']}.json", results)


if __name__ == "__main__":
    for name in ("DI", "D6"):
        for seed in (1801, 1802):
            inspect(name, seed)
