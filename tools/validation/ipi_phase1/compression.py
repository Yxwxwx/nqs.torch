"""Frozen inertia and equal-T controls. Compress K itself, not its squared normal equations."""

import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from common import dev_case, restore_theta, save
from replay import half_cut

from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import PhysicalPanel, RejectedStep, Trial
from nqs_torch.gradient._ipi import IPILinearSystem
from nqs_torch.optimizer import IPISolver


def compression(system):
    u, s, vt = torch.linalg.svd(
        system.t, full_matrices=False, driver="gesvd" if system.t.is_cuda else None
    )
    records = []
    k = u.T @ (system.b @ vt.T)
    ranks = set()
    for rho in (1e-6, 1e-3):
        rank = int((s > rho * s[0]).sum())
        if rank in ranks:
            rho = half_cut(s, rank)
            if rho is None:
                continue
            rank = int((s > rho * s[0]).sum())
        ranks.add(rank)
        a = k[:rank, :rank] / s[:rank]
        curvature = torch.linalg.eigvalsh((a + a.T) * 0.5)
        singular = torch.linalg.svdvals(a)
        records.append(
            dict(
                rank=rank,
                rho=rho,
                negative=int((curvature < -1e-9).sum()),
                positive=int((curvature > 1e-9).sum()),
                symmetric_min=float(curvature.min()),
                symmetric_max=float(curvature.max()),
                closest=float(curvature.abs().min()),
                singular_min=float(singular.min()),
                singular_max=float(singular.max()),
                asymmetry=float((a - a.T).norm() / a.norm()),
            )
        )
    return records


def equal_t(system, solver, solution):
    # Stack independent row equations in a single parameter chart. No new projections.
    idx = (
        torch.arange(len(system.r), device=system.t.device)
        .view(-1, system.basis.size(1))
        .T.flatten()
    )
    permuted = IPILinearSystem(system.t[idx], system.b[idx], system.r[idx], False)
    other = solver.solve(permuted)
    delta = other.direction - solution.direction
    return dict(
        relative=float(delta.norm() / solution.direction.norm()),
        tangent_error=float((system.t @ delta).norm()),
    )


@torch.no_grad()
def audit(suite, seed):
    folder = Path(os.environ["IPI_RUN"]) / "frozen" / f"{suite}-{seed}"
    support, (n, k, k2, m), _ = dev_case(suite, seed)
    records = []
    for second in (0, k2):
        sampler = support.sampling(n, first=k, second=second, capacity=m)
        d = support.driver(
            sampler, seed=seed, device="cuda", floor=0.02, rcond=1e-6 if suite == "DI" else 1e-3
        )
        st = d.state
        restore_theta(st.model, folder / "final.npy")
        for i in range(8):

            def draw(name):
                return sampler.draw(
                    st.space, stream_key(seed, "frozen/final/" + name, i), device=st.device
                )

            start = perf_counter()
            for groups in (
                [(), (2, 1), (1, 1, 1)] if i == 0 and suite != "DI" and not second else [()]
            ):
                st.set_fixed_batch(draw("A"))
                trial = Trial(panel=PhysicalPanel(d.H, st, draw("B"), groups), groups=groups)
                a = trial.evaluate(d.H, st)
                inertia = compression(a.ipi)
                row = dict(
                    suite=suite, seed=seed, second=second, groups=groups, pair=i, curvature=inertia
                )
                if i == 0:
                    assert isinstance(d.preconditioner, IPISolver)
                    assert a.ipi is not None
                    sol = d.preconditioner.solve(a.ipi)
                    row.update(force=float(a.force.norm()), direction=float(sol.direction.norm()))
                    if suite != "DI":
                        row["equal_T"] = equal_t(a.ipi, d.preconditioner, sol)
                    try:
                        trial.select_step(a, sol)
                    except RejectedStep:
                        pass
                    row.update(trials=trial.log["trials"])
                torch.cuda.synchronize()
                row["seconds_elapsed"] = perf_counter() - start
                records.append(row)
                del a, trial
    print(suite, seed, records[0], flush=True)
    save(folder / f"compression-{os.environ['SLURM_JOB_ID']}.json", records)


if __name__ == "__main__":
    for suite in ("DI", "D6", "D9"):
        audit(suite, int(sys.argv[1]))
