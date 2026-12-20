"""Development-only frozen panel comparisons. Never run on the sealed geometries."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from common import dev_case, restore_theta, tensor_identity

from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import (
    PhysicalPanel,
    RejectedStep,
    Trial,
    displaced,
    physical_frame,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._ipi import restore_rows
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState


def defects(system, d):
    q = system.basis
    g = system.force
    err = system.t.T @ (system.b @ d + system.r)
    b = restore_rows(system.b @ d, q)
    hor = restore_rows(system.r, q) + b - q @ (q.mH @ b)
    return [float(t.norm()) for t in (g, err, system.r, hor)]


class Full:
    """Offline linear and nonlinear responses. Form only requested JVPs in ket tiles."""

    def __init__(self, h, model):
        self.h = h.to_scipy_csr(chunk_size=256)
        idx = h.space.index
        self.x = idx.unrank(torch.arange(idx.dimension))
        self.layout = RealParameterLayout(model)
        self.model = model
        self.base = model.amplitude(self.x)
        self.initial = self.frame(self.base)

    def frame(self, y):
        return physical_frame(y, torch.from_numpy(self.h @ y.numpy()), 0.0)

    def at(self, d):
        return self.frame(displaced(self.layout, d, lambda model: model.amplitude(self.x)))

    def linear(self, directions):
        # Never materialize all ket-by-head-by-parameter derivatives on the 9-orbital space.
        d = torch.stack(directions, dim=1)
        net = self.model.module
        out = self.base.new_zeros(*self.base.shape, len(directions))
        zero = self.base.new_zeros(1, self.base.size(1))
        for x, y in zip(self.x.split(384), out.split(384), strict=True):
            for j, cols, jac in net.amplitude_jacobian_blocks(x, zero, self.layout, 384):
                y[:, j] += jac @ d[cols]
        return [self.frame(self.base + y) for y in out.unbind(-1)]


def evaluate(h, state, batch):
    state.set_fixed_batch(batch)
    return BlockIPI().evaluate(h, state)


def select(e, solution, panel, refit=False):
    trial = Trial(panel=panel, refit=refit)
    try:
        d = -trial.select_step(e, solution)
    except RejectedStep:
        d = None
    return d, trial.log["trials"]


def compare(full, e, solution, panel, refit=False):
    tic = perf_counter()
    d, trials = select(e, solution, panel, refit)
    elapsed = perf_counter() - tic
    if d is None:
        return dict(
            selected=0,
            step=0.0,
            correction=False,
            selected_gain=0.0,
            selection_seconds=elapsed,
            keep=1.0,
            held_gain=0.0,
            selected_attempts=len(trials),
            identity_rejects=sum(t["reason"] == "identity" for t in trials),
        )
    final = full.at(d)
    return dict(
        selected=1,
        step=trials[-1]["alpha"],
        correction=trials[-1]["correction"] == "applied",
        selected_gain=float(full.initial.norm - final.norm),
        selection_seconds=elapsed,
        keep=full.initial.retained(final),
        held_gain=float(panel(e.layout.model).norm) - trials[-1]["residual"],
        selected_attempts=len(trials),
        identity_rejects=sum(t["reason"] == "identity" for t in trials),
    )


def half_cut(spectrum, rank):
    if rank <= 1:
        return None
    cut = rank // 2
    while cut < rank and spectrum[cut - 1] - spectrum[cut] <= 1e-10 * spectrum[0]:
        cut += 1
    return float((spectrum[cut] + spectrum[cut - 1]) * 0.5 / spectrum[0]) if cut < rank else None


def candidates(a):
    last = None
    for rho in (1e-6, 1e-3):
        start = perf_counter()
        solution = IPISolver(rcond=rho).solve(a.ipi)
        duration = perf_counter() - start
        info = solution.diagnostics
        rank = info["effective_rank"]
        if rank == last:
            yield "same", rho, solution, duration
            cut = half_cut(info["tangent_spectrum"], rank)
            if cut is not None:
                start = perf_counter()
                reduced = IPISolver(rcond=cut).solve(a.ipi)
                yield "half", cut, reduced, perf_counter() - start
        else:
            yield "standard", rho, solution, duration
        last = rank


@torch.no_grad()
def audit(suite, seed, tag, mode, *, pairs=8):
    folder = Path(os.environ["IPI_RUN"]) / "frozen" / f"{suite}-{seed}"
    support, (n, k, k2, cap), driver = dev_case(suite, seed)
    state = driver.state
    assert isinstance(driver.preconditioner, IPISolver)
    meta = json.loads((folder / f"{tag}.json").read_text())
    restore_theta(state.model, folder / f"{tag}.npy")
    assert meta["sha256"] == tensor_identity(RealParameterLayout(state.model).pack_parameters())
    h = support.path(meta["lam"])
    full = Full(h, state.model)
    dense = suite != "D9"
    sample = support.sampling(
        n, first=k if mode != "uniform" else 0, second=k2 if mode == "second" else 0, capacity=cap
    )
    oracle = exact = None
    if dense:
        oracle = BlockIPI().evaluate(
            h, MultiState(state.space, model=state.model, sampling=ExactSum())
        )
        assert oracle.ipi is not None
        exact = driver.preconditioner.solve(oracle.ipi)
    records = []
    signals = []
    for pair in range(pairs):

        def panel(name):
            return sample.draw(state.space, stream_key(seed, "frozen/" + tag + "/" + name, pair))

        a_batch = panel("A")
        b_batch = panel("B")
        if mode == "pooled":
            other = panel("A2")
            a_batch = MeasureBatch(
                torch.cat([a_batch.configurations, other.configurations]),
                torch.cat([a_batch.log_measure, other.log_measure]),
            )
        tic = perf_counter()
        a = evaluate(h, state, a_batch)
        design_time = perf_counter() - tic
        b = evaluate(h, state, b_batch)
        signals.extend([a.force, b.force])
        check = PhysicalPanel(h, state, b_batch)
        on_a = PhysicalPanel(h, state, a_batch)
        proposals = list(candidates(a))
        dirs = [-item[2].direction for item in proposals]
        linear = full.linear(dirs)
        common = dict(
            suite=suite,
            seed=seed,
            point=tag,
            theta=meta["sha256"],
            lam=meta["lam"],
            layer=mode,
            pair=pair,
            centers=len(a_batch.configurations),
            union=len(torch.unique(a_batch.configurations, dim=0)),
            a_ids=state.space.index.rank(a_batch.configurations).tolist(),
            b_ids=state.space.index.rank(b_batch.configurations).tolist(),
            shared=int(
                (a_batch.configurations[:, None] == b_batch.configurations).all(-1).any(-1).sum()
            ),
            kets=a.diagnostics["kets"],
            edges=a.diagnostics["edges"],
            allocation=sample.allocation,
            design_seconds=design_time,
            full_pre=float(full.initial.norm),
            full_nodes=full.initial.nodes,
            node_residual=full.initial.node_residual,
            a_pre=float(on_a(state.model).norm),
            b_pre=float(check(state.model).norm),
        )
        for (label, rho, sol, cost), d, lin in zip(proposals, dirs, linear, strict=True):
            info = sol.diagnostics
            spec = info["tangent_spectrum"]
            rank = info["effective_rank"]
            a0, ga, ar, ha = defects(a.ipi, d)
            b0, gb, br, hb = defects(b.ipi, d)
            aq = displaced(a.layout, d, on_a)
            bq = displaced(b.layout, d, check)
            final = full.at(d)
            record = dict(
                common,
                kind=label,
                rho=rho,
                rank=rank,
                smin=float(spec[rank - 1] / spec[0]),
                skew=float(info["skew"]),
                solve_seconds=cost,
                a_force=a0,
                b_force=b0,
                a_defect=ga,
                b_defect=gb,
                a_residual=ar,
                b_residual=br,
                a_horizontal=ha,
                b_horizontal=hb,
                a_post=float(aq.norm),
                b_post=float(bq.norm),
                full_post=float(final.norm),
                linear_post=float(lin.norm),
                linear_gain=float(full.initial.norm - lin.norm),
                unit_keep=full.initial.retained(final),
                unit_gain=float(full.initial.norm - final.norm),
                **compare(full, a, sol, check),
            )
            if label == "standard":
                record.update(
                    {"refit_" + key: v for key, v in compare(full, a, sol, check, True).items()}
                )
            if dense and rho == driver.preconditioner.rcond:
                assert oracle is not None and exact is not None
                complete = PhysicalPanel(h, state, oracle.measure)
                for prefix, ev, solution, selection in (
                    ("full_A", oracle, exact, check),
                    ("full_B", a, sol, complete),
                    ("both", oracle, exact, complete),
                ):
                    record.update(
                        {
                            prefix + "_" + key: v
                            for key, v in compare(full, ev, solution, selection).items()
                        }
                    )
            records.append(record)
        print(suite, seed, tag, mode, pair, records[-1]["rank"], design_time, flush=True)
        del a, b, proposals
    g = torch.stack(signals)
    sem = float((g - g.mean(0)).norm() / (len(g) * (len(g) - 1)) ** 0.5)
    mean = float(g.mean(0).norm())
    for r in records:
        r.update(sem=sem, mean_signal=mean)
        valid = (
            mean > 2 * sem
            and min(r["a_force"], r["b_force"], r["a_residual"], r["b_residual"]) > 1e-12
        )
        r["signal_unresolved"] = not valid
        for prefix in ("a", "b"):
            r[prefix + "_eta_gal"] = r[prefix + "_defect"] / r[prefix + "_force"] if valid else None
            r[prefix + "_eta_hor"] = (
                r[prefix + "_horizontal"] / r[prefix + "_residual"] if valid else None
            )
    keys = list(dict.fromkeys(k for r in records for k in r))
    file = folder / f"{tag}-{mode}-{os.environ['SLURM_JOB_ID']}.csv"
    with file.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suite")
    cli.add_argument("seed", type=int)
    cli.add_argument("tags", nargs="+")
    cli.add_argument("--modes", nargs="+", default=["uniform", "first", "second"])
    opt = cli.parse_args()
    for tag in opt.tags:
        for mode in opt.modes:
            audit(opt.suite, opt.seed, tag, mode)
