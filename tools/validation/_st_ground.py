"""Validation-only sparse ground and shared multiroot projections on real QC rows."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
import torch
from _st_prior import Exhausted, PriorBudget, SpectrumProposal, Support, group, keys, tensor


def solve_ground(
    h,
    budget: PriorBudget,
    *,
    initial=None,
    two_s=0,
    joint_root=None,
    tolerance=1e-4,
    precondition=True,
):
    """Keep the full external H image, even on the last allowed Davidson iteration."""
    support = Support(h, budget, two_s)
    _, ne, ms = h.space.fermion_layout
    if initial is None:
        if ms or two_s or ne % 2:
            raise ValueError("open shells require explicit spin-projected seeds")
        initial = [bytes([3] * (ne // 2) + [0] * (support.n - ne // 2))]
    if not initial or len(initial) > budget.internal or tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("invalid initial support or tolerance")
    h.space.check(tensor(initial))
    k = joint_root
    if k is not None and (k < 1 or not precondition):
        raise ValueError("joint search requires a positive guarded ordinal")
    ids = [0] if k is None else sorted({0, k - 1, k, k + 1})
    method = ("diag_ground" if precondition else "ground") if k is None else "diag_joint"
    result = SpectrumProposal("budget_exhausted", root=0 if k is None else k, costs=support.cost)
    try:
        groups = sorted(set(map(group, initial)))
        support.append(support.explicit_basis(groups, budget.columns))
        if set(groups) != support.explicit:
            raise Exhausted("seed_columns")
        previous = None
        for iteration in range(budget.rounds + 1):
            values, y, hy = support.levels()
            if ids[-1] >= len(values):
                raise Exhausted("insufficient_protection")
            r = hy[:, ids] - y[:, ids] * values[ids]
            sigma = np.linalg.norm(r, axis=0)
            if not np.isfinite(sigma).all():
                raise ArithmeticError("nonfinite residual")
            active = np.any(support.q != 0, axis=1)
            change = None if previous is None else float(abs(values[ids] - previous).max())
            support.check()
            result.history.append(
                dict(
                    iteration=iteration,
                    columns=len(values),
                    roots=ids,
                    levels=values[ids].tolist(),
                    sigma=sigma.tolist(),
                    drift=change,
                    external_sigma=np.linalg.norm(r[~active], axis=0).tolist(),
                    full_action=True,
                    internal=int(active.sum()),
                    support=len(y),
                    seconds=support.cost["seconds"],
                )
            )
            result.configurations = tuple(support.rows)
            result.vectors = y[:, : ids[-1] + 1]
            if max(sigma) <= tolerance:
                result.status = "stopped_candidate"
                break
            room = budget.columns - len(values)
            if iteration == budget.rounds or not room:
                break
            previous = values[ids]
            support.expand(method, 0 if k is None else k, values, y, hy, room)
    except Exhausted as exc:
        result.status = str(exc)
    result.costs.update(
        seconds=perf_counter() - support.start,
        support_sha=hashlib.sha256(b"".join(result.configurations)).hexdigest(),
    )
    return result


def exact_sparse(h, configurations, vectors, budget: PriorBudget):
    """Reapply H to frozen columns. No assumption that the stored support is closed."""
    if len(configurations) != len(vectors) or len(set(configurations)) != len(vectors):
        raise ValueError("inconsistent sparse basis")
    if (
        not len(vectors)
        or len(vectors) > budget.external
        or vectors.ndim != 2
        or vectors.shape[1] > budget.columns
    ):
        raise Exhausted("endpoint_workspace")
    _, _, ms = h.space.fermion_layout
    replay = Support(h, budget, abs(ms))
    x = tensor(configurations)
    h.space.check(x)
    ids = [replay.include(key) for key in keys(x)]
    p = np.zeros((len(replay.rows), vectors.shape[1]), dtype=vectors.dtype)
    p[ids] = vectors
    if not np.allclose(p.conj().T @ p, np.eye(p.shape[1]), rtol=0, atol=1e-9):
        raise ValueError("rank or normalization failure")
    replay.append(p)
    energy = (replay.q.conj() * replay.hq).sum(0)
    if not np.isfinite(energy).all() or np.max(np.abs(np.imag(energy))) > 1e-9:
        raise ValueError("invalid frozen energy")
    sigma = np.linalg.norm(replay.hq - replay.q * np.real(energy), axis=0)
    return dict(
        healthy=bool(np.isfinite(sigma).all()),
        energies=np.real(energy).tolist(),
        sigma=sigma.tolist(),
        radii=[0.0] * len(energy),
        full_action=True,
        cost=replay.cost,
    )


def fit_column(head, guide, prior, seed, size):
    """Fit a complex column on an independent full-support measure including off-support norm."""
    from _st_paired import draw

    if prior.vectors is None:
        raise ValueError("missing shallow column")
    sample = draw(guide, size, seed, 0, 0, "fit")
    x, counts = torch.unique(sample.configurations, dim=0, return_counts=True)
    ref = dict(zip(prior.configurations, prior.vectors[:, 0], strict=True))
    scaled = (counts.double().log() - guide.log_probability(x)).mul(0.5).exp()
    target = scaled * torch.as_tensor(np.asarray([ref.get(key, 0.0) for key in keys(x)]))
    if target.norm() == 0:
        raise ArithmeticError("empty fit support")
    target = target / target.norm()
    opt = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")
    trace = []

    def closure():
        opt.zero_grad()
        y = head.amplitude(x).reshape(-1) * scaled
        loss = 1 - (target.conj() * y).sum().abs().square() / y.abs().square().sum()
        if not torch.isfinite(loss):
            raise ArithmeticError("invalid amplitude fit")
        trace.append(float(loss.detach()))
        loss.backward()
        return loss

    opt.step(closure)
    return trace


def train_vmc(h, net, cfg, seed, out, deadline):
    """G1 and G3 share a single-head MCState and a separate physical V stream."""
    import json

    from _st_baseline import physical

    from nqs_torch.driver import VMC
    from nqs_torch.optimizer import MinSR
    from nqs_torch.sampler import MetropolisSampler
    from nqs_torch.vqs import MCState

    sampler = MetropolisSampler(h.space, n_chains=64, sweep_size=1, n_discard=16, n_rethermalize=2)
    head = net.states[0]
    state = MCState(head, sampler, n_samples=cfg["tuples"], seed=seed + 50000, memory=None)
    driver = VMC(
        h,
        state=state,
        optimizer=torch.optim.SGD(head.parameters(), lr=cfg["lr"]),
        preconditioner=MinSR(diag_shift=cfg["ridge"]),
    )
    passing = 0
    status = "budget_exhausted"
    with (out / "events.jsonl").open("x") as events:
        for i in range(1, cfg["attempts"] + 1):
            if perf_counter() >= deadline:
                break
            before = torch.nn.utils.parameters_to_vector(head.parameters()).detach()
            step = driver.step()
            after = torch.nn.utils.parameters_to_vector(head.parameters()).detach()
            event = dict(
                attempt=i,
                energy=complex(step.energy).real,
                grad_norm=step.gradient_norm,
                displacement=float((after - before).norm()),
                residual=step.solver_residual,
                acceptance=step.acceptance_rate,
                sampling=step.sampling,
                stage_s=step.stage_seconds,
            )
            if i % 5 == 0:
                ev = physical(h, net, cfg, seed, "V", i)
                event["V"] = ev
                passing = (
                    passing + 1 if ev["healthy"] and ev["sigma"][0] <= cfg["stop_sigma"] else 0
                )
            events.write(json.dumps(event, allow_nan=False) + "\n")
            if passing >= 2:
                status = "stopped_candidate"
                break
    return dict(status=status, accepted=driver.iteration, attempts=driver.iteration)
