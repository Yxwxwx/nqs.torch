"""Fit a first-order path prediction to the anchored network once, before transport."""

from __future__ import annotations

import torch

from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.gradient._ipi import real_rows
from nqs_torch.sampler import StratifiedMeasure

from ._ipi_path import stream_key
from ._ipi_trial import compare_frames, displaced


class _Source:
    """A short-lived sparse amplitude table. No table is attached to the model."""

    def __init__(self, support, lam, device):
        self.index = support.path.space.index
        self.core = support.core.to(device)
        self.q = support.coefficients.to(device)
        vals = lam * support.first_order.clone()
        ids = self.index.rank(support.source_rows)
        self.ids, order = ids.sort()
        loc = torch.searchsorted(self.ids, self.index.rank(support.core))
        self.values = vals[order]
        self.values[loc] += support.coefficients
        self.core_ids = self.ids[loc].tolist()
        self.ids = self.ids.to(device)
        self.values = self.values.to(device)

    def lookup(self, x):
        keys = self.index.rank(x)
        idx = torch.searchsorted(self.ids, keys).clamp_max(len(self.ids) - 1)
        return idx, self.ids[idx] == keys

    def amplitude(self, x):
        idx, inside = self.lookup(x)
        return self.values[idx] * inside[:, None]


def _panel(source, count, seed):
    # A deterministic analytic source and a uniform tail. Even machine-small
    # source rows not in the core retain their true target on a draw.
    magnitude = source.values.abs().amax(1)
    active = source.ids[magnitude > magnitude.max() * 1e-12].tolist()
    core = tuple(sorted(set(active + source.core_ids)))
    size = source.index.dimension
    if len(core) >= size - 1:
        raise ArithmeticError("prediction lacks a stochastic complement")
    n = min(size - 1, len(core) + min(count, (size - len(core) + 1) // 2))
    measure = StratifiedMeasure(size, core, (), n)
    ids, weights = measure.indices(seed)
    device = source.q.device
    x = source.index.unrank(torch.tensor(ids, device=device))
    return x, torch.tensor(weights, dtype=torch.float64, device=device).sqrt(), len(core)


def _fit(runner, source, record):
    state = runner.state
    layout = runner.layout
    net = runner.model
    x, weight, count = _panel(
        source, state.n_samples, stream_key(state.seed, "predict", runner.p["attempts"])
    )
    m = state.n_states
    target = source.amplitude(x)
    loc = torch.searchsorted(source.index.rank(x[:count]), source.index.rank(source.core))
    record.update(rows=len(x), source=count, tail=len(x) - count, iterations=[])

    def normalized(model):
        a = model.amplitude(x)
        cross = source.q.mH @ a[loc]
        sv = torch.linalg.svdvals(cross)
        if sv[-1] <= 1e-8 * sv[0].clamp_min(1.0):
            raise ArithmeticError("predictor lost anchor rank")
        z = torch.linalg.solve(cross, torch.eye(m, device=x.device, dtype=cross.dtype))
        return a @ z, z

    def loss(model):
        a, _ = normalized(model)
        return float(((a - target) * weight[:, None]).norm())

    resource = state._memory_plan
    if (
        resource
        and 8 * len(x) * m * (6 * layout.n_parameters + 4 * len(x) * m)
        > resource["solver_budget_bytes"]
    ):
        raise MemoryError("first-order fit exceeds the planned workspace")
    for _ in range(8):
        y, z = normalized(net)
        e = realify_residual((target - y) * weight[:, None])
        norm = float(e.norm())
        if norm <= 1.0e-14:
            break
        raw = y.new_zeros(len(x), m, layout.n_parameters)
        for j, cols, d in net.module.amplitude_jacobian_blocks(
            x, weight.new_zeros(1, m), layout, state.chunk_size
        ):
            raw[:, j, cols] = d
        jac = raw.movedim(-1, 0)
        # Derivative of Psi (Q0* Psi_core)^(-1), including the derivative
        # of the column frame. The loss cannot shrink by zeroing the model.
        deriv = (jac - y @ (source.q.mH @ jac[:, loc])) @ z
        t = real_rows(deriv.movedim(0, -1) * weight[:, None, None])
        gram = t @ t.T
        largest = torch.linalg.eigvalsh(gram)[-1]
        if not largest > 0:
            break
        gram.diagonal().add_(1e-6 * largest)
        delta = t.T @ torch.linalg.solve(gram, e)
        del raw, jac, deriv, t, gram
        item = dict(before=norm, ridge_squared=float(1e-6 * largest), after=norm)
        record["iterations"].append(item)
        for rate in (1.0, 0.5, 0.25):
            try:
                new = displaced(layout, rate * delta, loss)
            except ArithmeticError:
                continue
            if new < norm:
                item.update(after=new, rate=rate)
                for param, d in zip(layout.parameters, layout.unflatten(delta), strict=True):
                    param.add_(d, alpha=rate)
                break
        else:
            break
    y, _ = normalized(net)
    record.update(
        source_error=float((y - target)[:count].norm()),
        tail_error=float(((y - target) * weight[:, None])[count:].norm()),
    )


@torch.no_grad()
def initialize(runner):
    """Validate the network after removing the analytic increment on two fresh panels."""
    tic = runner.time()
    seg = runner.p["segment"]
    support = runner.path.prepare(runner.target)
    source = _Source(support, seg["lam"], runner.device)
    record: dict = dict(
        first_edges=support.metadata["first_edges"], first_kets=len(source.ids), accepted=False
    )
    try:
        _fit(runner, source, record)
        for stream in ("predict_B", "predict_C"):
            check = runner.panel(stream, joint=True)
            old = runner.old(check)
            analytic = check(source)
            new = check(runner.model)
            verdict = compare_frames(old, new)
            record[stream] = dict(before=float(old.norm), analytic=float(analytic.norm), **verdict)
            runner.account(check)
            if verdict["reason"] != "accepted":
                break
        else:
            record["accepted"] = True
            seg["hits"] += 1
            runner.p["accepted"] += 1
    except ArithmeticError as error:
        record["error"] = str(error)
    finally:
        if not record["accepted"]:
            for p, value in zip(
                runner.layout.parameters, runner.layout.unflatten(seg["theta"]), strict=True
            ):
                p.copy_(value)
    record["seconds"] = runner.time() - tic
    runner.costs["prediction"] = runner.costs.get("prediction", 0.0) + record["seconds"]
    runner.emit("predictor", lam=seg["lam"], prediction=record)
