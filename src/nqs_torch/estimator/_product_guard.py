"""Independent ratio estimates and empirical grouped error diagnostics."""

import torch

from ._product_forms import row_action


def _paired_action(op, model, d, y, tau, *, core=None):
    """Contract matched rows, optionally alongside a common list of oscillator words."""
    words = y if core is None else torch.cat((core, y))
    # Keep one observation per pair. Only the oscillator evaluations can
    # be shared, including those reached by raising or lowering a mode.
    inverse = None
    if len(words) > 1 and words.numel() and words.device.type in ("cpu", "cuda"):
        unique, ids = torch.unique(words, dim=0, return_inverse=True)
        if len(unique) < len(words):
            words, inverse = unique, ids
    u, v, electronic, vibration = model.factor_values(d, words)

    def contract(a, b):
        if inverse is not None:
            b = b.index_select(0, inverse)
        if core is None:
            return (a * b).sum(1)
        fixed, tail = b.split((len(core), len(y)))
        return torch.cat((a @ fixed.T, (a * tail).sum(1, keepdim=True)), 1)

    q = contract(u, v)
    hq = torch.zeros_like(q)
    for weight, a, b in op.factor_actions(d, words, u, v, electronic, vibration, tau):
        hq.add_(contract(a, b), alpha=weight)
    return q, hq


def physical_rows(op, model, x, tau, chunk=None):
    """Exact matched rows, with no cross products between independent samples."""
    if hasattr(op, "factor_actions") and hasattr(model, "factor_values"):

        def action(z):
            d, y = z[:, : model.n_electronic], z[:, model.n_electronic :]
            return _paired_action(op, model, d, y, tau)

        batches = [action(z) for z in x.split(2048 if chunk is None else chunk)]
    else:
        batches = [
            row_action(op, b, lambda z: model.amplitude(z)[:, None], tau)
            for b in x.split(128 if chunk is None else chunk)
        ]
    return tuple(torch.cat(part).flatten() for part in zip(*batches, strict=True))


def _jk(num, den, n):
    if len(num) % n or n < 2 or len(num) < n:
        raise ValueError("need equally sized nonempty groups")
    a, b = num.sum(0), den.sum(0)
    jack = (a - num.reshape(n, -1).sum(1)) / (b - den.reshape(n, -1).sum(1))
    if not (b > 0 and a.isfinite() and b.isfinite() and jack.isfinite().all()):
        raise ArithmeticError("unresolved delete-group norm")
    se = ((n - 1) / n * (jack - jack.mean()).square().sum()).sqrt()
    return a / b, se


def _core_moments(op, model, tau, pools, core, energy, chunk):
    """Sum a disjoint core and an unconditional IID tail per electronic sample.

    The pools are independent. Keep electronic draws as statistical units,
    including draws whose paired oscillator word hits the exact set.
    """
    (d, ld), (y, ly) = pools
    if (
        not len(d)
        or len(d) != len(y)
        or ld.shape != (len(d),)
        or ly.shape != ld.shape
        or chunk < 1
        or core.ndim != 2
        or core.shape[1:] != y.shape[1:]
        or core.dtype != torch.int64
        or core.device != y.device
        or (core < 0).any()
        or (core >= op.levels).any()
    ):
        raise ValueError("invalid product draws, chunk or oscillator core")
    core = torch.unique(core, dim=0)
    # Membership uses local row IDs, never mixed-radix Hilbert indices.
    _, inv = torch.unique(torch.cat((core, y)), dim=0, return_inverse=True)
    exact = torch.zeros_like(inv, dtype=torch.bool)
    exact[inv[: len(core)]] = True
    log_tail = ly.masked_fill(exact[inv[len(core) :]], torch.inf)
    paired = hasattr(op, "factor_actions") and hasattr(model, "factor_values")
    parts = []
    for start in range(0, len(d), chunk):
        sl = slice(start, start + chunk)
        if paired:
            q, h = _paired_action(op, model, d[sl], y[sl], tau, core=core)
        else:
            words = torch.cat((core.expand(len(y[sl]), -1, -1), y[sl, None]), 1)
            rows = torch.cat((d[sl, None].expand(-1, words.shape[1], -1), words), 2)
            q, h = (
                v.view(len(rows), -1)
                for v in physical_rows(op, model, rows.flatten(0, 1), tau, chunk)
            )
        value = (q.conj() * h).real if energy is None else (h - energy * q).abs().square()
        terms = torch.stack((value, q.abs().square()), dim=2)
        core_sum = terms[:, :-1].sum(1)
        tail = terms[:, -1] * (-log_tail[sl, None]).exp()
        parts.append((core_sum + tail) * (-ld[sl, None]).exp())
    return torch.cat(parts).unbind(1)


@torch.no_grad()
def observe(op, model, tau, panels, *, groups=8, chunk=None, core=None):
    """Measure real energy and residual on independent streams.

    With independent electronic and oscillator pools an optional, fixed
    int64 [words, modes] core is summed exactly at each sampled determinant.
    All core words must belong to the same product space as the draws.
    """

    def evaluate(energy=None):
        if core is not None:
            return _core_moments(
                op, model, tau, panels.pools(), core, energy, 512 if chunk is None else chunk
            )
        x, logp = panels.joint()
        w = (-0.5 * logp).exp()
        q, hq = (a * w for a in physical_rows(op, model, x, tau, chunk))
        value = (q.conj() * hq).real if energy is None else (hq - energy * q).abs().square()
        return value, q.abs().square()

    first, weight = evaluate()
    energy, se = _jk(first, weight, groups)
    square, norm = evaluate(energy)
    rho2, err = _jk(square, norm, groups)
    ess = square.sum().square() / square.square().sum().clamp_min(torch.finfo(square.dtype).tiny)
    return dict(
        energy=float(energy),
        energy_se=float(se),
        rho=float(rho2.sqrt()),
        upper=float((rho2 + 3 * err).sqrt()),
        residual_ess=float(ess),
        norm=float(norm.mean()),
        norm_ess=float(norm.sum().square() / norm.square().sum()),
    )


@torch.no_grad()
def weighted_distance(model, first, second, panels):
    x, logp = panels.joint()
    w = (-0.5 * logp).exp()
    q = w * model.amplitude(x, first)
    p = w * model.amplitude(x, second)
    if not (q.norm() > 0 and p.norm() > 0):
        raise ArithmeticError("empty overlap support")
    q = q / q.norm()
    p = p / p.norm()
    overlap = p @ q
    return float((q - overlap * p).norm()), float(overlap.square())


@torch.no_grad()
def residual_pilot(op, model, tau, panels, *, width=None):
    """Finite pilot only. No pilot observations can enter the acceptance stream."""
    x, logp = panels.joint()
    q, hq = (a * (-0.5 * logp).exp() for a in physical_rows(op, model, x, tau))
    if not (q @ q > 0):
        raise ArithmeticError("empty pilot")
    e = q @ hq / (q @ q)
    residual = hq - e * q
    return x, residual.square(), select_chart(model, x, logp, q, residual, width)


@torch.no_grad()
def select_chart(model, x, logp, q, residual, width, *, chunk=32):
    """Screen a bounded dictionary against a pilot without a full Jacobian.

    q and residual carry the square root of the pilot importance weight.
    The normalized projected force and the previous readout both inform
    retention. Refit only after independent quadrature on the frozen chart.
    """
    all_ids = torch.arange(len(model.theta), device=x.device)
    if width is None or width >= len(all_ids):
        return model.chart()
    if width < 1:
        raise ValueError("positive chart width required")
    scores = []
    norms = []
    w = (-0.5 * logp).exp()
    q = q / q.norm()
    for indices in all_ids.split(chunk):
        v = model.chart(indices)(x)[:, 1:] * w[:, None]
        v -= q[:, None] * (q @ v)
        norm = v.norm(dim=0)
        scores.append((residual @ v).abs() / norm.clamp_min(1.0e-30))
        norms.append(norm)
    force = torch.cat(scores)
    activity = torch.cat(norms) * model.theta.abs()
    # Keep part of the previous representation and use the remainder for
    # new residual directions. Zero-weight channels have live differentials.
    order = torch.argsort(activity, descending=True, stable=True)[: width // 2]
    force[order] = torch.where(activity[order] > 0, torch.inf, force[order])
    keep = torch.argsort(force, descending=True, stable=True)[:width]
    return model.chart(keep.sort().values)
