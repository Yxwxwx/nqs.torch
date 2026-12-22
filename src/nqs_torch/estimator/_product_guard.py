"""Independent ratio estimates and empirical grouped error diagnostics."""

import torch

from ._product_forms import row_action


def physical_rows(op, model, x, tau, chunk=None):
    """Exact matched rows, with no cross products between independent samples."""
    if hasattr(op, "factor_actions") and hasattr(model, "factor_values"):

        def action(z):
            d, y = z[:, : model.n_electronic], z[:, model.n_electronic :]
            u, v, electronic, vibration = model.factor_values(d, y)
            q = (u * v).sum(1)
            hq = torch.zeros_like(q)
            for weight, a, b in op.factor_actions(d, y, u, v, electronic, vibration, tau):
                hq.add_((a * b).sum(1), alpha=weight)
            return q, hq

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


@torch.no_grad()
def observe(op, model, tau, panels, *, groups=8, chunk=None):
    def evaluate():
        x, logp = panels.joint()
        w = (-0.5 * logp).exp()
        return tuple(a * w for a in physical_rows(op, model, x, tau, chunk))

    q, hq = evaluate()
    energy, se = _jk(q * hq, q.square(), groups)
    q, hq = evaluate()
    square = (hq - energy * q).square()
    rho2, err = _jk(square, q.square(), groups)
    ess = square.sum().square() / square.square().sum().clamp_min(torch.finfo(q.dtype).tiny)
    return dict(
        energy=float(energy),
        energy_se=float(se),
        rho=float(rho2.sqrt()),
        upper=float((rho2 + 3 * err).sqrt()),
        residual_ess=float(ess),
        norm=float(q.square().mean()),
        norm_ess=float(q.square().sum().square() / q.pow(4).sum()),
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
