"""Retraction in a readout chart. Work is bounded by the selected correction width."""

import torch


def _normalize(z):
    norm = z.norm()
    if not norm.isfinite() or norm == 0:
        raise ArithmeticError("undefined ray")
    return z / norm


def _ray(x, target):
    p = _normalize(x)
    return p * torch.where(p @ target < 0, -1.0, 1.0)


@torch.no_grad()
def retract(model, chart, coeff, train, test, *, iterations=5):
    """Fit a frozen physical target using weighted Gauss–Newton, then score new rows."""
    x, logp = train
    w = (-0.5 * logp).exp()
    panel = chart(x) * w[:, None]
    target = _normalize(panel @ coeff)
    # The unnormalized target is c0*psi + J*c. Carry the known parameter
    # lift through directions invisible to the fit panel. Rediscovering it
    # by a pseudoinverse alone drops any channel absent from this sample.
    if coeff[0].abs() > torch.finfo(coeff.dtype).eps * coeff.norm():
        predicted = chart.theta.clone()
        predicted[chart.indices] += coeff[1:] / coeff[0]
        value = w * model.amplitude(x, predicted)
        if value.norm().isfinite() and value.norm() > 0:
            initial = (_ray(panel[:, 0], target) - target).norm()
            if (_ray(value, target) - target).norm() <= initial:
                model.theta.copy_(predicted)
    for _ in range(iterations):
        f = model.chart(chart.indices)(x) * w[:, None]
        raw = f[:, 0]
        z = _normalize(raw)
        j = f[:, 1:] / raw.norm()
        j -= z[:, None] * (z @ j)
        residual = _ray(target, z) - z
        if residual.norm() < 1.0e-12:
            break
        left_vectors, s, r = torch.linalg.svd(j, full_matrices=False)
        take = s > s.max() * 1.0e-9
        delta = r[take].T @ ((left_vectors[:, take].T @ residual) / s[take])
        new = model.theta.clone()
        for factor in (1.0, 0.5, 0.25, 0.125):
            new[chart.indices] = model.theta[chart.indices] + factor * delta
            candidate = _ray(w * model.amplitude(x, new), target)
            if (candidate - target).norm() < residual.norm():
                model.theta.copy_(new)
                break
        else:
            break
    x, logp = test
    w = (-0.5 * logp).exp()
    f = chart(x) * w[:, None]
    target = _normalize(f @ coeff)
    distance = (target - _ray(f[:, 0], target)).norm()
    achieved = (target - _ray(w * model.amplitude(x), target)).norm()
    return float(achieved / distance.clamp_min(1.0e-12)), float(distance)
