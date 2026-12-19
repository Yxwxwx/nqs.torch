"""Windowed Physical SR with detached, independently evaluable response blocks.

Only real molecular heads use the one-system shortcut. The general complex
action needs both shifted systems. No right-hand side contains a reference
state. A neural correction is never used as a physical output column.
"""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import torch

if __package__:
    from ._st11_sampled import _direct_module
else:
    from _st11_sampled import _direct_module

from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._grassmann import Metric, whiten


def window_action(x, plus, minus=None):
    if minus is not None:
        return x + (plus - minus) / 1j
    if x.is_complex():
        raise TypeError("complex states require both shifted systems")
    return x + 2 * plus.imag


def center_design(model, x, weight):
    layout = RealParameterLayout(model)
    base = weight.new_empty((len(x), model.n_states))
    if layout.n_parameters * base.numel() * 8 > 2 << 30:
        raise MemoryError("split physical design into smaller row panels")
    rows = SimpleNamespace(
        layout=layout,
        chunk=4096,
        weights=weight,
        stats={},
        scale=weight.new_zeros((1, model.n_states)),
        _inputs=lambda _: [(None, x)],
    )
    return _direct_module()._affine_design(rows, base, True)


def regularized(t, target, ridge):
    t = t.flatten(0, 1)
    b = target.flatten()
    g = t.mT @ b
    gram = t @ t.mT
    gram.diagonal().add_(ridge)
    d = t.mT @ torch.linalg.solve(gram, b)
    # Check the physical parameters, including errors in the lift. Refinement
    # solves the same ridge equation and never changes the regularization.
    for _ in range(3):
        residual = g - (t.mT @ (t @ d) + ridge * d)
        if residual.norm() <= 1e-8 * g.norm():
            break
        d += (residual - t.mT @ torch.linalg.solve(gram, t @ residual)) / ridge
    defect = (t.mT @ (t @ d) + ridge * d - g).norm()
    if not (defect <= 1e-8 * g.norm() and d.isfinite().all()):
        raise ArithmeticError(f"unresolved parameter equation, residual {float(defect / g.norm())}")
    return d, g, defect / g.norm() if g.count_nonzero() else defect


def physical(x, kx, raw, ridge):
    z, s = whiten(x)
    metric = Metric(x, whitening=z)
    q = metric.q
    assert q is not None
    target = metric.remove_vertical(kx @ z)
    if target.norm() <= 1e-12 * (kx @ z).norm():
        raise ArithmeticError("no resolved horizontal action")
    t = _direct_module()._project(raw, metric).reshape(*x.shape, -1)
    d, g, primal = regularized(t, 2 * target, ridge)
    c = q.mT @ (kx @ z)
    return (
        d,
        g,
        dict(
            surrogate_pre=c.trace(),
            horizontal=target.norm(),
            force_norm=g.norm(),
            skew=(c - c.mT).norm(),
            primal=primal,
            physical_singular=s,
            displacement_tangent=(t.flatten(0, 1) @ d).norm(),
        ),
    )


def move(model, d, rate, cap):
    layout = RealParameterLayout(model)
    before = layout.pack_parameters()
    scale = min(rate, cap / max(float(d.norm()), 1e-300))
    for param, delta in zip(layout.parameters, layout.unflatten(d), strict=True):
        param.add_(delta, alpha=-scale)
    diff = layout.pack_parameters() - before
    if not diff.isfinite().all():
        raise ArithmeticError("nonfinite update")
    return diff.norm()


def least_squares(images, rhs):
    u, s, vh = torch.linalg.svd(images, full_matrices=False)
    keep = s > s[0] * 1e-10
    if not keep.any():
        raise ArithmeticError("empty response design")
    c = (vh[keep].mH / s[keep]) @ (u[:, keep].mH @ rhs)
    res = rhs - images @ c
    return c, dict(
        retained_rank=keep.sum(),
        columns=images.shape[1],
        sigma_min=s[keep][-1],
        relative_smin=s[keep][-1] / s[0],
        coefficient_norm=c.norm(),
        fit_residual=res.norm() / rhs.norm(),
        projected=(images.mH @ res).norm(),
    )


@dataclass
class Equation:
    """An immutable row stencil shared by all real neural blocks on this panel."""

    x: torch.Tensor
    weights: torch.Tensor
    ops: list
    center: float
    eta: float

    def evaluate(self, model):
        pieces = []
        for op in self.ops:
            f = torch.cat([model.amplitude(chunk) for chunk in op.states.split(8192)])
            if f.dtype != torch.float64:
                raise TypeError("real FP64 neural block required")
            pieces.append(op.apply(f, self.center))
        x, y = torch.cat(pieces, 1)
        return x, y + 1j * self.eta * x

    def diagonal(self):
        return torch.cat([self.center - op.diag[op.order] for op in self.ops]) + 1j * self.eta

    def counts(self):
        return dict(
            kets=sum(len(op.states) for op in self.ops),
            edges=sum(len(op.values) for op in self.ops),
        )


@dataclass
class Fitted:
    models: list
    coefficients: torch.Tensor
    info: list
    inner: int

    def response(self, x):
        values = torch.cat([model.amplitude(x) for model in self.models], 1)
        return values.to(torch.complex128) @ self.coefficients

    def audit(self, held):
        rows = [held.evaluate(net) for net in self.models]
        x = rows[0][0]
        v = torch.cat([p[0] for p in rows], 1)
        image = torch.cat([p[1] for p in rows], 1)
        return check_equation(
            x, v.to(image.dtype) @ self.coefficients, image @ self.coefficients, held.eta
        )


def check_equation(x, phi, mphi, eta):
    z, _ = whiten(x)
    residual = mphi - eta * x
    rz = residual @ z.to(residual.dtype)
    horizontal = Metric(x, whitening=z).remove_vertical((window_action(x, phi)) @ z)
    return dict(
        unwhitened=residual.norm() / (eta * x.norm()),
        relative=residual.norm(dim=0) / (eta * x.norm(dim=0)),
        whitened=rz.norm() / (eta * x.shape[1] ** 0.5),
        real=rz.real.norm(dim=0) / eta,
        imag=rz.imag.norm(dim=0) / eta,
        horizontal=horizontal.norm(),
    )


@torch.no_grad()
def fit(model, correction, coeff, depth, *, warm=None, fits=2, ridge=1e-5, rate=0.5, cap=0.12):
    """Freeze H and physical RHS. Fit on correction rows, solve C on other rows."""
    if depth < 2:
        raise ValueError("the source block alone has zero horizontal action")
    m = model.n_states
    ax, y = coeff.evaluate(model)
    rhs = coeff.eta * ax.to(y.dtype)
    same = correction is coeff
    x, u = (ax, y) if same else correction.evaluate(model)
    trial = deepcopy(model if warm is None else warm)
    basis = [model]
    log = []
    updates = 0
    z, _ = whiten(ax)
    while True:
        c, stats = least_squares(y, rhs)
        stats["fit_whitened"] = ((y @ c - rhs) @ z.to(y.dtype)).norm() / (coeff.eta * m**0.5)
        log.append(stats)
        if len(basis) == depth:
            break
        e = correction.eta * x - u @ c
        stats["correction_residual"] = e.norm() / (correction.eta * x.norm())
        if e.norm() <= 1e-11 * correction.eta * x.norm():
            break
        pre = e / correction.diagonal()[:, None]
        left, s, _ = torch.linalg.svd(torch.cat((pre.real, pre.imag), 1), full_matrices=False)
        target = left[:, :m] * s[:m]
        if not target.norm() > 0:
            raise ArithmeticError("empty correction")
        target = target * (x.norm() / target.norm())
        errors = []
        for _ in range(fits):
            f = trial.amplitude(correction.x) * correction.weights[:, None]
            raw = center_design(trial, correction.x, correction.weights)
            d, _, defect = regularized(raw, f - target, ridge)
            del raw
            delta = move(trial, d, rate, cap)
            updates += int(delta > 0)
            errors.append(dict(primal=defect, displacement=delta))
        stats["updates"] = errors
        basis.append(deepcopy(trial))
        v = coeff.evaluate(trial)[1]
        y = torch.cat((y, v), 1)
        if len(basis) < depth:
            u = y if same else torch.cat((u, correction.evaluate(trial)[1]), 1)
    return Fitted(basis, c, log, updates)
