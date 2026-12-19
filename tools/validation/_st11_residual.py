"""Ritz residual response controls for fixed weighted physical panels.

This is a research demonstrator. A complete integration grid is required for
its deterministic error bound. H acts on physical amplitudes before weighting.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from nqs_torch.gradient._grassmann import whiten

if __package__:
    from . import _st11_resolvent as b
else:
    import _st11_resolvent as b


@dataclass
class Frame:
    q: torch.Tensor
    basis: torch.Tensor
    energies: torch.Tensor
    residual: torch.Tensor
    resolved: torch.Tensor
    center: float
    eta: float
    skew: torch.Tensor

    def diagonal(self, sign=1):
        if sign not in (-1, 1):
            raise ValueError("expected one of the conjugate poles")
        return self.eta / (self.center - self.energies + (sign * 1j) * self.eta)

    def source(self, normalize, sign=1):
        rhs = self.residual * self.diagonal(sign)
        scale = rhs.norm(dim=0) if normalize else torch.ones_like(self.energies)
        if (self.resolved & (scale == 0)).any():
            raise ArithmeticError("nonzero correction is outside the working range")
        scale = torch.where(self.resolved, scale, 0.0)
        return torch.where(self.resolved, rhs / torch.where(self.resolved, scale, 1.0), 0.0), scale

    def horizontal(self, plus, minus=None):
        """Apply both poles for a complex problem. Never use a log-amplitude ratio."""
        if minus is None:
            if self.q.is_complex():
                raise TypeError("a complex frame requires the conjugate pole")
            action = 2 * plus.imag
        else:
            action = (plus - minus) / 1j
        action = torch.where(self.resolved, action, 0.0)
        q = self.q.to(action.dtype)
        return action - q @ (q.mH @ action)

    def transport(self, old, delta):
        """Transport the unscaled correction, including phases and pole factors."""
        cross = old.q.mH @ self.q
        u, s, vh = torch.linalg.svd(cross, full_matrices=False)
        if cross.shape[0] != cross.shape[1] or s[-1] <= 1e-10:
            raise ArithmeticError("ambiguous warm-start subspace")
        mapped = (delta / old.diagonal()) @ (u @ vh).to(delta.dtype) * self.diagonal()
        return torch.where(self.resolved, mapped, 0.0)


def ritz(x, hx, center, eta):
    if eta <= 0 or not torch.isfinite(x).all() or not torch.isfinite(hx).all():
        raise ValueError("expected finite rows and positive width")
    if x.shape != hx.shape or x.dtype != hx.dtype:
        raise ValueError("mismatched H action")
    z, _ = whiten(x)
    q = x @ z
    hq = hx @ z
    t = q.mH @ hq
    e, u = torch.linalg.eigh((t + t.mH) * 0.5)
    q = q @ u
    hq = hq @ u
    raw = hq - q * e
    # Detect only an invariant block at the rounding scale of the subtraction.
    size = torch.maximum(hq.norm(dim=0), e.abs()).clamp_min(1.0)
    active = raw.norm(dim=0) > 64 * torch.finfo(e.dtype).eps * size
    return Frame(q, z @ u, e, raw, active, center, eta, (t - t.mH).norm())


@dataclass
class Warm:
    equation: b.Equation
    frame: Frame
    model: Any
    values: torch.Tensor
    images: torch.Tensor
    coeff: torch.Tensor


@dataclass
class Solution:
    frame: Frame
    delta: torch.Tensor
    horizontal: torch.Tensor
    warm: Warm | None
    info: dict
    response: b.Fitted | None = None


def _export(model, frame, networks, correction, info):
    # Restore the original (nonorthogonal) physical columns so that unseen
    # configurations can be evaluated without changing the fitted Ritz gauge.
    z = frame.basis.to(torch.complex128)
    coefficients = z * frame.diagonal()
    if networks:
        coefficients = torch.cat((coefficients, correction))
    return b.Fitted(
        [deepcopy(model), *networks],
        torch.linalg.solve(z, coefficients, left=False),
        info["blocks"],
        info["updates"],
    )


@torch.no_grad()
def fit(model, eq, *, normalize=True, adaptive=False, warm=None, ridge=1e-5, export=False):
    """Fit independent correction networks. Reuse only immutable auxiliary data."""
    x, mx = eq.evaluate(model)
    if x.is_complex():
        raise TypeError("this fitting control needs real physical columns")
    f = ritz(x, eq.center * x - mx.real, eq.center, eq.eta)
    target, scale = f.source(normalize)
    cached = warm is not None and warm.equation is eq
    info: dict[str, Any] = dict(
        h_actions=1, updates=0, active=f.resolved, scales=scale, blocks=[], reused=False
    )
    networks = []
    if not f.resolved.any():
        return Solution(
            f,
            torch.zeros_like(mx),
            torch.zeros_like(x),
            None,
            info,
            _export(model, f, networks, None, info) if export else None,
        )
    m = x.shape[1]
    assert isinstance(m, int)
    images = []
    basis = []
    error = target
    trial = deepcopy(model)
    if cached and warm is not None:
        try:
            coeff = f.transport(warm.frame, warm.coeff)
        except ArithmeticError:
            info["transport_rejected"] = True
            cached = False
        else:
            trial = deepcopy(warm.model)
            basis.append(warm.values)
            images.append(warm.images)
            if export:
                networks.append(deepcopy(warm.model))
            error = target - warm.images @ (coeff / torch.where(f.resolved, scale, 1.0))
            info.update(reused=True, warm_defect=error.norm(dim=0))
    limit = 7 if adaptive else (1 if cached else 3)
    diag = eq.diagonal()
    last = None
    for _ in range(limit):
        correction = error / diag[:, None]
        left, s, _ = torch.linalg.svd(
            torch.cat((correction.real, correction.imag), 1), full_matrices=False
        )
        if s[0] == 0:
            if last is None and not images:
                raise ArithmeticError("unresolved correction")
        else:
            goal = left[:, :m] * s[:m]
            goal = goal * (x.norm() / goal.norm())
            for _ in range(2):
                y = trial.amplitude(eq.x) * eq.weights[:, None]
                j = b.center_design(trial, eq.x, eq.weights)
                d, _, _ = b.regularized(j, y - goal, ridge)
                del j
                info["updates"] += int(b.move(trial, d, 0.5, 0.12) > 0)
            v, a = eq.evaluate(trial)
            info["h_actions"] += 1
            basis.append(v)
            images.append(a)
            if export:
                networks.append(deepcopy(trial))
        A = torch.cat(images, 1)
        V = torch.cat(basis, 1).to(A.dtype)
        c, raw_stats = b.least_squares(A, target)
        stats: dict[str, Any] = dict(raw_stats)
        error = target - A @ c
        result = V @ (c * scale)
        horizontal = f.horizontal(result)
        rel = error.norm(dim=0) / torch.where(f.resolved, target.norm(dim=0), 1.0)
        bound = 2 * (error * scale).norm() / eq.eta
        stats.update(column_defect=rel, bound=bound, horizontal=horizontal.norm())
        info["blocks"].append(stats)
        last = result, horizontal, rel, bound, c
        if s[0] == 0 or (adaptive and rel.max() <= 0.1 and bound <= 0.5 * horizontal.norm()):
            break
    if last is None:
        raise ArithmeticError("no correction trial")
    result, horizontal, rel, bound, c = last
    # Compress the solution to the last detached auxiliary network for transport.
    coeff, _ = b.least_squares(basis[-1].to(result.dtype), result)
    carry = Warm(eq, f, trial, basis[-1], images[-1], coeff)
    info.update(equation_error=(error * scale).norm(), normalized_defect=rel, bound=bound)
    return Solution(
        f,
        result,
        horizontal,
        carry,
        info,
        _export(model, f, networks, c * scale, info) if export else None,
    )
