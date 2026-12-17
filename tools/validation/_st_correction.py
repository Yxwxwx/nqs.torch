"""Small, fixed-energy corrections on one common physical quadrature."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from _st_block import herm, thin_factor, total
from _st_residual import _increment


@dataclass(frozen=True)
class Correction:
    """Frozen maps on the concatenated bank [L, M]. Reuse unchanged on new rows."""

    direction: torch.Tensor
    step: torch.Tensor
    singular: torch.Tensor

    def readout(self, anchor, scale=1.0):
        n = self.direction.shape[0] - anchor.shape[0]
        if n < 0 or anchor.shape[1] != self.step.shape[1] or not 0 <= scale <= 1:
            raise ValueError("incompatible anchor or step")
        return torch.nn.functional.pad(anchor, (0, 0, 0, n)) + scale * self.direction @ self.step


def _least_squares(matrix, rhs, rtol):
    # CUDA's gels assumes full column rank. Singular increments are legitimate.
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    keep = s > rtol * s[:, :1]
    inv = torch.where(keep, s.reciprocal(), 0)
    return (vh.mH @ (inv.unsqueeze(-1) * (u.mH @ rhs))).squeeze(-1)


@torch.no_grad()
def anchored(r, z, hz, theta, *, mu=0.0, radius=0.5, rtol=1e-10, group=None):
    """Solve the augmented rectangular problem, with radial trust damping.

    Z must already be orthonormal on the global fit measure. A radial
    shrink is feasible but need not solve a constrained optimum.
    """
    if (
        r.ndim != 2
        or z.ndim != 2
        or z.shape != hz.shape
        or z.size(0) != r.size(0)
        or not z.size(1)
        or not r.size(1)
        or theta.shape != (r.size(1), r.size(1))
        or z.dtype not in (torch.float64, torch.complex128)
        or any(v.dtype != z.dtype or v.device != z.device for v in (theta, hz, r))
        or not isfinite(mu)
        or mu < 0
        or not isfinite(radius)
        or radius < 0
        or not 0 < rtol < 1
    ):
        raise ValueError("invalid weighted correction problem")
    if not torch.allclose(theta, theta.mH, atol=rtol, rtol=rtol):
        raise ValueError("expected Hermitian right coupling")
    p, k = z.size(1), r.size(1)
    # Reduce once, including the right hand sides. Append the ridge only
    # on the small global system so it does not depend on world size.
    origin = theta.diagonal().real.mean()
    joint = thin_factor(torch.cat((z, hz - origin * z, r), 1), group)
    if not torch.isfinite(joint).all():
        raise ArithmeticError("nonfinite correction channels")
    a, b, y = joint.split([p, p, k], 1)
    eye = torch.eye(p, device=z.device, dtype=z.dtype)
    if not torch.allclose(a.mH @ a, eye, atol=rtol, rtol=rtol):
        raise ArithmeticError("unresolved correction frame")
    e, u = torch.linalg.eigh(herm(theta) - origin * torch.eye(k, device=z.device, dtype=z.dtype))
    left = b - e[:, None, None] * a
    rhs = -(y @ u).mT.unsqueeze(-1)
    lhs = torch.cat((left, (mu * eye).expand(k, -1, -1)), 1)
    fit = _least_squares(lhs, torch.nn.functional.pad(rhs, (0, 0, 0, p)), rtol)
    step = fit.mT @ u.mH
    if not torch.isfinite(step).all():
        raise ArithmeticError("nonfinite correction")
    norm = torch.linalg.matrix_norm(step, ord=2)
    return step * (radius / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1)


@torch.no_grad()
def fit_correction(bank, extra, anchor, theta, *, rtol=1e-10, group=None, **options):
    """Project new heads against all old columns. Never call this on verification rows."""
    x, hx = bank
    m, hm = extra
    if (
        x.ndim != 2
        or x.shape != hx.shape
        or m.ndim != 2
        or m.shape != hm.shape
        or x.shape[0] != m.shape[0]
        or x.shape[1] != anchor.shape[0]
        or not m.size(1)
        or any(v.dtype != x.dtype or v.device != x.device for v in (hx, m, hm, anchor, theta))
    ):
        raise ValueError("incompatible physical columns")
    n = x.size(1)
    factor = thin_factor(torch.cat((x, m), 1), group)
    _, _, direction, _ = _increment(factor[:, :n], factor[:, n:], rtol)
    if direction.size(1) == 0:
        return None
    z = x @ direction[:n] + m @ direction[n:]
    hz = hx @ direction[:n] + hm @ direction[n:]
    r = hx @ anchor - (x @ anchor) @ theta
    step = anchored(r, z, hz, theta, rtol=rtol, group=group, **options)
    return Correction(direction, step, torch.linalg.svdvals(thin_factor(r, group)))


def fixed_gain(bank, extra, anchor, theta, correction, *, scale=1.0, floor=0.0, group=None):
    """Signed relative gain and absolute squared gain at frozen energies."""
    x, hx = bank
    before = hx @ anchor - (x @ anchor) @ theta
    q, hq = torch.cat((bank, extra), dim=-1) @ correction.readout(anchor, scale)
    after = hq - q @ theta
    old, new = total(torch.stack([before, after]).abs().square().sum((1, 2)), group)
    return ((old - new) / old if old > floor**2 else None), old - new


class ResidualTangent:
    """Real-linear tangent of H Δ - Δ Θ in the outside space.

    The supplied forward and transpose use the OneHop convention [M,-HM].
    V contains right modes in the *original* Ritz gauge. A rank-one head
    can couple to every column through V†Θ. Only the sample axis is sharded.
    """

    @torch.no_grad()
    def __init__(self, bank, theta, modes, push, pull, *, group=None):
        from _st_block import whiten

        x, hx = bank
        if (
            theta.shape != (modes.size(0), modes.size(0))
            or x.shape != hx.shape
            or not modes.size(1)
            or not torch.allclose(theta, theta.mH)
            or any(a.dtype != x.dtype or a.device != x.device for a in (hx, modes, theta))
        ):
            raise ValueError("incompatible tangent frame")
        z = whiten(x, group=group)[0]
        self.q = x @ z
        self.hq = hx @ z
        self.right = modes.mH
        self.coupling = self.right @ theta
        self.group = group
        self._push, self._pull = push, pull

    @classmethod
    def neural(cls, rows, model, bank, theta, modes, *, chunk=8192, group=None):
        from nqs_torch.gradient._amplitude import RealParameterLayout

        layout = RealParameterLayout(model)
        version = layout.version_signature()

        def check():
            layout.verify()
            if layout.version_signature() != version:
                raise RuntimeError("linearization changed")

        def push(v):
            check()
            return rows.push(layout, v, chunk=chunk)

        def pull(g):
            check()
            return rows.pullback(layout, g, chunk=chunk)

        return cls(bank, theta, modes, push, pull, group=group)

    def push(self, v):
        x, minus_hx = self._push(v)
        c = total(self.q.mH @ x, self.group)
        return (-minus_hx - self.hq @ c) @ self.right - (x - self.q @ c) @ self.coupling

    def pull(self, y):
        hx = y @ self.right.mH
        x = -y @ self.coupling.mH
        c = total(self.q.mH @ x + self.hq.mH @ hx, self.group)
        pair = torch.stack([x - self.q @ c, -hx])
        return total(self._pull(pair), self.group)

    @torch.no_grad()
    def solve(self, residual, *, steps=4, mu=0.0, rtol=1e-12):
        """Fully reorthogonalized truncated least squares in a real Krylov basis.

        Return each iterate for cost-matched comparisons. Only the small
        projected problem is stored, never a parameter-sized square matrix.
        """
        if steps < 1 or not isfinite(mu) or mu < 0 or not 0 < rtol < 1:
            raise ValueError("invalid tangent budget")
        vectors = []
        images = []
        path = []

        def flat(a):
            return (torch.view_as_real(a.resolve_conj()) if a.is_complex() else a).reshape(-1)

        rhs = -flat(residual)
        v = self.pull(-residual)
        scale = v.norm()
        for _ in range(steps):
            if v.dtype != torch.float64 or not torch.isfinite(v).all():
                raise ArithmeticError("invalid real parameter cotangent")
            if vectors:
                frame = torch.stack(vectors, dim=1)
                for _pass in range(2):
                    v = v - frame @ (frame.mT @ v)
            length = v.norm()
            if length <= rtol * scale:
                break
            vectors.append(v / length)
            y = self.push(vectors[-1])
            images.append(flat(y))
            small = thin_factor(torch.stack([*images, rhs], 1), self.group)
            m = len(vectors)
            eye = torch.eye(m, dtype=v.dtype, device=v.device)
            left = torch.cat([small[:, :m], mu * eye])
            target = torch.nn.functional.pad(small[:, m:], (0, 0, 0, m))
            alpha = _least_squares(left[None], target[None], rtol)[0]
            direction = torch.stack(vectors, dim=1) @ alpha
            path.append(
                (
                    direction,
                    torch.linalg.svdvals(small[:, :m]),
                    (small[:, :m] @ alpha - small[:, m]).norm(),
                )
            )
            if m != steps:
                v = self.pull(y)
        return path
