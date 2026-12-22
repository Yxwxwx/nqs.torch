"""Signed projected solves for real-parameter IPI. No positive metric assumption."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.gradient._ipi import IPILinearSystem

from ._ipi_lift import guarded_lift
from .solver import relative_norm


@dataclass(frozen=True)
class IPIStep:
    # The optimizer subtracts this vector. The mathematical step is its negative.
    direction: torch.Tensor
    residual: float
    diagnostics: dict
    fit: torch.Tensor | None = None
    iterations: int = 1


def _svd(a):
    return torch.linalg.svd(a, full_matrices=False, driver="gesvd" if a.is_cuda else None)


def _skew(a):
    return relative_norm(a - a.T, a)


@dataclass(frozen=True)
class IPISolver:
    """Solve the signed IPI equation in a whitened tangent basis.

    The author mode takes a realified single-state log-derivative design
    from a compatible objective and preserves the original two-domain filter.
    """

    method: Literal["projected", "author"] = "projected"
    rcond: float = 1e-8
    acond: float = 1e-7
    gamma: float = 0.0

    lift: Literal["euclidean", "ket", "sampled_ket"] = field(default="euclidean", repr=False)
    guard_ridge_rel: float = field(default=0.01, repr=False)
    guard_rows: int | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.lift not in ("euclidean", "ket", "sampled_ket"):
            raise ValueError("unknown IPI lift")
        if self.lift == "sampled_ket":
            if type(self.guard_rows) is not int or self.guard_rows < 1:
                raise ValueError("sampled_ket requires positive guard_rows")
        elif self.guard_rows is not None:
            raise ValueError("guard_rows requires sampled_ket")
        if not isfinite(self.guard_ridge_rel) or self.guard_ridge_rel <= 0:
            raise ValueError("guard_ridge_rel must be positive")
        if self.method == "author" and self.lift != "euclidean":
            raise ValueError("ket guards require the projected solver")
        if self.method not in ("author", "projected"):
            raise ValueError("unknown IPI solver")
        if (
            not all(isfinite(x) and x >= 0 for x in (self.rcond, self.acond, self.gamma))
            or self.rcond >= 1
        ):
            raise ValueError("invalid IPI cutoff or shift")
        if self.method == "projected" and (self.gamma or self.acond != 1e-7):
            raise ValueError("acond and gamma are author-mode options")

    @torch.no_grad()
    def solve_moments(self, metric, action, *, damping=1.0e-8):
        """Solve on a finite, replayable dictionary with signed Ritz curvature."""
        from ._projected_correction import signed_step

        if self.method != "projected" or self.lift != "euclidean":
            raise ValueError("finite response moments need a projected Euclidean solve")
        return signed_step(metric, action, rtol=self.rcond, damping=damping)

    def checkpoint_metadata(self):
        meta: dict = dict(
            method=self.method, rcond=self.rcond, acond=self.acond, gamma=self.gamma, version=1
        )

        if self.lift != "euclidean":
            meta.update(
                version=2,
                lift=self.lift,
                guard_ridge_rel=self.guard_ridge_rel,
                guard_rows=self.guard_rows,
            )
        return meta

    @torch.no_grad()
    def solve(self, system: IPILinearSystem, *, memory_budget_bytes=None):
        system.verify()
        t, b, r = system.t, system.b, system.r
        if system.author != (self.method == "author"):
            raise ValueError("incompatible IPI design and solver")
        n, p = t.shape
        need = 8 * (10 * n * p + 12 * min(n, p) ** 2 + 8 * (n + p))
        if memory_budget_bytes is not None and need > memory_budget_bytes:
            raise MemoryError(f"explicit IPI solve needs about {need} bytes")
        info: dict
        force = system.force
        if not torch.isfinite(force).all():
            raise NumericalSolverError("nonfinite IPI force")
        if self.method == "author":
            step, info = self._author(t, b, r, force)
            fit = None
        else:
            guard = None
            if self.lift != "euclidean":
                if system.guard is None:
                    raise ValueError("a ket lift requires physical guard derivatives")
                guard = system.guard
                if callable(guard):
                    guard = guard(
                        self.guard_rows,
                        None if memory_budget_bytes is None else memory_budget_bytes - need,
                    )
            step, info, fit = self._projected(t, b, r, system.exact, guard)
        if not torch.isfinite(step).all():
            raise NumericalSolverError("nonfinite IPI direction")
        if not torch.count_nonzero(force):
            step.zero_()
            info.setdefault("status", "zero_force")
        defect = t.T @ (b @ step + r)
        err = float(relative_norm(defect, force))
        info.update(
            primal_defect=err,
            absolute_defect=defect.norm(),
            force_norm=force.norm(),
            linear_displacement=(t @ step).norm(),
        )
        system.verify()
        return IPIStep(-step, err, info, fit)

    def _author(self, t, b, r, force):
        dual = len(t) < t.shape[1]
        a, rhs = (b @ t.T, r) if dual else (t.T @ b, force)
        if self.gamma:
            a.diagonal().add_(self.gamma)
        u, s, vh = _svd(a)
        eps = torch.finfo(s.dtype).eps
        tau = (self.rcond * s[0]).clamp_min(max(eps, self.acond))
        smooth = (1 + (tau / s.clamp_min(eps)).pow(6)).reciprocal()
        inv = torch.where(s > eps, smooth / s.clamp_min(eps), 0.0)
        sol = vh.T @ (inv * (u.T @ rhs))
        step = -(t.T @ sol if dual else sol)
        return step, dict(
            domain="sample" if dual else "parameter",
            spectrum=s,
            cutoff=tau,
            effective_rank=smooth.sum(),
            skew=_skew(a),
            system_defect=relative_norm(a @ sol - rhs, rhs),
            regularized_defect=relative_norm(t.T @ (b @ step + r) + self.gamma * step, force),
        )

    def _projected(self, t, b, r, exact, guard=None):
        u, s, vh = _svd(t)
        keep = s > self.rcond * s[0]
        # A strict cutoff must not split a numerically degenerate multiplet.
        if guard is not None:
            tol = 8 * max(t.shape) * torch.finfo(s.dtype).eps * s[0]
            boundary = torch.where(keep, torch.inf, s).min()
            keep = keep & (s - boundary > tol if torch.isfinite(boundary) else keep)
        u, v, sv = u[:, keep], vh[keep].T, s[keep]
        info = dict(domain="horizontal", tangent_spectrum=s, effective_rank=len(sv))
        if not len(sv):
            info.update(status="zero_tangent")
            return t.new_zeros(t.shape[1]), info, None
        lift = v / sv
        if guard is None:
            fit = (v * (sv / (sv.square() + (1.0e-3 * s[0]).square()))) @ u.T
        else:
            mu = self.guard_ridge_rel * t.norm() / len(t) ** 0.5
            lift = guarded_lift(v, sv, guard, mu, info)
            fit = (lift * (sv.square() / (sv.square() + (1e-3 * s[0]).square()))) @ u.T
        k = u.T @ (b @ lift)
        rhs = u.T @ r
        skew = _skew(k)
        if exact and (guard is None or skew <= 1e-10):
            if skew > 1e-7 and (k - k.T).norm() > 1e-10:
                raise NumericalSolverError("asymmetric full-sum IPI curvature")
            vals, left = torch.linalg.eigh((k + k.T) * 0.5)
            right = left
            info.update(negative_curvatures=(vals < 0).sum())
        else:
            left, vals, vh = _svd(k)
            right = vh.T
        tau = (1e-7 * vals.abs().amax()).clamp_min(1e-9)
        z = -right @ ((vals / (vals.square() + tau.square())) * (left.T @ rhs))
        err = k @ z + rhs
        info.update(
            skew=skew,
            spectrum=vals,
            cutoff=tau,
            projected_source=rhs.norm().square() / r.square().sum().clamp_min(1e-300),
            system_defect=relative_norm(err, rhs),
            absolute_system_defect=err.norm(),
            regularized_defect=relative_norm(k.T @ err + tau.square() * z, k.T @ rhs),
        )
        return lift @ z, info, fit
