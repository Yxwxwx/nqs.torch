"""B0/B1 single-process projected resolvent controls. No production dispatch.

An inner iteration holds B fixed and updates the unnormalised response Phi.
The training residual is detached. Only the centre Jacobian enters the solve.
Use explicit physical amplitudes in deterministic eval mode and keep their
scale fixed throughout each inner solve. Never pass bare log amplitudes.

    b = ProjectedInverse(h, response.eval(), rhs.eval(), omega + 0.05j)
    record = b.step(rows, weights, tau=0.01, max_displacement=0.12)
    held_relative = b.audit(independent_rows, independent_weights)

The caller supplies unnormalised quadrature weights, handles outer subspace
iteration, checkpointing, independent acceptance, and rollback. One B1 step
is not an outer iteration. The full physical residual, not a projected zero,
controls acceptance. This implementation materialises the centre design.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from nqs_torch.hamiltonian._local_rows import split_constant
from nqs_torch.local_energy._api import _unique_state_rows
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.local_energy._sampling import check_generator, event_terms, row_events


def _checked(v):
    if v.dtype not in (torch.float64, torch.complex128) or not torch.isfinite(v).all():
        raise ArithmeticError("finite FP64/complex128 values required")
    return v


def _amplitudes(module, rows):
    y = getattr(module, "amplitude", module)(rows)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or not y.shape[1] or len(y) != len(rows) or y.device != rows.device:
        raise ValueError("expected amplitudes of shape (centres, heads) on input device")
    return y


def _relative(residual, rhs):
    norm = _checked(rhs).norm(dim=0)
    if not (norm > 0).all():
        raise ArithmeticError("unresolved RHS column norm on evaluation support")
    return _checked(residual.norm(dim=0) / norm)


def _real(a):
    return (torch.view_as_real(a.resolve_conj()) if a.is_complex() else a).reshape(-1)


class ComplexResponse(nn.Module):
    """Two real amplitude channels. Each has its own physical scale and parameters."""

    def __init__(self, real, imag):
        super().__init__()
        if {id(p) for p in real.parameters()} & {id(p) for p in imag.parameters()}:
            raise ValueError("use independent real and imaginary channels")
        self.real = real
        self.imag = imag

    def forward(self, rows):
        a, b = _amplitudes(self.real, rows), _amplitudes(self.imag, rows)
        if a.shape != b.shape or a.dtype != torch.float64 or b.dtype != torch.float64:
            raise ValueError("expected matched real FP64 channels")
        return torch.complex(a, b)


@torch.no_grad()
def galerkin(h, basis, rhs, z, *, rtol=1e-12):
    """B0 dense linear control. Return Phi, projected norm, physical relative residuals."""
    if h.ndim != 2 or h.shape != (len(basis), len(basis)) or basis.ndim != 2:
        raise ValueError("expected a square Hamiltonian and 2D basis")
    if rhs.ndim != 2 or len(rhs) != len(h) or not basis.shape[1] or not rhs.shape[1]:
        raise ValueError("expected at least one basis and RHS column")
    if not 0 < rtol < 1 or not torch.allclose(h, h.mH, atol=1e-12, rtol=1e-12):
        raise ValueError("invalid threshold or non-Hermitian Hamiltonian")
    h, basis, rhs = [_checked(v).to(torch.complex128) for v in (h, basis, rhs)]
    u, s, _ = torch.linalg.svd(basis, full_matrices=False)
    if len(s) != basis.shape[1] or s[-1] <= rtol * s[0]:
        raise ArithmeticError("rank-deficient response basis")
    au = z * u - h @ u
    projected = u.mH @ au
    if torch.linalg.svdvals(projected)[-1] <= rtol * au.norm().clamp_min(1):
        raise ArithmeticError("singular or unresolved compressed operator")
    phi = u @ torch.linalg.solve(projected, u.mH @ rhs)
    residual = z * phi - h @ phi - rhs
    return phi, (u.mH @ residual).norm(), _relative(residual, rhs)


def _sampled(h, rows, weights, threshold, draws, generator, workspace, stats):
    """Use the same sampled bra coefficients for every head. Preserve repeated centres."""
    if generator is None or not isinstance(draws, int) or draws < 1:
        raise ValueError("weak edge sampling requires a private generator and positive draws")
    check_generator(generator, rows.device)
    unique, order = _unique_state_rows(rows, h.space.dims, "auto")
    csr = h.connections(unique)
    diag, strong, weak = row_events(csr, threshold, draws, generator)
    stats.update(
        full_edges=len(csr[3]),
        strong_edges=len(strong.values),
        weak_draws=0 if weak is None else len(weak.values),
    )
    bra, dst, coeff, log_mult = event_terms(strong, weak, draws)
    if log_mult is not None:
        coeff = _checked(coeff * log_mult.exp())
    if (len(unique) + len(coeff)) * (32 * rows.shape[1] + 256) > workspace:
        raise MemoryError("sampled stencil exceeds workspace")
    states, idx = _unique_state_rows(torch.cat((unique, dst)), h.space.dims, "auto")
    return OneHop(
        idx[: len(unique)], diag, bra, idx[len(unique) :], coeff, weights.sqrt(), order, states
    )


@dataclass(frozen=True)
class Step:
    """Pre-update diagnostics. Training residuals can include weak-edge noise."""

    relative: torch.Tensor
    force: torch.Tensor
    direction: torch.Tensor
    primal_error: float
    applied_tau: float
    work: dict[str, int]


class ProjectedInverse:
    """One fixed RHS, arbitrary real-parameter response module, one shared block solve.

    c = -i sign(Im z) for a non-real shift, c = 1 for a real shift.
    The latter can diverge for an interior spectrum. Check independently.
    Ridge is in the units of the supplied weighted design. No normalisation,
    phase removal, log derivatives, or per-column gauge fixing is performed.
    """

    def __init__(
        self,
        h,
        response,
        rhs,
        z,
        *,
        ridge=0.1,
        chunk=4096,
        workspace=1 << 30,
        max_design_bytes=1 << 30,
    ):
        z = complex(z)
        if not math.isfinite(abs(z)) or not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("finite shift and positive finite ridge required")
        if min(chunk, workspace, max_design_bytes) <= 0:
            raise ValueError("positive chunk and memory limits required")
        if not isinstance(response, nn.Module) or not isinstance(rhs, nn.Module):
            raise TypeError("supply deterministic amplitude modules")
        self.analytic = False
        self.h, constant = split_constant(h)
        self.shift = (z if z.imag else z.real) - constant
        self.phase = (-1j if z.imag > 0 else 1j) if z.imag else 1.0
        self.response = response
        self.rhs = deepcopy(rhs, {id(h.space): h.space}).eval().requires_grad_(False)
        self.ridge = ridge
        self.chunk = chunk
        self.workspace = workspace
        self.max_design_bytes = max_design_bytes

    @torch.no_grad()
    def _residual(self, rows, weights, threshold, draws, generator):
        if any(m.training for m in self.response.modules()):
            raise ValueError("response must be in deterministic eval mode")
        if rows.ndim != 2 or rows.dtype != torch.int64 or not len(rows):
            raise ValueError("expected nonempty int64 centre rows")
        if (
            weights.shape != (len(rows),)
            or weights.dtype != torch.float64
            or weights.device != rows.device
            or not (weights >= 0).all()
            or not weights.isfinite().all()
            or not (weights > 0).any()
        ):
            raise ValueError("supply nonnegative finite raw FP64 weights with positive mass")
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be nonnegative and finite")
        self.events = {}
        if threshold:
            op = _sampled(
                self.h, rows, weights, threshold, draws, generator, self.workspace, self.events
            )
        else:
            op = OneHop.build(self.h, rows, weights, workspace=self.workspace)
        phi = _checked(
            torch.cat([_amplitudes(self.response, part) for part in op.states.split(self.chunk)])
        )
        if not phi.is_complex() and (
            self.shift.imag or op.values.is_complex() or op.diag.is_complex()
        ):
            raise ValueError("complex solve requires explicit complex response channels")
        center, shifted = op.contract(phi, self.shift)
        b = _checked(_amplitudes(self.rhs, rows)) * op.scale[:, None]
        if b.shape != shifted.shape:
            raise ValueError("RHS and response heads must match")
        residual = _checked(shifted - b)
        if not phi.is_complex() and residual.is_complex():
            raise ValueError("complex solve requires explicit complex response channels")
        return center, residual, _relative(residual, b), len(op.states), len(op.values)

    @torch.no_grad()
    def audit(self, rows, weights):
        """Exact edges on caller-provided independent physical rows. Full norm only at census."""
        return self._residual(rows, weights, 0.0, 0, None)[2]

    @torch.no_grad()
    def _affine_centers(self, rows, weights, expected, params):
        """Realify independent SA-NNBF channel Jacobians in row/head/channel order."""
        from _st_direct import SpatialOrbitals, _affine_design

        from nqs_torch.gradient._amplitude import RealParameterLayout
        from nqs_torch.models import StateCollection

        if not isinstance(self.response, ComplexResponse):
            raise TypeError("analytic centers require two explicit SA-NNBF channels")
        channels = (self.response.real, self.response.imag)
        if not all(
            type(m) is StateCollection
            and all(type(head.backbone) is SpatialOrbitals for head in m.states)
            for m in channels
        ):
            raise TypeError("unrecognized orbital map")
        layouts = [RealParameterLayout(m) for m in channels]
        if [id(p) for layout in layouts for p in layout.parameters] != list(map(id, params)):
            raise ValueError("unexpected channel parameter order")
        p = sum(layout.n_parameters for layout in layouts)
        out = weights.new_zeros((expected.numel(), 2, p))
        first = 0
        for channel, layout in enumerate(layouts):
            batch = SimpleNamespace(
                layout=layout,
                chunk=self.chunk,
                stats={},
                weights=weights.sqrt(),
                scale=weights.new_zeros((1, expected.shape[1])),
                _inputs=lambda physical: [(None, rows)],
            )
            block = _affine_design(batch, expected.real, True)
            last = first + layout.n_parameters
            out[:, channel, first:last].copy_(block.flatten(0, 1))
            first = last
            del block
        return _checked(out.flatten(0, 1))

    @torch.enable_grad()
    def _centers(self, rows, weights, expected, params):
        # No graph is built for any H-neighbour. Autograd traverses each centre
        # output channel separately, a portable reference even for custom VJPs.
        value = _amplitudes(self.response, rows) * weights.detach().sqrt()[:, None]
        if value.dtype != expected.dtype or not torch.allclose(
            value.detach(), expected, rtol=1e-9, atol=1e-13
        ):
            raise ArithmeticError("centre value or gauge changed on derivative replay")
        v = _real(value)
        n, p = len(v), sum(t.numel() for t in params)
        if 8 * ((1.5 if self.analytic else 1) * n * p + 4 * n * n + 8 * p) > self.max_design_bytes:
            raise MemoryError("explicit centre design and dual solve exceed budget")
        if self.analytic:
            return self._affine_centers(rows, weights, expected, params)
        design = v.new_zeros(n, p)
        for i, elem in enumerate(v.unbind()):
            grads = torch.autograd.grad(elem, params, retain_graph=i + 1 < n, allow_unused=True)
            start = 0
            for param, grad in zip(params, grads, strict=True):
                stop = start + param.numel()
                if grad is not None:
                    design[i, start:stop] = grad.detach().reshape(-1)
                start = stop
        return _checked(design)

    @torch.no_grad()
    def step(
        self, rows, weights, *, tau, max_displacement=None, threshold=0.0, draws=0, generator=None
    ):
        """Take one B1 update, asserting the primal equation before mutating parameters."""
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be positive and finite")
        if max_displacement is not None and (
            not math.isfinite(max_displacement) or max_displacement <= 0
        ):
            raise ValueError("max_displacement must be positive and finite")
        params = tuple(p for p in self.response.parameters() if p.requires_grad)
        if not params or any(p.dtype != torch.float64 or p.device != rows.device for p in params):
            raise ValueError("real trainable FP64 parameters on centre device required")
        center, r, rel, kets, edges = self._residual(rows, weights, threshold, draws, generator)
        j = self._centers(rows, weights, center, params)
        seed = _real(self.phase * r)
        f = j.T @ seed
        dual = j @ j.T
        dual.diagonal().add_(self.ridge)
        d = _checked(j.T @ torch.linalg.solve(dual, seed))
        defect = (j.T @ (j @ d) + self.ridge * d - f).norm()
        error = float(defect / f.norm()) if f.any() else (0.0 if not defect else math.inf)
        if not math.isfinite(error) or error > 1e-8:
            raise ArithmeticError(f"B1 primal equation unresolved ({error:.4g})")
        if max_displacement is not None:
            norm = float(_checked(d.norm()))
            if norm > 0:
                tau = min(tau, max_displacement / norm)
        steps = d.split([p.numel() for p in params])
        new = [p - tau * a.reshape_as(p) for p, a in zip(params, steps, strict=True)]
        _checked(torch.cat([v.flatten() for v in new]))
        for p, v in zip(params, new, strict=True):
            p.copy_(v)
        return Step(
            rel,
            f,
            d,
            error,
            float(tau),
            dict(
                edges=edges,
                forward_kets=kets,
                rhs_centers=len(rows),
                derivative_centers=len(rows),
                scalar_vjps=0 if self.analytic else len(j),
                analytic_rows=len(rows) if self.analytic else 0,
                rhs_columns=center.shape[1],
                channels=2 if center.is_complex() else 1,
                **self.events,
                neighbor_derivatives=0,
            ),
        )
