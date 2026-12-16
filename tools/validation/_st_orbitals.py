"""Real spatial orbital coordinates for the C1 response experiments.

A change of basis acts on the entire active Hamiltonian. A state evaluated
in the new coordinates must never be compared row-wise to original-basis
amplitudes. Save the rotation with the corresponding integral hash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from _st_charge import ChargeEnergy
from _st_radial import occupations


@dataclass(frozen=True)
class OrbitalFit:
    rotation: torch.Tensor
    energy: float
    evaluations: tuple[tuple[float, float], ...]


class SpatialOrbitals:
    """Transform real packed integrals without constructing a four-index array."""

    def __init__(self, h1, g8, offset):
        n = len(h1)
        k = n * (n + 1) // 2
        if (
            not n
            or h1.shape != (n, n)
            or g8.shape != (k * (k + 1) // 2,)
            or h1.device != g8.device
            or h1.dtype != torch.float64
            or g8.dtype != torch.float64
            or not math.isfinite(offset)
            or not torch.isfinite(g8).all()
            or not torch.isfinite(h1).all()
            or not torch.allclose(h1, h1.mT, atol=1.0e-12, rtol=1.0e-12)
        ):
            raise ValueError("expected real symmetric FP64 h1 and spatial s8 integrals")
        self.h = h1.detach()
        self.offset = offset
        self.i, self.j = torch.tril_indices(n, n, device=h1.device)
        self.a, self.b = torch.tril_indices(k, k, device=h1.device)
        self.g = g8.new_empty((k, k))
        self.g[self.a, self.b] = self.g[self.b, self.a] = g8.detach()
        self.eye = torch.eye(n, device=h1.device, dtype=h1.dtype)

    def transform(self, u):
        """Return h1 and s8 for new orbitals whose columns in the old basis are u."""
        if (
            u.shape != self.eye.shape
            or u.dtype != self.eye.dtype
            or u.device != self.eye.device
            or not torch.allclose(u.mT @ u, self.eye, atol=1.0e-12, rtol=1.0e-12)
        ):
            raise ValueError("expected a real orthogonal spatial rotation")
        i, j = self.i, self.j
        # Sum the two ordered contributions to each off-diagonal input pair.
        left, right = u[i], u[j]
        pairs = left[:, i] * right[:, j] + left[:, j] * right[:, i]
        pairs[i == j] *= 0.5
        g = pairs.mT @ (self.g @ pairs)
        return u.mT @ self.h @ u, g[self.a, self.b]

    def _validate(self, prototype):
        if prototype.ndim == 1:
            prototype = prototype[None]
        if (
            prototype.ndim != 2
            or not len(prototype)
            or prototype.shape[1] != len(self.h)
            or prototype.dtype != torch.long
            or prototype.device != self.h.device
            or not ((prototype >= 0) & (prototype <= 3)).all()
        ):
            raise ValueError("expected electron prototypes in the active space")
        charge = occupations(prototype)
        spin = (prototype == 1).sum(1) - (prototype == 2).sum(1)
        ms2 = int(spin[0])
        if ms2 < 0 or (spin != ms2).any() or (charge.sum(1) != charge[0].sum()).any():
            raise ValueError("expected one highest weight sector")
        if len(charge.unique(dim=0)) != len(charge):
            raise ValueError("distinct spatial occupations required")
        return prototype, ms2

    def semicanonical(self, u, prototype):
        """Fix redundant rotations inside each equal spin-occupation block.

        Diagonalizing the spin-averaged Fock blocks leaves the single
        projected prototype invariant up to phase. Mixing alpha-only and
        beta-only orbitals would not preserve the prototype.
        """
        if prototype.ndim != 1:
            raise ValueError("expected one prototype")
        self._validate(prototype)
        h, g = self.transform(u)
        pairs = torch.empty_like(self.h, dtype=torch.long)
        pairs[self.i, self.j] = pairs[self.j, self.i] = torch.arange(len(self.i), device=h.device)
        matrix = torch.empty_like(self.g)
        matrix[self.a, self.b] = matrix[self.b, self.a] = g
        direct = matrix[pairs[:, :, None], pairs.diagonal()]
        exchange = matrix[pairs[:, None, :], pairs[None, :, :]]
        fock = h + (direct - 0.5 * exchange) @ occupations(prototype).double()
        v = torch.zeros_like(u)
        for label in prototype.unique():
            ids = torch.where(prototype == label)[0]
            block = fock[ids[:, None], ids]
            v[ids[:, None], ids] = torch.linalg.eigh((block + block.mT) * 0.5).eigenvectors
        return u @ v

    @torch.enable_grad()
    def fit(self, prototype, *, steps):
        """Relax the mean energy of projected prototypes before any sampling.

        The Cayley map preserves the active space and treats both spins
        identically. Distinct spatial occupations make the spin-projected
        prototypes mutually orthogonal for every common orbital rotation.
        No guessed eigenvalue or orbital gradient from another program enters.
        """
        if steps < 1:
            raise ValueError("expected a positive fit budget")
        prototype, ms2 = self._validate(prototype)
        v = torch.zeros_like(self.h, requires_grad=True)
        solver = torch.optim.LBFGS(
            [v],
            max_iter=steps,
            line_search_fn="strong_wolfe",
            tolerance_change=1.0e-12,
            tolerance_grad=1.0e-8,
        )
        history = []

        def evaluate():
            a = (v - v.mT) * 0.25
            u = torch.linalg.solve(self.eye - a, self.eye + a)
            cost = ChargeEnergy(*self.transform(u), self.offset, ms2)
            return u, cost.projected(prototype).mean()

        def closure():
            solver.zero_grad()
            _, value = evaluate()
            value.backward()
            if v.grad is None or not torch.isfinite(value) or not torch.isfinite(v.grad).all():
                raise ArithmeticError("invalid orbital energy or derivative")
            history.append((float(value.detach()), float(v.grad.norm())))
            return value

        solver.step(closure)
        with torch.no_grad():
            u, e = evaluate()
        if not torch.isfinite(e) or e > history[0][0] + 1.0e-11:
            raise ArithmeticError("orbital relaxation failed the energy check")
        return OrbitalFit(u, float(e), tuple(history))
