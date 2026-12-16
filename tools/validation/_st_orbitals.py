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


def _pilot_reader(x, amplitudes, chunk):
    if (
        x.ndim != 2
        or x.dtype != torch.int64
        or not x.numel()
        or chunk < 1
        or ((x < 0) | (x > 3)).any()
    ):
        raise ValueError("expected spatial rows in 0, alpha, beta, pair order and positive chunk")

    def read(rows):
        y = amplitudes(rows)
        if (
            y.ndim != 2
            or y.shape[0] != len(rows)
            or not y.shape[1]
            or y.device != rows.device
            or y.dtype not in (torch.float64, torch.complex128)
        ):
            raise ValueError("expected an FP64 or complex128 amplitude matrix")
        return y

    centers = torch.cat([read(rows) for rows in x.split(chunk)])
    return centers, read


@torch.no_grad()
def spin_pair_response(x, amplitudes, *, chunk=16384):
    """Unweighted S_i · S_j responses, with pairs in upper triangle order.

    Return [row, pair, head] in the interleaved spatial basis. A spin flip
    is local and fermion-even. The two transverse terms exchange opposite
    singles with coefficient +1/2 including on nodes. Empty and doubly
    occupied sites carry no spin. These scalar generators preserve total
    spin and spatial occupations. Use only as supervision on pilot rows,
    never as functions to be evaluated recursively on H neighbors.
    """
    centers, read = _pilot_reader(x, amplitudes, chunk)
    sites = x.size(1)
    i, j = torch.triu_indices(sites, sites, offset=1, device=x.device)
    result = centers.new_empty((len(x), len(i), centers.size(1)))
    # Bound the list of swapped kets even for long strings and dense spins.
    tile = max(1, (1 << 20) // max(len(i), 1))
    for rows, a, out in zip(x.split(tile), centers.split(tile), result.split(tile), strict=True):
        spin = (rows & 1) - (rows >> 1)
        sign = spin[:, i] * spin[:, j]
        out.copy_(sign[:, :, None] * (0.25 * a[:, None]))
        r, p = (sign < 0).nonzero(as_tuple=True)
        for ix, pair in zip(r.split(chunk), p.split(chunk), strict=True):
            if not len(ix):
                continue
            ket = rows[ix]
            k = torch.arange(len(ket), device=x.device)
            ket[k, i[pair]] ^= 3
            ket[k, j[pair]] ^= 3
            y = read(ket)
            if y.size(1) != centers.size(1) or y.dtype != centers.dtype:
                raise ValueError("inconsistent amplitude channels")
            out[ix, pair] += 0.5 * y
    if not torch.isfinite(result).all():
        raise ArithmeticError("nonfinite spin response")
    return result


@torch.no_grad()
def orbital_response(x, amplitudes, *, chunk=16384):
    """Unweighted E_ij |psi> labels in the spatial C1, fixed-Ms basis.

    Return [row, i, j, head] for E_ij = sum_s c†_{is} c_{js}.
    The frozen callback returns signed amplitudes [row, head], including
    zeros. Weight the bra rows *after* this map. These labels supervise a
    new neural head on pilot rows only. Applying H to the readout must
    never evaluate this map recursively on Hamiltonian neighbors.

    The spin trace makes the generators commute with total spin. Individual
    generators can change a spatial irrep, hence the C1 restriction.
    """
    centers, read = _pilot_reader(x, amplitudes, chunk)
    n, sites = x.shape
    result = centers.new_zeros((n, sites, sites, centers.size(1)))
    diag = torch.arange(sites, device=x.device)
    result[:, diag, diag] = occupations(x)[:, :, None] * centers[:, None, :]
    # Bound edge work per tile. Packed keys permit deduplication across
    # all spin transfers without materializing [edge, site] configurations.
    packed = sites <= 31
    tile = max(1, (1 << 20) // (sites * sites * (1 if packed else sites)))
    for rows, out in zip(x.split(tile), result.split(tile), strict=True):
        occ = torch.stack((rows & 1, rows >> 1), dim=-1)
        r, i, j, spin = (occ[:, :, None, :] & (1 - occ[:, None, :, :])).nonzero(as_tuple=True)
        if not len(r):
            continue
        # The bra contains i and lacks j. An inclusive prefix difference
        # counts i exactly when i > j. Remove it to count the open interval.
        prefix = occ.flatten(1).cumsum(1)
        parity = (prefix[r, 2 * i + spin] - prefix[r, 2 * j + spin] - (i > j).long()) & 1
        bit = 1 << spin
        if packed:
            factor = 4**diag
            keys = (rows * factor).sum(1)[r] + bit * (factor[j] - factor[i])
            unique, inv = torch.unique(keys, return_inverse=True)
            y = torch.cat([read((k[:, None] // factor) & 3) for k in unique.split(chunk)])[inv]
        else:
            kets = rows[r]
            edge = torch.arange(len(r), device=x.device)
            kets[edge, i] ^= bit
            kets[edge, j] ^= bit
            y = torch.cat([read(z) for z in kets.split(chunk)])
        if y.shape[1] != centers.shape[1] or y.dtype != centers.dtype:
            raise ValueError("inconsistent amplitude channels")
        out.flatten(0, 2).index_add_(0, (r * sites + i) * sites + j, (1 - 2 * parity[:, None]) * y)
    if not torch.isfinite(result).all():
        raise ArithmeticError("nonfinite orbital response")
    return result
