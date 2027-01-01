"""Time reversal in the adjacent spinor gauge T|p> = |p̄>, T|p̄> = -|p>."""

from math import comb
from operator import index
from weakref import WeakSet

import numpy as np
import torch

from .hamiltonian import Hamiltonian
from .hamiltonian._providers import _uses_compiled_rows
from .hamiltonian._qc import MolecularRows
from .hilbert import Space

__all__ = ["check_kramers_hamiltonian", "time_reverse"]


def _check_space(space: Space, n_pairs: int) -> int:
    bits, n, _ = space.fermion_layout
    sites = len(space.dims)
    if bits != 1 or sites % 2 or not n % 2 or len(space.axes) != 1:
        raise ValueError(
            "Kramers pairs require only fixed odd N and complete adjacent spinor pairs"
        )
    if isinstance(n_pairs, bool) or not 1 <= index(n_pairs) <= comb(sites, n) // 2:
        raise ValueError("n_pairs must be positive and 2*n_pairs must fit the sector")
    return n


def time_reverse(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (τx, s_x) for binary occupations [..., 2P] in ascending creation order."""
    if x.ndim < 1 or x.shape[-1] % 2 or x.dtype != torch.int64:
        raise ValueError("expected int64 configurations ending in adjacent spinor pairs")
    pairs = x.unflatten(-1, (-1, 2))
    # On a doubly occupied pair the creation-order swap cancels the spinor sign.
    minus = pairs[..., 1] * (1 - pairs[..., 0])
    return pairs.flip(-1).flatten(-2), 1 - 2 * (minus.sum(-1) & 1)


def _partner(values: torch.Tensor) -> torch.Tensor:
    """Apply J conjugation on the last axis, without the many-body phase."""
    return torch.stack((-values[..., 1::2], values[..., ::2]), -1).flatten(-2).conj()


def _paired_rows(rows: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return torch.stack((rows, sign[..., None] * _partner(rows)), -2).flatten(-3, -2)


_checked: WeakSet[MolecularRows] = WeakSet()


def check_kramers_hamiltonian(H: object) -> None:
    """Certify an immutable spinor QC plan before paired sampling, without sector enumeration.

    The input basis must already use the adjacent gauge. The QC builder checks Hermiticity
    and the chemist permutation symmetries. Validate both tensors against T independently.
    """
    if (
        not isinstance(H, Hamiltonian)
        or not _uses_compiled_rows(H)
        or not isinstance(H._plan, MolecularRows)
    ):
        raise ValueError("cannot certify time reversal without compiled spinor QC integrals")
    plan = H._plan
    if plan in _checked:
        return
    _check_space(H.space, 1)
    h, coulomb, *_ = plan._integrals
    # All four indices transform by the same real J. Bound scratch to one L² slab.
    i = np.arange(len(h))
    sign = 1 - 2 * ((i[:, None] + i) & 1)
    error = np.abs(h - sign * h[i[:, None] ^ 1, i ^ 1].conj()).max()
    if not error <= 1e-12:
        raise ValueError(f"h1e breaks time reversal in the adjacent gauge (error {error:.3g})")
    for a in range(len(h)):
        for b in range(len(h)):
            g = coulomb(a, b, i[:, None], i)
            tr = coulomb(a ^ 1, b ^ 1, i[:, None] ^ 1, i ^ 1)
            error = np.abs(g - sign[a, b] * sign * tr.conj()).max()
            if not error <= 1e-12:
                raise ValueError(f"g2e breaks time reversal at ({a}, {b}) (error {error:.3g})")
    _checked.add(plan)
