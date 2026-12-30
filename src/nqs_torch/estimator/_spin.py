"""Exact sparse electronic spin-squared (S^2) and one-body transition operators."""

from __future__ import annotations

from collections.abc import Iterable
from operator import index
from typing import Literal, SupportsIndex

import numpy as np
import torch
from numpy.typing import ArrayLike

from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Space


class SpinSquaredOperator:
    """Exact total-spin-squared operator S^2 on any canonical SZ spatial-orbital Space.

    Supply ``orbitals`` for S_A^2 on a subset A of the spatial orbitals.
    Local state encoding: 0 = empty, 1 = alpha, 2 = beta, 3 = alpha+beta.
    In this interleaved spin-orbital convention (alpha=2p, beta=2p+1), each
    single-orbital spin ladder S_{p,+} = c_{2p}^dag c_{2p+1} has positive sign +1
    and bosonic parity 0, so:
        S^2 |x> = (M_S^2 + 0.5 * N_unpaired) |x> + sum_{p in alpha_only, q in beta_only} |swap(p,q) x>.
    """

    hermitian: bool = True

    def __init__(self, space: Space, *, orbitals: Iterable[SupportsIndex] | None = None) -> None:
        bits, _, ms2 = space.fermion_layout
        if bits != 2:
            raise ValueError("SpinSquaredOperator requires a canonical spatial-orbital SZ Space")
        self.space: Space = space
        self.orbitals: tuple[int, ...] | None = None
        if orbitals is not None:
            ids = tuple(map(index, orbitals))
            if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(space.dims):
                raise ValueError(
                    "expected a nonempty group of distinct spatial orbital indices in range"
                )
            self.orbitals = ids
        self.ms2: int | None = ms2
        self.dtype: torch.dtype = torch.float64

    def connections(self, x: torch.Tensor, *, execution: str = "auto") -> Connections:
        x = self.space.check(x, execution=execution)
        alpha_only = x == 1
        beta_only = x == 2
        if self.orbitals is not None:
            select = x.new_zeros(x.shape[1], dtype=torch.bool)
            select[list(self.orbitals)] = True
            alpha_only &= select
            beta_only &= select
        n_alpha_single = alpha_only.sum(dim=1)
        n_beta_single = beta_only.sum(dim=1)
        ms = 0.5 * (n_alpha_single - n_beta_single).to(torch.float64)
        diagonal = ms * ms + 0.5 * (n_alpha_single + n_beta_single).to(torch.float64)

        counts = n_alpha_single * n_beta_single
        return _spin_rows(x, diagonal, counts, alpha_only, beta_only)


class SpinCorrelationOperator:
    """S_A dot S_B for two disjoint groups of spatial orbital indices."""

    hermitian: bool = True
    dtype: torch.dtype = torch.float64

    def __init__(
        self, space: Space, left: Iterable[SupportsIndex], right: Iterable[SupportsIndex]
    ) -> None:
        self.space: Space = space
        if space.fermion_layout[0] != 2:
            raise ValueError("spin correlations require a spatial-orbital SZ space")
        self.left: tuple[int, ...] = tuple(map(index, left))
        self.right: tuple[int, ...] = tuple(map(index, right))
        ids = self.left + self.right
        if (
            not self.left
            or not self.right
            or len(ids) != len(set(ids))
            or min(ids) < 0
            or max(ids) >= len(space.dims)
        ):
            raise ValueError("expected disjoint nonempty orbital groups in range")

    def connections(self, x: torch.Tensor, *, execution: str = "auto") -> Connections:
        x = self.space.check(x, execution=execution)
        spin = (x & 1) - (x >> 1)
        diagonal = 0.25 * spin[:, self.left].sum(1).double() * spin[:, self.right].sum(1)
        groups = x.new_zeros(x.shape[1])
        groups[list(self.left)] = 1
        groups[list(self.right)] = 2
        cross = groups[:, None] + groups[None, :] == 3
        return _spin_rows(x, diagonal, None, x == 1, x == 2, cross)


def _spin_rows(x, diagonal, counts, alpha_only, beta_only, cross=None):
    b, n_sites = x.shape
    device = x.device
    weight = 1.0 if cross is None else 0.5
    pair_mask = None
    if cross is not None:
        pair_mask = alpha_only[:, :, None] & beta_only[:, None, :]
        pair_mask &= cross
        counts = pair_mask.sum((1, 2))
    offsets = torch.zeros(b + 1, dtype=torch.int64, device=device)
    if b > 0:
        offsets[1:] = counts.cumsum(0)
    total_edges = int(offsets[-1].item())
    if total_edges == 0:
        return Connections(
            diagonal=diagonal,
            row_offsets=offsets,
            states=torch.empty((0, n_sites), dtype=torch.int64, device=device),
            values=torch.empty(0, dtype=torch.float64, device=device),
        )

    if pair_mask is None:
        pair_mask = alpha_only[:, :, None] & beta_only[:, None, :]
    row_idx, p_idx, q_idx = pair_mask.nonzero(as_tuple=True)
    out_states = x[row_idx].clone()
    edge_ids = torch.arange(len(row_idx), device=device)
    out_states[edge_ids, p_idx] = 2
    out_states[edge_ids, q_idx] = 1
    values = torch.full((len(row_idx),), weight, dtype=torch.float64, device=device)
    return Connections(diagonal=diagonal, row_offsets=offsets, states=out_states, values=values)


class OneBodyOperator:
    """Exact spin-summed one-body operator O = sum_{p,q,sigma} M_{pq} c_{p,sigma}^dag c_{q,sigma}.

    Choose ``spin="alpha"`` or ``spin="beta"`` to restrict the sum to one spin.
    Supports arbitrary real or complex matrices M (both Hermitian observables such as
    dipole/hopping and non-Hermitian generators E_{pq} for transition 1-RDM blocks)
    with exact fermionic parity signs in the interleaved (alpha=2p, beta=2p+1) basis.
    """

    def __init__(
        self,
        space: Space,
        matrix: ArrayLike | torch.Tensor,
        *,
        spin: Literal["alpha", "beta"] | None = None,
    ) -> None:
        bits, _, _ = space.fermion_layout
        if bits != 2:
            raise ValueError("OneBodyOperator requires a canonical spatial-orbital SZ Space")
        if spin not in (None, "alpha", "beta"):
            raise ValueError("spin must be 'alpha', 'beta' or None")
        self.spin: Literal["alpha", "beta"] | None = spin
        if isinstance(matrix, torch.Tensor):
            matrix = matrix.detach().resolve_conj().resolve_neg().cpu().numpy()
        arr = np.asarray(matrix)
        n_sites = len(space.dims)
        if arr.shape != (n_sites, n_sites):
            raise ValueError(f"OneBodyOperator matrix must have shape ({n_sites}, {n_sites})")
        self.space: Space = space
        self.dtype: torch.dtype = torch.complex128 if np.iscomplexobj(arr) else torch.float64
        self._matrix_np = np.ascontiguousarray(
            arr.astype(np.complex128 if self.dtype == torch.complex128 else np.float64)
        )
        self.hermitian: bool = bool(
            np.allclose(self._matrix_np, self._matrix_np.conj().T, atol=1e-12)
        )
        diag = np.diagonal(self._matrix_np).copy()
        off = self._matrix_np.copy()
        np.fill_diagonal(off, 0)
        p_idx, q_idx = np.nonzero(off != 0)
        # Note: connections(x) produces bra rows <x| O |y> = M_{pq} <x| c_{p,s}^dag c_{q,s} |y>,
        # which is nonzero when x has mode (p,s) OCCUPIED and (q,s) EMPTY, and ket y has
        # (p,s) EMPTY and (q,s) OCCUPIED.
        self._diag_cpu = torch.from_numpy(diag)
        self._p_cpu = torch.from_numpy(p_idx.astype(np.int64))
        self._q_cpu = torch.from_numpy(q_idx.astype(np.int64))
        self._val_cpu = torch.from_numpy(off[p_idx, q_idx])

    def connections(self, x: torch.Tensor, *, execution: str = "auto") -> Connections:
        x = self.space.check(x, execution=execution)
        b, n_sites = x.shape
        device = x.device
        diag_vec = self._diag_cpu.to(device=device, dtype=self.dtype)
        spins = (0, 1) if self.spin is None else (int(self.spin == "beta"),)
        occ_total = ((x & 1) + (x >> 1) if self.spin is None else (x >> spins[0]) & 1).to(
            self.dtype
        )
        diagonal = (occ_total * diag_vec[None, :]).sum(dim=1)

        if len(self._p_cpu) == 0 or b == 0:
            return Connections(
                diagonal=diagonal,
                row_offsets=torch.zeros(b + 1, dtype=torch.int64, device=device),
                states=torch.empty((0, n_sites), dtype=torch.int64, device=device),
                values=torch.empty(0, dtype=self.dtype, device=device),
            )

        p_orb = self._p_cpu.to(device)
        q_orb = self._q_cpu.to(device)
        vals = self._val_cpu.to(device=device, dtype=self.dtype)

        all_rows: list[torch.Tensor] = []
        all_states: list[torch.Tensor] = []
        all_values: list[torch.Tensor] = []
        for _, r_idx, t_idx, out_states, sign in _one_body_edges(
            self.space, x, p_orb, q_orb, spins, execution
        ):
            all_rows.append(r_idx)
            all_states.append(out_states)
            all_values.append(sign * vals[t_idx])

        if not all_rows:
            return Connections(
                diagonal=diagonal,
                row_offsets=torch.zeros(b + 1, dtype=torch.int64, device=device),
                states=torch.empty((0, n_sites), dtype=torch.int64, device=device),
                values=torch.empty(0, dtype=self.dtype, device=device),
            )

        rows_cat = torch.cat(all_rows)
        states_cat = torch.cat(all_states, dim=0)
        vals_cat = torch.cat(all_values, dim=0)
        order = rows_cat.argsort(stable=True)
        rows_sorted = rows_cat[order]
        counts = torch.bincount(rows_sorted, minlength=b)
        offsets = torch.zeros(b + 1, dtype=torch.int64, device=device)
        offsets[1:] = counts.cumsum(0)
        return Connections(
            diagonal=diagonal,
            row_offsets=offsets,
            states=states_cat[order],
            values=vals_cat[order],
        )


def _one_body_edges(space, x, p_orb, q_orb, spins, execution):
    """Bra rows for c†_p c_q in the interleaved electron basis."""
    bits = torch.stack((x & 1, x >> 1), -1).flatten(1)
    prefix = bits.cumsum(dim=1) - bits
    for spin in spins:
        pm, qm = 2 * p_orb + spin, 2 * q_orb + spin
        r, t = ((bits[:, pm] == 1) & (bits[:, qm] == 0)).nonzero(as_tuple=True)
        if len(r) == 0:
            continue
        p, q = pm[t], qm[t]
        # The bra loses p before q is inserted, changing the parity if p < q.
        par = prefix[r, p] + prefix[r, q] - (p < q).long()
        y = x[r]
        e = torch.arange(len(r), device=x.device)
        y[e, p_orb[t]] ^= 1 << spin
        y[e, q_orb[t]] ^= 1 << spin
        # Point-group and other charge restrictions can forbid a single hop.
        keep = space.contains(y, execution=execution)
        yield spin, r[keep], t[keep], y[keep], 1 - 2 * (par[keep] & 1)
