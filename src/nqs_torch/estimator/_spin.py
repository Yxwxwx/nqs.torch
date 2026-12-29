"""Exact sparse electronic spin-squared (S^2) and one-body transition operators."""

from __future__ import annotations

from collections.abc import Iterable
from operator import index
from typing import SupportsIndex

import numpy as np
import torch
from numpy.typing import ArrayLike

from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Space


class SpinSquaredOperator:
    """Exact total-spin-squared operator S^2 on any canonical SZ spatial-orbital Space.

    Local state encoding: 0 = empty, 1 = alpha, 2 = beta, 3 = alpha+beta.
    In this interleaved spin-orbital convention (alpha=2p, beta=2p+1), each
    single-orbital spin ladder S_{p,+} = c_{2p}^dag c_{2p+1} has positive sign +1
    and bosonic parity 0, so:
        S^2 |x> = (M_S^2 + 0.5 * N_unpaired) |x> + sum_{p in alpha_only, q in beta_only} |swap(p,q) x>.
    """

    hermitian: bool = True

    def __init__(self, space: Space) -> None:
        bits, _, ms2 = space.fermion_layout
        if bits != 2:
            raise ValueError("SpinSquaredOperator requires a canonical spatial-orbital SZ Space")
        self.space: Space = space
        self.ms2: int | None = ms2
        self.dtype: torch.dtype = torch.float64

    def connections(self, x: torch.Tensor, *, execution: str = "auto") -> Connections:
        x = self.space.check(x, execution=execution)
        alpha_only = x == 1
        beta_only = x == 2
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

    Supports arbitrary real or complex matrices M (both Hermitian observables such as
    dipole/hopping and non-Hermitian generators E_{pq} for transition 1-RDM blocks)
    with exact fermionic parity signs in the interleaved (alpha=2p, beta=2p+1) basis.
    """

    def __init__(self, space: Space, matrix: ArrayLike | torch.Tensor) -> None:
        bits, _, _ = space.fermion_layout
        if bits != 2:
            raise ValueError("OneBodyOperator requires a canonical spatial-orbital SZ Space")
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
        # Total spatial occupation n_p = (x & 1) + (x >> 1) in {0, 1, 2}
        occ_total = ((x & 1) + (x >> 1)).to(self.dtype)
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

        # Expand x into interleaved spin-orbital occupation bits [B, 2*L]: mode 2*r = alpha, 2*r+1 = beta
        bits = torch.stack((x & 1, (x >> 1) & 1), dim=2).reshape(b, 2 * n_sites)
        prefix = bits.cumsum(dim=1) - bits  # number of occupied modes strictly before mode m

        # Check both spins s in {0 (alpha), 1 (beta)}
        all_rows: list[torch.Tensor] = []
        all_states: list[torch.Tensor] = []
        all_values: list[torch.Tensor] = []
        for spin in (0, 1):
            pm = 2 * p_orb + spin  # [T]
            qm = 2 * q_orb + spin  # [T]
            # Valid bra -> ket: bra has pm occupied (1) and qm empty (0)
            valid = (bits[:, pm] == 1) & (bits[:, qm] == 0)  # [B, T]
            r_idx, t_idx = valid.nonzero(as_tuple=True)
            if len(r_idx) == 0:
                continue
            p_sel = pm[t_idx]
            q_sel = qm[t_idx]
            # Sign of <bra| c_p^dag c_q |ket> = <ket| c_q^dag c_p |bra>^* (real sign):
            # annihilate p in bra -> (-1)^{prefix[r, p]}, then create q in (bra \ {p}) ->
            # (-1)^{prefix[r, q] - (p < q)}
            par = prefix[r_idx, p_sel] + prefix[r_idx, q_sel] - (p_sel < q_sel).to(torch.int64)
            sign = (1 - 2 * (par & 1)).to(self.dtype)
            new_states = x[r_idx].clone()
            e_ids = torch.arange(len(r_idx), device=device)
            bit_mask = 1 << spin
            new_states[e_ids, p_orb[t_idx]] ^= bit_mask
            new_states[e_ids, q_orb[t_idx]] ^= bit_mask
            all_rows.append(r_idx)
            all_states.append(new_states)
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
