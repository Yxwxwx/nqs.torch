"""Sparse model spaces and their exact contribution to Hamiltonian actions."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from math import comb
from typing import Any, Sequence

import numpy as np
import torch

from nqs_torch.models._deployment import _tensor_digest
from nqs_torch.models._refinement import _lookup_sorted_keys

from ._spin import SpinSquaredOperator


def _canonicalize_columns(mat: torch.Tensor) -> torch.Tensor:
    """Fix each column's phase at its first largest entry, leaving zero columns zero."""
    pivot = mat.gather(0, mat.abs().argmax(dim=0, keepdim=True))
    return mat * pivot.sgn().conj()


@dataclass(frozen=True)
class SparseBasis:
    """Immutable sparse basis columns on a compact determinant support (e.g., CSF core T or anchor Z0)."""

    space: Any
    rows: torch.Tensor  # [Nc, L] int64, sorted by keys
    keys: torch.Tensor  # [Nc] int64, strictly ascending
    values: torch.Tensor  # [Nc, p] float64 or complex128
    two_s: int | None = None
    patterns: tuple[tuple[int, ...], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_cols(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_rows(self) -> int:
        return int(self.keys.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        return self.values.device

    def to(self, device: str | torch.device) -> SparseBasis:
        dev = torch.device(device)
        if dev == self.device:
            return self
        return SparseBasis(
            space=self.space,
            rows=self.rows.to(dev),
            keys=self.keys.to(dev),
            values=self.values.to(dev),
            two_s=self.two_s,
            patterns=self.patterns,
            metadata=copy.deepcopy(self.metadata),
        )

    def digest(self) -> str:
        return sha256(
            f"{_tensor_digest(self.keys)}|{_tensor_digest(self.values)}".encode("utf-8")
        ).hexdigest()

    def lookup(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(B(x) [B, p], in_support [B])``."""
        dev = x.device
        n = len(x)
        if self.n_cols == 0 or self.n_rows == 0 or n == 0:
            return (
                torch.zeros((n, self.n_cols), dtype=self.dtype, device=dev),
                torch.zeros(n, dtype=torch.bool, device=dev),
            )
        q_keys = self.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.keys.to(dev), q_keys)
        out = torch.zeros((n, self.n_cols), dtype=self.dtype, device=dev)
        if bool(found.any()):
            out[found] = self.values.to(dev)[pos[found]]
        return out, found

    @classmethod
    def from_arrays(
        cls,
        space: Any,
        rows: torch.Tensor | np.ndarray | Sequence[Sequence[int]],
        values: torch.Tensor | np.ndarray,
        *,
        orthonormalize: bool = False,
        two_s: int | None = None,
        metadata: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> SparseBasis:
        """Public constructor for arbitrary sparse reference or anchor columns."""
        rows_t = torch.as_tensor(rows, dtype=torch.int64)
        vals_t = torch.as_tensor(values)
        if vals_t.ndim == 1:
            vals_t = vals_t.unsqueeze(1)
        if rows_t.ndim != 2 or vals_t.ndim != 2 or len(rows_t) != len(vals_t):
            raise ValueError("rows [Nc, L] and values [Nc, p] must have matching leading dimension")
        dtype = torch.complex128 if vals_t.is_complex() else torch.float64
        dev = torch.device(device) if device is not None else rows_t.device
        rows_t = rows_t.to(device=dev, dtype=torch.int64)
        vals_t = vals_t.to(device=dev, dtype=dtype)
        keys = space.index.rank(rows_t)
        order = torch.argsort(keys)
        rows_s = rows_t[order]
        keys_s = keys[order]
        vals_s = vals_t[order]
        if len(keys_s) > 1 and bool((keys_s[1:] == keys_s[:-1]).any()):
            raise ValueError("SparseBasis rows must be unique")
        if orthonormalize and vals_s.shape[1] > 0:
            u, sv, _ = torch.linalg.svd(vals_s, full_matrices=False)
            if sv.numel() > 0 and float(sv[0].item()) > 0.0:
                keep = sv > (1e-12 * float(sv[0].item()))
                vals_s = _canonicalize_columns(u[:, keep].to(dtype))
            else:
                vals_s = torch.empty((len(rows_s), 0), dtype=dtype, device=dev)
        return cls(
            space=space,
            rows=rows_s,
            keys=keys_s,
            values=vals_s,
            two_s=two_s,
            metadata=copy.deepcopy(metadata or {}),
        )

    @classmethod
    def from_patterns(
        cls,
        space: Any,
        patterns: Sequence[Sequence[int]],
        *,
        two_s: int = 0,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
        spin_tol: float = 1e-10,
    ) -> SparseBasis:
        """Build spin-complete CSF columns ``T`` on the given spatial occupation patterns."""
        dev = torch.device(device)
        n_sites = len(space.dims)
        pat_tuples = tuple(tuple(int(v) for v in p) for p in patterns)
        if not pat_tuples:
            return cls(
                space=space,
                rows=torch.empty((0, n_sites), dtype=torch.int64, device=dev),
                keys=torch.empty(0, dtype=torch.int64, device=dev),
                values=torch.empty((0, 0), dtype=dtype, device=dev),
                two_s=two_s,
                patterns=(),
            )
        if len(set(pat_tuples)) != len(pat_tuples):
            raise ValueError("duplicate spatial occupation patterns in SparseBasis.from_patterns")

        spin_op = SpinSquaredOperator(space)
        target_s2 = 0.25 * float(two_s * (two_s + 2))
        row_blocks: list[torch.Tensor] = []
        key_blocks: list[torch.Tensor] = []
        csf_blocks: list[torch.Tensor] = []

        for pat in pat_tuples:
            if len(pat) != n_sites or any(v not in (0, 1, 2) for v in pat):
                raise ValueError(f"invalid spatial pattern {pat} for {n_sites} orbitals")
            unpaired = [i for i, v in enumerate(pat) if v == 1]
            nu = len(unpaired)
            if (nu + two_s) % 2 != 0:
                raise ValueError(f"pattern {pat} cannot couple to two_s={two_s}")
            na = (nu + two_s) // 2
            if not (0 <= na <= nu):
                raise ValueError(f"pattern {pat} has {nu} unpaired electrons < two_s={two_s}")
            base = [3 if v == 2 else 0 for v in pat]
            dets = []
            for a_sites in combinations(unpaired, na):
                r = base.copy()
                aset = set(a_sites)
                for site in unpaired:
                    r[site] = 1 if site in aset else 2
                dets.append(r)
            rows_b = torch.tensor(dets, dtype=torch.int64, device=dev)
            keys_b = space.index.rank(rows_b)
            ord_b = torch.argsort(keys_b)
            rows_b = rows_b[ord_b]
            keys_b = keys_b[ord_b]

            exp_rank = comb(nu, na) - comb(nu, na + 1)
            if exp_rank == 0:
                continue

            conn = spin_op.connections(rows_b)
            s2 = torch.diag(conn.diagonal.to(torch.float64))
            if len(conn.values) > 0:
                dk = space.index.rank(conn.states)
                found, pos = _lookup_sorted_keys(keys_b, dk)
                if not bool(found.all()):
                    raise RuntimeError("S^2 connection escaped its spatial pattern")
                bra = torch.arange(len(rows_b), device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                s2.index_put_((bra, pos), conn.values.to(torch.float64), accumulate=True)
            s2 = 0.5 * (s2 + s2.T)
            ev, ec = torch.linalg.eigh(s2)
            sel = (ev - target_s2).abs() < spin_tol
            if int(sel.sum().item()) != exp_rank:
                raise RuntimeError(f"CSF rank mismatch for pattern {pat}")
            csf_b = _canonicalize_columns(ec[:, sel].to(dtype))
            row_blocks.append(rows_b)
            key_blocks.append(keys_b)
            csf_blocks.append(csf_b)

        all_rows = torch.cat(row_blocks, dim=0)
        all_keys = torch.cat(key_blocks, dim=0)
        p_tot = sum(int(c.shape[1]) for c in csf_blocks)
        vals = torch.zeros((len(all_rows), p_tot), dtype=dtype, device=dev)
        ro = co = 0
        for rb, cb in zip(row_blocks, csf_blocks, strict=True):
            nr, nc = cb.shape
            vals[ro : ro + nr, co : co + nc] = cb
            ro += nr
            co += nc
        order = torch.argsort(all_keys)
        return cls(
            space=space,
            rows=all_rows[order],
            keys=all_keys[order],
            values=vals[order],
            two_s=two_s,
            patterns=pat_tuples,
        )


@torch.no_grad()
def _evaluate_sparse_action(
    H: Any,
    basis: SparseBasis,
    v_support: torch.Tensor,  # [Nc, m]
    x: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact ``(H v)(x) = sum_{y in supp} H_{xy} v[y, :]`` without any global HT table."""
    dev = x.device
    m = v_support.shape[1]
    dtype = torch.promote_types(basis.dtype, v_support.dtype)
    n = len(x)
    out = torch.zeros((n, m), dtype=dtype, device=dev)
    if n == 0 or basis.n_rows == 0 or m == 0 or not bool((v_support != 0).any().item()):
        return out
    s_keys = basis.keys.to(dev)
    v_s = v_support.to(device=dev, dtype=dtype)
    for start in range(0, n, chunk_size):
        xb = x[start : start + chunk_size]
        nb = len(xb)
        conn = H.connections(xb)
        h_cplx = conn.diagonal.is_complex() or (len(conn.values) > 0 and conn.values.is_complex())
        if h_cplx and not dtype.is_complex:
            dtype = torch.complex128
            out = out.to(dtype)
            v_s = v_s.to(dtype)
        x_keys = H.space.index.rank(xb)
        f_d, p_d = _lookup_sorted_keys(s_keys, x_keys)
        chunk = torch.zeros((nb, m), dtype=dtype, device=dev)
        if bool(f_d.any()):
            chunk[f_d] = conn.diagonal[f_d].to(dtype)[:, None] * v_s[p_d[f_d]]
        if len(conn.values) > 0:
            dk = H.space.index.rank(conn.states)
            f_o, p_o = _lookup_sorted_keys(s_keys, dk)
            if bool(f_o.any()):
                bra = torch.arange(nb, device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                contrib = conn.values[f_o].to(dtype)[:, None] * v_s[p_o[f_o]]
                chunk.index_add_(0, bra[f_o], contrib)
        out[start : start + nb] = chunk
    return out


@torch.no_grad()
def _reference_block(H, basis: SparseBasis) -> tuple[torch.Tensor, float]:
    """Exact Hamiltonian block and lowest reference Ritz value on this solve's support."""
    device = basis.device
    count = basis.n_rows
    conn = H.connections(basis.rows)
    dtype = torch.promote_types(
        basis.dtype, torch.promote_types(conn.diagonal.dtype, conn.values.dtype)
    )
    block = torch.diag(conn.diagonal.to(dtype))
    if len(conn.values):
        found, pos = _lookup_sorted_keys(basis.keys, H.space.index.rank(conn.states))
        bra = torch.arange(count, device=device).repeat_interleave(
            conn.row_offsets.diff(), output_size=len(conn.values)
        )
        block.index_put_((bra[found], pos[found]), conn.values[found].to(dtype), accumulate=True)
    block = 0.5 * (block + block.mH)
    values = basis.values.to(dtype)
    overlap = values.mH @ values
    eig, vec = torch.linalg.eigh(0.5 * (overlap + overlap.mH))
    keep = eig > 1e-12 * eig[-1].clamp_min(1e-300)
    transform = vec[:, keep] / eig[keep].sqrt()[None, :]
    if not transform.shape[1]:
        return block, 0.0
    projected = values.mH @ block @ values
    reduced = transform.mH @ (0.5 * (projected + projected.mH)) @ transform
    return block, float(torch.linalg.eigvalsh(0.5 * (reduced + reduced.mH))[0].item())
