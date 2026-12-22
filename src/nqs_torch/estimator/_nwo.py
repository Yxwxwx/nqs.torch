"""Neural Wave Operator (NWO) spin-complete reference space, source tables, and physical readout."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import comb
from operator import index
from typing import Any, Sequence

import numpy as np
import torch
from scipy import stats as scipy_stats

from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.sampler import ExactSum, MeasureBatch, StratifiedMeasure

from ._cross_state import GeneralizedRitzResult, solve_generalized_ritz
from ._spin import SpinSquaredOperator

_CORE_OCC_ALLOWED = frozenset((0, 1, 2))


def _canonicalize_columns(mat: torch.Tensor) -> torch.Tensor:
    """Fix the sign/phase of each column so its largest-magnitude entry is positive real."""
    out = mat.clone()
    if out.numel() == 0:
        return out
    for col in range(out.shape[1]):
        vec = out[:, col]
        mag = vec.abs()
        idx = int(torch.argmax(mag).item())
        val = vec[idx]
        if float(val.abs().item()) == 0.0:
            continue
        if out.is_complex():
            phase = val / val.abs()
            out[:, col] = vec * phase.conj()
        elif float(val.item()) < 0.0:
            out[:, col] = -vec
    return out


def _tensor_digest(tensors: Sequence[torch.Tensor], extra: str = "") -> str:
    h = sha256()
    if extra:
        h.update(extra.encode("utf-8"))
    for t in tensors:
        arr = np.ascontiguousarray(t.detach().cpu().numpy())
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _hamiltonian_digest(H, probe_rows: torch.Tensor | None = None) -> str:
    parts = [
        type(H).__name__,
        str(getattr(H, "dtype", "")),
        str(tuple(int(d) for d in H.space.dims)),
        str(getattr(H.space, "fermion_layout", "")),
        str(int(H.space.index.dimension)),
    ]
    if probe_rows is not None and len(probe_rows) > 0:
        sample = probe_rows[: min(4, len(probe_rows))].detach().cpu()
        conn = H.connections(sample)
        for name, arr in (
            ("diag", conn.diagonal.detach().cpu().numpy()),
            ("offs", conn.row_offsets.detach().cpu().numpy()),
            ("vals", conn.values.detach().cpu().numpy()),
            ("dst", conn.states.detach().cpu().numpy()),
        ):
            parts.append(f"{name}:{sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()}")
    return sha256("|".join(parts).encode("utf-8")).hexdigest()


def _conservative_row_connections(space) -> int:
    """Conservative upper bound 1 + Ne*Nh + C(Ne,2)*C(Nh,2) on one-hop connections per row."""
    bits, ne, _ = space.fermion_layout
    n_sites = len(space.dims)
    if bits != 2 or ne is None:
        return max(1, n_sites * n_sites)
    nh = max(0, 2 * n_sites - ne)
    return 1 + ne * nh + comb(ne, 2) * comb(nh, 2)


def _lookup_sorted_keys(
    sorted_keys: torch.Tensor, query_keys: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary-search ``query_keys`` in ascending ``sorted_keys``. Returns ``(found_mask, pos)``."""
    n = int(sorted_keys.numel())
    if n == 0 or query_keys.numel() == 0:
        empty_mask = torch.zeros(query_keys.shape, dtype=torch.bool, device=query_keys.device)
        empty_pos = torch.zeros(query_keys.shape, dtype=torch.int64, device=query_keys.device)
        return empty_mask, empty_pos
    pos = torch.searchsorted(sorted_keys, query_keys)
    clamped = pos.clamp(max=n - 1)
    found = (pos < n) & (sorted_keys[clamped] == query_keys)
    return found, clamped


def _build_pattern_csf_block(
    space,
    pattern: tuple[int, ...],
    *,
    two_s: int,
    spin_op: SpinSquaredOperator,
    spin_tol: float,
    orth_tol: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct all spin-complete CSF columns for one spatial occupation pattern."""
    n_sites = len(space.dims)
    if len(pattern) != n_sites or any(v not in _CORE_OCC_ALLOWED for v in pattern):
        raise ValueError(f"invalid spatial occupation pattern {pattern} for {n_sites} sites")
    unpaired = [site for site, occ in enumerate(pattern) if occ == 1]
    n_unpaired = len(unpaired)
    if (n_unpaired + two_s) % 2 != 0:
        raise ValueError(f"pattern {pattern} cannot couple to two_s={two_s}")
    n_alpha = (n_unpaired + two_s) // 2
    if not (0 <= n_alpha <= n_unpaired):
        raise ValueError(f"pattern {pattern} has {n_unpaired} unpaired electrons < two_s={two_s}")

    base = [3 if occ == 2 else 0 for occ in pattern]
    det_rows = []
    for alpha_sites in combinations(unpaired, n_alpha):
        row = base.copy()
        alpha_set = set(alpha_sites)
        for site in unpaired:
            row[site] = 1 if site in alpha_set else 2
        det_rows.append(row)

    rows = torch.tensor(det_rows, dtype=torch.int64, device=device)
    keys = space.index.rank(rows)
    order = torch.argsort(keys)
    rows = rows[order]
    keys = keys[order]

    expected_rank = comb(n_unpaired, n_alpha) - comb(n_unpaired, n_alpha + 1)
    n_det = len(rows)
    if expected_rank == 0:
        return (
            rows,
            keys,
            torch.empty((n_det, 0), dtype=dtype, device=device),
        )

    # Exact S^2 matrix on this spatial occupation block (swaps preserve the spatial pattern).
    conn = spin_op.connections(rows)
    s2 = torch.diag(conn.diagonal.to(torch.float64))
    if len(conn.values) > 0:
        dst_keys = space.index.rank(conn.states)
        found, pos = _lookup_sorted_keys(keys, dst_keys)
        if not bool(found.all().item()):
            raise RuntimeError("S^2 connection escaped its spatial occupation pattern")
        bra = torch.arange(n_det, device=device, dtype=torch.int64).repeat_interleave(
            conn.row_offsets.diff(), output_size=len(conn.values)
        )
        s2.index_put_((bra, pos), conn.values.to(torch.float64), accumulate=True)

    if float((s2 - s2.T).abs().max().item()) > 1e-12:
        raise RuntimeError("S^2 block is not symmetric")
    s2 = 0.5 * (s2 + s2.T)

    target_s2 = 0.25 * float(two_s * (two_s + 2))
    eigvals, eigvecs = torch.linalg.eigh(s2)
    sel = (eigvals - target_s2).abs() < spin_tol
    n_found = int(sel.sum().item())
    if n_found != expected_rank:
        raise RuntimeError(
            f"spin-complete CSF rank mismatch for pattern {pattern}: "
            f"expected {expected_rank}, found {n_found}"
        )

    csf = _canonicalize_columns(eigvecs[:, sel].to(dtype))
    orth_err = float(
        (csf.mH @ csf - torch.eye(n_found, dtype=dtype, device=device)).abs().max().item()
    )
    if orth_err > orth_tol:
        raise RuntimeError(f"CSF block orthonormality failed: {orth_err:.3e}")
    spin_err = float(((s2.to(dtype) @ csf) - target_s2 * csf).abs().max().item())
    if spin_err > spin_tol:
        raise RuntimeError(f"CSF block spin eigenstate check failed: {spin_err:.3e}")
    return rows, keys, csf


def _evaluate_model_amplitudes(
    model,
    x: torch.Tensor,
    log_scales: torch.Tensor | float,
    *,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Evaluate scaled amplitudes [B, K] for StateCollection or single-state modules."""
    n_rows = len(x)
    n_states = int(getattr(model, "n_states", 1))
    scale_t = torch.as_tensor(log_scales, device=x.device, dtype=torch.float64)
    if scale_t.ndim == 0:
        scale_arg = scale_t if n_states == 1 else scale_t.expand(1, n_states)
    elif scale_t.ndim == 1:
        if len(scale_t) != n_states:
            raise ValueError(f"log_scales length {len(scale_t)} != model n_states {n_states}")
        scale_arg = scale_t[0] if n_states == 1 else scale_t.reshape(1, n_states)
    else:
        scale_arg = scale_t

    def _eval_batch(xb: torch.Tensor) -> torch.Tensor:
        amp_fn = getattr(model, "amplitude", None)
        if callable(amp_fn):
            out = amp_fn(xb, log_scale=scale_arg)
        else:
            log_psi = model(xb)
            out = (log_psi - scale_arg).exp()
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out

    if chunk_size is None or chunk_size <= 0 or n_rows <= chunk_size:
        return _eval_batch(x)
    chunks = [_eval_batch(x[s : s + chunk_size]) for s in range(0, n_rows, chunk_size)]
    return torch.cat(chunks, dim=0)


@dataclass(frozen=True)
class NWOReference:
    """Immutable spin-complete Löwdin reference space T and exact sparse tables HT and B = QHT."""

    space: Any
    two_s: int
    patterns: tuple[tuple[int, ...], ...]
    core_rows: torch.Tensor  # [Nc, L] int64, sorted by core_keys
    core_keys: torch.Tensor  # [Nc] int64, strictly ascending
    T_core: torch.Tensor  # [Nc, p] float64/complex128
    A: torch.Tensor  # [p, p] Hermitian
    ht_keys: torch.Tensor  # [Ns] int64, strictly ascending
    HT: torch.Tensor  # [Ns, p]
    B: torch.Tensor  # [Ns, p] = HT - T A
    hamiltonian_digest: str
    digest: str
    spin_complete: bool = True
    mask_exact: bool = True
    anti_hermitian_error: float = 0.0
    orthogonality_error: float = 0.0
    core_b_error: float = 0.0
    build_seconds: float = 0.0

    @property
    def p(self) -> int:
        return int(self.T_core.shape[1])

    @property
    def n_core_rows(self) -> int:
        return int(self.core_rows.shape[0])

    @property
    def n_support_rows(self) -> int:
        return int(self.ht_keys.shape[0])

    @property
    def support_fraction(self) -> float:
        return float(self.n_support_rows) / float(self.space.index.dimension)

    @property
    def dtype(self) -> torch.dtype:
        return self.T_core.dtype

    @property
    def device(self) -> torch.device:
        return self.T_core.device

    def to(self, device: str | torch.device) -> NWOReference:
        dev = torch.device(device)
        if dev == self.device:
            return self
        return NWOReference(
            space=self.space,
            two_s=self.two_s,
            patterns=self.patterns,
            core_rows=self.core_rows.to(dev),
            core_keys=self.core_keys.to(dev),
            T_core=self.T_core.to(dev),
            A=self.A.to(dev),
            ht_keys=self.ht_keys.to(dev),
            HT=self.HT.to(dev),
            B=self.B.to(dev),
            hamiltonian_digest=self.hamiltonian_digest,
            digest=self.digest,
            spin_complete=self.spin_complete,
            mask_exact=self.mask_exact,
            anti_hermitian_error=self.anti_hermitian_error,
            orthogonality_error=self.orthogonality_error,
            core_b_error=self.core_b_error,
            build_seconds=self.build_seconds,
        )

    def validate_hamiltonian(self, H) -> None:
        if _hamiltonian_digest(H, self.core_rows) != self.hamiltonian_digest:
            raise ValueError("NWOReference does not match the supplied Hamiltonian/sector")

    def is_core_mask(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.space.index.rank(x)
        found, _ = _lookup_sorted_keys(self.core_keys, keys)
        return found

    def lookup_T(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.core_keys, keys)
        out = torch.zeros((len(x), self.p), dtype=self.dtype, device=x.device)
        if bool(found.any().item()):
            out[found] = self.T_core[pos[found]]
        return out

    def lookup_HT(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.ht_keys, keys)
        out = torch.zeros((len(x), self.p), dtype=self.dtype, device=x.device)
        if bool(found.any().item()):
            out[found] = self.HT[pos[found]]
        return out

    def lookup_B(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.ht_keys, keys)
        out = torch.zeros((len(x), self.p), dtype=self.dtype, device=x.device)
        if bool(found.any().item()):
            out[found] = self.B[pos[found]]
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "two_s": int(self.two_s),
            "n_patterns": len(self.patterns),
            "patterns": [list(p) for p in self.patterns],
            "n_core_rows": self.n_core_rows,
            "p": self.p,
            "n_support_rows": self.n_support_rows,
            "space_dimension": int(self.space.index.dimension),
            "support_fraction": self.support_fraction,
            "dtype": str(self.dtype),
            "spin_complete": self.spin_complete,
            "mask_exact": self.mask_exact,
            "hamiltonian_digest": self.hamiltonian_digest,
            "digest": self.digest,
            "anti_hermitian_error": self.anti_hermitian_error,
            "orthogonality_error": self.orthogonality_error,
            "core_b_error": self.core_b_error,
            "build_seconds": self.build_seconds,
        }

    @classmethod
    def from_patterns(
        cls,
        H,
        patterns: Sequence[Sequence[int]],
        *,
        two_s: int,
        memory_budget_bytes: int | None = None,
        spin_tol: float = 1e-9,
        orth_tol: float = 1e-10,
        tile_size: int = 64,
        execution: str = "auto",
        device: str | torch.device | None = None,
    ) -> NWOReference:
        """Build a spin-complete NWOReference and sparse HT, B tables from spatial patterns."""
        from time import perf_counter

        t0 = perf_counter()
        space = H.space
        bits, ne, ms2 = space.fermion_layout
        if bits != 2 or ne is None or ms2 is None:
            raise ValueError("NWOReference requires a canonical spatial-orbital U1Fermi/U1 Space")
        two_s_i = index(two_s)
        if two_s_i < 0 or ms2 != two_s_i:
            raise ValueError(
                f"NWOReference requires highest-weight sector two_sz == two_s >= 0 "
                f"(got two_sz={ms2}, two_s={two_s_i})"
            )

        norm_patterns = tuple(sorted({tuple(int(v) for v in p) for p in patterns}))
        if not norm_patterns:
            raise ValueError("patterns must be nonempty")
        for pat in norm_patterns:
            if sum(pat) != ne:
                raise ValueError(f"pattern {pat} has {sum(pat)} electrons != sector ne={ne}")

        h_dtype = getattr(H, "dtype", torch.float64)
        dtype = torch.complex128 if getattr(h_dtype, "is_complex", False) else torch.float64
        dev = torch.device("cpu" if device is None else device)

        spin_op = SpinSquaredOperator(space)
        row_blocks: list[torch.Tensor] = []
        key_blocks: list[torch.Tensor] = []
        csf_blocks: list[torch.Tensor] = []
        total_p = 0
        for pat in norm_patterns:
            r_blk, k_blk, c_blk = _build_pattern_csf_block(
                space,
                pat,
                two_s=two_s_i,
                spin_op=spin_op,
                spin_tol=spin_tol,
                orth_tol=orth_tol,
                dtype=dtype,
                device=dev,
            )
            if c_blk.shape[1] == 0:
                continue
            row_blocks.append(r_blk)
            key_blocks.append(k_blk)
            csf_blocks.append(c_blk)
            total_p += int(c_blk.shape[1])

        if total_p == 0:
            raise ValueError("no valid spin-complete CSF columns produced from patterns")

        raw_rows = torch.cat(row_blocks, dim=0)
        raw_keys = torch.cat(key_blocks, dim=0)
        n_core = len(raw_rows)
        T_unsorted = torch.zeros((n_core, total_p), dtype=dtype, device=dev)
        r_off = 0
        c_off = 0
        for r_blk, c_blk in zip(row_blocks, csf_blocks, strict=True):
            nr, nc = c_blk.shape
            T_unsorted[r_off : r_off + nr, c_off : c_off + nc] = c_blk
            r_off += nr
            c_off += nc

        order = torch.argsort(raw_keys)
        core_keys = raw_keys[order]
        if n_core > 1 and bool((core_keys[1:] == core_keys[:-1]).any().item()):
            raise RuntimeError("duplicate determinant keys across patterns")
        core_rows = raw_rows[order]
        T_core = _canonicalize_columns(T_unsorted[order])

        orth_err = float(
            (T_core.mH @ T_core - torch.eye(total_p, dtype=dtype, device=dev)).abs().max().item()
        )
        if orth_err > orth_tol:
            raise RuntimeError(f"T_core is not orthonormal: {orth_err:.3e}")

        # Tile OneHop.build over core_rows using conservative connection bound to respect memory cap.
        n_sites = len(space.dims)
        row_conn_ub = _conservative_row_connections(space)
        bytes_per_center = max(1, row_conn_ub) * (32 * n_sites + 256 + 16 * total_p)
        eff_tile = max(1, int(tile_size))
        tile_workspace = None
        if memory_budget_bytes is not None:
            budget = index(memory_budget_bytes)
            if budget <= 0:
                raise MemoryError("memory_budget_bytes must be positive")
            max_centers = max(1, budget // (2 * bytes_per_center))
            eff_tile = min(eff_tile, max_centers)
            tile_workspace = budget

        # Stream-merge tiles incrementally so peak memory stays bounded even on large cores (e.g. Fe2S2).
        acc_keys: torch.Tensor | None = None
        acc_ht: torch.Tensor | None = None
        pending_keys: list[torch.Tensor] = []
        pending_ht: list[torch.Tensor] = []
        pending_rows = 0
        merge_threshold = 250_000

        def _flush_pending() -> None:
            nonlocal acc_keys, acc_ht, pending_rows
            if not pending_keys:
                return
            k_cat = (
                torch.cat(pending_keys, dim=0)
                if acc_keys is None
                else torch.cat([acc_keys, *pending_keys], dim=0)
            )
            h_cat = (
                torch.cat(pending_ht, dim=0)
                if acc_ht is None
                else torch.cat([acc_ht, *pending_ht], dim=0)
            )
            pending_keys.clear()
            pending_ht.clear()
            pending_rows = 0
            u_keys, inv_idx = torch.unique(k_cat, sorted=True, return_inverse=True)
            u_ht = torch.zeros((len(u_keys), total_p), dtype=dtype, device=dev)
            u_ht.index_add_(0, inv_idx, h_cat)
            acc_keys = u_keys
            acc_ht = u_ht

        for start in range(0, n_core, eff_tile):
            end = min(n_core, start + eff_tile)
            tile_x = core_rows[start:end]
            tile_T = T_core[start:end]
            ones = torch.ones(len(tile_x), dtype=torch.float64, device=dev)
            op = OneHop.build(H, tile_x, ones, execution=execution, workspace=tile_workspace)
            ht_part = -op.pull(torch.stack((torch.zeros_like(tile_T), tile_T)), 0.0)
            k_part = space.index.rank(op.states)
            pending_keys.append(k_part)
            pending_ht.append(ht_part.to(dtype))
            pending_rows += int(len(k_part))
            del op
            if pending_rows >= merge_threshold:
                _flush_pending()

        _flush_pending()
        assert acc_keys is not None and acc_ht is not None
        ht_keys = acc_keys
        HT = acc_ht

        # Extract HT on core rows, build A = T^H H T, and B = HT - T A.
        found_core, core_pos = _lookup_sorted_keys(ht_keys, core_keys)
        HT_core = torch.zeros((n_core, total_p), dtype=dtype, device=dev)
        if bool(found_core.any().item()):
            HT_core[found_core] = HT[core_pos[found_core]]

        A_raw = T_core.mH @ HT_core
        anti_herm = float((A_raw - A_raw.mH).abs().max().item())
        if anti_herm > 1e-9:
            raise RuntimeError(f"reference Hamiltonian block A is non-Hermitian: {anti_herm:.3e}")
        A = 0.5 * (A_raw + A_raw.mH)

        # Ensure all core keys exist in ht_keys when subtracting T A.
        B = HT.clone()
        TA = T_core @ A
        if bool(found_core.all().item()):
            B[core_pos] = B[core_pos] - TA
            B_core = B[core_pos]
        else:
            merged_keys = torch.unique(torch.cat((ht_keys, core_keys)), sorted=True)
            HT_full = torch.zeros((len(merged_keys), total_p), dtype=dtype, device=dev)
            _, pos_ht = _lookup_sorted_keys(merged_keys, ht_keys)
            HT_full[pos_ht] = HT
            _, pos_c = _lookup_sorted_keys(merged_keys, core_keys)
            B = HT_full.clone()
            B[pos_c] = B[pos_c] - TA
            ht_keys = merged_keys
            HT = HT_full
            B_core = B[pos_c]

        tb_err = float((T_core.mH @ B_core).abs().max().item())
        core_b_err = float(B_core.abs().max().item())
        if tb_err > orth_tol:
            raise RuntimeError(f"T^H B != 0: max abs {tb_err:.3e}")
        if core_b_err > orth_tol:
            raise RuntimeError(
                f"spin-complete core rows must have B_core == 0 (max abs {core_b_err:.3e})"
            )

        h_digest = _hamiltonian_digest(H, core_rows)
        digest = _tensor_digest(
            (core_keys, T_core, A, ht_keys, B),
            extra=f"nwo-ref-v1|{two_s_i}|{h_digest}|{norm_patterns}",
        )
        return cls(
            space=space,
            two_s=two_s_i,
            patterns=norm_patterns,
            core_rows=core_rows,
            core_keys=core_keys,
            T_core=T_core,
            A=A,
            ht_keys=ht_keys,
            HT=HT,
            B=B,
            hamiltonian_digest=h_digest,
            digest=digest,
            spin_complete=True,
            mask_exact=True,
            anti_hermitian_error=anti_herm,
            orthogonality_error=max(orth_err, tb_err),
            core_b_error=core_b_err,
            build_seconds=perf_counter() - t0,
        )

    def initial(self, n_roots: int, *, downshift: float = 0.0, version: int = 0) -> NWOBlock:
        """Build the initial frozen NWOBlock from the lowest ``n_roots`` eigenstates of A."""
        m = index(n_roots)
        if not (0 < m <= self.p):
            raise ValueError(f"n_roots={m} must satisfy 1 <= n_roots <= p={self.p}")
        s = float(downshift)
        if not np.isfinite(s) or s < 0.0:
            raise ValueError("downshift must be finite and nonnegative")
        evals, evecs = torch.linalg.eigh(self.A)
        theta = evals[:m].to(torch.float64)
        U = _canonicalize_columns(evecs[:, :m].to(self.dtype))
        return self._make_block(U=U, energies=theta, downshift=s, version=version)

    def from_ritz_update(
        self,
        U: torch.Tensor,
        energies: torch.Tensor,
        *,
        V: torch.Tensor | None = None,
        downshift: float = 0.0,
        version: int = 1,
    ) -> NWOBlock:
        """Build a refreshed NWOBlock with R' = B @ U and optional exterior mixing V."""
        U_t = U.to(device=self.device, dtype=self.dtype)
        E_t = energies.to(device=self.device, dtype=torch.float64)
        if U_t.ndim != 2 or U_t.shape[0] != self.p:
            raise ValueError(f"U must have shape ({self.p}, m), got {tuple(U_t.shape)}")
        m = U_t.shape[1]
        if E_t.ndim != 1 or E_t.shape[0] != m:
            raise ValueError("energies length must match columns of U")
        V_t = None
        if V is not None:
            V_t = V.to(device=self.device, dtype=self.dtype)
            if V_t.shape != (m, m):
                raise ValueError(f"V must have shape ({m}, {m}), got {tuple(V_t.shape)}")
        s = float(downshift)
        if not np.isfinite(s) or s < 0.0:
            raise ValueError("downshift must be finite and nonnegative")
        return self._make_block(U=U_t, energies=E_t, V=V_t, downshift=s, version=version)

    def _make_block(
        self,
        *,
        U: torch.Tensor,
        energies: torch.Tensor,
        downshift: float,
        version: int,
        V: torch.Tensor | None = None,
    ) -> NWOBlock:
        sigma = energies - float(downshift)
        R = self.B @ U
        norms = torch.linalg.vector_norm(R, dim=0).to(torch.float64)
        zero_cols = tuple(int(i) for i in range(R.shape[1]) if float(norms[i].item()) <= 1e-14)
        digest_tensors = (U, energies, sigma, R) if V is None else (U, energies, sigma, R, V)
        digest = _tensor_digest(
            digest_tensors,
            extra=f"nwo-block-v1|{self.digest}|v={version}|s={downshift:.16g}",
        )
        return NWOBlock(
            reference=self,
            U=U,
            energies=energies,
            sigma=sigma,
            downshift=float(downshift),
            R=R,
            source_norms=norms,
            zero_source_columns=zero_cols,
            version=int(version),
            digest=digest,
            V=V,
        )

    def check_negative_curvature_probe(
        self,
        H,
        block: NWOBlock,
        *,
        n_probe_patterns: int = 4,
        negative_tol: float = 1e-9,
        execution: str = "auto",
    ) -> dict[str, Any]:
        """Deterministic negative-curvature probe on top external spin-complete patterns."""
        from time import perf_counter

        t0 = perf_counter()
        self.validate_hamiltonian(H)
        dev = self.device
        # Score external support rows by sum_i |R_i(x)|^2 and group by spatial pattern.
        ext_mask = ~_lookup_sorted_keys(self.core_keys, self.ht_keys)[0]
        ext_keys = self.ht_keys[ext_mask]
        ext_r2 = (block.R[ext_mask].abs() ** 2).sum(dim=1).to(torch.float64)
        if len(ext_keys) == 0:
            return {
                "negative_curvature": False,
                "probe_min_eig_Eh": None,
                "max_sigma_Eh": float(block.sigma.max().item()),
                "margin_Eh": None,
                "n_probe_patterns": 0,
                "n_probe_csf": 0,
                "seconds": perf_counter() - t0,
            }

        ext_rows = self.space.index.unrank(ext_keys)
        occ = ((ext_rows & 1) + (ext_rows >> 1)).cpu().numpy()
        r2_np = ext_r2.cpu().numpy()
        pat_scores: dict[tuple[int, ...], float] = {}
        for row_occ, score in zip(occ, r2_np, strict=True):
            if score <= 0.0:
                continue
            pat = tuple(int(v) for v in row_occ)
            pat_scores[pat] = pat_scores.get(pat, 0.0) + float(score)

        ranked_pats = sorted(pat_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:n_probe_patterns]
        if not ranked_pats:
            return {
                "negative_curvature": False,
                "probe_min_eig_Eh": None,
                "max_sigma_Eh": float(block.sigma.max().item()),
                "margin_Eh": None,
                "n_probe_patterns": 0,
                "n_probe_csf": 0,
                "seconds": perf_counter() - t0,
            }

        spin_op = SpinSquaredOperator(self.space)
        row_blocks, key_blocks, csf_blocks = [], [], []
        total_w = 0
        for pat, _ in ranked_pats:
            r_blk, k_blk, c_blk = _build_pattern_csf_block(
                self.space,
                pat,
                two_s=self.two_s,
                spin_op=spin_op,
                spin_tol=1e-9,
                orth_tol=1e-10,
                dtype=self.dtype,
                device=dev,
            )
            if c_blk.shape[1] > 0:
                row_blocks.append(r_blk)
                key_blocks.append(k_blk)
                csf_blocks.append(c_blk)
                total_w += int(c_blk.shape[1])

        if total_w == 0:
            return {
                "negative_curvature": False,
                "probe_min_eig_Eh": None,
                "max_sigma_Eh": float(block.sigma.max().item()),
                "margin_Eh": None,
                "n_probe_patterns": 0,
                "n_probe_csf": 0,
                "seconds": perf_counter() - t0,
            }

        w_rows = torch.cat(row_blocks, dim=0)
        w_keys = torch.cat(key_blocks, dim=0)
        W = torch.zeros((len(w_rows), total_w), dtype=self.dtype, device=dev)
        r_off = c_off = 0
        for c_blk in csf_blocks:
            nr, nc = c_blk.shape
            W[r_off : r_off + nr, c_off : c_off + nc] = c_blk
            r_off += nr
            c_off += nc

        ones = torch.ones(len(w_rows), dtype=torch.float64, device=dev)
        op = OneHop.build(H, w_rows, ones, execution=execution)
        hw_part = -op.pull(torch.stack((torch.zeros_like(W), W)), 0.0)
        hw_keys = self.space.index.rank(op.states)
        hw_order = torch.argsort(hw_keys)
        hw_keys_s = hw_keys[hw_order]
        hw_vals_s = hw_part[hw_order].to(self.dtype)
        found, pos = _lookup_sorted_keys(hw_keys_s, w_keys)
        HW_on_w = torch.zeros_like(W)
        if bool(found.any().item()):
            HW_on_w[found] = hw_vals_s[pos[found]]
        H_probe_raw = W.mH @ HW_on_w
        anti_h = float((H_probe_raw - H_probe_raw.mH).abs().max().item())
        if anti_h > 1e-9:
            raise RuntimeError(f"probe block W^H H W is non-Hermitian: {anti_h:.3e}")
        H_probe = 0.5 * (H_probe_raw + H_probe_raw.mH)
        min_eig = float(torch.linalg.eigvalsh(H_probe)[0].item())
        max_sig = float(block.sigma.max().item())
        margin = min_eig - max_sig
        return {
            "negative_curvature": bool(margin < -float(negative_tol)),
            "probe_min_eig_Eh": min_eig,
            "max_sigma_Eh": max_sig,
            "margin_Eh": margin,
            "anti_hermitian_error": anti_h,
            "n_probe_patterns": len(ranked_pats),
            "n_probe_csf": total_w,
            "seconds": perf_counter() - t0,
        }


@dataclass(frozen=True)
class NWOBlock:
    """Frozen source block (U, energies, sigma, R = B U) attached to an NWOReference."""

    reference: NWOReference
    U: torch.Tensor  # [p, m]
    energies: torch.Tensor  # [m] float64
    sigma: torch.Tensor  # [m] float64
    downshift: float
    R: torch.Tensor  # [Ns, m] aligned with reference.ht_keys
    source_norms: torch.Tensor  # [m] float64
    zero_source_columns: tuple[int, ...]
    version: int
    digest: str
    V: torch.Tensor | None = None  # optional [m, m] exterior mixing matrix (None => I_m)

    @property
    def n_roots(self) -> int:
        return int(self.U.shape[1])

    def effective_V(self) -> torch.Tensor:
        if self.V is not None:
            return self.V
        return torch.eye(self.n_roots, dtype=self.dtype, device=self.device)

    @property
    def device(self) -> torch.device:
        return self.U.device

    @property
    def dtype(self) -> torch.dtype:
        return self.U.dtype

    def to(self, device: str | torch.device) -> NWOBlock:
        dev = torch.device(device)
        if dev == self.device:
            return self
        return NWOBlock(
            reference=self.reference.to(dev),
            U=self.U.to(dev),
            energies=self.energies.to(dev),
            sigma=self.sigma.to(dev),
            downshift=self.downshift,
            R=self.R.to(dev),
            source_norms=self.source_norms.to(dev),
            zero_source_columns=self.zero_source_columns,
            version=self.version,
            digest=self.digest,
            V=None if self.V is None else self.V.to(dev),
        )

    def build_rank_source_tables(
        self, rhf_row: Sequence[int], *, ranks: Sequence[int] = (2, 3)
    ) -> tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        """Build per-excitation-rank mixture tables from current source s(x) = sum_i |R_i(x)|^2."""
        ref = self.reference
        if ref.n_support_rows == 0:
            return ()
        is_core, _ = _lookup_sorted_keys(ref.core_keys, ref.ht_keys)
        ext = ~is_core
        if not bool(ext.any().item()):
            return ()
        ext_keys = ref.ht_keys[ext]
        scores = (self.R[ext].conj() * self.R[ext]).real.sum(dim=1).to(torch.float64)
        nz = scores > 0.0
        if not bool(nz.any().item()):
            return ()
        ext_keys = ext_keys[nz]
        scores = scores[nz]
        rows = ref.space.index.unrank(ext_keys)
        rhf_t = torch.tensor(list(rhf_row), dtype=torch.int64, device=rows.device)
        da = ((rows & 1) != (rhf_t[None, :] & 1)).sum(dim=1) // 2
        db = (((rows >> 1) & 1) != ((rhf_t[None, :] >> 1) & 1)).sum(dim=1) // 2
        exc_rank = da + db
        tables = []
        for d in ranks:
            d_i = index(d)
            mask = exc_rank == d_i
            if not bool(mask.any().item()):
                continue
            sc = scores[mask]
            probs = sc / sc.sum()
            tables.append(
                (
                    d_i,
                    ext_keys[mask].detach().cpu(),
                    rows[mask].detach().cpu(),
                    probs.detach().cpu(),
                )
            )
        return tuple(tables)

    def source(self, x: torch.Tensor, columns: Sequence[int] | None = None) -> torch.Tensor:
        """Look up R(x, columns) on arbitrary int64[B, L] rows; returns 0 outside support."""
        cols = tuple(range(self.n_roots)) if columns is None else tuple(index(c) for c in columns)
        keys = self.reference.space.index.rank(x)
        found, pos = _lookup_sorted_keys(self.reference.ht_keys, keys)
        out = torch.zeros((len(x), len(cols)), dtype=self.dtype, device=x.device)
        if bool(found.any().item()):
            col_idx = torch.tensor(cols, dtype=torch.int64, device=self.device)
            out[found] = self.R[pos[found]][:, col_idx]
        return out

    def scored_external_indices(
        self,
        column: int | None = None,
        *,
        atol: float = 0.0,
    ) -> tuple[int, ...]:
        """Return deduplicated external nonzero source row keys sorted by (-|r|^2, key)."""
        ref = self.reference
        core_hit, _ = _lookup_sorted_keys(ref.core_keys, ref.ht_keys)
        ext_mask = ~core_hit
        if column is None:
            scores = (self.R.abs() ** 2).sum(dim=1)
        else:
            scores = self.R[:, index(column)].abs() ** 2
        keep = ext_mask & (scores > float(atol))
        keys_np = ref.ht_keys[keep].detach().cpu().numpy()
        scores_np = scores[keep].detach().cpu().numpy()
        if len(keys_np) == 0:
            return ()
        order = np.lexsort((keys_np, -scores_np))
        return tuple(int(keys_np[i]) for i in order)

    def build_stratified_policy(
        self,
        n_samples: int,
        *,
        column: int | None = None,
        core_divisor: int = 8,
    ) -> StratifiedMeasure:
        """Build the Section 03-2 StratifiedMeasure for a single head or joint panel."""
        b = index(n_samples)
        dim = int(self.reference.space.index.dimension)
        scored_ids = self.scored_external_indices(column=column)
        if not (4 <= b < dim) or not scored_ids:
            raise ValueError(
                f"ineligible stratified panel (b={b}, D={dim}, nonzero_sources={len(scored_ids)})"
            )
        k = min(max(1, b // index(core_divisor)), len(scored_ids))
        core = tuple(scored_ids[:k])
        pool = tuple(scored_ids[k : k + min(2 * b, dim - b)])
        quota = min((b - k) // 2, 2 * len(pool) // 3)
        layers = ((pool, quota),) if len(pool) >= 2 and quota else ()
        panel = StratifiedMeasure(dim, core=core, layers=layers, n_samples=b)
        if not all(0 < n <= size for size, n in panel.allocation if size):
            raise RuntimeError("invalid StratifiedMeasure allocation")
        if sum(n for _, n in panel.allocation) != b:
            raise RuntimeError("StratifiedMeasure allocation does not sum to b")
        return panel

    def metadata(self) -> dict[str, Any]:
        return {
            "reference_digest": self.reference.digest,
            "version": self.version,
            "n_roots": self.n_roots,
            "downshift_Eh": self.downshift,
            "energies_Eh": [float(v) for v in self.energies.detach().cpu().tolist()],
            "sigma_Eh": [float(v) for v in self.sigma.detach().cpu().tolist()],
            "source_norms": [float(v) for v in self.source_norms.detach().cpu().tolist()],
            "zero_source_columns": list(self.zero_source_columns),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class NWOPanelMoments:
    """Sufficient statistics S, K, L on one physical panel for V = [T, Z]."""

    S: torch.Tensor  # [p+k, p+k]
    K: torch.Tensor  # [p+k, p+k]
    L: torch.Tensor  # [p+k, p+k]
    n_rows: int
    n_unique_kets: int
    anti_hermitian_error: float


@dataclass(frozen=True)
class NWOReadoutResult:
    """Physical Rayleigh-Ritz readout in V = [T, Z] with residuals and raw-K diagnostics."""

    energies: torch.Tensor  # [m] float64
    coefficients: torch.Tensor  # [p+k, m]
    D_P: torch.Tensor  # [p, m]
    D_Z: torch.Tensor  # [k, m]
    residuals: torch.Tensor  # [m] float64 normalized ||(H - E_i) X_i|| / ||X_i||
    effective_rank: int
    retained_columns: tuple[int, ...]
    anti_hermitian_error: float
    orthogonality_drift: float
    ritz: GeneralizedRitzResult
    raw_diagnostic: dict[str, Any]
    diagnostics: dict[str, Any]


def _panel_moments_for_batch(
    H,
    reference: NWOReference,
    states,
    log_scales: torch.Tensor | float,
    batch: MeasureBatch,
    *,
    exact: bool,
    execution: str = "auto",
    chunk_size: int = 256,
    workspace: int | None = None,
) -> NWOPanelMoments:
    """Compute S = V^H W V, K = V^H W (HV), L = (HV)^H W (HV) for V = [T, QF] on one panel."""
    x = batch.configurations
    w = (
        torch.ones(len(x), dtype=torch.float64, device=x.device)
        if exact
        else (-batch.log_measure).exp()
    )
    sqrt_w = w.sqrt()

    with torch.no_grad():
        op = OneHop.build(H, x, w, execution=execution, workspace=workspace)
        raw_ket = _evaluate_model_amplitudes(states, op.states, log_scales, chunk_size=chunk_size)
        if not reference.mask_exact:
            raise ValueError("panel readout requires a spin-complete pattern NWOReference")
        ket_core = reference.is_core_mask(op.states)
        z_ket = raw_ket.masked_fill(ket_core[:, None], 0.0)
        zw, minus_hzw = op.apply(z_ket, 0.0)
        hzw = -minus_hzw

        tw = reference.lookup_T(x) * sqrt_w[:, None]
        htw = reference.lookup_HT(x) * sqrt_w[:, None]

        dtype = torch.promote_types(tw.dtype, zw.dtype)
        dtype = torch.promote_types(dtype, hzw.dtype)
        V = torch.cat((tw.to(dtype), zw.to(dtype)), dim=1)
        HV = torch.cat((htw.to(dtype), hzw.to(dtype)), dim=1)

        S = V.mH @ V
        K = V.mH @ HV
        L = HV.mH @ HV
        anti_h = float((K - K.mH).abs().max().item())

    return NWOPanelMoments(
        S=S,
        K=K,
        L=L,
        n_rows=int(len(x)),
        n_unique_kets=int(len(op.states)),
        anti_hermitian_error=anti_h,
    )


def solve_raw_nonhermitian_diagnostic(
    S: torch.Tensor,
    K: torch.Tensor,
    *,
    n_roots: int,
    rank_tol: float = 1e-10,
    eval_moments: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Diagnostic non-Hermitian eigensolve on the same balanced, rank-truncated whitened space."""
    m = index(n_roots)
    S_h = 0.5 * (S + S.mH)
    diag = S_h.diagonal().real.clamp(min=0.0)
    col_norms = diag.sqrt()
    active = col_norms > 1e-13
    if int(active.sum().item()) < m:
        return {"valid": False, "reason": "insufficient_nonzero_columns"}
    act_idx = active.nonzero(as_tuple=False).reshape(-1)
    inv_scale = 1.0 / col_norms[act_idx]
    S_bal = (inv_scale[:, None] * S_h[act_idx][:, act_idx]) * inv_scale[None, :]
    K_bal = (inv_scale[:, None] * K[act_idx][:, act_idx]) * inv_scale[None, :]

    s_vals, s_vecs = torch.linalg.eigh(S_bal)
    s_max = float(s_vals[-1].item())
    if not np.isfinite(s_max) or s_max <= 0.0:
        return {"valid": False, "reason": "nonpositive_gram"}
    keep = s_vals > float(rank_tol) * s_max
    eff_rank = int(keep.sum().item())
    if eff_rank < m:
        return {"valid": False, "reason": "rank_deficient", "effective_rank": eff_rank}

    U_s = s_vecs[:, keep]
    inv_sqrt = s_vals[keep].rsqrt()
    W_white = U_s * inv_sqrt[None, :]  # whitens S_bal: W_white^H S_bal W_white = I
    K_white = W_white.mH @ K_bal @ W_white

    eigvals, eigvecs = torch.linalg.eig(K_white)
    if not (torch.isfinite(eigvals.real).all() and torch.isfinite(eigvals.imag).all()):
        return {"valid": False, "reason": "nonfinite_eig"}

    order = torch.argsort(eigvals.real)
    sel = order[:m]
    roots_c = eigvals[sel]
    vecs_c = eigvecs[:, sel]

    cond_white = float(torch.linalg.cond(eigvecs).item())
    max_eig_imag = float(roots_c.imag.abs().max().item())

    is_real_problem = not (S.is_complex() or K.is_complex())
    # Align phase of each column so largest entry is positive real before checking imag norm.
    vecs_phased = _canonicalize_columns(vecs_c)
    vecs_normed = vecs_phased / torch.linalg.vector_norm(vecs_phased, dim=0, keepdim=True).clamp(
        min=1e-30
    )
    max_vec_imag = float(vecs_normed.imag.abs().max().item())

    if is_real_problem and (
        max_eig_imag > 1e-10
        or max_vec_imag > 1e-9
        or not np.isfinite(cond_white)
        or cond_white > 1e8
    ):
        return {
            "valid": False,
            "reason": "raw_nonhermitian_unstable",
            "max_eig_imag_Eh": max_eig_imag,
            "max_vec_imag": max_vec_imag,
            "cond_white": cond_white,
            "effective_rank": eff_rank,
        }

    # Map right eigenvectors back to original coordinates: d_act = diag(inv_scale) @ W_white @ vecs
    d_act = inv_scale[:, None].to(vecs_phased.dtype) * (W_white.to(vecs_phased.dtype) @ vecs_phased)
    coeff = torch.zeros((S.shape[0], m), dtype=S.dtype, device=S.device)
    coeff[act_idx] = d_act.real.to(S.dtype) if is_real_problem else d_act.to(S.dtype)

    out: dict[str, Any] = {
        "valid": True,
        "effective_rank": eff_rank,
        "max_eig_imag_Eh": max_eig_imag,
        "max_vec_imag": max_vec_imag,
        "cond_white": cond_white,
        "a_energies_Eh": roots_c.real.to(torch.float64).detach().cpu().tolist(),
        "coefficients": coeff,
    }
    if eval_moments is not None:
        S_b, K_b, L_b = eval_moments
        energies_b, res_b, drift_b, ok_b = _evaluate_fixed_coefficients(S_b, K_b, L_b, coeff)
        if not ok_b:
            out["valid"] = False
            out["reason"] = "b_rank_loss"
        else:
            out["b_energies_Eh"] = energies_b.detach().cpu().tolist()
            out["b_residuals_Eh"] = res_b.detach().cpu().tolist()
            out["b_orthogonality_drift"] = drift_b
    return out


def _evaluate_fixed_coefficients(
    S: torch.Tensor,
    K: torch.Tensor,
    L: torch.Tensor,
    coeff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    """Evaluate Rayleigh quotients, normalized residuals, and X^H X drift for fixed coeff."""
    m = coeff.shape[1]
    X_S = coeff.mH @ S @ coeff
    X_K = coeff.mH @ K @ coeff
    X_L = coeff.mH @ L @ coeff
    norms_sq = X_S.diagonal().real
    if not bool((torch.isfinite(norms_sq) & (norms_sq > 1e-14)).all().item()):
        nan_v = torch.full((m,), float("nan"), dtype=torch.float64, device=S.device)
        return nan_v, nan_v, float("nan"), False
    energies = (X_K.diagonal().real / norms_sq).to(torch.float64)
    # ||(H - E) X||^2 = L_ii - 2 E Re(K_ii) + E^2 S_ii (clamped at 0 for roundoff only).
    res_sq = X_L.diagonal().real - 2.0 * energies * X_K.diagonal().real + (energies**2) * norms_sq
    res = (res_sq.clamp(min=0.0) / norms_sq).sqrt().to(torch.float64)
    # Normalized Gram matrix of X = V coeff for orthogonality drift.
    inv_n = norms_sq.rsqrt()
    G_norm = (inv_n[:, None] * X_S) * inv_n[None, :]
    drift = float(
        (G_norm - torch.eye(m, dtype=G_norm.dtype, device=G_norm.device)).abs().max().item()
    )
    return energies, res, drift, True


def solve_nwo_ritz_from_moments(
    S: torch.Tensor,
    K: torch.Tensor,
    L: torch.Tensor,
    *,
    p: int,
    n_roots: int,
    rank_tol: float = 1e-10,
    eval_moments: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> NWOReadoutResult:
    """Solve Hermitian generalized Ritz on A moments and evaluate physical quantities on B (or A)."""
    m = index(n_roots)
    n_tot = int(S.shape[0])
    S_h = 0.5 * (S + S.mH)
    anti_h = float((K - K.mH).abs().max().item())
    col_norms = S_h.diagonal().real.clamp(min=0.0).sqrt()
    active_mask = col_norms > 1e-13
    retained = tuple(int(i) for i in range(n_tot) if bool(active_mask[i].item()))
    dropped = tuple(int(i) for i in range(n_tot) if not bool(active_mask[i].item()))
    if len(retained) < m:
        raise ValueError(f"only {len(retained)} nonzero columns available for n_roots={m}")

    act_idx = torch.tensor(retained, dtype=torch.int64, device=S.device)
    S_sub = S[act_idx][:, act_idx]
    K_sub = K[act_idx][:, act_idx]
    ritz = solve_generalized_ritz(
        S_sub,
        K_sub,
        rank_tol=rank_tol,
        require_full_rank=False,
        compute_nes_direct=False,
    )
    if ritz.effective_rank < m or len(ritz.energies) < m:
        raise ValueError(
            f"rank-deficient NWO readout: effective_rank={ritz.effective_rank} < n_roots={m}"
        )

    coeff = torch.zeros((n_tot, m), dtype=ritz.eigenvectors.dtype, device=S.device)
    coeff[act_idx] = _canonicalize_columns(ritz.eigenvectors[:, :m])

    S_ev, K_ev, L_ev = (S, K, L) if eval_moments is None else eval_moments
    energies, residuals, drift, ok = _evaluate_fixed_coefficients(S_ev, K_ev, L_ev, coeff)
    if not ok:
        raise ValueError("evaluation panel produced nonpositive or nonfinite state norm")

    raw_diag = solve_raw_nonhermitian_diagnostic(
        S, K, n_roots=m, rank_tol=rank_tol, eval_moments=(S_ev, K_ev, L_ev)
    )
    return NWOReadoutResult(
        energies=energies,
        coefficients=coeff,
        D_P=coeff[:p, :],
        D_Z=coeff[p:, :],
        residuals=residuals,
        effective_rank=int(ritz.effective_rank),
        retained_columns=retained,
        anti_hermitian_error=anti_h,
        orthogonality_drift=drift,
        ritz=ritz,
        raw_diagnostic=raw_diag,
        diagnostics={
            "dropped_zero_columns": dropped,
            "a_energies_Eh": ritz.energies[:m].to(torch.float64).detach().cpu().tolist(),
            "condition_number": float(getattr(ritz, "overlap_condition_number", float("nan"))),
            "min_singular_value_DP": float(torch.linalg.svdvals(coeff[:p, :])[-1].item())
            if p >= m
            else 0.0,
        },
    )


def estimate_nwo(
    H,
    *,
    reference: NWOReference,
    states,
    log_scales: torch.Tensor | float = 0.0,
    n_roots: int,
    sampling=ExactSum(),
    rank_tol: float = 1e-10,
    execution: str = "auto",
    chunk_size: int = 256,
    seed: int = 0,
) -> NWOReadoutResult:
    """Evaluate physical Ritz roots and normalized eigen-residuals in V = [T, QF]."""
    reference.validate_hamiltonian(H)
    dev = reference.device
    if getattr(sampling, "is_exact_sum", False):
        dim = int(H.space.index.dimension)
        ranks = torch.arange(dim, dtype=torch.int64, device=dev)
        x = H.space.index.unrank(ranks)
        batch = MeasureBatch(
            x,
            torch.zeros(dim, dtype=torch.float64, device=dev),
            guide_identity="exact_sum",
            n_draws_local=dim,
            n_draws_global=dim,
        )
        mom = _panel_moments_for_batch(
            H,
            reference,
            states,
            log_scales,
            batch,
            exact=True,
            execution=execution,
            chunk_size=chunk_size,
        )
    elif isinstance(sampling, StratifiedMeasure):
        batch = sampling.draw(H.space, seed, device=dev)
        mom = _panel_moments_for_batch(
            H,
            reference,
            states,
            log_scales,
            batch,
            exact=False,
            execution=execution,
            chunk_size=chunk_size,
        )
    elif isinstance(sampling, MeasureBatch):
        mom = _panel_moments_for_batch(
            H,
            reference,
            states,
            log_scales,
            sampling,
            exact=False,
            execution=execution,
            chunk_size=chunk_size,
        )
    else:
        raise TypeError(f"unsupported sampling source for estimate_nwo: {type(sampling).__name__}")

    return solve_nwo_ritz_from_moments(
        mom.S,
        mom.K,
        mom.L,
        p=reference.p,
        n_roots=n_roots,
        rank_tol=rank_tol,
    )


def readout_nwo_ab_panels(
    H,
    *,
    reference: NWOReference,
    states,
    log_scales: torch.Tensor | float,
    n_roots: int,
    panels_a: Sequence[MeasureBatch],
    panels_b: Sequence[MeasureBatch],
    rank_tol: float = 1e-10,
    confidence: float = 0.95,
    execution: str = "auto",
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Independent A/B multi-panel readout with separate A and B leave-one-out jackknife CIs."""
    reference.validate_hamiltonian(H)
    na, nb = len(panels_a), len(panels_b)
    if na < 2 or nb < 2:
        raise ValueError("separate A/B jackknife requires at least 2 panels in both A and B")

    moms_a = [
        _panel_moments_for_batch(
            H,
            reference,
            states,
            log_scales,
            b,
            exact=False,
            execution=execution,
            chunk_size=chunk_size,
        )
        for b in panels_a
    ]
    moms_b = [
        _panel_moments_for_batch(
            H,
            reference,
            states,
            log_scales,
            b,
            exact=False,
            execution=execution,
            chunk_size=chunk_size,
        )
        for b in panels_b
    ]

    Sa = sum(m.S for m in moms_a) / na
    Ka = sum(m.K for m in moms_a) / na
    La = sum(m.L for m in moms_a) / na
    Sb = sum(m.S for m in moms_b) / nb
    Kb = sum(m.K for m in moms_b) / nb
    Lb = sum(m.L for m in moms_b) / nb

    main = solve_nwo_ritz_from_moments(
        Sa,
        Ka,
        La,
        p=reference.p,
        n_roots=n_roots,
        rank_tol=rank_tol,
        eval_moments=(Sb, Kb, Lb),
    )

    # Separate leave-one-panel-out jackknife on A (holding B fixed) and on B (holding A fixed).
    m = index(n_roots)
    ci_valid = True
    ci_reasons: list[str] = []

    def _loo_stats(
        samples_e: list[np.ndarray], samples_g: list[np.ndarray], samples_r: list[np.ndarray]
    ):
        n = len(samples_e)
        ae = np.stack(samples_e, axis=0)
        ag = np.stack(samples_g, axis=0)
        ar = np.stack(samples_r, axis=0)
        ve = ((n - 1) / n) * np.sum((ae - ae.mean(axis=0)) ** 2, axis=0)
        vg = ((n - 1) / n) * np.sum((ag - ag.mean(axis=0)) ** 2, axis=0)
        vr = ((n - 1) / n) * np.sum((ar - ar.mean(axis=0)) ** 2, axis=0)
        return ve, vg, vr

    a_e, a_g, a_r = [], [], []
    for j in range(na):
        S_loo = (Sa * na - moms_a[j].S) / (na - 1)
        K_loo = (Ka * na - moms_a[j].K) / (na - 1)
        L_loo = (La * na - moms_a[j].L) / (na - 1)
        try:
            res_j = solve_nwo_ritz_from_moments(
                S_loo,
                K_loo,
                L_loo,
                p=reference.p,
                n_roots=m,
                rank_tol=rank_tol,
                eval_moments=(Sb, Kb, Lb),
            )
            if res_j.effective_rank != main.effective_rank:
                ci_valid = False
                ci_reasons.append(f"a_loo_{j}_rank_jump")
                break
            ev = res_j.energies.detach().cpu().numpy()
            a_e.append(ev)
            a_g.append(ev - ev[0])
            a_r.append(res_j.residuals.detach().cpu().numpy())
        except Exception as exc:
            ci_valid = False
            ci_reasons.append(f"a_loo_{j}_{type(exc).__name__}")
            break

    b_e, b_g, b_r = [], [], []
    if ci_valid:
        for j in range(nb):
            S_loo = (Sb * nb - moms_b[j].S) / (nb - 1)
            K_loo = (Kb * nb - moms_b[j].K) / (nb - 1)
            L_loo = (Lb * nb - moms_b[j].L) / (nb - 1)
            ev, rv, _, ok = _evaluate_fixed_coefficients(S_loo, K_loo, L_loo, main.coefficients)
            if not ok:
                ci_valid = False
                ci_reasons.append(f"b_loo_{j}_invalid")
                break
            ev_np = ev.detach().cpu().numpy()
            b_e.append(ev_np)
            b_g.append(ev_np - ev_np[0])
            b_r.append(rv.detach().cpu().numpy())

    e_se = g_se = r_se = None
    gap_half_Eh = res_upper_Eh = None
    if ci_valid:
        ve_a, vg_a, vr_a = _loo_stats(a_e, a_g, a_r)
        ve_b, vg_b, vr_b = _loo_stats(b_e, b_g, b_r)
        e_se = np.sqrt(ve_a + ve_b)
        g_se = np.sqrt(vg_a + vg_b)
        r_se = np.sqrt(vr_a + vr_b)
        df = min(na, nb) - 1
        t_crit = float(scipy_stats.t.ppf(0.5 + 0.5 * float(confidence), df))
        gap_half_Eh = float(np.max(t_crit * g_se[1:])) if m > 1 else 0.0
        res_upper_Eh = float(np.max(main.residuals.detach().cpu().numpy() + t_crit * r_se))

    return {
        "result": main,
        "energies_Eh": main.energies.detach().cpu().tolist(),
        "gaps_Eh": (main.energies - main.energies[0]).detach().cpu().tolist(),
        "residuals_Eh": main.residuals.detach().cpu().tolist(),
        "effective_rank": main.effective_rank,
        "anti_hermitian_error": main.anti_hermitian_error,
        "orthogonality_drift": main.orthogonality_drift,
        "ci_valid": ci_valid,
        "ci_reasons": ci_reasons,
        "energy_se_Eh": None if e_se is None else e_se.tolist(),
        "gap_se_Eh": None if g_se is None else g_se.tolist(),
        "residual_se_Eh": None if r_se is None else r_se.tolist(),
        "max_gap_halfwidth_Eh": gap_half_Eh,
        "max_residual_upper_Eh": res_upper_Eh,
        "raw_diagnostic": {k: v for k, v in main.raw_diagnostic.items() if k != "coefficients"},
        "moments_a": (Sa, Ka, La),
        "moments_b": (Sb, Kb, Lb),
        "n_unique_kets_a": [m.n_unique_kets for m in moms_a],
        "n_unique_kets_b": [m.n_unique_kets for m in moms_b],
    }


__all__ = [
    "NWOBlock",
    "NWOPanelMoments",
    "NWOReadoutResult",
    "NWOReference",
    "estimate_nwo",
    "readout_nwo_ab_panels",
    "solve_nwo_ritz_from_moments",
    "solve_raw_nonhermitian_diagnostic",
]
