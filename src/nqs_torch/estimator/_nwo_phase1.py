"""Phase 1 NWO components: pattern-mean analytic anchor Z^0, Q-projection wrapper,
A1/A2 real-Schur subspace selection, and unbiased A/B/C dual-replica residual audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from operator import index
from typing import Any, Sequence

import numpy as np
import torch
from scipy import linalg as scipy_linalg
from scipy import stats as scipy_stats

from nqs_torch.local_energy import anchor_action_on_rows, apply_operator, apply_operator_pair
from nqs_torch.sampler import MeasureBatch

from ._nwo import (
    NWOBlock,
    NWOReference,
    _conservative_row_connections,
    _evaluate_model_amplitudes,
    _lookup_sorted_keys,
    _tensor_digest,
)


def estimate_nwo_reference_memory_bytes(
    space,
    n_core_rows: int,
    p: int,
    *,
    dtype: torch.dtype = torch.float64,
    tile_size: int = 64,
) -> dict[str, int]:
    """Pre-allocation memory estimate for NWOReference covering resident tables and merge scratch."""
    nc = index(n_core_rows)
    p_i = index(p)
    n_sites = len(space.dims)
    elem_bytes = 16 if dtype.is_complex else 8
    row_conn_ub = _conservative_row_connections(space)
    max_ht_rows = min(int(space.index.dimension), nc * row_conn_ub)
    ht_bytes = max_ht_rows * p_i * elem_bytes
    b_bytes = ht_bytes
    keys_bytes = max_ht_rows * 8
    core_bytes = nc * n_sites * 8 + nc * p_i * elem_bytes + p_i * p_i * elem_bytes
    resident = core_bytes + keys_bytes + ht_bytes + b_bytes
    # Concatenation + unique/sort inverse + tile OneHop scratch.
    eff_tile = min(nc, max(1, index(tile_size)))
    tile_edges = eff_tile * row_conn_ub
    tile_scratch = tile_edges * (n_sites * 8 + elem_bytes + 16) + tile_edges * p_i * elem_bytes
    merge_scratch = max_ht_rows * (16 + p_i * elem_bytes)
    peak = resident + max(tile_scratch, merge_scratch)
    return {
        "n_core_rows": nc,
        "p": p_i,
        "row_conn_ub": int(row_conn_ub),
        "max_ht_rows_ub": int(max_ht_rows),
        "resident_bytes_ub": int(resident),
        "tile_scratch_bytes_ub": int(tile_scratch),
        "merge_scratch_bytes_ub": int(merge_scratch),
        "peak_bytes_ub": int(peak),
    }


def _pattern_mean_diagonal_qc(H, rows: torch.Tensor) -> torch.Tensor | None:
    """Closed-form spatial pattern-mean diagonal bar{D}_omega for spin-restricted QCHamiltonian."""
    qc_rows = getattr(H, "_qc_rows", None)
    if qc_rows is None or getattr(qc_rows, "bits", None) != 2:
        return None
    diag_1e, inter = qc_rows._diagonal
    n_sites = int(rows.shape[1])
    if len(diag_1e) != 2 * n_sites:
        return None
    # Verify spin-restricted diagonal integrals (alpha == beta).
    h_a = diag_1e[0::2].to(device=rows.device, dtype=torch.float64)
    h_b = diag_1e[1::2].to(device=rows.device, dtype=torch.float64)
    if float((h_a - h_b).abs().max().item()) > 1e-11:
        return None
    inter_f = inter.to(device=rows.device, dtype=torch.float64)
    j_ab = inter_f[0::2, 1::2]  # (pp|qq) = J_pq
    same_aa = inter_f[0::2, 0::2]  # (pp|qq) - (pq|qp) for p != q, 0 for p == q
    same_bb = inter_f[1::2, 1::2]
    if float((same_aa - same_bb).abs().max().item()) > 1e-11:
        return None
    k_pq = j_ab - same_aa
    k_pq = k_pq.clone()
    k_pq.fill_diagonal_(0.0)
    j_diag = j_ab.diagonal()

    # Upper-triangular pair masks (p < q)
    tri_mask = torch.triu(
        torch.ones((n_sites, n_sites), dtype=torch.float64, device=rows.device), diagonal=1
    )
    j_tri = j_ab * tri_mask
    k_tri = k_pq * tri_mask

    occ_a = (rows & 1).to(torch.float64)
    occ_b = ((rows >> 1) & 1).to(torch.float64)
    n_p = occ_a + occ_b  # [B, L] in {0, 1, 2}
    d_p = (n_p == 2.0).to(torch.float64)
    u_p = (n_p == 1.0).to(torch.float64)

    n_double = d_p.sum(dim=1)
    a = occ_a.sum(dim=1) - n_double
    b = occ_b.sum(dim=1) - n_double
    s_unp = a + b
    denom = (s_unp * (s_unp - 1.0)).clamp(min=1.0)
    parallel_prob = torch.where(
        s_unp >= 2.0, (a * (a - 1.0) + b * (b - 1.0)) / denom, torch.zeros_like(s_unp)
    )

    e_one = n_p @ h_a
    e_same_orb = d_p @ j_diag
    e_coul = ((n_p @ j_tri) * n_p).sum(dim=1)
    # kappa_pq = 2 d_p d_q + d_p u_q + u_p d_q + parallel_prob * u_p u_q for p < q
    e_ex_dd = 2.0 * ((d_p @ k_tri) * d_p).sum(dim=1)
    e_ex_du = ((d_p @ k_tri) * u_p).sum(dim=1) + ((u_p @ k_tri) * d_p).sum(dim=1)
    e_ex_uu = parallel_prob * ((u_p @ k_tri) * u_p).sum(dim=1)

    return float(qc_rows.constant) + e_one + e_same_orb + e_coul - (e_ex_dd + e_ex_du + e_ex_uu)


def pattern_mean_diagonal(H, rows: torch.Tensor) -> torch.Tensor:
    """Compute exact spatial-occupation pattern-mean diagonal bar{D}_{omega(x)} in FP64."""
    if rows.ndim != 2 or rows.dtype != torch.int64:
        raise ValueError("rows must be an int64 tensor [B, L]")
    if len(rows) == 0:
        return torch.empty(0, dtype=torch.float64, device=rows.device)
    fast = _pattern_mean_diagonal_qc(H, rows)
    if fast is not None:
        return fast

    # Portable fallback: average H.connections(partner_dets).diagonal over each complete pattern.
    device = rows.device
    rows_cpu = rows.detach().cpu().numpy()
    out = np.empty(len(rows_cpu), dtype=np.float64)
    cache: dict[tuple[tuple[int, ...], int], float] = {}
    for idx, row in enumerate(rows_cpu):
        pat = tuple(int((v & 1) + ((v >> 1) & 1)) for v in row)
        na = int(sum(1 for v in row if (v & 1) != 0))
        key = (pat, na)
        if key not in cache:
            unpaired = [s for s, occ in enumerate(pat) if occ == 1]
            n_double = sum(1 for occ in pat if occ == 2)
            n_unp_a = na - n_double
            base = [3 if occ == 2 else 0 for occ in pat]
            dets = []
            for a_sites in combinations(unpaired, n_unp_a):
                r_det = base.copy()
                a_set = set(a_sites)
                for s in unpaired:
                    r_det[s] = 1 if s in a_set else 2
                dets.append(r_det)
            det_t = torch.tensor(dets, dtype=torch.int64, device=device)
            diag_vals = H.connections(det_t).diagonal.real.to(torch.float64)
            cache[key] = float(diag_vals.mean().item())
        out[idx] = cache[key]
    return torch.from_numpy(out).to(device=device, dtype=torch.float64)


@dataclass(frozen=True)
class NWOAnalyticAnchor:
    """Frozen v=0 sparse pattern-mean analytic exterior response Z^0(x) = -R_0(x)/(bar{D}-sigma_0)."""

    keys: torch.Tensor  # [N_nz] int64, strictly ascending, all in Q
    values: torch.Tensor  # [N_nz, m] float64/complex128
    sigma0: torch.Tensor  # [m] float64
    min_denominator: float
    reference_digest: str
    block0_digest: str
    digest: str

    @property
    def n_roots(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_support_rows(self) -> int:
        return int(self.keys.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        return self.values.device

    def to(self, device: str | torch.device) -> NWOAnalyticAnchor:
        dev = torch.device(device)
        if dev == self.device:
            return self
        return NWOAnalyticAnchor(
            keys=self.keys.to(dev),
            values=self.values.to(dev),
            sigma0=self.sigma0.to(dev),
            min_denominator=self.min_denominator,
            reference_digest=self.reference_digest,
            block0_digest=self.block0_digest,
            digest=self.digest,
        )

    def lookup(self, space, x: torch.Tensor) -> torch.Tensor:
        """Look up Z^0(x) [B, m] on physical configurations x (zero outside support and on core)."""
        if len(x) == 0:
            return torch.empty((0, self.n_roots), dtype=self.dtype, device=x.device)
        q_keys = space.index.rank(x)
        keys_dev = self.keys.to(x.device)
        vals_dev = self.values.to(x.device)
        found, pos = _lookup_sorted_keys(keys_dev, q_keys)
        out = torch.zeros((len(x), self.n_roots), dtype=self.dtype, device=x.device)
        if bool(found.any().item()):
            out[found] = vals_dev[pos[found]]
        return out

    def metadata(self) -> dict[str, Any]:
        norms = torch.linalg.vector_norm(self.values, dim=0).detach().cpu().tolist()
        return {
            "n_roots": self.n_roots,
            "n_support_rows": self.n_support_rows,
            "min_denominator_Eh": float(self.min_denominator),
            "sigma0_Eh": [float(v) for v in self.sigma0.detach().cpu().tolist()],
            "column_norms": [float(v) for v in norms],
            "reference_digest": self.reference_digest,
            "block0_digest": self.block0_digest,
            "digest": self.digest,
        }

    def build_rank_anchor_tables(
        self, space, rhf_row: Sequence[int], *, ranks: Sequence[int] = (2, 3)
    ) -> tuple[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        """Build per-excitation-rank mixture tables (d, keys_d, rows_d, probs_d) from a(x)=sum|Z^0|^2."""
        if self.n_support_rows == 0:
            return ()
        rhf_t = torch.tensor(list(rhf_row), dtype=torch.int64, device=self.keys.device)
        rows = space.index.unrank(self.keys)
        a_scores = (self.values.conj() * self.values).real.sum(dim=1).to(torch.float64)
        da = ((rows & 1) != (rhf_t[None, :] & 1)).sum(dim=1) // 2
        db = (((rows >> 1) & 1) != ((rhf_t[None, :] >> 1) & 1)).sum(dim=1) // 2
        exc_rank = da + db
        tables = []
        for d in ranks:
            d_i = index(d)
            mask = (exc_rank == d_i) & (a_scores > 0.0)
            if not bool(mask.any().item()):
                continue
            sc = a_scores[mask]
            probs = sc / sc.sum()
            tables.append(
                (
                    d_i,
                    self.keys[mask].detach().cpu(),
                    rows[mask].detach().cpu(),
                    probs.detach().cpu(),
                )
            )
        return tuple(tables)

    @classmethod
    def build(
        cls,
        H,
        reference: NWOReference,
        block0: NWOBlock,
        *,
        min_denom_tol: float = 1e-4,
        chunk_size: int = 8192,
    ) -> NWOAnalyticAnchor:
        """Build frozen v=0 analytic response Z^0 on nonzero Q source support."""
        if block0.version != 0:
            raise ValueError(
                f"NWOAnalyticAnchor must be built from v=0 initial block, got v={block0.version}"
            )
        if block0.reference.digest != reference.digest:
            raise ValueError("block0 reference mismatch")
        reference.validate_hamiltonian(H)

        dev = reference.device
        r0 = reference.B @ block0.U.to(device=dev, dtype=reference.dtype)  # [Ns, m]
        # Exclude core rows explicitly (B_core == 0 up to roundoff) and keep nonzero support.
        is_core, _ = _lookup_sorted_keys(reference.core_keys, reference.ht_keys)
        nz = (~is_core) & (r0.abs().max(dim=1).values > 0.0)
        nz_keys = reference.ht_keys[nz]
        r0_nz = r0[nz]
        sigma0 = block0.sigma.to(device=dev, dtype=torch.float64).detach().clone()

        if len(nz_keys) == 0:
            raise ValueError("zero initial source R_0 on exterior Q; cannot build analytic anchor")

        # Compute pattern-mean diagonal in chunks without ever enumerating D.
        bar_d_parts = []
        for s in range(0, len(nz_keys), chunk_size):
            rows_c = reference.space.index.unrank(nz_keys[s : s + chunk_size])
            bar_d_parts.append(pattern_mean_diagonal(H, rows_c))
        bar_d = torch.cat(bar_d_parts, dim=0)
        denom = bar_d[:, None] - sigma0[None, :]  # [N_nz, m]
        min_denom = float(denom.min().item())
        if not np.isfinite(min_denom) or min_denom <= float(min_denom_tol):
            raise ValueError(
                f"unsafe pattern-mean analytic denominator: min(bar_D - sigma_0) = {min_denom:.6e} Eh "
                f"<= {min_denom_tol:.3e} Eh (do not take abs; use downshift ladder or expand T)"
            )
        vals = -r0_nz / denom.to(r0_nz.dtype)
        digest = _tensor_digest(
            (nz_keys, vals, sigma0),
            extra=f"nwo-anchor-v1|{reference.digest}|{block0.digest}",
        )
        return cls(
            keys=nz_keys.detach(),
            values=vals.detach(),
            sigma0=sigma0,
            min_denominator=min_denom,
            reference_digest=reference.digest,
            block0_digest=block0.digest,
            digest=digest,
        )


class QProjectedFamily(torch.nn.Module):
    """Wrap a wavefunction family so core rows map to exact zero amplitude (Q projection).

    Handles both ``forward(x)`` (log-amplitudes: -inf real part, 0 phase on core) and
    ``amplitude(x, log_scale=...)`` (exact 0.0 on core) without copying parameters.
    """

    def __init__(self, family: torch.nn.Module, reference: NWOReference) -> None:
        super().__init__()
        self.family = family
        self._space = reference.space
        self.register_buffer("_core_keys", reference.core_keys.detach().clone(), persistent=False)

    @property
    def n_states(self) -> int:
        return int(getattr(self.family, "n_states", 1))

    @property
    def real_amplitudes(self) -> bool:
        return bool(getattr(self.family, "real_amplitudes", False))

    def is_core_mask(self, x: torch.Tensor) -> torch.Tensor:
        keys = self._space.index.rank(x)
        found, _ = _lookup_sorted_keys(self._core_keys.to(x.device), keys)
        return found

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logs = self.family(x)
        core = self.is_core_mask(x)
        if not bool(core.any().item()):
            return logs
        mask = core[:, None] if logs.ndim == 2 else core
        if logs.is_complex():
            neg_inf = torch.complex(
                torch.full_like(logs.real, -torch.inf),
                torch.zeros_like(logs.imag),
            )
            return torch.where(mask, neg_inf, logs)
        return torch.where(mask, torch.full_like(logs, -torch.inf), logs)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        amp_fn = getattr(self.family, "amplitude", None)
        if callable(amp_fn):
            out = amp_fn(x, log_scale=log_scale)
        else:
            logs = self.family(x)
            scale = torch.as_tensor(log_scale, device=logs.device, dtype=logs.real.dtype)
            out = (logs - scale).exp()
        core = self.is_core_mask(x)
        if not bool(core.any().item()):
            return out
        mask = core[:, None] if out.ndim == 2 else core
        return torch.where(mask, torch.zeros_like(out), out)


@dataclass(frozen=True)
class NWOSelectionResult:
    """Result of A1 right-invariant real-Schur selection and A2 within-cluster gauge fixing."""

    status: str  # "ok" or "unresolved"
    reason: str
    coefficients: np.ndarray | None  # [p+m, m] real
    clusters: list[dict[str, Any]]
    a1_eigenvalues_real_Eh: list[float]
    a1_eigenvalues_imag_Eh: list[float]
    min_guard_gap_Eh: float | None
    whitening_cond: float | None
    repeat_min_cos2: float | None
    combined_gram_cond: float | None


def _auto_clusters(roots: np.ndarray, n_roots: int, cluster_tol: float) -> list[int]:
    """Group the lowest n_roots sorted eigenvalues into contiguous clusters."""
    order = np.argsort(roots.real)
    re = roots.real[order]
    im = roots.imag[order]
    groups: list[int] = []
    cur = 1
    for i in range(1, n_roots):
        same_cluster = (re[i] - re[i - 1] <= cluster_tol) or (
            abs(im[i]) > 1e-12 and abs(im[i - 1]) > 1e-12 and abs(re[i] - re[i - 1]) <= 1e-6
        )
        if same_cluster:
            cur += 1
        else:
            groups.append(cur)
            cur = 1
    groups.append(cur)
    return groups


def _select_single_a1_a2(
    s1: np.ndarray,
    k1: np.ndarray,
    s2: np.ndarray,
    k2: np.ndarray,
    *,
    n_roots: int,
    n_guard: int,
    clusters: Sequence[int] | None,
    rank_tol: float,
    guard_tol: float,
    cluster_tol: float,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray, float, float, float]:
    n_dim = s1.shape[0]
    if n_dim < n_roots + n_guard:
        raise ValueError(f"basis dim {n_dim} < n_roots({n_roots}) + n_guard({n_guard})")
    for arr in (s1, k1, s2, k2):
        if arr.shape != (n_dim, n_dim) or not np.isfinite(arr).all():
            raise ValueError("nonfinite or incompatible moment matrix")
        if np.iscomplexobj(arr):
            if float(np.max(np.abs(arr.imag))) > 1e-11:
                raise ValueError("select_nwo_a1_a2 requires real moments")
    s1_r = np.asarray(s1.real, dtype=np.float64)
    k1_r = np.asarray(k1.real, dtype=np.float64)
    s2_r = np.asarray(s2.real, dtype=np.float64)
    k2_r = np.asarray(k2.real, dtype=np.float64)
    s1_sym = 0.5 * (s1_r + s1_r.T)
    s2_sym = 0.5 * (s2_r + s2_r.T)

    diag = np.diag(s1_sym)
    if np.any(diag <= 0.0):
        raise ValueError("nonpositive diagonal in S_A1")
    d_inv = 1.0 / np.sqrt(diag)
    val, vec = scipy_linalg.eigh(s1_sym * d_inv[:, None] * d_inv[None, :])
    if val[0] <= rank_tol * val[-1]:
        raise ValueError(
            f"A1 rank loss: min/max={val[0] / max(val[-1], 1e-30):.3e} <= {rank_tol:.1e}"
        )
    w_cond = float(val[-1] / val[0])
    u_white = d_inv[:, None] * vec / np.sqrt(val)
    f_mat = u_white.T @ k1_r @ u_white
    roots = np.linalg.eigvals(f_mat)
    order = np.argsort(roots.real)
    re = roots.real[order]
    im = roots.imag[order]

    # Reject a complex conjugate pair split across the target/guard boundary (m-1 / m).
    guard_gap = float(re[n_roots] - re[n_roots - 1])
    if guard_gap <= guard_tol:
        raise ValueError(
            f"target/guard boundary unresolved: gap={guard_gap:.3e} <= {guard_tol:.1e}"
        )
    if (
        abs(im[n_roots - 1]) > 1e-10
        and abs(im[n_roots]) > 1e-10
        and abs(re[n_roots] - re[n_roots - 1]) <= 1e-7
    ):
        raise ValueError("complex conjugate pair splits across target/guard boundary")

    groups = list(clusters) if clusters is not None else _auto_clusters(roots, n_roots, cluster_tol)
    if not groups or min(groups) < 1 or sum(groups) != n_roots:
        raise ValueError(f"invalid clusters {groups} for n_roots={n_roots}")

    coeff_blocks: list[np.ndarray] = []
    block_info: list[dict[str, Any]] = []
    start = 0
    f_norm = max(1.0, float(np.linalg.norm(f_mat)))
    for width in groups:
        end = start + width
        if re[end] - re[end - 1] <= guard_tol:
            raise ValueError(
                f"cluster boundary [{start}:{end}] unresolved: gap={re[end] - re[end - 1]:.3e}"
            )
        lo = 0.5 * (re[start] + re[start - 1]) if start > 0 else -np.inf
        hi = 0.5 * (re[end - 1] + re[end])

        def _picked(wr, wi, _lo=lo, _hi=hi):
            return _lo < wr < _hi

        _, q_schur, count = scipy_linalg.schur(f_mat, output="real", sort=_picked)
        if count != width:
            raise ValueError(f"Schur reordering failed for cluster [{start}:{end}]: count={count}")
        q_blk = q_schur[:, :width]
        defect = float(np.linalg.norm(f_mat @ q_blk - q_blk @ (q_blk.T @ f_mat @ q_blk)))
        if defect > 1e-8 * f_norm:
            raise ValueError(f"unstable Schur invariant subspace: defect={defect:.3e}")

        c_blk = u_white @ q_blk
        sc = 0.5 * (c_blk.T @ s2_sym @ c_blk + (c_blk.T @ s2_sym @ c_blk).T)
        kc = 0.5 * (c_blk.T @ k2_r @ c_blk + (c_blk.T @ k2_r @ c_blk).T)
        sc_eigs = np.linalg.eigvalsh(sc)
        if sc_eigs[0] <= rank_tol * max(float(np.linalg.norm(sc, ord=2)), 1e-30):
            raise ValueError(f"A2 rank loss in cluster [{start}:{end}]")
        e_a2, rot = scipy_linalg.eigh(kc, sc)
        coeff_blocks.append(c_blk @ rot)
        block_info.append(
            {
                "start": int(start),
                "width": int(width),
                "invariance_error": defect,
                "A2_estimates_Eh": [float(v) for v in e_a2.tolist()],
                "max_A1_imag_Eh": float(np.max(np.abs(im[start:end]))),
            }
        )
        start = end

    joined = np.column_stack(coeff_blocks)
    gram_joined = joined.T @ s1_sym @ joined
    comb_cond = float(np.linalg.cond(gram_joined))
    if not np.isfinite(comb_cond) or comb_cond > 1.0 / rank_tol:
        raise ValueError(f"combined basis rank loss: cond={comb_cond:.3e}")
    return joined, block_info, roots[order], guard_gap, w_cond, comb_cond


def select_nwo_a1_a2(
    S_a1: torch.Tensor | np.ndarray,
    K_a1: torch.Tensor | np.ndarray,
    S_a2: torch.Tensor | np.ndarray,
    K_a2: torch.Tensor | np.ndarray,
    *,
    n_roots: int,
    n_guard: int = 2,
    clusters: Sequence[int] | None = None,
    rank_tol: float = 1e-10,
    guard_tol: float = 1e-7,
    cluster_tol: float = 1e-3,
    repeat_moments: tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray] | None = None,
    repeat_min_cos2: float = 0.98,
) -> NWOSelectionResult:
    """A1 one-sided real-Schur selection + A2 within-cluster gauge + optional repeat cos^2 check."""

    def _to_np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    s1, k1, s2, k2 = _to_np(S_a1), _to_np(K_a1), _to_np(S_a2), _to_np(K_a2)
    try:
        joined, blocks, sorted_roots, guard_gap, w_cond, comb_cond = _select_single_a1_a2(
            s1,
            k1,
            s2,
            k2,
            n_roots=index(n_roots),
            n_guard=index(n_guard),
            clusters=clusters,
            rank_tol=float(rank_tol),
            guard_tol=float(guard_tol),
            cluster_tol=float(cluster_tol),
        )
    except Exception as exc:
        return NWOSelectionResult(
            status="unresolved",
            reason=str(exc),
            coefficients=None,
            clusters=[],
            a1_eigenvalues_real_Eh=[],
            a1_eigenvalues_imag_Eh=[],
            min_guard_gap_Eh=None,
            whitening_cond=None,
            repeat_min_cos2=None,
            combined_gram_cond=None,
        )

    rep_cos2: float | None = None
    if repeat_moments is not None:
        s1_b, k1_b = _to_np(repeat_moments[0]), _to_np(repeat_moments[1])
        try:
            joined_b, _, _, _, _, _ = _select_single_a1_a2(
                s1_b,
                k1_b,
                s2,
                k2,
                n_roots=index(n_roots),
                n_guard=index(n_guard),
                clusters=clusters,
                rank_tol=float(rank_tol),
                guard_tol=float(guard_tol),
                cluster_tol=float(cluster_tol),
            )
            # Principal angles between span(joined) and span(joined_b) in S_a2 metric.
            s2_sym = 0.5 * (s2.real + s2.real.T)
            qa, _ = np.linalg.qr(scipy_linalg.sqrtm(s2_sym).real @ joined)
            qb, _ = np.linalg.qr(scipy_linalg.sqrtm(s2_sym).real @ joined_b)
            sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
            rep_cos2 = float(np.min(np.clip(sv, 0.0, 1.0)) ** 2)
        except Exception as exc:
            return NWOSelectionResult(
                status="unresolved",
                reason=f"repeat_a1_failed: {exc}",
                coefficients=None,
                clusters=blocks,
                a1_eigenvalues_real_Eh=[float(v) for v in sorted_roots.real.tolist()],
                a1_eigenvalues_imag_Eh=[float(v) for v in sorted_roots.imag.tolist()],
                min_guard_gap_Eh=guard_gap,
                whitening_cond=w_cond,
                repeat_min_cos2=None,
                combined_gram_cond=comb_cond,
            )
        if rep_cos2 < float(repeat_min_cos2):
            return NWOSelectionResult(
                status="unresolved",
                reason=f"repeat_min_cos2={rep_cos2:.4f} < {repeat_min_cos2:.4f}",
                coefficients=joined,
                clusters=blocks,
                a1_eigenvalues_real_Eh=[float(v) for v in sorted_roots.real.tolist()],
                a1_eigenvalues_imag_Eh=[float(v) for v in sorted_roots.imag.tolist()],
                min_guard_gap_Eh=guard_gap,
                whitening_cond=w_cond,
                repeat_min_cos2=rep_cos2,
                combined_gram_cond=comb_cond,
            )

    return NWOSelectionResult(
        status="ok",
        reason="ok",
        coefficients=joined,
        clusters=blocks,
        a1_eigenvalues_real_Eh=[float(v) for v in sorted_roots.real.tolist()],
        a1_eigenvalues_imag_Eh=[float(v) for v in sorted_roots.imag.tolist()],
        min_guard_gap_Eh=guard_gap,
        whitening_cond=w_cond,
        repeat_min_cos2=rep_cos2,
        combined_gram_cond=comb_cond,
    )


def _eval_panel_vy(
    H,
    reference: NWOReference,
    q_family: QProjectedFamily,
    log_scales: torch.Tensor,
    batch: MeasureBatch,
    *,
    anchor: NWOAnalyticAnchor | None,
    action_method: str,
    threshold: float,
    n_draws: int,
    generator: torch.Generator | None,
    dual_replica: bool,
    chunk_size: int,
    execution: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, int]]:
    """Evaluate V=[T, Z], w, Y1=[HT, HZ^(1)] (and optional Y2) on one panel."""
    if action_method == "semistochastic" and (float(threshold) <= 0.0 or index(n_draws) <= 0):
        raise ValueError("semistochastic action requires threshold > 0 and n_draws > 0")
    x = batch.configurations
    device = x.device
    w = (-batch.log_measure.to(torch.float64)).exp()
    ref = reference.to(device)
    ell = log_scales.to(device=device, dtype=torch.float64)

    with torch.no_grad():
        t_x = ref.lookup_T(x)
        ht_x = ref.lookup_HT(x)
        f_x = _evaluate_model_amplitudes(q_family, x, ell, chunk_size=chunk_size)
        z0_x = anchor.lookup(ref.space, x).to(f_x.dtype) if anchor is not None else None
        z_x = f_x if z0_x is None else (z0_x + f_x)
        v_mat = torch.cat((t_x.to(z_x.dtype), z_x), dim=1)

        if anchor is not None:
            hz0_x, anc_stats = anchor_action_on_rows(
                H,
                anchor.keys,
                anchor.values,
                x,
                chunk_size=min(256, chunk_size),
                execution=execution,
            )
        else:
            hz0_x = None
            anc_stats = {"n_centers": len(x), "n_candidate_edges": 0, "n_anchor_hits": 0}

        opts = dict(
            log_scale=ell.reshape(1, -1),
            chunk_size=chunk_size,
            execution=execution,
            method=action_method,
            threshold=float(threshold),
            n_draws=index(n_draws),
            generator=generator,
        )
        if dual_replica:
            hf1, hf2 = apply_operator_pair(H, q_family, x, **opts)
            hz1 = hf1 if hz0_x is None else (hz0_x.to(hf1.dtype) + hf1)
            hz2 = hf2 if hz0_x is None else (hz0_x.to(hf2.dtype) + hf2)
            y1 = torch.cat((ht_x.to(hz1.dtype), hz1), dim=1)
            y2 = torch.cat((ht_x.to(hz2.dtype), hz2), dim=1)
        else:
            hf1 = apply_operator(H, q_family, x, **opts)
            hz1 = hf1 if hz0_x is None else (hz0_x.to(hf1.dtype) + hf1)
            y1 = torch.cat((ht_x.to(hz1.dtype), hz1), dim=1)
            y2 = None

    stats = {
        "n_centers": int(len(x)),
        "n_candidate_edges_anchor": int(anc_stats["n_candidate_edges"]),
        "n_anchor_hits": int(anc_stats["n_anchor_hits"]),
        "n_weak_draws_requested": int(len(x) * n_draws * (2 if dual_replica else 1))
        if action_method == "semistochastic"
        else 0,
    }
    return v_mat, w, y1, y2, stats


def audit_nwo_abc(
    H,
    *,
    reference: NWOReference,
    states: torch.nn.Module,
    log_scales: torch.Tensor,
    n_roots: int,
    panels_a1: Sequence[MeasureBatch],
    panels_a2: Sequence[MeasureBatch],
    panels_b: Sequence[MeasureBatch],
    panels_c: Sequence[MeasureBatch],
    panels_a1_repeat: Sequence[MeasureBatch] | None = None,
    anchor: NWOAnalyticAnchor | None = None,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    n_draws: int = 256,
    generators: dict[str, torch.Generator] | None = None,
    n_guard: int = 2,
    clusters: Sequence[int] | None = None,
    rank_tol: float = 1e-10,
    guard_tol: float = 1e-7,
    cluster_tol: float = 1e-3,
    repeat_min_cos2: float = 0.98,
    residual_gate_Eh: float = 0.010,
    alpha_family: float = 0.05,
    chunk_size: int = 1024,
    execution: str = "auto",
) -> dict[str, Any]:
    """Production A1/A2/B/C unbiased audit for NWO subspace [T, Z^0 + F]."""
    gens = generators or {}
    q_fam = QProjectedFamily(states, reference)
    m = index(n_roots)

    def _mean_sk(panels: Sequence[MeasureBatch], g_key: str):
        s_acc = k_acc = None
        st_tot = {
            "n_centers": 0,
            "n_candidate_edges_anchor": 0,
            "n_anchor_hits": 0,
            "n_weak_draws_requested": 0,
        }
        for bat in panels:
            v_m, w, y1, _, st = _eval_panel_vy(
                H,
                reference,
                q_fam,
                log_scales,
                bat,
                anchor=anchor,
                action_method=action_method,
                threshold=threshold,
                n_draws=n_draws,
                generator=gens.get(g_key),
                dual_replica=False,
                chunk_size=chunk_size,
                execution=execution,
            )
            wv = w.to(v_m.dtype)[:, None] * v_m
            sb = v_m.mH @ wv
            kb = wv.mH @ y1
            s_acc = sb if s_acc is None else (s_acc + sb)
            k_acc = kb if k_acc is None else (k_acc + kb)
            for k_s in st_tot:
                st_tot[k_s] += st[k_s]
        n_p = float(len(panels))
        return s_acc / n_p, k_acc / n_p, st_tot

    sa1, ka1, st_a1 = _mean_sk(panels_a1, "A1")
    sa2, ka2, st_a2 = _mean_sk(panels_a2, "A2")
    rep_mom = None
    st_a1_rep = None
    if panels_a1_repeat:
        sa1_r, ka1_r, st_a1_rep = _mean_sk(panels_a1_repeat, "A1_repeat")
        rep_mom = (sa1_r, ka1_r)

    sel = select_nwo_a1_a2(
        sa1,
        ka1,
        sa2,
        ka2,
        n_roots=m,
        n_guard=n_guard,
        clusters=clusters,
        rank_tol=rank_tol,
        guard_tol=guard_tol,
        cluster_tol=cluster_tol,
        repeat_moments=rep_mom,
        repeat_min_cos2=repeat_min_cos2,
    )
    if sel.coefficients is None:
        return {
            "status": "unresolved",
            "reason": sel.reason,
            "selection": sel.__dict__,
            "workload": {"A1": st_a1, "A1_repeat": st_a1_rep, "A2": st_a2},
        }

    coeff_np = sel.coefficients  # [p+m, m]

    # B: independent energy estimation (ratio of summed numerators and denominators across B groups).
    b_nums: list[np.ndarray] = []
    b_dens: list[np.ndarray] = []
    st_b = {
        "n_centers": 0,
        "n_candidate_edges_anchor": 0,
        "n_anchor_hits": 0,
        "n_weak_draws_requested": 0,
    }
    for bat in panels_b:
        v_m, w, y1, _, st = _eval_panel_vy(
            H,
            reference,
            q_fam,
            log_scales,
            bat,
            anchor=anchor,
            action_method=action_method,
            threshold=threshold,
            n_draws=n_draws,
            generator=gens.get("B"),
            dual_replica=False,
            chunk_size=chunk_size,
            execution=execution,
        )
        c_t = torch.from_numpy(coeff_np).to(device=v_m.device, dtype=v_m.dtype)
        u_b = v_m @ c_t
        hu_b = y1 @ c_t
        num = (w[:, None] * (u_b.conj() * hu_b).real).sum(dim=0).detach().cpu().numpy()
        den = (w[:, None] * (u_b.conj() * u_b).real).sum(dim=0).detach().cpu().numpy()
        b_nums.append(num)
        b_dens.append(den)
        for k_s in st_b:
            st_b[k_s] += st[k_s]

    b_nums_arr = np.stack(b_nums, axis=0)  # [G_b, m]
    b_dens_arr = np.stack(b_dens, axis=0)
    b_den_sum = b_dens_arr.sum(axis=0)
    if np.any(b_den_sum <= 0.0):
        return {
            "status": "unresolved",
            "reason": "nonpositive B denominator",
            "selection": {k: v for k, v in sel.__dict__.items() if k != "coefficients"},
        }
    e_b = b_nums_arr.sum(axis=0) / b_den_sum  # [m]
    gaps_b = e_b - e_b[0]

    # Jackknife SE on B energies and paired gaps.
    nb = len(panels_b)
    e_se = g_se = None
    if nb >= 2:
        tot_n = b_nums_arr.sum(axis=0)
        tot_d = b_dens_arr.sum(axis=0)
        loo_e = (tot_n[None, :] - b_nums_arr) / (tot_d[None, :] - b_dens_arr)
        loo_g = loo_e - loo_e[:, 0:1]
        e_se = np.sqrt(((nb - 1) / nb) * np.sum((loo_e - loo_e.mean(axis=0)) ** 2, axis=0))
        g_se = np.sqrt(((nb - 1) / nb) * np.sum((loo_g - loo_g.mean(axis=0)) ** 2, axis=0))

    # C: independent centers with dual conditionally independent weak-edge replicas.
    c_nums: list[np.ndarray] = []
    c_dens: list[np.ndarray] = []
    c_single_nums: list[np.ndarray] = []
    st_c = {
        "n_centers": 0,
        "n_candidate_edges_anchor": 0,
        "n_anchor_hits": 0,
        "n_weak_draws_requested": 0,
    }
    e_b_t_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
    for bat in panels_c:
        v_m, w, y1, y2, st = _eval_panel_vy(
            H,
            reference,
            q_fam,
            log_scales,
            bat,
            anchor=anchor,
            action_method=action_method,
            threshold=threshold,
            n_draws=n_draws,
            generator=gens.get("C_edges"),
            dual_replica=True,
            chunk_size=chunk_size,
            execution=execution,
        )
        assert y2 is not None
        c_t = torch.from_numpy(coeff_np).to(device=v_m.device, dtype=v_m.dtype)
        key_eb = (v_m.device, v_m.dtype)
        if key_eb not in e_b_t_cache:
            e_b_t_cache[key_eb] = torch.from_numpy(e_b).to(device=v_m.device, dtype=v_m.dtype)
        eb_t = e_b_t_cache[key_eb]
        u_c = v_m @ c_t
        r1 = y1 @ c_t - u_c * eb_t[None, :]
        r2 = y2 @ c_t - u_c * eb_t[None, :]
        # Signed unbiased cross-moment numerator (NEVER clamped to zero).
        num_cross = (w[:, None] * (r1.conj() * r2).real).sum(dim=0).detach().cpu().numpy()
        num_self = (w[:, None] * (r1.conj() * r1).real).sum(dim=0).detach().cpu().numpy()
        den_c = (w[:, None] * (u_c.conj() * u_c).real).sum(dim=0).detach().cpu().numpy()
        c_nums.append(num_cross)
        c_single_nums.append(num_self)
        c_dens.append(den_c)
        for k_s in st_c:
            st_c[k_s] += st[k_s]

    c_nums_arr = np.stack(c_nums, axis=0)  # [G_c, m]
    c_single_arr = np.stack(c_single_nums, axis=0)
    c_dens_arr = np.stack(c_dens, axis=0)
    c_den_sum = c_dens_arr.sum(axis=0)
    signed_r2 = c_nums_arr.sum(axis=0) / c_den_sum  # [m]
    single_r2 = c_single_arr.sum(axis=0) / c_den_sum
    res_mEh = [float(1e3 * np.sqrt(v)) if v >= 0.0 else None for v in signed_r2.tolist()]

    # One-sided Bonferroni Student-t test on Z_g = N_g - gate^2 * D_g < 0.
    nc = len(panels_c)
    gate2 = float(residual_gate_Eh) ** 2
    z_g = c_nums_arr - gate2 * c_dens_arr  # [G_c, m]
    z_mean = z_g.mean(axis=0)
    t_upper = None
    gate_pass = None
    if nc >= 2:
        z_se = z_g.std(axis=0, ddof=1) / np.sqrt(nc)
        t_crit = float(scipy_stats.t.ppf(1.0 - float(alpha_family) / m, df=nc - 1))
        t_upper = (z_mean + t_crit * z_se).tolist()
        gate_pass = bool(sel.status == "ok" and all(v < 0.0 for v in t_upper))

    return {
        "status": sel.status,
        "reason": sel.reason,
        "coefficients": coeff_np,
        "selection": {k: v for k, v in sel.__dict__.items() if k != "coefficients"},
        "B_energies_Eh": [float(v) for v in e_b.tolist()],
        "B_gaps_mEh": [float(1e3 * v) for v in gaps_b.tolist()],
        "B_energy_se_Eh": None if e_se is None else [float(v) for v in e_se.tolist()],
        "B_gap_se_mEh": None if g_se is None else [float(1e3 * v) for v in g_se.tolist()],
        "B_group_numerators": b_nums_arr.tolist(),
        "B_group_denominators": b_dens_arr.tolist(),
        "C_signed_r2_Eh2": [float(v) for v in signed_r2.tolist()],
        "C_residual_mEh": res_mEh,
        "C_single_replica_r2_Eh2": [float(v) for v in single_r2.tolist()],
        "C_group_numerators": c_nums_arr.tolist(),
        "C_group_denominators": c_dens_arr.tolist(),
        "C_gate_z_upper_Eh2": t_upper,
        "C_gate_pass_bonferroni": gate_pass,
        "workload": {
            "A1": st_a1,
            "A1_repeat": st_a1_rep,
            "A2": st_a2,
            "B": st_b,
            "C": st_c,
        },
    }


__all__ = [
    "NWOAnalyticAnchor",
    "NWOSelectionResult",
    "QProjectedFamily",
    "audit_nwo_abc",
    "estimate_nwo_reference_memory_bytes",
    "pattern_mean_diagonal",
    "select_nwo_a1_a2",
]
