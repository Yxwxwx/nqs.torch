"""Core linear algebra, dynamic projection, secondary block, Ritz, folding, and A/B/C audit for iNWO.

All functions in this module are pure numerical/physical primitives operating on panel
evaluations or small dense Gram/Hamiltonian matrices. No full-sector vectors are ever
constructed here unless the caller explicitly passes an enumerated small-system panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator._nwo import NWOReference, _evaluate_model_amplitudes
from nqs_torch.estimator._nwo_phase1 import NWOAnalyticAnchor, QProjectedFamily
from nqs_torch.estimator._nwo_sds import subspace_overlap_cos2
from nqs_torch.local_energy import AnchorActionCache, apply_operator, apply_operator_pair


def _hermitianize(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.mH)


def _canonical_sign_fix(vecs: torch.Tensor) -> torch.Tensor:
    """Fix arbitrary column phase/sign by largest-magnitude entry."""
    out = vecs.clone()
    for j in range(out.shape[1]):
        col = out[:, j]
        idx = int(col.abs().argmax().item())
        val = col[idx]
        if float(val.abs().item()) > 0.0:
            if out.is_complex():
                phase = val / val.abs()
                out[:, j] = col * phase.conj()
            elif float(val.real.item()) < 0.0:
                out[:, j] = -col
    return out


def _as_sqrt_weights(
    weights: torch.Tensor | None, n_rows: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    if weights is None:
        return torch.ones(n_rows, dtype=torch.float64, device=device)
    w = weights.to(device=device, dtype=torch.float64)
    if w.ndim != 1 or len(w) != n_rows:
        raise ValueError(f"weights must have shape ({n_rows},), got {tuple(w.shape)}")
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError("weights must be finite and nonnegative")
    return w.sqrt().to(dtype=torch.float64)


@dataclass(frozen=True)
class ProtectedBasisResult:
    """Rank-revealing weighted orthonormalization protecting the leading ``n_protected`` columns."""

    U: (
        torch.Tensor
    )  # [B, r] orthonormal under inner product <u, v> = u^H v (already sqrt(w)-weighted)
    raw_transform: torch.Tensor  # [n_cols, r] such that D_w @ B @ raw_transform == U
    singular_values: torch.Tensor
    rank: int
    n_protected: int
    condition_number: float
    protected_residual: float


def protect_and_orthonormalize(
    columns: torch.Tensor,
    *,
    n_protected: int,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
) -> ProtectedBasisResult:
    """Orthonormalize weighted columns while strictly protecting the leading ``n_protected`` columns.

    The leading ``n_protected`` columns (e.g., committed physical states ``X_k``) are
    orthonormalized first with strict full-rank enforcement. Remaining columns are
    orthogonalized against the protected span and rank-revealed via SVD with threshold ``rtol``.
    """
    if columns.ndim != 2:
        raise ValueError(f"columns must be 2D [B, K], got {tuple(columns.shape)}")
    n_rows, n_cols = columns.shape
    if n_protected < 0 or n_protected > n_cols:
        raise ValueError(f"n_protected={n_protected} out of range for {n_cols} columns")
    dtype = torch.complex128 if columns.is_complex() else torch.float64
    sw = _as_sqrt_weights(weights, n_rows, columns.device, dtype).to(dtype)
    weighted = columns.to(dtype) * sw[:, None]

    # Step 1: Protected leading block (must be full rank).
    if n_protected > 0:
        prot = weighted[:, :n_protected]
        prot_norms = prot.norm(dim=0)
        if float(prot_norms.min().item()) <= 1e-14:
            raise ValueError("Protected column has near-zero norm")
        prot_scaled = prot / prot_norms[None, :]
        u_p, s_p, vh_p = torch.linalg.svd(prot_scaled, full_matrices=False)
        if len(s_p) < n_protected or float(s_p[-1].item()) <= rtol * float(s_p[0].item()):
            raise ValueError(
                f"Protected columns lost rank: s_min/s_max = "
                f"{float(s_p[-1].item() / max(float(s_p[0].item()), 1e-30)):.3e}"
            )
        t_p = (vh_p.mH / s_p[None, :]) / prot_norms[:, None]
        u_p = prot @ t_p
        # Re-orthogonalize once for FP64 precision.
        q_p, r_p = torch.linalg.qr(u_p, mode="reduced")
        t_p = torch.linalg.solve_triangular(r_p.T, t_p.T, upper=False).T
        u_p = q_p
    else:
        u_p = torch.empty((n_rows, 0), dtype=dtype, device=columns.device)
        t_p = torch.empty((0, 0), dtype=dtype, device=columns.device)
        s_p = torch.empty((0,), dtype=torch.float64, device=columns.device)

    # Step 2: Optional remaining columns orthogonalized against protected span.
    n_rem = n_cols - n_protected
    if n_rem > 0:
        rem = weighted[:, n_protected:]
        if n_protected > 0:
            proj = u_p.mH @ rem
            rem_perp = rem - u_p @ proj
            # Double-Gram-Schmidt for numerical stability.
            proj2 = u_p.mH @ rem_perp
            rem_perp = rem_perp - u_p @ proj2
            proj_total = proj + proj2
        else:
            rem_perp = rem
            proj_total = torch.empty((0, n_rem), dtype=dtype, device=columns.device)

        col_norms = rem_perp.norm(dim=0)
        rem_orig_norms = rem.norm(dim=0).clamp_min(1e-30)
        keep_cols = col_norms > (rtol * rem_orig_norms)
        if bool(keep_cols.any()):
            idx = keep_cols.nonzero(as_tuple=False).reshape(-1)
            sub = rem_perp[:, idx]
            sub_norms = col_norms[idx]
            u_r, s_r, vh_r = torch.linalg.svd(sub / sub_norms[None, :], full_matrices=False)
            r_keep = int((s_r > rtol * s_r[0]).sum().item())
            u_r = u_r[:, :r_keep]
            s_r_kept = s_r[:r_keep]
            vh_r_kept = vh_r[:r_keep, :]
            # Construct transform mapping original columns -> u_r:
            # sub @ (vh_r_kept^H / s_r_kept / sub_norms) = u_r
            # and sub = rem[:, idx] - u_p @ proj_total[:, idx]
            t_sub = (vh_r_kept.mH / s_r_kept[None, :]) / sub_norms[:, None]
            t_rem = torch.zeros((n_cols, r_keep), dtype=dtype, device=columns.device)
            t_rem[n_protected + idx, :] = t_sub
            if n_protected > 0:
                t_rem[:n_protected, :] = -t_p @ (proj_total[:, idx] @ t_sub)
            U = torch.cat((u_p, u_r), dim=1)
            T_full = torch.zeros((n_cols, n_protected + r_keep), dtype=dtype, device=columns.device)
            if n_protected > 0:
                T_full[:n_protected, :n_protected] = t_p
            T_full[:, n_protected:] = t_rem
            s_all = torch.cat((s_p, s_r_kept)) if n_protected > 0 else s_r_kept
        else:
            U = u_p
            T_full = torch.zeros((n_cols, n_protected), dtype=dtype, device=columns.device)
            if n_protected > 0:
                T_full[:n_protected, :n_protected] = t_p
            s_all = s_p
    else:
        U = u_p
        T_full = t_p
        s_all = s_p

    # Verify protected columns lie strictly in span(U).
    if n_protected > 0:
        prot_w = weighted[:, :n_protected]
        prot_res = float((prot_w - U @ (U.mH @ prot_w)).norm().item() / prot_w.norm().item())
    else:
        prot_res = 0.0

    cond = float((s_all.max() / s_all.min().clamp_min(1e-30)).item()) if len(s_all) > 0 else 1.0
    return ProtectedBasisResult(
        U=U,
        raw_transform=T_full,
        singular_values=s_all,
        rank=int(U.shape[1]),
        n_protected=n_protected,
        condition_number=cond,
        protected_residual=prot_res,
    )


@dataclass(frozen=True)
class FrozenProjectionResult:
    """Frozen linear projection C_F = (B^H W B)^+ B^H W G fitted on a single panel."""

    C_F: torch.Tensor  # [n_basis, m]
    basis_rank: int
    condition_number: float
    residual_norm: float


def fit_frozen_projection(
    basis_B: torch.Tensor,
    raw_G: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
) -> FrozenProjectionResult:
    """Fit frozen gauge coefficients ``C_F`` on a panel so ``Xi = G - B @ C_F`` everywhere."""
    dtype = torch.promote_types(basis_B.dtype, raw_G.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    sw = _as_sqrt_weights(weights, len(basis_B), basis_B.device, dtype).to(dtype)
    bw = basis_B.to(dtype) * sw[:, None]
    gw = raw_G.to(dtype) * sw[:, None]

    # Column-normalized SVD pseudoinverse for numerical accuracy.
    b_norms = bw.norm(dim=0)
    active = b_norms > 1e-14
    C_F = torch.zeros((basis_B.shape[1], raw_G.shape[1]), dtype=dtype, device=basis_B.device)
    if not bool(active.any()):
        return FrozenProjectionResult(
            C_F=C_F,
            basis_rank=0,
            condition_number=float("inf"),
            residual_norm=float(gw.norm().item()),
        )
    idx = active.nonzero(as_tuple=False).reshape(-1)
    bw_a = bw[:, idx] / b_norms[idx][None, :]
    u, s, vh = torch.linalg.svd(bw_a, full_matrices=False)
    keep = int((s > rtol * s[0]).sum().item())
    u_k, s_k, vh_k = u[:, :keep], s[:keep], vh[:keep, :]
    c_a = (vh_k.mH @ ((u_k.mH @ gw) / s_k[:, None])) / b_norms[idx][:, None]
    C_F[idx, :] = c_a
    res = gw - bw @ C_F
    cond = float((s_k[0] / s_k[-1].clamp_min(1e-30)).item()) if keep > 0 else float("inf")
    return FrozenProjectionResult(
        C_F=C_F,
        basis_rank=keep,
        condition_number=cond,
        residual_norm=float(res.norm().item()),
    )


def solve_exact_external_correction(
    U: torch.Tensor,
    h_src: torch.Tensor,
    M_diag: torch.Tensor,
) -> torch.Tensor:
    """Solve constrained positive-diagonal correction ``Q M_i Q xi_i = -Q b_i`` with ``U^H xi_i = 0``.

    For small-system exact verification only. Never construct full-sector vectors on Fe20.
    Uses the exact Lagrange-multiplier elimination:
        lambda_i = (U^H M_i^{-1} U)^{-1} (U^H M_i^{-1} b_i),
        xi_i* = -M_i^{-1} (b_i - U lambda_i).
    """
    dtype = torch.promote_types(U.dtype, h_src.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    u_t = U.to(dtype)
    b_t = h_src.to(dtype)
    m_t = M_diag.to(device=U.device, dtype=torch.float64)
    if float(m_t.min().item()) <= 0.0:
        raise ValueError("M_diag must be strictly positive")
    if b_t.ndim == 1:
        b_t = b_t[:, None]
    if m_t.ndim == 1:
        m_t = m_t[:, None].expand(-1, b_t.shape[1])

    cols = []
    for i in range(b_t.shape[1]):
        mi = m_t[:, i].to(dtype)
        wu = u_t / mi[:, None]
        wr = b_t[:, i] / mi
        lam = torch.linalg.solve(u_t.mH @ wu, u_t.mH @ wr)
        cols.append(-wr + wu @ lam)
    return torch.stack(cols, dim=1)


@dataclass(frozen=True)
class SecondaryBlockResult:
    """Frozen secondary block ``Theta = (P_k - P_{X_k}) H Xi`` and its linear map."""

    Theta: torch.Tensor  # [B, m]
    HTheta: torch.Tensor  # [B, m]
    coeff_B: torch.Tensor  # [n_B, m]
    coeff_X: torch.Tensor  # [m, m]
    basis_rank: int
    adjoint_discrepancy: float | None = None


def build_secondary_columns(
    B: torch.Tensor,
    HB: torch.Tensor,
    X: torch.Tensor,
    HX: torch.Tensor,
    Xi: torch.Tensor,
    *,
    HXi: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
) -> SecondaryBlockResult:
    """Construct secondary columns ``Theta = (P_k - P_{X_k}) H Xi`` via frozen adjoint coefficients.

    Uses the non-orthogonal identity:
        Theta = B S_B^+ (H B)^H W Xi - X S_X^{-1} (H X)^H W Xi,
        HTheta = (H B) S_B^+ (H B)^H W Xi - (H X) S_X^{-1} (H X)^H W Xi.
    The returned ``coeff_B`` and ``coeff_X`` can be frozen and evaluated on any independent panel.
    """
    dtype = torch.promote_types(torch.promote_types(B.dtype, X.dtype), Xi.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    sw = _as_sqrt_weights(weights, len(B), B.device, dtype).to(dtype)

    b_t, hb_t = B.to(dtype), HB.to(dtype)
    x_t, hx_t = X.to(dtype), HX.to(dtype)
    xi_t = Xi.to(dtype)

    # S_B^+ (HB)^H W Xi via column-normalized SVD of sqrt(w) B.
    bw = b_t * sw[:, None]
    b_norms = bw.norm(dim=0)
    active = b_norms > 1e-14
    idx = active.nonzero(as_tuple=False).reshape(-1)
    bw_a = bw[:, idx] / b_norms[idx][None, :]
    u_b, s_b, vh_b = torch.linalg.svd(bw_a, full_matrices=False)
    r_b = int((s_b > rtol * s_b[0]).sum().item())
    # Gram inverse on active columns: S_B^+ = D^{-1} V S^{-2} V^H D^{-1}
    rhs_b = (hb_t[:, idx] * sw[:, None]).mH @ (xi_t * sw[:, None])
    rhs_b_scaled = rhs_b / b_norms[idx][:, None]
    v_k = vh_b[:r_b, :].mH
    s_k = s_b[:r_b]
    c_b_active = (v_k @ ((v_k.mH @ rhs_b_scaled) / (s_k[:, None] ** 2))) / b_norms[idx][:, None]
    coeff_B = torch.zeros((b_t.shape[1], xi_t.shape[1]), dtype=dtype, device=B.device)
    coeff_B[idx, :] = c_b_active

    # S_X^{-1} (HX)^H W Xi
    xw = x_t * sw[:, None]
    sx = _hermitianize(xw.mH @ xw)
    rhs_x = (hx_t * sw[:, None]).mH @ (xi_t * sw[:, None])
    coeff_X = torch.linalg.solve(sx, rhs_x)

    Theta = b_t @ coeff_B - x_t @ coeff_X
    HTheta = hb_t @ coeff_B - hx_t @ coeff_X

    adj_disc = None
    if HXi is not None:
        hxi_w = HXi.to(dtype) * sw[:, None]
        # Direct form: U_B (U_B^H HXi_w) - U_X (U_X^H HXi_w)
        q_x, _ = torch.linalg.qr(xw, mode="reduced")
        direct_w = u_b[:, :r_b] @ (u_b[:, :r_b].mH @ hxi_w) - q_x @ (q_x.mH @ hxi_w)
        adj_w = Theta * sw[:, None]
        denom = max(float(direct_w.norm().item()), float(adj_w.norm().item()), 1e-30)
        adj_disc = float((direct_w - adj_w).norm().item() / denom)

    return SecondaryBlockResult(
        Theta=Theta,
        HTheta=HTheta,
        coeff_B=coeff_B,
        coeff_X=coeff_X,
        basis_rank=r_b,
        adjoint_discrepancy=adj_disc,
    )


@dataclass(frozen=True)
class VariationalRitzResult:
    """Result of protected Hermitian generalized Ritz in ``V = [X_k, Xi, Theta]``."""

    energies: torch.Tensor  # [n_roots]
    guard_energy: float | None
    coefficients: torch.Tensor  # [n_cols, n_roots] in original V coordinates
    guard_coefficient: torch.Tensor | None
    effective_rank: int
    condition_number: float
    anti_hermitian_defect: float
    raw_nonhermitian_eigs: torch.Tensor | None
    status: str  # "ok" or "unresolved"
    reason: str = "ok"


def solve_inwo_variational_ritz(
    V: torch.Tensor,
    HV: torch.Tensor,
    *,
    n_roots: int,
    n_protected: int,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
    min_boundary_gap: float = 1e-7,
) -> VariationalRitzResult:
    """Solve protected Hermitian Ritz ``K_V C = S_V C E`` in ``V`` (e.g. ``[X_k, Xi, Theta]``).

    Leading ``n_protected`` columns are strictly protected; remaining columns are rank-revealed
    with ``rtol``. Records both Hermitian solution and raw non-Hermitian anti-Hermitian defect.
    """
    dtype = torch.promote_types(V.dtype, HV.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    v_t, hv_t = V.to(dtype), HV.to(dtype)
    sw = _as_sqrt_weights(weights, len(V), V.device, dtype).to(dtype)

    try:
        basis = protect_and_orthonormalize(v_t, n_protected=n_protected, weights=weights, rtol=rtol)
    except ValueError as exc:
        return VariationalRitzResult(
            energies=torch.full((n_roots,), float("nan"), dtype=torch.float64, device=V.device),
            guard_energy=None,
            coefficients=torch.zeros((V.shape[1], n_roots), dtype=dtype, device=V.device),
            guard_coefficient=None,
            effective_rank=0,
            condition_number=float("inf"),
            anti_hermitian_defect=float("nan"),
            raw_nonhermitian_eigs=None,
            status="unresolved",
            reason=str(exc),
        )

    if basis.rank < n_roots:
        return VariationalRitzResult(
            energies=torch.full((n_roots,), float("nan"), dtype=torch.float64, device=V.device),
            guard_energy=None,
            coefficients=torch.zeros((V.shape[1], n_roots), dtype=dtype, device=V.device),
            guard_coefficient=None,
            effective_rank=basis.rank,
            condition_number=basis.condition_number,
            anti_hermitian_defect=float("nan"),
            raw_nonhermitian_eigs=None,
            status="unresolved",
            reason=f"effective_rank={basis.rank} < n_roots={n_roots}",
        )

    # K_raw in orthonormalized basis U = D_w V T_full: U^H (D_w HV T_full)
    hv_u = (hv_t * sw[:, None]) @ basis.raw_transform
    k_raw = basis.U.mH @ hv_u
    k_herm = _hermitianize(k_raw)
    denom = max(float(k_raw.norm().item()), 1.0)
    anti_herm = float((k_raw - k_raw.mH).norm().item() / denom)

    eigs, vecs = torch.linalg.eigh(k_herm)
    vecs = _canonical_sign_fix(vecs)
    coeffs_all = basis.raw_transform @ vecs

    try:
        raw_eigs = torch.linalg.eigvals(k_raw)
        order = torch.argsort(raw_eigs.real)
        raw_eigs = raw_eigs[order]
    except RuntimeError:
        raw_eigs = None

    guard_e = float(eigs[n_roots].item()) if len(eigs) > n_roots else None
    guard_c = coeffs_all[:, n_roots] if len(eigs) > n_roots else None
    status = "ok"
    reason = "ok"
    if guard_e is not None and (guard_e - float(eigs[n_roots - 1].item())) <= min_boundary_gap:
        status = "unresolved"
        reason = f"boundary_gap={guard_e - float(eigs[n_roots - 1].item()):.3e} <= {min_boundary_gap:.1e}"

    return VariationalRitzResult(
        energies=eigs[:n_roots].real.to(torch.float64),
        guard_energy=guard_e,
        coefficients=coeffs_all[:, :n_roots],
        guard_coefficient=guard_c,
        effective_rank=basis.rank,
        condition_number=basis.condition_number,
        anti_hermitian_defect=anti_herm,
        raw_nonhermitian_eigs=raw_eigs,
        status=status,
        reason=reason,
    )


def fold_first_cycle_coefficients(
    D_X: torch.Tensor,
    C_F: torch.Tensor,
    C_ritz: torch.Tensor,
    *,
    coeff_B: torch.Tensor | None = None,
    coeff_X: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless algebraic fold for Cycle 1 starting from ``B_0 = [T, Z^0]``.

    Given ``X_0 = B_0 D_X``, ``Xi = G - B_0 C_F``, and optional
    ``Theta = B_0 coeff_B - X_0 coeff_X = B_0 (coeff_B - D_X coeff_X)``,
    any teacher ``X^+ = X_0 A + Xi L + Theta N`` (where ``C_ritz = [A; L; N]``)
    rewrites identically as ``X^+ = B_0 D^+ + G W^+`` with:
        ``D^+ = D_X A - C_F L + (coeff_B - D_X coeff_X) N``,
        ``W^+ = L``.
    """
    m = D_X.shape[1]
    n_b = D_X.shape[0]
    dtype = torch.promote_types(torch.promote_types(D_X.dtype, C_F.dtype), C_ritz.dtype)
    dx = D_X.to(dtype)
    cf = C_F.to(dtype)
    cr = C_ritz.to(dtype)

    A = cr[:m, :]
    L = cr[m : 2 * m, :]
    D_plus = dx @ A - cf @ L
    if cr.shape[0] > 2 * m:
        if coeff_B is None or coeff_X is None:
            raise ValueError("coeff_B and coeff_X are required when C_ritz includes Theta block")
        N = cr[2 * m : 3 * m, :]
        cb = coeff_B.to(dtype)
        cx = coeff_X.to(dtype)
        if cb.shape[0] != n_b:
            raise ValueError(f"coeff_B rows {cb.shape[0]} != n_B {n_b}")
        D_plus = D_plus + (cb - dx @ cx) @ N
    W_plus = L.clone()
    return D_plus, W_plus


@dataclass
class INWODeployState:
    """Single-group deployable iNWO physical state ``X_k = T D_T + Z^0 D_Z + F_{theta_k} W_k``."""

    D_T: torch.Tensor  # [p, m]
    D_Z: torch.Tensor  # [m_z, m]
    W: torch.Tensor | None  # [m, m] or None for cold anchor-only state
    log_scales: torch.Tensor  # [m]
    model: torch.nn.Module | None = None
    energies_Eh: torch.Tensor | None = None
    cycle: int = 0
    commit_version: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_roots(self) -> int:
        return int(self.D_T.shape[1])

    @property
    def has_neural_columns(self) -> bool:
        return self.model is not None and self.W is not None


@torch.no_grad()
def evaluate_inwo_state(
    state: INWODeployState,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    x: torch.Tensor,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Evaluate physical state columns ``X_k(x) = T D_T + Z^0 D_Z + Q F_theta W``."""
    T_x = ref.lookup_T(x)
    Z_x = anchor.lookup(ref.space, x)
    dtype = torch.promote_types(T_x.dtype, state.D_T.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    out = T_x.to(dtype) @ state.D_T.to(device=x.device, dtype=dtype)
    out = out + Z_x.to(dtype) @ state.D_Z.to(device=x.device, dtype=dtype)
    if state.has_neural_columns:
        assert state.model is not None and state.W is not None
        F_x = _evaluate_model_amplitudes(
            state.model, x, state.log_scales.to(x.device), chunk_size=chunk_size
        )
        core_mask = ref.is_core_mask(x)
        F_x = F_x.masked_fill(core_mask[:, None], 0.0)
        out = out + F_x.to(dtype) @ state.W.to(device=x.device, dtype=dtype)
    return out


@torch.no_grad()
def evaluate_inwo_action(
    state: INWODeployState,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    anchor_cache: AnchorActionCache,
    x: torch.Tensor,
    *,
    method: str = "semistochastic",
    threshold: float = 0.02,
    draws: int = 128,
    generator: torch.Generator | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(X_k(x), HX_k(x))`` with consistent scaling on center and neighbors."""
    T_x = ref.lookup_T(x)
    HT_x = ref.lookup_HT(x)
    Z_x = anchor.lookup(ref.space, x)
    HZ_x, _ = anchor_cache.evaluate(
        H, anchor.keys, anchor.values, x, chunk_size=min(256, chunk_size)
    )
    dtype = torch.promote_types(T_x.dtype, state.D_T.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    dt = state.D_T.to(device=x.device, dtype=dtype)
    dz = state.D_Z.to(device=x.device, dtype=dtype)

    X_x = T_x.to(dtype) @ dt + Z_x.to(dtype) @ dz
    HX_x = HT_x.to(dtype) @ dt + HZ_x.to(dtype) @ dz

    if state.has_neural_columns:
        assert state.model is not None and state.W is not None
        log_sc = state.log_scales.to(x.device)
        q_fam = QProjectedFamily(state.model, ref)
        F_x = q_fam.amplitude(x, log_scale=log_sc[None, :])
        HF_x = apply_operator(
            H,
            q_fam,
            x,
            log_scale=log_sc[None, :],
            method=method,
            threshold=threshold,
            n_draws=draws,
            generator=generator,
            chunk_size=chunk_size,
        )
        w = state.W.to(device=x.device, dtype=dtype)
        X_x = X_x + F_x.to(dtype) @ w
        HX_x = HX_x + HF_x.to(dtype) @ w
    return X_x, HX_x


@torch.no_grad()
def evaluate_inwo_action_pair(
    state: INWODeployState,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    anchor_cache: AnchorActionCache,
    x: torch.Tensor,
    *,
    method: str = "semistochastic",
    threshold: float = 0.02,
    draws: int = 256,
    generator_a: torch.Generator,
    generator_b: torch.Generator,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(X_k(x), HX_k^(1)(x), HX_k^(2)(x))`` with two independent weak-edge streams."""
    T_x = ref.lookup_T(x)
    HT_x = ref.lookup_HT(x)
    Z_x = anchor.lookup(ref.space, x)
    HZ_exact, _ = anchor_cache.evaluate(
        H, anchor.keys, anchor.values, x, chunk_size=min(256, chunk_size)
    )
    HZ_a = HZ_exact
    HZ_b = HZ_exact
    dtype = torch.promote_types(T_x.dtype, state.D_T.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    dt = state.D_T.to(device=x.device, dtype=dtype)
    dz = state.D_Z.to(device=x.device, dtype=dtype)

    X_x = T_x.to(dtype) @ dt + Z_x.to(dtype) @ dz
    HX_a = HT_x.to(dtype) @ dt + HZ_a.to(dtype) @ dz
    HX_b = HT_x.to(dtype) @ dt + HZ_b.to(dtype) @ dz

    if state.has_neural_columns:
        assert state.model is not None and state.W is not None
        log_sc = state.log_scales.to(x.device)
        q_fam = QProjectedFamily(state.model, ref)
        F_x = q_fam.amplitude(x, log_scale=log_sc[None, :])
        if method == "exact":
            hf_ex = apply_operator(
                H,
                q_fam,
                x,
                log_scale=log_sc[None, :],
                method="exact",
                chunk_size=chunk_size,
            )
            HF_a, HF_b = hf_ex, hf_ex
        else:
            HF_a, HF_b = apply_operator_pair(
                H,
                q_fam,
                x,
                log_scale=log_sc[None, :],
                method=method,
                threshold=threshold,
                n_draws=draws,
                generator=generator_a,
                generator2=generator_b,
                chunk_size=chunk_size,
            )
        w = state.W.to(device=x.device, dtype=dtype)
        X_x = X_x + F_x.to(dtype) @ w
        HX_a = HX_a + HF_a.to(dtype) @ w
        HX_b = HX_b + HF_b.to(dtype) @ w
    return X_x, HX_a, HX_b


@dataclass(frozen=True)
class CrossReplicaResidualResult:
    """Full-support two-replica signed squared physical residual estimate (Role C)."""

    signed_res2_Eh2: torch.Tensor  # [m], signed! Never clamped to zero.
    signed_res2_se_Eh2: torch.Tensor  # [m]
    upper_bound_res_mEh: torch.Tensor  # [m], sqrt(max(0, res2 + 1.645 * se)) * 1000
    block_res2_Eh2: float  # signed subspace block residual ||HX - X Lambda||_F^2 / tr(S)
    block_res2_se_Eh2: float
    group_res2_Eh2: torch.Tensor  # [n_groups, m]


def compute_cross_replica_residual(
    X_groups: list[torch.Tensor],
    HX_a_groups: list[torch.Tensor],
    HX_b_groups: list[torch.Tensor],
    weights_groups: list[torch.Tensor],
    frozen_energies_Eh: torch.Tensor,
) -> CrossReplicaResidualResult:
    """Compute signed two-replica cross-residual U-statistic on independent groups.

    For each group g and root i:
        d_i^(a) = HX_i^(a) - E_{B,i} X_i,
        num_{g,i} = sum_x w_x Re[(d_i^(1)(x))^* d_i^(2)(x)],
        den_{g,i} = sum_x w_x |X_i(x)|^2.
    Uses ratio-of-means across groups with leave-one-group-out jackknife SE.
    Never clamps negative squared estimates to zero.
    """
    n_groups = len(X_groups)
    if n_groups < 1:
        raise ValueError("At least one group is required for C residual audit")
    m = X_groups[0].shape[1]
    e_vec = frozen_energies_Eh.to(device=X_groups[0].device, dtype=torch.float64)

    nums = torch.zeros((n_groups, m), dtype=torch.float64)
    dens = torch.zeros((n_groups, m), dtype=torch.float64)
    b_nums = torch.zeros(n_groups, dtype=torch.float64)
    b_dens = torch.zeros(n_groups, dtype=torch.float64)

    for g in range(n_groups):
        xg = X_groups[g]
        ha = HX_a_groups[g]
        hb = HX_b_groups[g]
        wg = weights_groups[g].to(device=xg.device, dtype=torch.float64)
        da = ha - xg * e_vec[None, :]
        db = hb - xg * e_vec[None, :]
        cross = (da.conj() * db).real.to(torch.float64)
        norm2 = (xg.conj() * xg).real.to(torch.float64)
        nums[g] = (wg[:, None] * cross).sum(dim=0).cpu()
        dens[g] = (wg[:, None] * norm2).sum(dim=0).cpu()
        b_nums[g] = nums[g].sum()
        b_dens[g] = dens[g].sum()

    res2 = nums.sum(dim=0) / dens.sum(dim=0).clamp_min(1e-30)
    b_res2 = float((b_nums.sum() / b_dens.sum().clamp_min(1e-30)).item())
    group_res2 = nums / dens.clamp_min(1e-30)

    if n_groups >= 2:
        tot_n, tot_d = nums.sum(dim=0), dens.sum(dim=0)
        jack = torch.stack(
            [(tot_n - nums[g]) / (tot_d - dens[g]).clamp_min(1e-30) for g in range(n_groups)],
            dim=0,
        )
        se = jack.std(dim=0, unbiased=False) * ((n_groups - 1) ** 0.5)
        bt_n, bt_d = b_nums.sum(), b_dens.sum()
        b_jack = torch.stack(
            [(bt_n - b_nums[g]) / (bt_d - b_dens[g]).clamp_min(1e-30) for g in range(n_groups)]
        )
        b_se = float((b_jack.std(unbiased=False) * ((n_groups - 1) ** 0.5)).item())
    else:
        se = torch.full((m,), float("nan"), dtype=torch.float64)
        b_se = float("nan")

    ub_arg = (res2 + 1.6448536269514722 * torch.nan_to_num(se, nan=0.0)).clamp_min(0.0)
    ub_mEh = ub_arg.sqrt() * 1000.0

    return CrossReplicaResidualResult(
        signed_res2_Eh2=res2,
        signed_res2_se_Eh2=se,
        upper_bound_res_mEh=ub_mEh,
        block_res2_Eh2=b_res2,
        block_res2_se_Eh2=b_se,
        group_res2_Eh2=group_res2,
    )


@dataclass(frozen=True)
class ResidualCouplingResult:
    """Direct residual-correction coupling ``J = R_0^H W Xi`` and whitened singular values."""

    J: torch.Tensor  # [m_roots, m_corr]
    S_xi: torch.Tensor  # [m_corr, m_corr]
    s_xi_evals: torch.Tensor
    effective_rank: int
    stable_rank: float
    whitened_singular_values: torch.Tensor
    per_root_coupling: torch.Tensor  # [m_roots] norm of row i of J S_xi^{-1/2}
    excited_cluster_coupling: float


def compute_residual_coupling(
    R0: torch.Tensor,
    Xi: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
) -> ResidualCouplingResult:
    """Compute direct residual-correction coupling ``J = R_0^H W Xi`` and ``J S_{Xi,Xi}^{-1/2}``.

    Requires only ``R_0 = H X_0 - X_0 E_0`` and projected center amplitudes ``Xi = (I - P_0) F``
    (zero ``HF`` evaluations). Supports real FP64 and complex128.
    """
    dtype = torch.promote_types(R0.dtype, Xi.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    sw = _as_sqrt_weights(weights, len(R0), R0.device, dtype).to(dtype)
    rw = R0.to(dtype) * sw[:, None]
    xw = Xi.to(dtype) * sw[:, None]

    J = rw.mH @ xw
    S_xi = _hermitianize(xw.mH @ xw)
    evals, evecs = torch.linalg.eigh(S_xi)
    evals_real = evals.real.to(torch.float64)
    max_ev = float(evals_real.max().item()) if len(evals_real) > 0 else 0.0
    if max_ev <= 1e-30:
        m_r = R0.shape[1]
        return ResidualCouplingResult(
            J=J,
            S_xi=S_xi,
            s_xi_evals=evals_real,
            effective_rank=0,
            stable_rank=0.0,
            whitened_singular_values=torch.zeros(0, dtype=torch.float64, device=R0.device),
            per_root_coupling=torch.zeros(m_r, dtype=torch.float64, device=R0.device),
            excited_cluster_coupling=0.0,
        )

    keep_mask = evals_real > (rtol * max_ev)
    eff_rank = int(keep_mask.sum().item())
    stable_rank = float((evals_real.clamp_min(0.0).sum() / max_ev).item())

    ev_k = evals_real[keep_mask]
    vec_k = evecs[:, keep_mask]
    inv_sqrt = vec_k @ (ev_k.rsqrt().to(dtype)[:, None] * vec_k.mH)
    J_white = J @ inv_sqrt
    sv = torch.linalg.svdvals(J_white).real.to(torch.float64)
    per_root = J_white.norm(dim=1).real.to(torch.float64)
    exc_cpl = float(J_white[1:, :].norm().real.item()) if R0.shape[1] > 1 else 0.0
    return ResidualCouplingResult(
        J=J,
        S_xi=S_xi,
        s_xi_evals=evals_real,
        effective_rank=eff_rank,
        stable_rank=stable_rank,
        whitened_singular_values=sv,
        per_root_coupling=per_root,
        excited_cluster_coupling=exc_cpl,
    )


def _panel_generalized_metrics(
    S: torch.Tensor, K: torch.Tensor, *, excited_indices: tuple[int, ...]
) -> tuple[float, float, float, torch.Tensor]:
    """Return ``(trace_Eh, exc_trace_Eh, E0_Eh, rayleigh_Eh)`` from merged ``(S, K)``."""
    s_h = _hermitianize(S)
    k_h = _hermitianize(K)
    ev = torch.linalg.eigvalsh(s_h).real
    if float(ev.min().item()) <= 1e-12 * max(float(ev.max().item()), 1e-30):
        raise ValueError("rank-deficient Gram matrix in paired validation")
    trace_val = float(torch.trace(torch.linalg.solve(s_h, k_h)).real.item())
    rayleigh = (k_h.diagonal().real / s_h.diagonal().real.clamp_min(1e-30)).to(torch.float64)
    e0 = float(rayleigh[0].item())
    if len(excited_indices) > 0:
        idx = list(excited_indices)
        s_ex = s_h[idx][:, idx]
        k_ex = k_h[idx][:, idx]
        exc_trace = float(torch.trace(torch.linalg.solve(s_ex, k_ex)).real.item())
    else:
        exc_trace = 0.0
    return trace_val, exc_trace, e0, rayleigh


@dataclass(frozen=True)
class PairedValidationResult:
    """Same-panel paired validation comparing ``old``, ``teacher``, and ``student``."""

    status: str  # "ok" or "unresolved"
    reason: str
    n_groups: int
    L_trace_mEh: float
    L_trace_se_mEh: float
    L_trace_lcb95_mEh: float
    N_trace_mEh: float
    N_trace_se_mEh: float
    N_trace_lcb95_mEh: float
    D_trace_070_mEh: float
    D_trace_070_se_mEh: float
    D_trace_070_lcb95_mEh: float
    D_trace_060_lcb95_mEh: float
    L_exc_mEh: float
    L_exc_se_mEh: float
    L_exc_lcb95_mEh: float
    N_exc_mEh: float
    N_exc_se_mEh: float
    N_exc_lcb95_mEh: float
    D_exc_070_mEh: float
    D_exc_070_lcb95_mEh: float
    gs_drift_mEh: float
    gs_drift_se_mEh: float
    gs_drift_ucb95_mEh: float
    old_rayleigh_Eh: list[float]
    teacher_rayleigh_Eh: list[float]
    student_rayleigh_Eh: list[float]


def evaluate_paired_validation_groups(
    old_groups: list[tuple[torch.Tensor, torch.Tensor]],
    teacher_groups: list[tuple[torch.Tensor, torch.Tensor]],
    student_groups: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    excited_indices: tuple[int, ...] | None = None,
    keep_fraction: float = 0.70,
    old_keep_fraction: float = 0.60,
    z_one_sided: float = 1.6448536269514722,
) -> PairedValidationResult:
    """Evaluate same-panel paired ``L, N, D`` and leave-one-group-out jackknife SEs.

    All three lists must contain per-group ``(S_g, K_g)`` evaluated on the exact same frozen
    centers and shared group weak-edge RNG streams. Never reads any ``train_ritz`` value.
    """
    n_g = len(old_groups)
    if n_g < 1 or len(teacher_groups) != n_g or len(student_groups) != n_g:
        raise ValueError("old, teacher, and student must have identical group counts >= 1")
    m = old_groups[0][0].shape[0]
    exc_idx = tuple(range(1, m)) if excited_indices is None else tuple(excited_indices)

    def _sum_sk(grps: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        return sum(g[0] for g in grps), sum(g[1] for g in grps)

    so, ko = _sum_sk(old_groups)
    st, kt = _sum_sk(teacher_groups)
    ss, ks = _sum_sk(student_groups)

    try:
        tr_o, ex_o, e0_o, r_o = _panel_generalized_metrics(so, ko, excited_indices=exc_idx)
        tr_t, ex_t, _, r_t = _panel_generalized_metrics(st, kt, excited_indices=exc_idx)
        tr_s, ex_s, e0_s, r_s = _panel_generalized_metrics(ss, ks, excited_indices=exc_idx)
    except ValueError as exc:
        nan_list = [float("nan")] * m
        return PairedValidationResult(
            status="unresolved",
            reason=str(exc),
            n_groups=n_g,
            L_trace_mEh=0.0,
            L_trace_se_mEh=float("nan"),
            L_trace_lcb95_mEh=float("nan"),
            N_trace_mEh=0.0,
            N_trace_se_mEh=float("nan"),
            N_trace_lcb95_mEh=float("nan"),
            D_trace_070_mEh=0.0,
            D_trace_070_se_mEh=float("nan"),
            D_trace_070_lcb95_mEh=float("nan"),
            D_trace_060_lcb95_mEh=float("nan"),
            L_exc_mEh=0.0,
            L_exc_se_mEh=float("nan"),
            L_exc_lcb95_mEh=float("nan"),
            N_exc_mEh=0.0,
            N_exc_se_mEh=float("nan"),
            N_exc_lcb95_mEh=float("nan"),
            D_exc_070_mEh=0.0,
            D_exc_070_lcb95_mEh=float("nan"),
            gs_drift_mEh=0.0,
            gs_drift_se_mEh=float("nan"),
            gs_drift_ucb95_mEh=float("nan"),
            old_rayleigh_Eh=nan_list,
            teacher_rayleigh_Eh=nan_list,
            student_rayleigh_Eh=nan_list,
        )

    L_tr = 1000.0 * (tr_o - tr_t)
    N_tr = 1000.0 * (tr_o - tr_s)
    D_tr_070 = N_tr - keep_fraction * L_tr
    D_tr_060 = N_tr - old_keep_fraction * L_tr
    L_ex = 1000.0 * (ex_o - ex_t)
    N_ex = 1000.0 * (ex_o - ex_s)
    D_ex_070 = N_ex - keep_fraction * L_ex
    gs_dr = 1000.0 * (e0_s - e0_o)

    if n_g >= 2:
        loo_vals = []
        for g in range(n_g):
            try:
                lo_tr_o, lo_ex_o, lo_e0_o, _ = _panel_generalized_metrics(
                    so - old_groups[g][0], ko - old_groups[g][1], excited_indices=exc_idx
                )
                lo_tr_t, lo_ex_t, _, _ = _panel_generalized_metrics(
                    st - teacher_groups[g][0], kt - teacher_groups[g][1], excited_indices=exc_idx
                )
                lo_tr_s, lo_ex_s, lo_e0_s, _ = _panel_generalized_metrics(
                    ss - student_groups[g][0], ks - student_groups[g][1], excited_indices=exc_idx
                )
            except ValueError as exc:
                return PairedValidationResult(
                    status="unresolved",
                    reason=f"jackknife_group_{g}:{exc}",
                    n_groups=n_g,
                    L_trace_mEh=L_tr,
                    L_trace_se_mEh=float("nan"),
                    L_trace_lcb95_mEh=float("nan"),
                    N_trace_mEh=N_tr,
                    N_trace_se_mEh=float("nan"),
                    N_trace_lcb95_mEh=float("nan"),
                    D_trace_070_mEh=D_tr_070,
                    D_trace_070_se_mEh=float("nan"),
                    D_trace_070_lcb95_mEh=float("nan"),
                    D_trace_060_lcb95_mEh=float("nan"),
                    L_exc_mEh=L_ex,
                    L_exc_se_mEh=float("nan"),
                    L_exc_lcb95_mEh=float("nan"),
                    N_exc_mEh=N_ex,
                    N_exc_se_mEh=float("nan"),
                    N_exc_lcb95_mEh=float("nan"),
                    D_exc_070_mEh=D_ex_070,
                    D_exc_070_lcb95_mEh=float("nan"),
                    gs_drift_mEh=gs_dr,
                    gs_drift_se_mEh=float("nan"),
                    gs_drift_ucb95_mEh=float("nan"),
                    old_rayleigh_Eh=r_o.cpu().tolist(),
                    teacher_rayleigh_Eh=r_t.cpu().tolist(),
                    student_rayleigh_Eh=r_s.cpu().tolist(),
                )
            l_tr = 1000.0 * (lo_tr_o - lo_tr_t)
            n_tr = 1000.0 * (lo_tr_o - lo_tr_s)
            l_ex = 1000.0 * (lo_ex_o - lo_ex_t)
            n_ex = 1000.0 * (lo_ex_o - lo_ex_s)
            loo_vals.append(
                [
                    l_tr,
                    n_tr,
                    n_tr - keep_fraction * l_tr,
                    n_tr - old_keep_fraction * l_tr,
                    l_ex,
                    n_ex,
                    n_ex - keep_fraction * l_ex,
                    1000.0 * (lo_e0_s - lo_e0_o),
                ]
            )
        arr = torch.tensor(loo_vals, dtype=torch.float64)
        ses = (arr.std(dim=0, unbiased=False) * ((n_g - 1) ** 0.5)).tolist()
    else:
        ses = [0.0] * 8

    return PairedValidationResult(
        status="ok",
        reason="ok",
        n_groups=n_g,
        L_trace_mEh=L_tr,
        L_trace_se_mEh=ses[0],
        L_trace_lcb95_mEh=L_tr - z_one_sided * ses[0],
        N_trace_mEh=N_tr,
        N_trace_se_mEh=ses[1],
        N_trace_lcb95_mEh=N_tr - z_one_sided * ses[1],
        D_trace_070_mEh=D_tr_070,
        D_trace_070_se_mEh=ses[2],
        D_trace_070_lcb95_mEh=D_tr_070 - z_one_sided * ses[2],
        D_trace_060_lcb95_mEh=D_tr_060 - z_one_sided * ses[3],
        L_exc_mEh=L_ex,
        L_exc_se_mEh=ses[4],
        L_exc_lcb95_mEh=L_ex - z_one_sided * ses[4],
        N_exc_mEh=N_ex,
        N_exc_se_mEh=ses[5],
        N_exc_lcb95_mEh=N_ex - z_one_sided * ses[5],
        D_exc_070_mEh=D_ex_070,
        D_exc_070_lcb95_mEh=D_ex_070 - z_one_sided * ses[6],
        gs_drift_mEh=gs_dr,
        gs_drift_se_mEh=ses[7],
        gs_drift_ucb95_mEh=gs_dr + z_one_sided * ses[7],
        old_rayleigh_Eh=r_o.cpu().tolist(),
        teacher_rayleigh_Eh=r_t.cpu().tolist(),
        student_rayleigh_Eh=r_s.cpu().tolist(),
    )


def physical_subspace_angles(
    c1: Any,
    c2: Any,
    metric: Any,
    m: int,
    *,
    rank_tol: float = 1e-12,
) -> dict[str, float]:
    """Compute metric-weighted minimum cos^2 principal angles for gs, exc, and all slices.

    Slices the target physical columns BEFORE whitening each subspace separately, preventing
    spurious zero overlaps caused by arbitrary Gram-eigenvalue ordering when whitening all
    ``m`` columns jointly and slicing afterward. Supports real FP64 and complex128.
    """
    a1 = c1.detach().cpu().numpy() if hasattr(c1, "detach") else np.asarray(c1)
    a2 = c2.detach().cpu().numpy() if hasattr(c2, "detach") else np.asarray(c2)
    sm = metric.detach().cpu().numpy() if hasattr(metric, "detach") else np.asarray(metric)
    if a1.ndim != 2 or a2.ndim != 2 or a1.shape != a2.shape:
        raise ValueError(f"c1 and c2 must have identical 2D shapes, got {a1.shape} vs {a2.shape}")
    if a1.shape[1] < m or m < 2:
        raise ValueError(f"Expected c1.shape[1] >= m >= 2, got shape={a1.shape}, m={m}")
    if sm.shape != (a1.shape[0], a1.shape[0]):
        raise ValueError(f"metric shape {sm.shape} incompatible with column rows {a1.shape[0]}")
    if not (np.isfinite(a1).all() and np.isfinite(a2).all() and np.isfinite(sm).all()):
        raise ValueError("non-finite inputs to physical_subspace_angles")
    sm_h = 0.5 * (sm + sm.conj().T)

    def _check_slice(cols: np.ndarray, name: str) -> None:
        g = cols.conj().T @ sm_h @ cols
        g = 0.5 * (g + g.conj().T)
        ev = np.linalg.eigvalsh(g)
        if not np.isfinite(ev).all() or float(ev[-1]) <= 1e-30:
            raise ValueError(f"unresolved rank in {name}: zero/non-finite Gram")
        if float(ev[0]) <= float(rank_tol) * float(ev[-1]):
            raise ValueError(
                f"unresolved rank in {name}: min_eig/max_eig={float(ev[0] / ev[-1]):.3e}"
            )

    out: dict[str, float] = {}
    for key, sl in (("gs", slice(0, 1)), ("exc", slice(1, m)), ("all", slice(0, m))):
        _check_slice(a1[:, sl], f"c1[{key}]")
        _check_slice(a2[:, sl], f"c2[{key}]")
        val = float(subspace_overlap_cos2(a1[:, sl], a2[:, sl], sm_h, rank_tol=rank_tol))
        if not np.isfinite(val):
            raise ValueError(f"non-finite principal angle in {key}")
        out[key] = val
    return out


@torch.no_grad()
def draw_fixed_quota_full_support_panel(
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    n_outer: int,
    gen: torch.Generator,
    device: torch.device,
    *,
    anchor_fraction: float = 0.80,
    return_diagnostics: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Draw a full-support fixed-quota stratified panel (exact core + anchor/uniform outer).

    Uses exact pre-draw integer quotas ``(n_anc, n_uni)`` with replacement. Any random draw
    hitting the core contributes zero weight (dropped without renormalizing by surviving
    count), while deterministic core rows enter exactly once with weight ``1.0``.
    On every surviving non-core draw ``x``:
        ``w(x) = 1.0 / (n_anc * p_anc(x) + n_uni / D_sector)``.
    Duplicate rows are merged by summing their weights, preserving exact unbiasedness for
    all non-core sums ``E[sum_r w(x_r) f(x_r) 1_out(x_r)] = sum_{x in out} f(x)``.
    """
    n_tot = int(n_outer)
    if n_tot <= 0:
        raise ValueError(f"n_outer must be positive, got {n_outer}")
    frac = float(anchor_fraction)
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"anchor_fraction must lie in [0, 1], got {frac}")

    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(device)
    n_core = len(core_rows)
    anc_keys = anchor.keys.cpu()
    dim = int(ref.space.index.dimension)

    has_anchor = len(anc_keys) > 0 and frac > 0.0
    if has_anchor:
        anc_mass = anchor.values.detach().abs().square().sum(dim=-1).double().cpu()
        mass_sum = float(anc_mass.sum().item())
        if mass_sum <= 1e-30:
            has_anchor = False
        else:
            anc_prob = anc_mass / mass_sum

    if not has_anchor:
        n_anc = 0
        n_uni = n_tot
    elif frac >= 1.0:
        n_anc = n_tot
        n_uni = 0
    else:
        n_anc = int(round(frac * n_tot))
        n_anc = min(max(0, n_anc), n_tot - 1)
        n_uni = n_tot - n_anc

    key_parts: list[torch.Tensor] = []
    if n_anc > 0:
        a_idx = torch.multinomial(anc_prob, n_anc, replacement=True, generator=gen)
        key_parts.append(anc_keys[a_idx])
    if n_uni > 0:
        key_parts.append(torch.randint(0, dim, (n_uni,), dtype=torch.int64, generator=gen))
    drawn_keys = torch.cat(key_parts, dim=0)

    outer_rows = ref.space.index.unrank(drawn_keys).to(device)
    is_core = ref.is_core_mask(outer_rows)
    n_core_hits = int(is_core.sum().item())
    keep = ~is_core
    outer_rows = outer_rows[keep]
    outer_keys = drawn_keys[keep.cpu()]

    if len(outer_keys) > 0:
        if has_anchor and n_anc > 0:
            pos = torch.searchsorted(anc_keys, outer_keys).clamp_max(len(anc_keys) - 1)
            in_anc = anc_keys[pos] == outer_keys
            p_anc = torch.where(in_anc, anc_prob[pos], torch.zeros_like(anc_prob[pos]))
            n_in_anc = int(in_anc.sum().item())
        else:
            p_anc = torch.zeros(len(outer_keys), dtype=torch.float64)
            n_in_anc = 0
        density = float(n_anc) * p_anc + float(n_uni) / float(dim)
        w_outer = (1.0 / density.clamp_min(1e-300)).to(device=device, dtype=torch.float64)
        n_out_anc = int(len(outer_keys) - n_in_anc)
        x_all = torch.cat((core_rows, outer_rows), dim=0)
        w_all = torch.cat((torch.ones(n_core, dtype=torch.float64, device=device), w_outer), dim=0)
    else:
        n_in_anc = 0
        n_out_anc = 0
        x_all = core_rows
        w_all = torch.ones(n_core, dtype=torch.float64, device=device)

    uniq, inv = torch.unique(x_all, dim=0, return_inverse=True, sorted=True)
    w_sum = torch.zeros(len(uniq), dtype=torch.float64, device=device)
    w_sum.index_add_(0, inv, w_all)

    if return_diagnostics:
        diag = {
            "n_outer_requested": n_tot,
            "n_anc_quota": n_anc,
            "n_uni_quota": n_uni,
            "n_core": n_core,
            "n_core_hits": n_core_hits,
            "n_surviving_outer_draws": int(len(outer_keys)),
            "n_unique_total": int(len(uniq)),
            "n_unique_outer": int(len(uniq) - n_core),
            "in_anchor_draws": n_in_anc,
            "outside_anchor_draws": n_out_anc,
            "max_weight": float(w_sum.max().item()) if len(w_sum) else 0.0,
        }
        return uniq, w_sum, diag
    return uniq, w_sum
