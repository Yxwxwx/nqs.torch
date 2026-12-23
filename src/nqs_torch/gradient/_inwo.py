"""Projected amplitude Jacobian, two-stage nested force, and arbitrary-RHS MinSR for iNWO.

Implements Section 3.3 & Section 2.4 of the iNWO Phase 4 specification:
  - Duplicate-row compression preserving exact normal equations.
  - Weighted projected design A = M^{1/2} Q D_w J via two thin matmuls (no B x B projector).
  - Realification of complex amplitudes (real rows stacked above imaginary rows).
  - Conditionally unbiased two-stage nested force (metric on b_J, linear source on b_H).
  - Woodbury dual / primal linear solver for arbitrary RHS with relative-residual guard.
  - Fixed-capacity student distillation linear + MinSR step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jacobian_rows
from nqs_torch.gradient._nwo import eval_scaled_amplitudes, realify_jacobian, realify_residual


def merge_duplicate_rows(
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    weighted_values: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Compress duplicate configurations ``x`` by summing weights and weight-averaging values.

    Preserves deterministic sorted unique row order so ``B``, ``J``, and ``h`` enter the
    weighted projector in identical order.
    """
    if len(x) == 0:
        return x, weights, weighted_values
    uniq, inv = torch.unique(x, dim=0, return_inverse=True, sorted=True)
    n_u = len(uniq)
    w_in = weights.to(dtype=torch.float64)
    w_sum = torch.zeros(n_u, dtype=torch.float64, device=x.device)
    w_sum.index_add_(0, inv, w_in)

    merged_vals: list[torch.Tensor] = []
    for val in weighted_values:
        v_dtype = torch.complex128 if val.is_complex() else torch.float64
        v_t = val.to(device=x.device, dtype=v_dtype)
        tail = v_t.shape[1:]
        acc = torch.zeros((n_u, *tail), dtype=v_dtype, device=x.device)
        w_b = w_in.to(v_dtype).reshape((-1,) + (1,) * len(tail))
        acc.index_add_(0, inv, v_t * w_b)
        denom = w_sum.clamp_min(1e-30).to(v_dtype).reshape((-1,) + (1,) * len(tail))
        merged_vals.append(acc / denom)
    return uniq, w_sum, tuple(merged_vals)


def _weighted_projector_basis(
    basis_B: torch.Tensor,
    sqrt_w: torch.Tensor,
    *,
    rtol: float = 1e-9,
) -> torch.Tensor:
    """Return thin orthonormal basis ``U_tilde`` spanning ``diag(sqrt_w) B``."""
    dtype = torch.complex128 if basis_B.is_complex() else torch.float64
    bw = basis_B.to(dtype) * sqrt_w.to(dtype)[:, None]
    norms = bw.norm(dim=0)
    active = norms > 1e-14
    if not bool(active.any()):
        return torch.empty((len(basis_B), 0), dtype=dtype, device=basis_B.device)
    bw_a = bw[:, active] / norms[active][None, :]
    u, s, _ = torch.linalg.svd(bw_a, full_matrices=False)
    keep = int((s > rtol * s[0]).sum().item())
    return u[:, :keep]


def _apply_thin_project(u: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    if u.shape[1] == 0:
        return mat
    return mat - u @ (u.mH @ mat)


@dataclass(frozen=True)
class INWOProjectedSystem:
    """Realified projected amplitude design ``A_real`` and RHS for a single head."""

    A_real: torch.Tensor  # [R_real, P]
    g_real: torch.Tensor  # [P], positive update direction rhs: (A^T A + lambda I) d = g
    y_same_panel: torch.Tensor | None  # [R_real] if same-panel (g = A^T y), else None
    trace_gram: float
    n_params: int
    n_rows: int
    is_complex: bool


def inwo_projected_design_and_force(
    model_head: torch.nn.Module,
    x: torch.Tensor,
    basis_B: torch.Tensor,
    h_src: torch.Tensor,
    M_diag: torch.Tensor,
    weights: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scale: torch.Tensor | float,
    layout: RealParameterLayout,
    *,
    source_multiplier: torch.Tensor | None = None,
    chunk_size: int = 256,
    force_complex: bool = False,
    rtol: float = 1e-9,
) -> INWOProjectedSystem:
    """Build projected design ``A = M^{1/2} Q D_w J`` and positive-step force ``g`` for one head.

    When ``source_multiplier`` is ``None`` (same-panel):
        ``y = -M^{-1/2}(M xi_tilde + D_w h_src)``, ``g = A_R^T y_R``.
    When ``source_multiplier`` is provided (two-stage nested common-projector):
        ``K = A_R^T A_R`` and ``-J_proj^H M xi_tilde`` use the full ``b_J`` pool, while
        only the linear source term ``-J_proj^H (D_w h_src * source_multiplier)`` is thinned
        to the ``b_H`` subsample (with exact core rows carrying multiplier 1.0).
    """
    n_rows = len(x)
    n_params = layout.n_parameters
    w = weights.to(device=x.device, dtype=torch.float64)
    if float(w.min().item()) <= 0.0:
        raise ValueError("inwo_projected_design_and_force requires strictly positive weights")
    m_d = M_diag.to(device=x.device, dtype=torch.float64)
    if float(m_d.min().item()) <= 0.0:
        raise ValueError("M_diag must be strictly positive")
    sqrt_w = w.sqrt()
    sqrt_m = m_d.sqrt()

    ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)
    if len(ext_idx) == 0:
        is_c = bool(force_complex or basis_B.is_complex() or h_src.is_complex())
        r_real = n_rows * (2 if is_c else 1)
        return INWOProjectedSystem(
            A_real=torch.zeros((r_real, n_params), dtype=torch.float64, device=x.device),
            g_real=torch.zeros(n_params, dtype=torch.float64, device=x.device),
            y_same_panel=torch.zeros(r_real, dtype=torch.float64, device=x.device)
            if source_multiplier is None
            else None,
            trace_gram=0.0,
            n_params=n_params,
            n_rows=n_rows,
            is_complex=is_c,
        )

    x_ext = x[ext_idx]

    def _eval_chunk(rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(model_head, rows, log_scale)

    def _func_eval(mod: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(mod, rows, log_scale)

    with torch.no_grad():
        f_ext = torch.cat(
            [_eval_chunk(chunk) for chunk in x_ext.split(max(1, int(chunk_size)))], dim=0
        ).reshape(-1)

    j_ext = (
        parameter_jacobian_rows(
            _eval_chunk,
            x_ext,
            layout,
            chunk_size=max(1, int(chunk_size)),
            functional_eval=_func_eval,
        )
        .detach()
        .reshape(len(ext_idx), n_params)
    )

    is_c = bool(force_complex or j_ext.is_complex() or basis_B.is_complex() or h_src.is_complex())
    dtype = torch.complex128 if is_c else torch.float64

    f_full = torch.zeros(n_rows, dtype=dtype, device=x.device)
    f_full[ext_idx] = f_ext.to(dtype)

    j_full = torch.zeros((n_rows, n_params), dtype=dtype, device=x.device)
    j_full[ext_idx] = j_ext.to(dtype)

    sw_t = sqrt_w.to(dtype)
    sm_t = sqrt_m.to(dtype)
    m_t = m_d.to(dtype)

    u_tilde = _weighted_projector_basis(basis_B.to(dtype), sqrt_w, rtol=rtol)
    # Q D_w f and Q D_w J via thin matmuls (no B x B projector).
    xi_tilde = _apply_thin_project(u_tilde, sw_t * f_full)
    qj = _apply_thin_project(u_tilde, sw_t[:, None] * j_full)

    A_c = sm_t[:, None] * qj
    A_real = realify_jacobian(A_c, force_complex=is_c)
    trace_gram = float(A_real.square().sum().item())

    h_t = h_src.to(device=x.device, dtype=dtype).reshape(-1)
    if source_multiplier is None:
        # Same-panel: y = -M^{-1/2}(M xi_tilde + D_w h_src).
        # Note: A^H y = -(Q D_w J)^H (M xi_tilde + D_w h_src), Q adjoint is inside A^H.
        y_c = -(m_t * xi_tilde + sw_t * h_t) / sm_t
        y_real = realify_residual(y_c)
        g_real = A_real.T @ y_real
        return INWOProjectedSystem(
            A_real=A_real,
            g_real=g_real,
            y_same_panel=y_real,
            trace_gram=trace_gram,
            n_params=n_params,
            n_rows=n_rows,
            is_complex=is_c,
        )

    # Nested two-stage common-projector force:
    # known part uses full b_J pool; linear source part uses b_H multiplier.
    mult = source_multiplier.to(device=x.device, dtype=torch.float64).reshape(-1)
    if len(mult) != n_rows:
        raise ValueError(f"source_multiplier length {len(mult)} != n_rows {n_rows}")
    rhs_known = -(m_t * xi_tilde)
    rhs_source = -(sw_t * h_t * mult.to(dtype))
    total_cot = rhs_known + rhs_source
    # Re(qj^H total_cot) == realify(qj)^T realify(total_cot)
    g_real = (qj.conj().T @ total_cot).real.to(torch.float64)
    return INWOProjectedSystem(
        A_real=A_real,
        g_real=g_real,
        y_same_panel=None,
        trace_gram=trace_gram,
        n_params=n_params,
        n_rows=n_rows,
        is_complex=is_c,
    )


@dataclass(frozen=True)
class INWOLinearStepResult:
    """Solution ``d`` of ``(A^T A + ridge * I) d = g`` with numerical residual diagnostics."""

    step: torch.Tensor  # [P] FP64
    ridge: float
    rel_residual: float
    solver_path: str
    step_norm: float


def solve_inwo_linear_step(
    A_real: torch.Tensor,
    g_real: torch.Tensor,
    *,
    ridge: float,
    y_same_panel: torch.Tensor | None = None,
    residual_tol: float = 1e-6,
) -> INWOLinearStepResult:
    """Solve ``(A^T A + ridge * I) d = g`` via dual MinSR, Woodbury arbitrary-RHS, or primal.

    Verifies the primal relative residual ``||(A^T A + ridge I) d - g|| / ||g||`` and
    automatically falls back to primal/CG if small-ridge cancellation occurs in Woodbury.
    """
    r_rows, n_params = A_real.shape
    lam = float(ridge)
    if lam <= 0.0:
        raise ValueError(f"ridge must be strictly positive, got {lam}")
    g = g_real.to(dtype=torch.float64)
    g_norm = float(g.norm().item())
    if g_norm == 0.0 or n_params == 0:
        z = torch.zeros_like(g)
        return INWOLinearStepResult(
            step=z, ridge=lam, rel_residual=0.0, solver_path="zero", step_norm=0.0
        )

    def _rel_res(d_vec: torch.Tensor) -> float:
        lhs = A_real.T @ (A_real @ d_vec) + lam * d_vec
        return float((lhs - g).norm().item() / max(g_norm, 1e-30))

    if r_rows < n_params:
        k_dual = A_real @ A_real.T
        k_dual.diagonal().add_(lam)
        if y_same_panel is not None:
            d = A_real.T @ torch.linalg.solve(k_dual, y_same_panel.to(torch.float64))
            rel = _rel_res(d)
            if rel <= residual_tol:
                return INWOLinearStepResult(
                    step=d,
                    ridge=lam,
                    rel_residual=rel,
                    solver_path="dual_same_panel",
                    step_norm=float(d.norm().item()),
                )
        else:
            # Woodbury identity for arbitrary RHS g: d = (g - A^T (A A^T + lam I)^{-1} A g) / lam
            ag = A_real @ g
            sol = torch.linalg.solve(k_dual, ag)
            d = (g - A_real.T @ sol) / lam
            rel = _rel_res(d)
            if rel <= residual_tol:
                return INWOLinearStepResult(
                    step=d,
                    ridge=lam,
                    rel_residual=rel,
                    solver_path="woodbury_dual",
                    step_norm=float(d.norm().item()),
                )

    # Primal fallback (or when r_rows >= n_params) or CG if P is large.
    if n_params <= 4096:
        k_primal = A_real.T @ A_real
        k_primal.diagonal().add_(lam)
        d = torch.linalg.solve(k_primal, g)
        return INWOLinearStepResult(
            step=d,
            ridge=lam,
            rel_residual=_rel_res(d),
            solver_path="primal_direct",
            step_norm=float(d.norm().item()),
        )

    # Matrix-free CG fallback for large P when Woodbury had cancellation.
    d = torch.zeros_like(g)
    r = g.clone()
    p = r.clone()
    rs_old = float((r @ r).item())
    for _ in range(min(200, n_params)):
        ap = A_real.T @ (A_real @ p) + lam * p
        denom = float((p @ ap).item())
        if denom <= 1e-30:
            break
        alpha = rs_old / denom
        d = d + alpha * p
        r = r - alpha * ap
        rs_new = float((r @ r).item())
        if (rs_new**0.5) <= residual_tol * g_norm:
            break
        p = r + (rs_new / max(rs_old, 1e-30)) * p
        rs_old = rs_new
    return INWOLinearStepResult(
        step=d,
        ridge=lam,
        rel_residual=_rel_res(d),
        solver_path="cg_fallback",
        step_norm=float(d.norm().item()),
    )


def solve_distill_linear_coefficients(
    B0: torch.Tensor,
    F_student: torch.Tensor,
    X_teacher: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    rtol: float = 1e-9,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Solve ``min_{D, W} ||D_w (B0 D + F_student W - X_teacher)||_F^2`` via rank-checked SVD."""
    dtype = torch.promote_types(torch.promote_types(B0.dtype, F_student.dtype), X_teacher.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    n_rows = len(B0)
    sw = (
        torch.ones(n_rows, dtype=torch.float64, device=B0.device)
        if weights is None
        else weights.to(device=B0.device, dtype=torch.float64).sqrt()
    ).to(dtype)

    n_b0 = B0.shape[1]
    n_f = F_student.shape[1]
    mat = torch.cat((B0.to(dtype), F_student.to(dtype)), dim=1) * sw[:, None]
    rhs = X_teacher.to(dtype) * sw[:, None]

    col_norms = mat.norm(dim=0)
    active = col_norms > 1e-14
    coeff = torch.zeros((n_b0 + n_f, X_teacher.shape[1]), dtype=dtype, device=B0.device)
    if not bool(active.any()):
        return (
            coeff[:n_b0],
            coeff[n_b0:],
            {"rank": 0, "cond": float("inf"), "rel_fit_error": 1.0},
        )
    idx = active.nonzero(as_tuple=False).reshape(-1)
    u, s, vh = torch.linalg.svd(mat[:, idx] / col_norms[idx][None, :], full_matrices=False)
    keep = int((s > rtol * s[0]).sum().item())
    c_a = (vh[:keep].mH @ ((u[:, :keep].mH @ rhs) / s[:keep, None])) / col_norms[idx][:, None]
    coeff[idx] = c_a
    res = rhs - mat @ coeff
    rel_err = float((res.norm() / rhs.norm().clamp_min(1e-30)).item())
    cond = float((s[0] / s[keep - 1].clamp_min(1e-30)).item()) if keep > 0 else float("inf")
    return (
        coeff[:n_b0],
        coeff[n_b0:],
        {"rank": keep, "cond": cond, "rel_fit_error": rel_err},
    )


def align_teacher_clusters_procrustes(
    X_ref: torch.Tensor,
    X_teacher: torch.Tensor,
    *,
    clusters: tuple[tuple[int, ...], ...],
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Align teacher columns to reference within declared clusters via weighted unitary Procrustes."""
    dtype = torch.promote_types(X_ref.dtype, X_teacher.dtype)
    dtype = torch.complex128 if dtype.is_complex else torch.float64
    sw = (
        torch.ones(len(X_ref), dtype=torch.float64, device=X_ref.device)
        if weights is None
        else weights.to(device=X_ref.device, dtype=torch.float64).sqrt()
    ).to(dtype)
    xr = X_ref.to(dtype) * sw[:, None]
    xt = X_teacher.to(dtype) * sw[:, None]
    aligned = X_teacher.to(dtype).clone()

    for cl in clusters:
        idx = list(cl)
        ov = xt[:, idx].mH @ xr[:, idx]
        if len(idx) == 1:
            val = ov[0, 0]
            if float(val.abs().item()) > 0.0:
                if dtype.is_complex:
                    rot = (val / val.abs()).reshape(1, 1)
                else:
                    rot = torch.tensor(
                        [[1.0 if float(val.real.item()) >= 0.0 else -1.0]],
                        dtype=dtype,
                        device=X_ref.device,
                    )
                aligned[:, idx] = aligned[:, idx] @ rot
        else:
            u, _, vh = torch.linalg.svd(ov, full_matrices=False)
            rot = u @ vh
            aligned[:, idx] = aligned[:, idx] @ rot
    return aligned
