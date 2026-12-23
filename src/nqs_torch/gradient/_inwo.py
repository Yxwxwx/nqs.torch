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
    u_tilde: torch.Tensor | None = None  # [B, r_B] frozen weighted projector basis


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
            u_tilde=torch.empty(
                (n_rows, 0), dtype=torch.complex128 if is_c else torch.float64, device=x.device
            ),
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
            u_tilde=u_tilde.detach(),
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
        u_tilde=u_tilde.detach(),
    )


def compute_dual_clip_step(
    d: torch.Tensor,
    Ad: torch.Tensor,
    *,
    base_lr: float = 1.0,
    max_param_step: float = 0.4,
    max_amp_change: float = 0.4,
) -> tuple[float, float, float]:
    """Compute simultaneous dual-clipped initial step ``eta_0`` on UNSCALED ``d`` and ``Ad``.

    Returns ``(eta_0, d_norm, ad_norm)`` where:
        ``eta_0 = min(base_lr, max_param_step / ||d||, max_amp_change / ||Ad||)``.
    Returns ``(0.0, d_norm, ad_norm)`` if ``d`` or ``Ad`` is non-finite or ``||d|| == 0``.
    """
    if not (bool(torch.isfinite(d).all()) and bool(torch.isfinite(Ad).all())):
        return 0.0, float("nan"), float("nan")
    d_norm = float(d.norm().item())
    ad_norm = float(Ad.norm().item())
    if d_norm <= 0.0 or not (d_norm < float("inf")) or not (ad_norm < float("inf")):
        return 0.0, d_norm, ad_norm
    eta = float(base_lr)
    if max_param_step > 0.0 and d_norm > 0.0:
        eta = min(eta, float(max_param_step) / d_norm)
    if max_amp_change > 0.0 and ad_norm > 0.0:
        eta = min(eta, float(max_amp_change) / ad_norm)
    return max(0.0, eta), d_norm, ad_norm


@torch.no_grad()
def evaluate_inwo_projected_loss(
    model_head: torch.nn.Module,
    x: torch.Tensor,
    u_tilde: torch.Tensor,
    h_src: torch.Tensor,
    M_diag: torch.Tensor,
    weights: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scale: torch.Tensor | float,
    *,
    source_multiplier: torch.Tensor | None = None,
    chunk_size: int = 256,
    force_complex: bool = False,
) -> float:
    """Evaluate exact nonlinear projected functional ``L(theta)`` on a frozen pool.

    ``xi(theta) = Q_w sqrt(w) F_theta`` (zero on core rows), and
    ``L(theta) = 0.5 * xi^H M xi + Re[ xi^H (sqrt(w) h_src * mult) ]``.
    Requires ONLY network forward passes (zero HF and zero Jacobian).
    Its directional derivative along ``theta + eta d`` at ``eta = 0`` is ``-g^T d``.
    """
    n_rows = len(x)
    ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)
    if len(ext_idx) == 0:
        return 0.0
    x_ext = x[ext_idx]
    f_ext = torch.cat(
        [
            eval_scaled_amplitudes(model_head, chunk, log_scale)
            for chunk in x_ext.split(max(1, int(chunk_size)))
        ],
        dim=0,
    ).reshape(-1)
    is_c = bool(force_complex or f_ext.is_complex() or u_tilde.is_complex() or h_src.is_complex())
    dtype = torch.complex128 if is_c else torch.float64

    f_full = torch.zeros(n_rows, dtype=dtype, device=x.device)
    f_full[ext_idx] = f_ext.to(dtype)

    sw = weights.to(device=x.device, dtype=torch.float64).sqrt().to(dtype)
    m_t = M_diag.to(device=x.device, dtype=torch.float64).to(dtype)
    h_t = h_src.to(device=x.device, dtype=dtype).reshape(-1)
    u_t = u_tilde.to(device=x.device, dtype=dtype)

    xi = _apply_thin_project(u_t, sw * f_full)
    quad = 0.5 * (xi.conj() * (m_t * xi)).real.sum()
    if source_multiplier is not None:
        mult = source_multiplier.to(device=x.device, dtype=torch.float64).reshape(-1).to(dtype)
        lin = (xi.conj() * (sw * h_t * mult)).real.sum()
    else:
        lin = (xi.conj() * (sw * h_t)).real.sum()
    return float((quad + lin).item())


@dataclass(frozen=True)
class INWOStepAcceptanceResult:
    """Diagnostics for dual-clipped step with actual nonlinear functional backtracking."""

    accepted: bool
    eta_0: float
    eta_applied: float
    d_norm: float
    ad_norm: float
    g_dot_d: float
    loss_before: float
    loss_after: float
    backtracks: int
    reason: str


def backtrack_inwo_head_step(
    model_head: torch.nn.Module,
    layout: RealParameterLayout,
    sys: INWOProjectedSystem,
    d: torch.Tensor,
    x: torch.Tensor,
    h_src: torch.Tensor,
    M_diag: torch.Tensor,
    weights: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scale: torch.Tensor | float,
    *,
    source_multiplier: torch.Tensor | None = None,
    base_lr: float = 1.0,
    max_param_step: float = 0.4,
    max_amp_change: float = 0.4,
    backtrack_factors: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
    armijo_c1: float = 1e-4,
    use_backtracking: bool = True,
    chunk_size: int = 256,
) -> INWOStepAcceptanceResult:
    """Apply dual-clipped step with Armijo backtracking on the true nonlinear functional ``L(theta)``.

    Verifies ``g^T d > 0``, computes ``eta_0 = min(base_lr, p_max/||d||, a_max/||Ad||)`` on
    unscaled ``d`` and ``Ad``, and tries ``eta_0 * factor`` in order. Accepts the first step
    satisfying ``L(theta + eta d) - L(theta) <= -armijo_c1 * eta * (g^T d)``. On failure,
    restores the original parameters atomically.
    """
    if sys.u_tilde is None:
        raise ValueError("sys.u_tilde is required for nonlinear functional backtracking")
    ad = sys.A_real @ d
    eta_0, d_norm, ad_norm = compute_dual_clip_step(
        d,
        ad,
        base_lr=base_lr,
        max_param_step=max_param_step,
        max_amp_change=max_amp_change,
    )
    g_dot_d = float((sys.g_real @ d).item()) if torch.isfinite(d).all() else float("nan")
    if eta_0 <= 0.0 or not (g_dot_d > 0.0):
        return INWOStepAcceptanceResult(
            accepted=False,
            eta_0=eta_0,
            eta_applied=0.0,
            d_norm=d_norm,
            ad_norm=ad_norm,
            g_dot_d=g_dot_d,
            loss_before=float("nan"),
            loss_after=float("nan"),
            backtracks=0,
            reason="non_descent_or_zero_step",
        )

    orig_vec = layout.pack_parameters().clone()
    loss_before = evaluate_inwo_projected_loss(
        model_head,
        x,
        sys.u_tilde,
        h_src,
        M_diag,
        weights,
        outside_mask,
        log_scale,
        source_multiplier=source_multiplier,
        chunk_size=chunk_size,
        force_complex=sys.is_complex,
    )
    if not (loss_before == loss_before and abs(loss_before) < float("inf")):
        return INWOStepAcceptanceResult(
            accepted=False,
            eta_0=eta_0,
            eta_applied=0.0,
            d_norm=d_norm,
            ad_norm=ad_norm,
            g_dot_d=g_dot_d,
            loss_before=loss_before,
            loss_after=loss_before,
            backtracks=0,
            reason="nonfinite_loss_before",
        )

    factors = backtrack_factors if use_backtracking else (1.0,)
    last_loss = loss_before
    for bt_idx, factor in enumerate(factors):
        eta = eta_0 * float(factor)
        trial_vec = orig_vec + eta * d
        if not bool(torch.isfinite(trial_vec).all()):
            continue
        with torch.no_grad():
            for p0, val in zip(layout.parameters, layout.unflatten(trial_vec), strict=True):
                p0.copy_(val)
        loss_after = evaluate_inwo_projected_loss(
            model_head,
            x,
            sys.u_tilde,
            h_src,
            M_diag,
            weights,
            outside_mask,
            log_scale,
            source_multiplier=source_multiplier,
            chunk_size=chunk_size,
            force_complex=sys.is_complex,
        )
        last_loss = loss_after
        if not (loss_after == loss_after and abs(loss_after) < float("inf")):
            continue
        if (not use_backtracking) or (
            loss_after - loss_before <= -float(armijo_c1) * eta * g_dot_d
        ):
            return INWOStepAcceptanceResult(
                accepted=True,
                eta_0=eta_0,
                eta_applied=eta,
                d_norm=d_norm,
                ad_norm=ad_norm,
                g_dot_d=g_dot_d,
                loss_before=loss_before,
                loss_after=loss_after,
                backtracks=bt_idx,
                reason="ok",
            )

    # All factors failed -> atomic restore.
    with torch.no_grad():
        for p0, val in zip(layout.parameters, layout.unflatten(orig_vec), strict=True):
            p0.copy_(val)
    return INWOStepAcceptanceResult(
        accepted=False,
        eta_0=eta_0,
        eta_applied=0.0,
        d_norm=d_norm,
        ad_norm=ad_norm,
        g_dot_d=g_dot_d,
        loss_before=loss_before,
        loss_after=last_loss,
        backtracks=len(factors),
        reason="armijo_backtrack_exhausted",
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
