"""Uncentered amplitude Jacobian, realification, and tangent operators for NWO."""

from __future__ import annotations

import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jacobian_rows,
    parameter_vjp_from_output,
)


def realify_residual(residual: torch.Tensor) -> torch.Tensor:
    """Flatten residual [B, k] (centers then columns) and place all real parts before imag parts."""
    flat = residual.reshape(-1)
    if flat.is_complex():
        return torch.cat((flat.real.to(torch.float64), flat.imag.to(torch.float64)), dim=0)
    return flat.to(torch.float64)


def realify_jacobian(
    jacobian: torch.Tensor,
    *,
    force_complex: bool = False,
) -> torch.Tensor:
    """Realify Jacobian [R, P] placing all real rows before all imaginary rows."""
    if jacobian.is_complex() or force_complex:
        jc = jacobian.to(torch.complex128)
        return torch.cat((jc.real.to(torch.float64), jc.imag.to(torch.float64)), dim=0)
    return jacobian.to(torch.float64)


def eval_scaled_amplitudes(
    model: torch.nn.Module,
    x: torch.Tensor,
    log_scales: torch.Tensor | float,
) -> torch.Tensor:
    """Evaluate scaled amplitudes [B, k] preserving polynomial derivatives at amplitude nodes."""
    n_states = int(getattr(model, "n_states", 1))
    scale_t = torch.as_tensor(log_scales, device=x.device, dtype=torch.float64).detach()
    if scale_t.ndim == 0:
        scale_arg = scale_t if n_states == 1 else scale_t.expand(1, n_states)
    elif scale_t.ndim == 1:
        if len(scale_t) != n_states:
            raise ValueError(f"log_scales length {len(scale_t)} != model n_states {n_states}")
        scale_arg = scale_t[0] if n_states == 1 else scale_t.reshape(1, n_states)
    else:
        scale_arg = scale_t

    amp_fn = getattr(model, "amplitude", None)
    if callable(amp_fn):
        out = amp_fn(x, log_scale=scale_arg)
    else:
        log_psi = model(x)
        out = (log_psi - scale_arg).exp()
    if out.ndim == 1:
        out = out.unsqueeze(1)
    return out


def projected_amplitude(
    model: torch.nn.Module,
    x: torch.Tensor,
    log_scales: torch.Tensor | float,
    *,
    outside_mask: torch.Tensor,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Evaluate Q * psi_theta(x) using the exact spin-complete mask AFTER amplitude()."""
    if outside_mask.ndim != 1 or len(outside_mask) != len(x):
        raise ValueError("outside_mask must be 1D bool tensor matching len(x)")
    if chunk_size is None or chunk_size <= 0 or len(x) <= chunk_size:
        raw = eval_scaled_amplitudes(model, x, log_scales)
    else:
        raw = torch.cat(
            [
                eval_scaled_amplitudes(model, x[s : s + chunk_size], log_scales)
                for s in range(0, len(x), chunk_size)
            ],
            dim=0,
        )
    return raw.masked_fill(~outside_mask[:, None], 0.0)


def nwo_design_memory_bytes(
    n_centers: int,
    n_columns: int,
    n_parameters: int,
    *,
    is_complex: bool,
    chunk_size: int = 256,
) -> int:
    """Conservative peak bytes to construct the realified NWO design matrix X."""
    n_rows = n_centers * n_columns * (2 if is_complex else 1)
    # Output X [n_rows, P] (FP64) + complex Jacobian staging if complex + chunk work.
    x_bytes = 8 * n_rows * n_parameters
    jac_bytes = (16 if is_complex else 8) * n_centers * n_columns * n_parameters
    chunk_bytes = 16 * min(n_centers, max(1, chunk_size)) * n_columns * n_parameters
    return int(x_bytes + jac_bytes + chunk_bytes)


def build_nwo_design_matrix(
    model: torch.nn.Module,
    x: torch.Tensor,
    sqrt_w: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scales: torch.Tensor | float,
    layout: RealParameterLayout,
    *,
    n_columns: int,
    force_complex: bool = False,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Build uncentered weighted realified design matrix X = R(sqrt(w) J_Q) on center rows.

    Only external rows (outside_mask=True) are differentiated; masked core rows are exact zero
    without invoking autograd on them, and amplitude nodes outside the core retain their exact
    polynomial derivatives.
    """
    n_centers = len(x)
    n_params = layout.n_parameters
    ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)

    if len(ext_idx) == 0:
        rows = n_centers * n_columns * (2 if force_complex else 1)
        return torch.zeros((rows, n_params), dtype=torch.float64, device=x.device)

    x_ext = x[ext_idx]

    def _eval_chunk(rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(model, rows, log_scales)

    def _func_eval(mod: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(mod, rows, log_scales)

    j_ext = parameter_jacobian_rows(
        _eval_chunk,
        x_ext,
        layout,
        chunk_size=max(1, int(chunk_size)),
        functional_eval=_func_eval,
    ).detach()
    is_c = bool(j_ext.is_complex() or force_complex)
    jac_dtype = torch.complex128 if is_c else torch.float64
    j_full = torch.zeros((n_centers, n_columns, n_params), dtype=jac_dtype, device=x.device)
    j_full[ext_idx] = j_ext.reshape(len(ext_idx), n_columns, n_params).to(jac_dtype)
    j_full = j_full * sqrt_w.to(jac_dtype)[:, None, None]
    j_flat = j_full.reshape(n_centers * n_columns, n_params)
    return realify_jacobian(j_flat, force_complex=is_c)


def nwo_center_force_vjp(
    model: torch.nn.Module,
    x: torch.Tensor,
    sqrt_w: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scales: torch.Tensor | float,
    layout: RealParameterLayout,
    y_raw: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute exact real-parameter force g = Re sum_x w_x J_Q(x)^H d_raw(x) via VJP only."""
    ext_idx = outside_mask.nonzero(as_tuple=False).reshape(-1)
    if len(ext_idx) == 0 or layout.n_parameters == 0:
        return torch.zeros(layout.n_parameters, dtype=torch.float64, device=x.device)
    total = torch.zeros(layout.n_parameters, dtype=torch.float64, device=x.device)
    step = max(1, int(chunk_size))
    for start in range(0, len(ext_idx), step):
        sl = ext_idx[start : start + step]
        x_sub = x[sl]
        # y_raw already contains sqrt(w) * d_raw; multiply once more by sqrt(w) for w * d_raw.
        cotangent = (sqrt_w[sl, None] * y_raw[sl]).detach()
        with torch.enable_grad():
            z_sub = eval_scaled_amplitudes(model, x_sub, log_scales)
            grad = parameter_vjp_from_output(z_sub, layout, cotangent)
        total.add_(grad.to(torch.float64))
    return total


def build_nwo_tangent_operator(
    design: torch.Tensor,
    *,
    layout: RealParameterLayout,
    parallel: SampleParallel,
    residual_shape: tuple[int, ...],
    complex_residual: bool,
    design_peak_bytes: int | None = None,
) -> AmplitudeTangentOperator:
    """Wrap an explicit realified NWO design matrix X as an AmplitudeTangentOperator.

    ``jvp_fn`` maps real parameter vectors to ``residual_shape`` (complex128 when
    ``complex_residual=True``), while ``adjoint_fn`` accepts either a ``residual_shape``
    tensor (real or complex, as passed by ``adjoint_euclidean``) or an already realified
    1D FP64 vector and returns ``X^T y``.
    """

    def jvp_fn(vec: torch.Tensor) -> torch.Tensor:
        out = design @ vec.to(torch.float64)
        if complex_residual:
            half = out.numel() // 2
            return torch.complex(out[:half], out[half:]).reshape(residual_shape)
        return out.reshape(residual_shape)

    def adjoint_fn(res: torch.Tensor) -> torch.Tensor:
        y = realify_residual(res)
        return design.T @ y

    def design_fn() -> torch.Tensor:
        return design

    return AmplitudeTangentOperator(
        layout=layout,
        parallel=parallel,
        device=design.device,
        jvp_fn=jvp_fn,
        adjoint_fn=adjoint_fn,
        design_fn=design_fn,
        metric_scale=1.0,
        design_rows_local=int(design.shape[0]),
        design_construction_peak_bytes=design_peak_bytes,
        residual_shape=residual_shape,
        complex_residual=complex_residual,
        general_rhs=False,
    )


def nwo_block_jacobi_metric_and_pullback(
    residual: torch.Tensor,
    diag_precond: torch.Tensor,
    mixing_V: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-head block-Jacobi diagonal metric M_a(x) and pullback force G(x) = R(x) V^H.

    For Y = Z V and residual R = Q(R_src + H Y - Y Sigma) with positive diagonal preconditioner
    D_i(x) = bar{D}_{omega(x)} - sigma_i > 0:
        M_a(x) = sum_i |V_{ai}|^2 D_i(x) > 0,
        G_a(x) = sum_i R_i(x) V_{ai}^*.
    When ``mixing_V`` is None, V = I_m so M = D and G = R.
    """
    if residual.ndim != 2 or diag_precond.ndim != 2 or residual.shape != diag_precond.shape:
        raise ValueError(
            f"residual {tuple(residual.shape)} and diag_precond {tuple(diag_precond.shape)} "
            "must be matching 2D [B, m] tensors"
        )
    d_real = diag_precond.real.to(torch.float64)
    if mixing_V is None:
        return d_real, residual
    m = residual.shape[1]
    if mixing_V.shape != (m, m):
        raise ValueError(f"mixing_V must have shape ({m}, {m}), got {tuple(mixing_V.shape)}")
    v_t = mixing_V.to(
        device=residual.device, dtype=torch.promote_types(residual.dtype, mixing_V.dtype)
    )
    r_t = residual.to(v_t.dtype)
    pullback = r_t @ v_t.mH
    v_abs2 = (v_t.conj() * v_t).real.to(torch.float64)  # [m, m], entry (a, i) = |V_{ai}|^2
    metric = d_real @ v_abs2.T  # [B, m], entry (x, a) = sum_i D_i(x) |V_{ai}|^2
    return metric, pullback


def build_nwo_preconditioned_design_and_target(
    model: torch.nn.Module,
    x: torch.Tensor,
    weights: torch.Tensor,
    outside_mask: torch.Tensor,
    log_scales: torch.Tensor | float,
    layout: RealParameterLayout,
    *,
    metric_col: torch.Tensor,
    pullback_col: torch.Tensor,
    space=None,
    force_complex: bool = False,
    chunk_size: int = 256,
    deduplicate_centers: bool = True,
    min_metric: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build preconditioned single-head design matrix X_pre and target t_pre with optional center dedup.

    For head ``a`` on exterior rows (``outside_mask=True``):
      - Without deduplication: row ``r`` has design ``sqrt(w_r * M_a(x_r)) J_a(x_r)`` and target
        ``sqrt(w_r / M_a(x_r)) G_a(x_r)``.
      - With center deduplication: repeated exterior rows ``S_u = {r : x_r = u}`` collapse to
        total weight ``W_u = sum_{r in S_u} w_r`` and weighted-average pullback
        ``G_bar(u) = (1 / W_u) sum_{r in S_u} w_r G_{a,r}``, giving algebraically identical
        ``X_pre^T X_pre`` and ``X_pre^T t_pre = g_a`` while reducing Jacobian and MinSR rows.

    Returns ``(design_pre [R, P], target_pre [R], sqrt_metric_ext [N_ext], unique_ext_weights [N_ext])``
    so callers can recover exact unpreconditioned physical tangent change
    ``sqrt(W_u) (J_a(u) d_a) = (design_pre @ d_a) / sqrt_metric_ext`` without extra autograd.
    """
    n_params = layout.n_parameters
    w_f64 = weights.to(device=x.device, dtype=torch.float64).reshape(-1)
    m_f64 = metric_col.to(device=x.device, dtype=torch.float64).reshape(-1)
    g_col = pullback_col.reshape(-1)
    ext_idx = (outside_mask & (w_f64 > 0.0)).nonzero(as_tuple=False).reshape(-1)
    is_c_req = bool(force_complex or g_col.is_complex())

    if len(ext_idx) == 0:
        empty_x = torch.zeros((0, n_params), dtype=torch.float64, device=x.device)
        empty_t = torch.zeros(0, dtype=torch.float64, device=x.device)
        empty_m = torch.ones(0, dtype=torch.float64, device=x.device)
        empty_w = torch.zeros(0, dtype=torch.float64, device=x.device)
        return empty_x, empty_t, empty_m, empty_w

    x_ext = x[ext_idx]
    w_ext = w_f64[ext_idx]
    m_ext = m_f64[ext_idx]
    g_ext = g_col[ext_idx]

    if float(m_ext.min().item()) <= float(min_metric) or not bool(torch.isfinite(m_ext).all()):
        raise ValueError(
            f"preconditioned metric must be finite and > {min_metric:.1e}, "
            f"got min={float(m_ext.min().item()):.3e}"
        )

    if deduplicate_centers and len(x_ext) > 1:
        if space is not None and hasattr(space, "index"):
            keys = space.index.rank(x_ext)
            uniq_keys, inv = torch.unique(keys, sorted=True, return_inverse=True)
            n_u = len(uniq_keys)
            # First occurrence index for each unique key (deterministic).
            first_pos = torch.empty(n_u, dtype=torch.int64, device=x.device)
            first_pos.scatter_(0, inv, torch.arange(len(x_ext), device=x.device, dtype=torch.int64))
            x_u = x_ext[first_pos]
            m_u = m_ext[first_pos]
        else:
            x_u, inv = torch.unique(x_ext, dim=0, return_inverse=True)
            n_u = len(x_u)
            first_pos = torch.empty(n_u, dtype=torch.int64, device=x.device)
            first_pos.scatter_(0, inv, torch.arange(len(x_ext), device=x.device, dtype=torch.int64))
            m_u = m_ext[first_pos]

        w_u = torch.zeros(n_u, dtype=torch.float64, device=x.device)
        w_u.index_add_(0, inv, w_ext)
        wg_dtype = torch.complex128 if is_c_req else torch.float64
        wg_u = torch.zeros(n_u, dtype=wg_dtype, device=x.device)
        wg_u.index_add_(0, inv, w_ext.to(wg_dtype) * g_ext.to(wg_dtype))
        g_u = wg_u / w_u.to(wg_dtype)
    else:
        x_u = x_ext
        w_u = w_ext
        m_u = m_ext
        g_u = g_ext.to(torch.complex128 if is_c_req else torch.float64)

    def _eval_chunk(rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(model, rows, log_scales)

    def _func_eval(mod: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
        return eval_scaled_amplitudes(mod, rows, log_scales)

    j_u = parameter_jacobian_rows(
        _eval_chunk,
        x_u,
        layout,
        chunk_size=max(1, int(chunk_size)),
        functional_eval=_func_eval,
    ).detach()
    is_c = bool(j_u.is_complex() or is_c_req)
    jac_dtype = torch.complex128 if is_c else torch.float64
    j_u = j_u.reshape(len(x_u), n_params).to(jac_dtype)
    sqrt_w_u = w_u.sqrt()
    sqrt_m_u = m_u.sqrt()
    design_c = j_u * (sqrt_w_u * sqrt_m_u).to(jac_dtype)[:, None]
    target_c = g_u.to(jac_dtype) * (sqrt_w_u / sqrt_m_u).to(jac_dtype)
    design_pre = realify_jacobian(design_c, force_complex=is_c)
    target_pre = realify_residual(target_c)
    return design_pre, target_pre, sqrt_m_u, w_u


def unpreconditioned_tangent_change(
    design_pre: torch.Tensor,
    direction: torch.Tensor,
    sqrt_metric_ext: torch.Tensor,
    *,
    is_complex: bool,
) -> torch.Tensor:
    """Recover exact weighted unpreconditioned tangent change sqrt(W_u) (J_a(u) d_a) from X_pre @ d."""
    if design_pre.shape[0] == 0:
        dtype = torch.complex128 if is_complex else torch.float64
        return torch.zeros(0, dtype=dtype, device=design_pre.device)
    xd = design_pre @ direction.to(torch.float64)
    if is_complex:
        half = xd.numel() // 2
        re = xd[:half] / sqrt_metric_ext
        im = xd[half:] / sqrt_metric_ext
        return torch.complex(re, im)
    return xd / sqrt_metric_ext


def compensated_source_pullback(
    bu: torch.Tensor,
    y_theta: torch.Tensor,
    hy_theta: torch.Tensor,
    y_frozen: torch.Tensor,
    energies: torch.Tensor,
    shifts: torch.Tensor,
    w_mix: torch.Tensor,
    *,
    outside_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan 3.1 compensated-source residual and pullback force on Q-projected neural columns F.

    For frozen physical columns ``y_frozen = Z0 @ A_z + F_k @ W`` and trial parameterization
    ``y_theta = Z0 @ A_z + F_theta @ W = y_frozen + (F_theta - F_k) @ W``, the proximal
    compensated-source functional

        L_comp(F) = sum_i [ 0.5 * y_i^H (C - E_i) y_i + Re(y_i^H B u_i)
                            + 0.5 * s_i * ||y_i - y_{k,i}||^2 ]

    has exact Q-space residual and pullback onto ``F_theta`` (never inverting ``W``):

        d_theta = Q (B U + H Y_theta - Y_theta diag(E) + (Y_theta - Y_frozen) diag(s))
        g_F     = d_theta @ W^H

    Supports real ``float64`` and complex ``complex128`` tensors. At ``Y_theta == Y_frozen``
    (or ``shifts == 0``), ``d_theta`` reduces identically to the exact unshifted physical
    Q-residual ``Q(B U + (H - E) Y_frozen)``.

    Returns ``(g_F [B, m_heads], d_theta [B, m_roots])``.
    """
    if bu.ndim != 2 or y_theta.ndim != 2 or hy_theta.ndim != 2 or y_frozen.ndim != 2:
        raise ValueError("bu, y_theta, hy_theta, y_frozen must all be 2D [B, m_roots]")
    if not (bu.shape == y_theta.shape == hy_theta.shape == y_frozen.shape):
        raise ValueError(
            f"Shape mismatch: bu={bu.shape}, y_theta={y_theta.shape}, "
            f"hy_theta={hy_theta.shape}, y_frozen={y_frozen.shape}"
        )
    b_rows, m_roots = bu.shape
    if w_mix.ndim != 2 or w_mix.shape[1] != m_roots:
        raise ValueError(f"Expected w_mix [m_heads, {m_roots}], got {tuple(w_mix.shape)}")

    dtype = torch.result_type(bu, y_theta)
    dtype = torch.result_type(torch.empty(0, dtype=dtype), hy_theta)
    dtype = torch.result_type(torch.empty(0, dtype=dtype), y_frozen)
    dtype = torch.result_type(torch.empty(0, dtype=dtype), w_mix)
    if dtype.is_complex:
        dtype = torch.complex128
    else:
        dtype = torch.float64

    e_vec = torch.as_tensor(energies, device=bu.device, dtype=torch.float64).reshape(1, m_roots)
    s_vec = torch.as_tensor(shifts, device=bu.device, dtype=torch.float64).reshape(1, m_roots)
    if not (torch.isfinite(e_vec).all() and torch.isfinite(s_vec).all()):
        raise ValueError("energies and shifts must be finite")

    d_theta = (
        bu.to(dtype)
        + hy_theta.to(dtype)
        - y_theta.to(dtype) * e_vec.to(dtype)
        + (y_theta.to(dtype) - y_frozen.to(dtype)) * s_vec.to(dtype)
    )
    if outside_mask is not None:
        if outside_mask.ndim != 1 or len(outside_mask) != b_rows:
            raise ValueError("outside_mask must be 1D bool tensor matching batch size")
        d_theta = d_theta.masked_fill(~outside_mask[:, None], 0.0)
    g_f = d_theta @ w_mix.to(dtype).mH
    return g_f, d_theta


__all__ = [
    "build_nwo_design_matrix",
    "build_nwo_preconditioned_design_and_target",
    "build_nwo_tangent_operator",
    "compensated_source_pullback",
    "eval_scaled_amplitudes",
    "nwo_block_jacobi_metric_and_pullback",
    "nwo_center_force_vjp",
    "nwo_design_memory_bytes",
    "projected_amplitude",
    "realify_jacobian",
    "realify_residual",
    "unpreconditioned_tangent_change",
]
