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


__all__ = [
    "build_nwo_design_matrix",
    "build_nwo_tangent_operator",
    "eval_scaled_amplitudes",
    "nwo_center_force_vjp",
    "nwo_design_memory_bytes",
    "projected_amplitude",
    "realify_jacobian",
    "realify_residual",
]
