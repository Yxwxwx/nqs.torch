"""Fixed-coefficient physical-trace joint MinSR solver for vNWO (Phase V).

Implements Sections 2.3, 3.4, and 3.5 of the Phase V specification:
  - Fixed stored-coefficient physical trace ``phi_C = Tr(S_X^{-1} K_X)`` with
    whitening ``L^H S_X L = I_m``, ``Y = D_w X L``, ``P = I - Y Y^H``,
    ``b = -P D_w HX L``, and ``A d = P D_w (J_c d) W L``.
  - Fast real FP64 independent-head Kronecker kernel path:
    ``A A^T = sum_h (B_h B_h^T) kron (c_h^T c_h)`` avoiding explicit ``A``.
  - General complex128 / shared-parameter realified dense path (never silently
    misdispatching complex or shared parameters to the real independent-head formula).
  - Frozen reference-row damping denominator and normal-equation residual check.
  - Dual step-size capping on unscaled parameter and tangent norms.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VNWOJointStepResult:
    """Result of one fixed-coefficient vNWO joint MinSR linear solve."""

    steps: tuple[torch.Tensor, ...]
    ridge: float
    predicted_slope: float
    tangent_norm: float
    normal_error: float
    physical_cond: float
    path: str
    reference_rows: int


def _realify_matrix_rows(mat: torch.Tensor) -> torch.Tensor:
    """Stack real rows above imaginary rows matching ``realify_residual`` convention."""
    if mat.is_complex():
        return torch.cat((mat.real, mat.imag), dim=0)
    return mat


def _realify_vector(vec: torch.Tensor) -> torch.Tensor:
    if vec.is_complex():
        return torch.cat((vec.real, vec.imag), dim=0)
    return vec


def vnwo_fixed_coeff_joint_step(
    x: torch.Tensor,
    hx: torch.Tensor,
    wnet: torch.Tensor,
    jacobians: Sequence[torch.Tensor] | torch.Tensor,
    weights: torch.Tensor,
    *,
    damping: float = 1e-3,
    reference_rows: int | None = None,
    rtol: float = 1e-6,
    min_gram_ratio: float = 1e-10,
    verify_dense: bool = False,
) -> VNWOJointStepResult:
    """Solve the damped fixed-coefficient physical-trace MinSR normal equations.

    Parameters
    ----------
    x, hx:
        Physical columns ``X`` and ``HX`` on the sample panel, shape ``[n, m]``.
    wnet:
        Frozen stored neural coefficient matrix ``W``, shape ``[k, m]``.
    jacobians:
        Either a sequence of ``k`` disjoint per-head Jacobians ``[n, p_h]``
        (independent heads) or a single tensor ``[n, k, p_tot]`` for shared
        parameters.
    weights:
        Strictly positive sample weights ``w``, shape ``[n]`` (up to one global scale).
    damping:
        Relative damping factor ``lambda = damping * Tr(A A^T) / (m * n_ref)``.
    reference_rows:
        Optional frozen row-count denominator ``n_ref`` (defaults to ``n``).
    rtol:
        Maximum allowed relative normal-equation residual.
    min_gram_ratio:
        Minimum eigenvalue ratio ``lam_min / lam_max`` of the weighted physical Gram.
    verify_dense:
        If True (for small tests), cross-check the Kronecker kernel against explicit ``A``.
    """
    if x.ndim != 2 or hx.shape != x.shape:
        raise ValueError(
            f"x and hx must have matching 2D shape [n, m], got {x.shape} vs {hx.shape}"
        )
    n, m = x.shape
    if wnet.ndim != 2 or wnet.shape[1] != m:
        raise ValueError(f"wnet must have shape [k, {m}], got {tuple(wnet.shape)}")
    k = wnet.shape[0]
    if (
        weights.shape != (n,)
        or not bool(torch.isfinite(weights).all())
        or bool((weights <= 0).any())
    ):
        raise ValueError("weights must be finite strictly positive 1D tensor of length n")
    if damping <= 0.0:
        raise ValueError(f"damping must be positive, got {damping}")

    shared_params = isinstance(jacobians, torch.Tensor)
    if shared_params:
        jac_tensor = jacobians
        if jac_tensor.ndim != 3 or jac_tensor.shape[0] != n or jac_tensor.shape[1] != k:
            raise ValueError(
                f"shared jacobians must have shape [{n}, {k}, p], got {tuple(jac_tensor.shape)}"
            )
        jac_list: list[torch.Tensor] = [jac_tensor]
    else:
        jac_list = list(jacobians)
        if len(jac_list) != k:
            raise ValueError(f"expected {k} per-head Jacobians, got {len(jac_list)}")
        for j_idx, j_mat in enumerate(jac_list):
            if j_mat.ndim != 2 or j_mat.shape[0] != n:
                raise ValueError(
                    f"jacobian[{j_idx}] must have shape [{n}, p_h], got {tuple(j_mat.shape)}"
                )

    for tensor in (x, hx, wnet, weights, *jac_list):
        if tensor.device != x.device:
            raise ValueError("all inputs to vnwo_fixed_coeff_joint_step must be on the same device")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite input in vnwo_fixed_coeff_joint_step")

    is_complex = any(t.is_complex() for t in (x, hx, wnet, *jac_list))
    work_dtype = torch.complex128 if is_complex else torch.float64

    x_w = x.to(work_dtype)
    hx_w = hx.to(work_dtype)
    w_mat = wnet.to(work_dtype)
    sw = weights.to(torch.float64).sqrt().to(work_dtype)[:, None]

    sw_x = sw * x_w
    gram = sw_x.mH @ sw_x
    gram = 0.5 * (gram + gram.mH)
    lam, u = torch.linalg.eigh(gram)
    if float(lam[-1].item()) <= 0.0 or float(lam[0].item()) <= min_gram_ratio * float(
        lam[-1].item()
    ):
        raise ValueError(
            f"unresolved physical Gram: lam_min/lam_max = "
            f"{float(lam[0].item() / max(float(lam[-1].item()), 1e-300)):.3e}"
        )
    phys_cond = float((lam[-1] / lam[0]).item())
    whitening = u / lam.sqrt().to(work_dtype)[None, :]
    y = sw_x @ whitening
    mix = w_mat @ whitening  # [k, m]

    def perp(mat: torch.Tensor) -> torch.Tensor:
        return mat - y @ (y.mH @ mat)

    b = -perp((sw * hx_w) @ whitening)  # [n, m]
    n_ref = int(reference_rows) if reference_rows is not None else n
    if n_ref <= 0:
        raise ValueError(f"reference_rows must be positive, got {n_ref}")

    if not shared_params and not is_complex:
        # Fast real FP64 independent-head Kronecker kernel path (Section 3.5).
        kernel = x_w.new_zeros((n * m, n * m))
        cols: list[torch.Tensor] = []
        a_parts: list[torch.Tensor] = []
        for j_idx, slope in enumerate(jac_list):
            t_h = perp(sw * slope.to(torch.float64))  # [n, p_h]
            c_h = mix[j_idx]  # [m]
            cols.append(t_h)
            kernel.add_(torch.kron((t_h @ t_h.T).contiguous(), torch.outer(c_h, c_h).contiguous()))
            if verify_dense:
                a_parts.append((t_h[:, None, :] * c_h[None, :, None]).reshape(n * m, -1))
        ridge = float(damping * float(kernel.trace().item()) / float(m * n_ref))
        if not (ridge > 1.0e-30):
            raise ValueError("cold tangent or invalid scale")
        if verify_dense:
            a_dense = torch.cat(a_parts, dim=1)
            torch.testing.assert_close(kernel, a_dense @ a_dense.T, rtol=1e-9, atol=1e-12)
            del a_parts
        kernel.diagonal().add_(ridge)
        v = torch.linalg.solve(kernel, b.reshape(-1)).reshape(n, m)
        steps = tuple(t_h.T @ (v @ c_h) for t_h, c_h in zip(cols, mix, strict=True))
        ad = sum((t_h @ d_h)[:, None] * c_h for t_h, c_h, d_h in zip(cols, mix, steps, strict=True))
        norm_rhs = sum(
            (t_h.T @ (b @ c_h)).square().sum() for t_h, c_h in zip(cols, mix, strict=True)
        )
        err = sum(
            (t_h.T @ ((ad - b) @ c_h) + ridge * d_h).square().sum()
            for t_h, c_h, d_h in zip(cols, mix, steps, strict=True)
        )
        rel = float((err / norm_rhs.clamp_min(1e-300)).sqrt().item())
        if rel > rtol:
            raise ArithmeticError(f"relative normal equation error {rel:.3e} > {rtol:.3e}")
        if verify_dense:
            torch.testing.assert_close(
                a_dense @ torch.cat(steps), ad.reshape(-1), rtol=1e-8, atol=1e-10
            )
        return VNWOJointStepResult(
            steps=steps,
            ridge=ridge,
            predicted_slope=float((-2.0 * (b * ad).sum()).item()),
            tangent_norm=float(ad.norm().item()),
            normal_error=rel,
            physical_cond=phys_cond,
            path="real_independent_heads",
            reference_rows=n_ref,
        )

    # General complex128 and/or shared-parameter realified dense path.
    if shared_params:
        # jac_list[0] is [n, k, p_tot]
        j_all = jac_list[0].to(work_dtype)
        # (J_c d) W L -> for each param p: sum_h J[:, h, p] * mix[h, :]
        # Shape: [n, m, p_tot]
        a_cplx = torch.einsum("nhp,hm->nmp", sw[:, :, None] * j_all, mix)
        # Apply thin projector P = I - Y Y^H along row dim 0:
        a_cplx = a_cplx - torch.einsum("nr,rmp->nmp", y, torch.einsum("rn,nmp->rmp", y.mH, a_cplx))
        a_flat = a_cplx.reshape(n * m, -1)
        head_sizes = [int(j_all.shape[2])]
    else:
        a_blocks = []
        head_sizes = []
        for j_idx, slope in enumerate(jac_list):
            t_h = perp(sw * slope.to(work_dtype))  # [n, p_h]
            c_h = mix[j_idx]  # [m]
            a_blocks.append((t_h[:, None, :] * c_h[None, :, None]).reshape(n * m, -1))
            head_sizes.append(int(slope.shape[1]))
        a_flat = torch.cat(a_blocks, dim=1)

    a_real = _realify_matrix_rows(a_flat).to(torch.float64)
    b_real = _realify_vector(b.reshape(-1)).to(torch.float64)
    n_rows_real, n_params_tot = a_real.shape
    tr_gram = float((a_real * a_real).sum().item())
    ridge = float(damping * tr_gram / float(m * n_ref))
    if not (ridge > 1.0e-30):
        raise ValueError("cold tangent or invalid scale")

    if n_rows_real <= n_params_tot:
        k_mat = a_real @ a_real.T
        k_mat.diagonal().add_(ridge)
        v_real = torch.linalg.solve(k_mat, b_real)
        d_full = a_real.T @ v_real
    else:
        g_mat = a_real.T @ a_real
        g_mat.diagonal().add_(ridge)
        d_full = torch.linalg.solve(g_mat, a_real.T @ b_real)

    ad_real = a_real @ d_full
    rhs = a_real.T @ b_real
    res = a_real.T @ (ad_real - b_real) + ridge * d_full
    rel = float((res.norm() / rhs.norm().clamp_min(1e-300)).item())
    if rel > rtol:
        raise ArithmeticError(f"relative normal equation error {rel:.3e} > {rtol:.3e}")

    steps_out: list[torch.Tensor] = []
    offset = 0
    for sz in head_sizes:
        steps_out.append(d_full[offset : offset + sz])
        offset += sz

    return VNWOJointStepResult(
        steps=tuple(steps_out),
        ridge=ridge,
        predicted_slope=float((-2.0 * (b_real * ad_real).sum()).item()),
        tangent_norm=float(ad_real.norm().item()),
        normal_error=rel,
        physical_cond=phys_cond,
        path="general_dense",
        reference_rows=n_ref,
    )


def apply_vnwo_dual_cap(
    steps: Sequence[torch.Tensor],
    tangent_norm: float,
    *,
    max_param_norm: float = 0.05,
    max_tangent_norm: float = 0.05,
    base_lr: float = 1.0,
) -> tuple[float, tuple[torch.Tensor, ...], float, str]:
    """Simultaneously cap unscaled parameter displacement and tangent norm."""
    if max_param_norm <= 0.0 or max_tangent_norm <= 0.0 or base_lr <= 0.0:
        raise ValueError("caps and base_lr must be positive")
    d_sq = sum(float(s.square().sum().item()) for s in steps)
    param_norm = float(d_sq**0.5)
    eta_p = max_param_norm / max(param_norm, 1e-30)
    eta_a = max_tangent_norm / max(float(tangent_norm), 1e-30)
    eta = min(float(base_lr), eta_p, eta_a)
    if eta == float(base_lr):
        clipped_by = "none"
    elif eta_p <= eta_a:
        clipped_by = "param_norm"
    else:
        clipped_by = "tangent_norm"
    scaled = tuple(eta * s for s in steps)
    return eta, scaled, param_norm, clipped_by
