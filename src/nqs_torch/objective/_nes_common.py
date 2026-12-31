"""Gauge and Ritz operations common to natural excited-state estimators."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
)
from nqs_torch._wavefunction import (
    scale_amplitude,
    scaled_family,
)
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jvp_functional,
    parameter_vjp_from_output,
)
from nqs_torch.linalg import _ordered_eigensystem

from ._protocols import ObjectiveEvaluation


class TupleAction(NamedTuple):
    """Normalized Monte Carlo row weights and matched scaled column actions."""

    configurations: torch.Tensor
    amplitudes: torch.Tensor
    applied: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor | None
    weights: torch.Tensor


def _tuple_scale_slice(scales, key):
    return scales if scales.ndim == 1 else scales[key]


def _row_jvps(layout, x, scales, chunk, vector):
    """Differentiate physical rows, preserving each caller's grouping and gauge."""
    if not len(x):
        return
    for start in range(0, len(x), chunk):
        part = slice(start, start + chunk)
        rows = x[part].flatten(0, -2)
        gauge = _tuple_scale_slice(scales, part)
        yield (
            part,
            parameter_jvp_functional(lambda m: scaled_family(m, rows, gauge), layout, vector),
        )


def _write_design_rows(out, start, block):
    """Use the same real-then-imaginary layout as realify_residual."""
    out[start : start + len(block)].copy_(block.real)
    if block.is_complex():
        start += len(out) // 2
        out[start : start + len(block)].copy_(block.imag)


def _row_vjp(
    layout: RealParameterLayout,
    x: torch.Tensor,
    scales: torch.Tensor,
    chunk: int,
    cotangent: Callable[[slice], torch.Tensor],
    factored_force=None,
    workspace: int = 0,
) -> torch.Tensor:
    """Pull back physical amplitudes, keeping tuples whole when the caller groups rows."""
    if layout.n_parameters and 0 < len(x) <= chunk and factored_force is not None and workspace:
        local = factored_force(cotangent(slice(None)), workspace)
        if local is not None:
            return local
    acc = torch.zeros(layout.n_parameters, dtype=torch.float64, device=x.device)
    if layout.n_parameters and len(x):
        for start in range(0, len(x), chunk):
            part = slice(start, start + chunk)
            rows = x[part].flatten(0, -2)
            value = scaled_family(layout.model, rows, _tuple_scale_slice(scales, part))
            acc.add_(parameter_vjp_from_output(value, layout, cotangent(part)))
    return acc


def _root_projector(matrix, weights, *, hermitian=False):
    """Return V diag(w) V^-1 without discarding complex eigenvectors."""
    if not bool(matrix.isfinite().all()):
        raise NumericalValueError("unresolved NES roots: nonfinite matrix")
    values, vectors, condition, residual = _ordered_eigensystem(matrix, hermitian=hermitian)
    w = values.real.new_tensor(weights)
    norm = matrix.norm().clamp_min(1)
    gaps = values.real.diff()
    if not bool((condition <= 1e8) & (residual <= 1e-9)):
        raise NumericalValueError("unresolved NES roots: ill-conditioned eigenbasis")
    if values.is_complex() and bool((values.imag.abs() > 1e-9 * norm).any()):
        raise NumericalValueError("unresolved NES roots: complex spectrum")
    if bool(((gaps <= 1e-10 * norm * condition) & (w.diff() != 0)).any()):
        raise NumericalValueError("unresolved NES roots: unequal weights across a degeneracy")
    projector = (
        (vectors * w) @ vectors.mH
        if hermitian
        else torch.linalg.solve(vectors, vectors * w, left=False)
    )
    if not matrix.is_complex():
        if projector.is_complex() and bool(
            (projector.imag.abs() > 1e-9 * projector.abs().clamp_min(1)).any()
        ):
            raise NumericalValueError("unresolved NES roots: nonreal projector")
        projector = projector.real
    return projector, {
        "root_energies": values.real.tolist(),
        "root_imag": values.imag.tolist() if values.is_complex() else [0.0] * len(values),
        "raw_trace": float(values.real.sum()),
        "root_status": "resolved",
        "gap": gaps.tolist(),
        "cond": float(condition),
        "residual": float(residual),
        "root_weights": list(weights),
        "nonincreasing_weights": bool((w.diff() <= 0).all()),
    }


def _restore_matrix(matrix, offsets):
    if offsets is None:
        return matrix
    restored = scale_amplitude(matrix, offsets[:, None, :] - offsets[:, :, None])
    if not bool(restored.isfinite().all()):
        raise NumericalValueError("NES root matrix exceeds common gauge range")
    return restored


def finish_evaluation(
    layout: RealParameterLayout,
    batch,
    diag,
    roots,
    scale_factor: float,
    *,
    loss: torch.Tensor,
    energy_real: torch.Tensor,
    energy_imag: torch.Tensor,
    force: torch.Tensor,
    tangent: AmplitudeTangentOperator | None,
    target_vec: torch.Tensor | None,
) -> ObjectiveEvaluation:
    """Keep the physical trace separate from the variational loss on every route."""
    if roots:
        diag.update(roots, objective_value=float(loss))
    return ObjectiveEvaluation(
        loss=loss.detach(),
        physical_energy=(energy_real * scale_factor).detach(),
        energy_imag=(energy_imag * scale_factor).detach(),
        force=force.detach(),
        layout=layout,
        tangent=tangent,
        target=target_vec,
        measure=batch,
        diagnostics=diag,
        revision=layout.version_signature(),
    )
