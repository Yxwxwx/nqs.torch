"""Normalized amplitude geometry shared by physical columns and guided determinants."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
    realify_residual,
)


class RowDerivatives(NamedTuple):
    """A local pullback and two ways of differentiating a bounded slice of rows."""

    vjp: Callable[[torch.Tensor], torch.Tensor]
    jvp: Callable[[slice, torch.Tensor], torch.Tensor]
    jacobian: Callable[[slice], torch.Tensor]


def model_derivatives(layout: RealParameterLayout, inputs, chunk, amplitude) -> RowDerivatives:
    def vjp(cot):
        acc = cot.real.new_zeros(layout.n_parameters)
        if layout.n_parameters:
            for start in range(0, len(inputs), chunk):
                key = slice(start, start + chunk)
                acc.add_(
                    parameter_vjp_from_output(
                        amplitude(layout.model, inputs[key]), layout, cot[key]
                    )
                )
        return acc

    def jvp(key, vector):
        return parameter_jvp_functional(lambda m: amplitude(m, inputs[key]), layout, vector)

    def jacobian(key):
        return parameter_jacobian_rows(
            lambda batch: amplitude(layout.model, batch),
            inputs[key],
            layout,
            chunk_size=chunk,
            functional_eval=amplitude,
        )

    return RowDerivatives(vjp, jvp, jacobian)


def normalized_tangent(
    layout, parallel, unit, scale, chunk, derivatives: RowDerivatives, *, metric_scale=1.0
):
    """Apply (I - u u†) scale to each raw derivative column, including remote rows."""
    b = len(unit)
    k = unit.shape[1] if unit.ndim == 2 else 1
    p = layout.n_parameters
    complex_output = unit.is_complex()
    rows = b * k * (2 if complex_output else 1)

    def slices():
        for start in range(0, b, chunk):
            yield slice(start, min(b, start + chunk))

    def project(v):
        mean = parallel.sum_((unit.conj() * v).sum(0))
        return v - unit * mean

    def jvp(vector):
        def local():
            result = torch.empty_like(unit)
            for key in slices():
                result[key] = derivatives.jvp(key, vector) * scale[key]
            return result

        return project(before_collective(local))

    @torch.enable_grad()
    def adjoint(residual):
        cot = project(residual.reshape_as(unit).to(unit.dtype)) * scale
        return parallel.sum_(before_collective(derivatives.vjp, cot))

    def design():
        u = unit.view(b, k)

        def fill():
            out = unit.real.new_empty((rows, p))
            mean = unit.new_zeros((k, p))
            for key in slices():
                jac = derivatives.jacobian(key).reshape(len(u[key]), k, p).to(unit.dtype)
                jac.mul_(scale[key].reshape(-1, k, 1))
                mean.add_(torch.einsum("bk,bkp->kp", u[key].conj(), jac))
                out[: b * k].view(b, k, p)[key] = jac.real
                if complex_output:
                    out[b * k :].view(b, k, p)[key] = jac.imag
                del jac
            return out, mean

        out, mean = before_collective(fill)
        parallel.sum_(mean)
        for key in slices():
            offset = u[key, :, None] * mean
            out[: b * k].view(b, k, p)[key] -= offset.real
            if complex_output:
                out[b * k :].view(b, k, p)[key] -= offset.imag
        return out

    return AmplitudeTangentOperator(
        layout=layout,
        parallel=parallel,
        device=unit.device,
        jvp_fn=jvp,
        adjoint_fn=adjoint,
        design_fn=design,
        metric_scale=metric_scale,
        design_rows_local=rows,
        design_construction_peak_bytes=8 * rows * p
        + unit.element_size() * k * p * (3 * min(chunk, b) + 1),
        residual_shape=tuple(unit.shape),
        complex_residual=complex_output,
    )


def scalar_response(
    layout,
    parallel,
    values,
    norm,
    weights,
    source,
    chunk,
    derivatives: RowDerivatives,
    *,
    need_tangent,
    metric_scale=1.0,
):
    """Differentiate a scalar amplitude under a frozen measure in real parameter coordinates."""
    drift = parallel.sum_((weights * values.conj() * source).sum()) / norm
    source = source - drift * values
    cot = (2.0 * metric_scale) * weights * source
    with torch.enable_grad():
        force = parallel.sum_(before_collective(derivatives.vjp, cot))
    if not need_tangent:
        return force, None, None
    sqrt_mass = weights.sqrt()
    scale = sqrt_mass * norm.rsqrt()
    tangent = normalized_tangent(
        layout, parallel, values * scale, scale, chunk, derivatives, metric_scale=metric_scale
    )
    target = (2.0 * metric_scale**0.5) * (sqrt_mass * norm.sqrt()) * source
    return force, tangent, realify_residual(target)
