"""Column-normalized tangent for joint optimization, including shared parameters."""

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.gradient._amplitude import (
    AmplitudeTangentOperator,
    RealParameterLayout,
    parameter_jacobian_rows,
    parameter_jvp_functional,
    parameter_vjp_from_output,
)


def joint_tangent(state, x, amplitude, unit, scale):
    """Return the differential of each normalized column projected off that column."""
    layout = RealParameterLayout(state.model)
    parallel = state.parallel
    chunk = state.chunk_size
    b, k = unit.shape
    p = layout.n_parameters
    complex_output = unit.is_complex()
    rows = b * k * (2 if complex_output else 1)

    def slices():
        for start in range(0, b, chunk):
            yield slice(start, start + chunk)

    def project(v):
        mean = parallel.sum_((unit.conj() * v).sum(0))
        return v - unit * mean

    def jvp(vector):
        def local():
            result = torch.empty_like(unit)
            for key in slices():
                result[key] = (
                    parameter_jvp_functional(lambda m: amplitude(m, x[key]), layout, vector)
                    * scale[key]
                )
            return result

        return project(before_collective(local))

    @torch.enable_grad()
    def adjoint(residual):
        cot = project(residual.reshape_as(unit)) * scale

        def local():
            acc = unit.real.new_zeros(p)
            for key in slices():
                acc += parameter_vjp_from_output(amplitude(state.model, x[key]), layout, cot[key])
            return acc

        return parallel.sum_(before_collective(local))

    def design():
        def fill():
            out = unit.real.new_empty((rows, p))
            mean = unit.new_zeros((k, p))
            for key in slices():
                jac = (
                    parameter_jacobian_rows(
                        lambda batch: amplitude(state.model, batch),
                        x[key],
                        layout,
                        chunk_size=chunk,
                        functional_eval=amplitude,
                    )
                    .reshape(-1, k, p)
                    .to(unit.dtype)
                )
                jac.mul_(scale[key, :, None])
                mean.add_(torch.einsum("bk,bkp->kp", unit[key].conj(), jac))
                out[: b * k].view(b, k, p)[key] = jac.real
                if complex_output:
                    out[b * k :].view(b, k, p)[key] = jac.imag
            return out, mean

        out, mean = before_collective(fill)
        parallel.sum_(mean)
        for key in slices():
            offset = unit[key, :, None] * mean
            out[: b * k].view(b, k, p)[key] -= offset.real
            if complex_output:
                out[b * k :].view(b, k, p)[key] -= offset.imag
        return out

    return AmplitudeTangentOperator(
        layout=layout,
        parallel=parallel,
        device=x.device,
        jvp_fn=jvp,
        adjoint_fn=adjoint,
        design_fn=design,
        design_rows_local=rows,
        design_construction_peak_bytes=8 * rows * p
        + unit.element_size() * k * p * (3 * min(chunk, b) + 1),
        residual_shape=(b, k),
        complex_residual=complex_output,
    )
