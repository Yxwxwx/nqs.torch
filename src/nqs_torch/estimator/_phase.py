"""Fixed-sample differentiation of the phase of exact local energies."""

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._wavefunction import scale_amplitude, wavefunction_logs, wavefunction_values
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import _accumulate_vjp, trainable_parameters, vjp
from nqs_torch.hamiltonian._providers import _ConnectionSource
from nqs_torch.sampler import SampleBatch


@torch.no_grad()
def direct_energy_gradient(
    H: _ConnectionSource,
    model: torch.nn.Module,
    samples: SampleBatch,
    *,
    chunk_size: int = 4096,
    parallel: SampleParallel = SampleParallel(),
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Return energy and a real-parameter gradient for Born samples of a Hermitian H.

    Keep the covariance estimator for log magnitude. Differentiate only the
    phase dependence of each local energy at fixed samples (Xue et al.,
    arXiv:2606.13912). This trades neighbor VJPs for potentially lower noise.
    Use deterministic forward calls, exact rows and a fixed wavefunction support.
    """
    x = samples.configurations
    with coordination_scope(parallel, x.device):
        weights = samples.normalized_weights(parallel)
        params = before_collective(trainable_parameters, model)
        values, gradient = before_collective(_edges, H, model, x, weights, params, chunk_size)
        mean = parallel.sum_((weights * values).sum())
        # The two phase terms cancel a constant shift exactly. Center only
        # the amplitude covariance, even if the finite-sample mean is complex.
        target = weights * torch.complex(2 * (values.real - mean.real), values.imag)
        center = before_collective(vjp, model, params, x, target, chunk_size=chunk_size)
        for g, local in zip(gradient, center, strict=True):
            parallel.sum_(g.add_(local))
        return mean, gradient


def _edges(H, model, x, weights, params, chunk):
    if chunk < 1:
        raise ValueError("chunk_size must be positive")
    gradient = tuple(torch.zeros_like(p) for p in params)
    values = x.new_empty(len(x), dtype=torch.complex128)
    for start in range(0, len(x), chunk):
        batch = x[start : start + chunk]
        logs = wavefunction_logs(model, batch, chunk).to(torch.complex128)
        if not torch.isfinite(logs).all():
            raise ValueError("Born samples require finite center log amplitudes")
        diagonal, offsets, states, matrix = H.connections(batch)
        energy = values[start : start + len(batch)]
        energy.copy_(diagonal)
        parents = torch.repeat_interleave(
            torch.arange(len(batch), device=x.device), offsets.diff(), output_size=len(states)
        )
        for i in range(0, len(states), chunk):
            y = states[i : i + chunk]
            parent = parents[i : i + chunk]
            with torch.enable_grad():
                output = wavefunction_values(model, y)
            neighbor = output.detach().to(torch.complex128)
            live = ~neighbor.real.isneginf()
            delta = neighbor - logs[parent]
            phase = torch.where(live, delta.imag, 0.0)
            rotation = torch.polar(torch.ones_like(phase), phase).masked_fill_(
                phase.abs() == torch.pi, -1.0
            )
            t = scale_amplitude(matrix[i : i + chunk] * rotation, delta.real)
            energy.index_add_(0, parent, t)
            # d Re(t_xy) = Im(t_xy) (d phase_x - d phase_y).
            cotangent = -1j * weights[start + parent] * t.imag
            if not params or not output.requires_grad or not output.is_complex():
                continue
            if live.all():
                _accumulate_vjp(gradient, output, params, cotangent)
            else:
                # Even a zero cotangent can yield NaNs through log(0).
                # Rebuild the graph on the nonzero support alone.
                del output
                grad = vjp(model, params, y[live], cotangent[live], chunk_size=chunk)
                for g, local in zip(gradient, grad, strict=True):
                    g.add_(local)
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite local energy")
    return values, gradient
