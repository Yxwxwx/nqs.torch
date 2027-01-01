"""Frozen physical rows for pair-volume Monte Carlo and independent pooled measurements."""

from typing import NamedTuple, cast

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch.kramers import _check_space, _paired_rows, check_kramers_hamiltonian, time_reverse
from nqs_torch.local_energy._action import _apply_operator
from nqs_torch.memory import _inference_workspace
from nqs_torch.sampler import QuaternionicMeasure
from nqs_torch.sampler._quaternionic import _density, _representatives

from ._marginal import marginal_rows


class PairedRows(NamedTuple):
    phi: torch.Tensor
    action: torch.Tensor
    scale: torch.Tensor
    log_t: torch.Tensor


def check_pair_policy(H, state):
    check_kramers_hamiltonian(H)
    if H.space.dims != state.space.dims or H.space.target != state.space.target:
        raise ValueError("Kramers operator and state spaces differ")
    if (
        getattr(state.model, "kramers_paired", False) is not True
        or state.n_states % 2
        or not isinstance(getattr(state.sampling, "measure", None), QuaternionicMeasure)
    ):
        raise ValueError("quaternionic sampling requires a paired Kramers model and measure")
    _check_space(state.space, state.n_states // 2)


def check_pair_batch(state, batch, revision):
    if (
        batch.quaternionic != state.sampling.measure
        or batch.guide_identity != batch.quaternionic.identity
    ):
        raise ValueError("mismatched quaternionic sampling measure")
    if batch.model_revision != revision:
        raise ValueError("stale Kramers batch model revision")
    if batch.n_states != state.n_states:
        raise ValueError("Kramers tuple width does not match the model")
    state.space.check(batch.configurations.flatten(0, 1))
    _representatives(batch.configurations)


@torch.no_grad()
def paired_observations(H, state, x, log_measure, *, mirror=True):
    """Use a common physical gauge for the two rows, before changing measure."""
    b, d, sites = x.shape
    centers = x[:, ::2] if mirror else x
    rows = centers.reshape(-1, sites)
    width = centers.shape[1]
    with state.value_scope(), _inference_workspace(state._neighbor_workspace):
        logs = torch.cat([state.model(part) for part in rows.split(state.chunk_size)])
        logs = logs.to(torch.complex128).reshape(b, width, d)
        reps = logs if mirror else logs[:, ::2]
        expected, log_t = _density(state.sampling.measure, x[:, ::2], reps)
        if not expected.isfinite().all() or not torch.allclose(
            log_measure.to(torch.float64), expected, atol=1e-9, rtol=1e-11
        ):
            raise NumericalValueError("invalid Kramers volume or stale log_measure")
        # Normalize by the physical row norm. This gauge is independent of beta.
        gauge = 0.5 * (2 * reps.real).logsumexp(-1, keepdim=True)
        scale = gauge if mirror else gauge.repeat_interleave(2, 1)
        phi = (logs - scale).exp()
        if (logs.real.isfinite() & (phi == 0)).any():
            raise NumericalValueError("Kramers row underflow in the physical gauge")
        action = _apply_operator(
            H,
            state.model,
            rows,
            log_scale=scale.reshape(-1, 1),
            chunk_size=state.chunk_size,
            method=state.action_method,
            execution=state.execution,
            threshold=state.action_threshold,
            n_draws=state.action_draws,
            generator=state.estimator_rng,
            neighbor_chunk_size=state._neighbor_chunk_size,
            neighbor_extra_bytes=state._neighbor_extra_bytes,
        )
    values = cast(torch.Tensor, action).reshape(b, width, d)
    if mirror:
        # Both partners use a single scalar gauge, so J commutes with the scaling.
        sign = time_reverse(centers)[1]
        phi, values = _paired_rows(phi, sign), _paired_rows(values, sign)
        scale = scale.repeat_interleave(2, 1)
    return PairedRows(phi, values, scale.expand_as(phi), log_t)


@torch.no_grad()
def paired_marginal(rows, weights, parallel, *, diagnostic_rows=None):
    """Fit directions, then undo the frozen tilt in values, actions and derivatives."""
    f, h, gauge, tilt = rows
    d = f.shape[-1]
    if d == 2:
        # S_t is scalar. The raw pair has already been divided by sqrt(r).
        log_root = 0.5 * weights.log()[:, None, None]
        u = log_root.exp()
        phi, action, scales = (
            (f * u).reshape(-1, 2),
            (h * u).reshape(-1, 2),
            (gauge - log_root).reshape(-1, 2),
        )
        info: dict[str, object] = dict(
            marginal_iterations=0, marginal_residual=0.0, marginal_tyler_method="analytic"
        )
        if diagnostic_rows is not None:
            from ._tyler import row_statistics

            info.update(row_statistics(diagnostic_rows, weights.repeat_interleave(2), parallel))
    else:
        phi, action, scales, fit = marginal_rows(
            f, h, gauge, None, weights, parallel, diagnostic_rows=diagnostic_rows
        )
        info = dict(fit)
    lo = tilt.min() if tilt.numel() else weights.new_tensor(torch.inf)
    c = -parallel.max_(-lo)
    adjust = 0.5 * (tilt.reshape(-1, 1).repeat_interleave(2, dim=0) - c)

    def reweight():
        raw = torch.stack((phi, action))
        corrected = scale_amplitude(raw, -adjust)
        if not corrected.isfinite().all() or ((raw != 0) & (corrected == 0)).any():
            raise NumericalValueError("Kramers inverse row weighting outside FP64 range")
        return corrected[0], corrected[1], scales + adjust

    phi, action, scales = before_collective(reweight)
    info.update(mode="quaternionic", n_pairs=d // 2)
    if diagnostic_rows is not None:
        log_w = -2 * scales[::2, 0]
        peak = parallel.max_(log_w.max() if len(log_w) else log_w.new_tensor(-torch.inf))
        w = (log_w - peak).exp()
        total, squared = parallel.sum_(torch.stack((w.sum(), w.square().sum())))
        info.update(
            marginal_unique_pairs=cast(int, info["marginal_unique_rows"]) // 2,
            importance_pair_ess=float(total.square() / squared),
            importance_pair_max=float(total.reciprocal()),
            log_t_min=float(c),
        )
    return phi, action, scales, info
