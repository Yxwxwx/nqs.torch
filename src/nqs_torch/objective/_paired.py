"""Frozen physical rows for pair-volume Monte Carlo and independent pooled measurements."""

from typing import NamedTuple, cast

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch.hilbert._configuration import pack_ids
from nqs_torch.kramers import _check_space, _paired_rows, check_kramers_hamiltonian, time_reverse
from nqs_torch.local_energy._action import _apply_operator
from nqs_torch.memory import _inference_workspace
from nqs_torch.sampler import PositivePairMetropolis, QuaternionicMeasure
from nqs_torch.sampler._quaternionic import _density

from ._marginal import _fit_directions, _scale_rows
from ._self_dual import self_dual_fit
from ._tyler import row_statistics


class PairCenters(NamedTuple):
    phi: torch.Tensor
    scale: torch.Tensor
    log_t: torch.Tensor | None


class FitPool(NamedTuple):
    phi: torch.Tensor
    mass: torch.Tensor
    configurations: torch.Tensor | None = None


class PairedRows(NamedTuple):
    phi: torch.Tensor
    action: torch.Tensor
    scale: torch.Tensor
    log_t: torch.Tensor | None


def check_pair_policy(H, state):
    check_kramers_hamiltonian(H)
    if H.space.dims != state.space.dims or H.space.target != state.space.target:
        raise ValueError("Kramers operator and state spaces differ")
    if isinstance(state.sampling, PositivePairMetropolis):
        model = getattr(state.model, "module", state.model)
        if not callable(getattr(model, "amplitude", None)) or not getattr(
            model, "supports_nodal_amplitude", True
        ):
            raise ValueError("positive pair sampling needs raw amplitude derivatives at nodes")
    elif not isinstance(getattr(state.sampling, "measure", None), QuaternionicMeasure):
        raise ValueError("missing quaternionic sampling measure")
    if getattr(state.model, "kramers_paired", False) is not True or state.n_states % 2:
        raise ValueError("quaternionic sampling requires a paired Kramers model and measure")
    _check_space(state.space, state.n_states // 2)


@torch.no_grad()
def center_values(state, x, log_measure, *, mirror=True, guide=None):
    """Use a common physical gauge for the two rows, before changing measure."""
    b, d, sites = x.shape
    centers = x[:, ::2] if mirror else x
    rows = centers.reshape(-1, sites)
    width = centers.shape[1]
    with state.value_scope(), _inference_workspace(state._neighbor_workspace):
        logs = torch.cat([state.model(part) for part in rows.split(state.chunk_size)])
        logs = logs.to(torch.complex128).reshape(b, width, d)
        reps = logs if mirror else logs[:, ::2]
        if guide is None:
            expected, log_t = _density(state.sampling.measure, x[:, ::2], reps)
            gauge = 0.5 * (2 * reps.real).logsumexp(-1, keepdim=True)
        else:
            # This finite gauge absorbs q^{-1/2} even at a whole-pair node.
            log_q = guide.log_density(reps)
            expected, log_t = log_q.sum(1), None
            gauge = 0.5 * log_q.unsqueeze(-1)
        if not expected.isfinite().all() or not torch.allclose(
            log_measure.to(torch.float64), expected, atol=1e-9, rtol=1e-11
        ):
            raise NumericalValueError("invalid Kramers density or stale log_measure")
        scale = gauge if mirror else gauge.repeat_interleave(2, 1)
        phi = (logs - scale).exp()
        if (logs.real.isfinite() & (phi == 0)).any():
            raise NumericalValueError("Kramers row underflow in the physical gauge")
    if mirror:
        phi = _paired_rows(phi, time_reverse(centers)[1])
        scale = scale.repeat_interleave(2, 1)
    return PairCenters(phi, scale.expand_as(phi), log_t)


def auxiliary_pool(state, batch):
    """Additional independent events enter only the global shape fit."""
    extra = batch.fit_batch
    if extra is None:
        return None
    mass = extra.normalized_weights(state.parallel)

    def observe():
        active = slice(None) if extra.weights is None and extra.counts is None else mass > 0
        x = extra.configurations[active]
        u = extra.log_measure[active]
        # Bound the intermediate log and both partner columns by the inference tile.
        tile = max(1, state.chunk_size // (x.shape[1] // 2))
        parts = [
            center_values(state, x[i : i + tile], u[i : i + tile]).phi
            for i in range(0, len(x), tile)
        ]
        phi = (
            torch.cat(parts)
            if parts
            else x.new_empty((0, x.shape[1], x.shape[1]), dtype=torch.complex128)
        )
        return FitPool(phi, mass[active], x)

    return before_collective(observe)


@torch.no_grad()
def paired_observations(
    H, state, x, log_measure, *, mirror=True, event_counts=None, primary=None, guide=None
):
    """Apply H only to the preassigned primary rows in their original physical gauge."""
    if primary is None:
        primary = center_values(state, x, log_measure, mirror=mirror, guide=guide)
    phi, gauge, log_t = primary
    b, d, sites = x.shape
    centers = x[:, ::2] if mirror else x
    rows = centers.reshape(-1, sites)
    width = centers.shape[1]
    scale = gauge[:, ::2, :1] if mirror else gauge[:, :, :1]
    with state.value_scope(), _inference_workspace(state._neighbor_workspace):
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
            event_counts=event_counts,
        )
    values = cast(torch.Tensor, action).reshape(b, width, d)
    if mirror:
        # Both partners use a single scalar gauge, so J commutes with the scaling.
        sign = time_reverse(centers)[1]
        values = _paired_rows(values, sign)
    return PairedRows(phi, values, gauge, log_t)


@torch.no_grad()
def fit_directions(
    primary, weights, parallel, *, solver="legacy", multiplier=1, auxiliary=None, diagnostics=True
):
    """Return weights for primary rows only. Both pools have unit mass before mixing."""
    f = primary.phi
    d = f.shape[-1]
    if (auxiliary is None) != (multiplier == 1):
        raise ValueError("fit_multiplier requires a matching auxiliary pool")
    if primary.log_t is None:
        if multiplier != 1 or auxiliary is not None or solver != "none":
            raise ValueError("positive pairs exclude Tyler fitting")
        return None, None, dict(marginal_iterations=0, marginal_tyler_method="none")
    if d == 2:
        if multiplier != 1:
            raise ValueError("one Kramers pair needs no extra shape samples")
        return (
            None,
            None,
            dict(marginal_iterations=0, marginal_residual=0.0, marginal_tyler_method="analytic"),
        )

    def combine():
        if auxiliary is None:
            return f, weights
        return torch.cat((f, auxiliary.phi)), torch.cat(
            (weights, (multiplier - 1) * auxiliary.mass)
        ) / multiplier

    frames, mass = before_collective(combine)
    if solver == "self_dual":
        b, info = self_dual_fit(frames, mass, parallel)
        leverage = (f[:, ::2] @ b).abs().square().sum(2)
        return None, (weights[:, None] / leverage).reshape(-1).repeat_interleave(2), info
    if solver != "legacy":
        raise ValueError("unknown paired Tyler solver")

    def normalize():
        peak = frames.abs().log().amax(-1, keepdim=True)
        unit = scale_amplitude(frames, -peak)
        volumes = torch.linalg.slogdet(unit).logabsdet
        if not volumes.isfinite().all():
            raise NumericalValueError("invalid positive-mass pair volume")
        return peak[: len(f)], unit.reshape(-1, d), mass.repeat_interleave(d), volumes

    peak, unit, wm, volume = before_collective(normalize)
    stats = {}
    w, steps, error = _fit_directions(unit, wm, volume, parallel, stats if diagnostics else None)
    stats.update(marginal_iterations=steps, marginal_residual=error)
    return peak, w[: len(f) * d] * multiplier, stats


def _inclusion(x, weights, d, positive, pool, multiplier, parallel):
    def occurrences():
        keys = pack_ids(x, 1)
        if positive:
            # Independent slots may repeat a pair. Inclusion counts it once per tuple.
            ids = torch.arange(len(weights), device=x.device).repeat_interleave(d)
            events = torch.unique(torch.cat((ids[:, None], keys), dim=1), dim=0)
            return events[:, 1:], weights[events[:, 0]]
        return keys, weights.repeat_interleave(d)

    keys, mass = before_collective(occurrences)
    stats = row_statistics(keys, mass, parallel)
    if positive or d == 2:
        return stats
    fitted = stats
    if pool is not None:

        def union():
            extra = pack_ids(pool.configurations.flatten(0, 1), 1)
            m = (multiplier - 1) * pool.mass.repeat_interleave(d)
            return torch.cat((keys, extra)), torch.cat((mass, m)) / multiplier

        fitted = row_statistics(*before_collective(union), parallel)
    stats["marginal_fit_max_inclusion"] = fitted["marginal_max_inclusion"]
    return stats


@torch.no_grad()
def paired_marginal(
    rows, weights, parallel, *, diagnostic_rows=None, fit=None, pool=None, multiplier=1
):
    """Freeze shape and measure, then reweight the physical action and pullback gauges."""
    f, h, gauge, tilt = rows
    d = f.shape[-1]
    peak, weight, details = fit if fit is not None else fit_directions(rows, weights, parallel)
    info: dict[str, object] = dict(details)
    info["n_fit_tuples_local"] = (
        0 if weight is None else len(f) + (0 if pool is None else len(pool.phi))
    )
    if diagnostic_rows is not None:
        info.update(
            _inclusion(diagnostic_rows, weights, d, tilt is None, pool, multiplier, parallel)
        )
    if weight is None:
        log_root = 0.5 * weights.log()[:, None, None]
        u = log_root.exp()
        phi, action, scales = (
            (f * u).reshape(-1, d),
            (h * u).reshape(-1, d),
            (gauge - log_root).reshape(-1, d),
        )
    else:

        def scale():
            raw = torch.stack((f, h))
            offset = gauge
            if peak is not None:
                raw = scale_amplitude(raw, -peak)
                offset = gauge + peak
            return _scale_rows(
                raw[0].reshape(-1, d), raw[1].reshape(-1, d), offset.reshape(-1, d), weight
            )

        phi, action, scales = before_collective(scale)
    if tilt is not None:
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
        if diagnostic_rows is not None:
            info["log_t_min"] = float(c)
    info.update(mode="positive_pairs" if tilt is None else "quaternionic", n_pairs=d // 2)
    if diagnostic_rows is not None:
        log_w = -2 * scales[::2, 0]
        peak = parallel.max_(log_w.max() if len(log_w) else log_w.new_tensor(-torch.inf))
        w = (log_w - peak).exp()
        total, squared = parallel.sum_(torch.stack((w.sum(), w.square().sum())))
        info.update(
            marginal_unique_pairs=cast(int, info["marginal_unique_rows"]) // 2,
            importance_pair_ess=float(total.square() / squared),
            importance_pair_max=float(total.reciprocal()),
        )
    return phi, action, scales, info
