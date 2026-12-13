"""Batched Metropolis-Hastings with user-supplied transition rules."""

from dataclasses import dataclass
from math import isfinite
from operator import index

import torch

from nqs_torch._dispatch import use_fp64_sampler_graph, use_triton_metropolis
from nqs_torch._precision.failure import NumericalValueError, before_collective
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.distributed import SampleParallel

from ._state import SampleBatch
from .rules import ConstrainedRule, _sweep_rules, _sweep_size


@dataclass(frozen=True)
class SamplerState:
    """Persistent states and acceptance counters from the most recent sample call."""

    configurations: torch.Tensor
    sweeps: int = 0
    accepted: int = 0
    attempts: int = 0

    @property
    def acceptance_rate(self):
        return self.accepted / self.attempts if self.attempts else None


class MetropolisSampler:
    """Sample with independent chains and one explicit device RNG per rank.

    A single rule is repeated sweep_size times (default one). A tuple of
    rules runs in order, with one Hastings decision per rule and a retained
    observation only at the end of the sweep. Its length sets sweep_size.
    Cold chains discard n_discard sweeps. Subsequent calls refresh log
    amplitudes at the current parameters and discard n_rethermalize sweeps.
    Discarded sweeps advance the clock and do not affect acceptance statistics.

    Powers below two sample from |ψ|**sampling_power and return Born importance
    weights. Use the same parallel group for this sampler and weight consumers.
    """

    provides_sample_logs = True

    def __init__(
        self,
        space,
        *,
        rule=None,
        n_chains=128,
        sweep_size=None,
        n_discard=16,
        n_rethermalize=0,
        sampling_power=2.0,
        parallel=SampleParallel(),
    ):
        self.space = space
        self.rule = ConstrainedRule() if rule is None else rule
        self.sampling_power = float(sampling_power)
        self.parallel = parallel
        if not isfinite(self.sampling_power) or not 0 < self.sampling_power <= 2:
            raise ValueError("sampling_power must be finite and in (0, 2]")
        self.n_chains, self.n_discard = index(n_chains), index(n_discard)
        self.sweep_size = _sweep_size(self.rule, sweep_size)
        self.n_rethermalize = index(n_rethermalize)
        if min(self.n_chains, self.sweep_size) < 1 or self.n_discard < 0:
            raise ValueError(
                "positive chain and sweep sizes and nonnegative n_discard are required"
            )
        if self.n_rethermalize < 0:
            raise ValueError("n_rethermalize must be nonnegative")
        self._graph_cache = None
        self._fp64_graph_enabled = True

    def graph_report(self):
        """Return bounded CUDA Graph cache statistics if initialized, else None."""
        cache = self._graph_cache
        return None if not cache else cache.report()

    def _initial(self, model, generator):
        x = self.space.random_states(self.n_chains, generator=generator)
        logs = wavefunction_values(model, x)
        for _ in range(32):
            nodes = logs.real == -torch.inf
            if not torch.any(nodes):
                return x, logs
            new = self.space.random_states(self.n_chains, generator=generator)
            x = torch.where(nodes[:, None], new, x)
            logs = torch.where(nodes, wavefunction_values(model, x), logs)
        raise NumericalValueError("could not initialize all Metropolis chains away from nodes")

    def _born_weights(self, logabs, invalid):
        temper = self.sampling_power < 2.0
        peak = None
        if temper:
            local_peak = logabs.max() if len(logabs) else logabs.new_full((), -torch.inf)
            peak, invalid = self.parallel.max_(torch.stack((local_peak, invalid)))
        if invalid:
            raise NumericalValueError(
                "Metropolis encountered an invalid wavefunction, proposal ratio, or sampled node"
            )
        return ((2.0 - self.sampling_power) * (logabs - peak)).exp() if peak is not None else None

    def _proposal(self, model, x, logs, generator, rule=None):
        if rule is None:
            rule = self.rule
        proposed, correction = rule(self.space, x, generator=generator)
        if (
            proposed.dtype != torch.int64
            or proposed.device != x.device
            or proposed.shape != x.shape
        ):
            raise ValueError("rules must return int64 proposals matching the chain batch")
        legal = self.space.contains(proposed)
        candidate = torch.where(legal[:, None], proposed, x)
        new_logs = wavefunction_values(model, candidate).to(logs.dtype)
        if correction is not None:
            if (
                correction.shape != (len(x),)
                or correction.device != x.device
                or not correction.is_floating_point()
            ):
                raise ValueError("proposal log ratios must be real [n_chains] on the same device")
        return candidate, new_logs, legal, correction

    def _trial(self, model, x, logs, generator, rule=None):
        """Evaluate the log Hastings ratio, with zero weight for forbidden trials."""
        candidate, new_logs, legal, correction = self._proposal(model, x, logs, generator, rule)
        valid = _valid_log(new_logs)
        invalid = (~valid).any()
        nonzero = valid & (new_logs.real != -torch.inf)
        log_alpha = self.sampling_power * (new_logs.real - logs.real)
        if correction is not None:
            correction_valid = torch.isfinite(correction) | (correction == -torch.inf)
            invalid |= (~correction_valid & legal).any()
            log_alpha = log_alpha + correction
            # A zero reverse probability is an unconditional rejection.
            nonzero &= correction_valid & (correction != -torch.inf)
        return candidate, new_logs, log_alpha, legal & nonzero, invalid

    def _transition(self, model, x, logs, generator, rule=None):
        candidate, new_logs, log_ratio, allowed, invalid = self._trial(
            model, x, logs, generator, rule
        )
        u = torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator)
        accept = allowed & (u.log() < log_ratio)
        return (
            torch.where(accept[:, None], candidate, x),
            torch.where(accept, new_logs, logs),
            invalid,
        )

    @torch.no_grad()
    def sample(self, model, *, n_samples, generator, state=None):
        """Return time-major SampleBatch and the updated persistent SamplerState."""
        n_samples = index(n_samples)
        if n_samples < 0:
            raise ValueError("sample count must be nonnegative")
        x, logs, invalid, before, new_state = before_collective(
            self._draw, model, n_samples, generator, state
        )
        weights = self._born_weights(logs.real, invalid) if self.sampling_power < 2.0 else None
        if not n_samples:
            return SampleBatch(x, weights=weights), state
        ids = torch.arange(n_samples, device=x.device)
        samples = SampleBatch(
            x,
            weights=weights,
            chain_ids=ids % self.n_chains,
            time_ids=before + 1 + ids // self.n_chains,
            log_psi=logs,
        )
        return samples, new_state

    def _draw(self, model, n_samples, generator, state):
        # Keep rank-local proposal evaluation ahead of tempered weight collectives.
        if not n_samples:
            x = torch.empty((0, len(self.space.dims)), device=generator.device, dtype=torch.int64)
            logs = x.new_empty(0, dtype=torch.float64)
            return x, logs, x.new_zeros(()), 0, state
        if state is None:
            x, logs = self._initial(model, generator)
            sweep = 0
        else:
            x = self.space.check(state.configurations)
            device = generator.device
            if device.type != "cpu" and device.index is None:
                device = torch.empty(0, device=device).device
            if len(x) != self.n_chains or x.device != device:
                raise ValueError("persistent chains do not match the sampler and generator")
            logs = None
            sweep = state.sweeps
        steps = (n_samples + self.n_chains - 1) // self.n_chains
        discard = self.n_discard if sweep == 0 else self.n_rethermalize
        fused = type(self) is MetropolisSampler and use_triton_metropolis(x)
        result = None
        if fused and self.sampling_power == 2:
            identity = precision_identity()
            if sweep and identity is not None and not identity[2]:
                from nqs_torch._kernels.native.cuda.sampler_graph import replay_trajectory

                result = replay_trajectory(
                    identity[0], self, model, x, n_samples, steps, discard, generator
                )
            elif identity is None and self._fp64_graph_enabled and use_fp64_sampler_graph(x.device):
                from nqs_torch._kernels.native.cuda.sampler_graph import (
                    SamplerGraphCache,
                    replay_fp64_trajectory,
                )

                cache = self._graph_cache
                if cache is None:
                    cache = self._graph_cache = SamplerGraphCache()
                result = replay_fp64_trajectory(
                    cache, self, model, x, logs, n_samples, steps, discard, generator
                )
            elif discard >= 256 and identity is None and self._fp64_graph_enabled:
                from nqs_torch._kernels.native.cuda.sampler_graph import replay_burn_in

                result = replay_burn_in(self, model, x, logs, n_samples, steps, discard, generator)
        if result is None:
            result = self._trajectory(model, x, logs, n_samples, steps, discard, generator, fused)
        batch, logs, x, count, invalid, counters = result
        if self.sampling_power == 2:
            # Recover diagnostics with one host read in the fused path.
            accepted, failed = counters.tolist() if counters is not None else (count, invalid)
            if failed:
                raise NumericalValueError(
                    "Metropolis encountered an invalid wavefunction, proposal ratio, or sampled node"
                )
        else:
            accepted = count
        before = sweep + discard
        return (
            batch,
            logs,
            invalid.to(torch.bool),
            before,
            SamplerState(x, before + steps, int(accepted), steps * self.n_chains * self.sweep_size),
        )

    def _trajectory(self, model, x, logs, n_samples, steps, discard, generator, fused):
        """Run the device-local trajectory before reading counters or building sample metadata."""
        if logs is None:
            logs = wavefunction_values(model, x)
        logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
        n_chains, sites = x.shape
        out_states = x.new_empty((steps, n_chains, sites))
        out_logs = logs.new_empty((steps, n_chains))
        advance = counters = None
        if fused:
            from nqs_torch._kernels.triton.sampler.metropolis import advance

            counters = x.new_zeros(2)
            count, invalid = counters.unbind()
            invalid.copy_(~_valid_log(logs).all())
        else:
            count = x.new_zeros(())
            invalid = ~_valid_log(logs).all()
        for i in range(discard + steps):
            for rule in _sweep_rules(self.rule, self.sweep_size):
                if advance is None:
                    next_x, logs, failure = self._transition(model, x, logs, generator, rule)
                    invalid |= failure
                    if i >= discard:
                        count += (next_x != x).any(1).sum()
                else:
                    candidate, trial, legal, correction = self._proposal(
                        model, x, logs, generator, rule
                    )
                    u = torch.rand(
                        n_chains, device=x.device, dtype=torch.float64, generator=generator
                    )
                    next_x, logs = advance(
                        x,
                        candidate,
                        logs,
                        trial,
                        legal,
                        correction,
                        u,
                        self.sampling_power,
                        invalid,
                        count if i >= discard else None,
                    )
                x = next_x
            if i >= discard:
                out_states[i - discard].copy_(x)
                out_logs[i - discard].copy_(logs)
        flat_logs = out_logs.reshape(steps * n_chains)[:n_samples]
        invalid |= (flat_logs.real == -torch.inf).any()
        return (
            out_states.reshape(steps * n_chains, sites)[:n_samples],
            flat_logs,
            x,
            count,
            invalid,
            counters,
        )


def _valid_log(logs):
    valid = torch.isfinite(logs.real) | (logs.real == -torch.inf)
    return valid & torch.isfinite(logs.imag) if logs.is_complex() else valid
