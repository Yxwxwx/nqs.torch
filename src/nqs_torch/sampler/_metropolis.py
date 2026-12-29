"""Batched Metropolis-Hastings with user-supplied transition rules."""

from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Protocol, Self, TypedDict, Unpack, cast

import torch
from numpy.typing import ArrayLike

from nqs_torch._dispatch import (
    use_fp64_sampler_graph,
    use_row_amplitude_graph,
    use_triton_metropolis,
)
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import check_wavefunction_values, wavefunction_values
from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import prepare_metropolis

from ._state import SampleBatch, _Wavefunction
from .rules import (
    DoubleExcitationRule,
    FermionHopRule,
    IndependentRule,
    MetropolisRule,
    _check_move,
    _default_sweep,
    _has_fermion_layout,
    _sweep_rules,
    _sweep_size,
)

type _Configurations = torch.Tensor | ArrayLike
type _Sweep = MetropolisRule | tuple[MetropolisRule, ...]


class _HasSpace(Protocol):
    @property
    def space(self) -> Space: ...


class _ChainOptions(TypedDict, total=False):
    n_chains: int
    sweep_size: int | None
    n_discard: int | None
    n_rethermalize: int
    sampling_power: float
    parallel: SampleParallel


@dataclass(frozen=True)
class SamplerState:
    """Persistent states and acceptance counters from the most recent sample call."""

    configurations: torch.Tensor
    sweeps: int = 0
    accepted: int = 0
    attempts: int = 0

    @property
    def acceptance_rate(self) -> float | None:
        return self.accepted / self.attempts if self.attempts else None


class MetropolisSampler:
    """Sample with independent chains and one explicit device RNG per rank.

    Without a rule, fixed-electron spaces alternate local excitations
    with full-sector jumps. Other spaces use full-sector proposals.
    A single explicit rule is repeated sweep_size times (default one). A tuple of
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
        space: Space,
        *,
        rule: _Sweep | None = None,
        n_chains: int = 128,
        sweep_size: int | None = None,
        n_discard: int | None = None,
        n_rethermalize: int = 0,
        sampling_power: float = 2.0,
        parallel: SampleParallel = SampleParallel(),
    ) -> None:
        self.space = space
        self.rule: _Sweep = _default_sweep(space, sweep_size) if rule is None else rule
        self.sampling_power: float = float(sampling_power)
        self.parallel = parallel
        if not isfinite(self.sampling_power) or not 0 < self.sampling_power <= 2:
            raise ValueError("sampling_power must be finite and in (0, 2]")
        self.n_chains: int = index(n_chains)
        self.sweep_size: int = _sweep_size(self.rule, sweep_size)
        if n_discard is None:
            n_discard = 16
            if rule is None and self.sweep_size > 0 and _has_fermion_layout(space):
                n_discard = max(n_discard, -(-20 * len(space.dims) // self.sweep_size))
        self.n_discard: int = index(n_discard)
        self.n_rethermalize: int = index(n_rethermalize)
        if min(self.n_chains, self.sweep_size) < 1 or self.n_discard < 0:
            raise ValueError(
                "positive chain and sweep sizes and nonnegative n_discard are required"
            )
        if self.n_rethermalize < 0:
            raise ValueError("n_rethermalize must be nonnegative")
        self._graph_cache = None
        self._fp64_graph_enabled = True

    @classmethod
    @torch.no_grad()
    def from_reference(
        cls,
        H: _HasSpace,
        model: _Wavefunction,
        reference: _Configurations,
        *,
        max_rows: int = 65536,
        chunk_size: int = 4096,
        **kwargs: Unpack[_ChainOptions],
    ) -> Self:
        """Freeze a jump on a determinant bank and its Hamiltonian neighbors.

        Use [L] or [N,L] on the model device. The fixed four-attempt
        sweep retains full sector support. No model or Hamiltonian is stored.
        Rebuild from the same model snapshot for checkpoint replay.
        """
        from nqs_torch.hamiltonian._providers import bind_rows

        space = H.space
        if not _has_fermion_layout(space):
            raise ValueError("reference sweeps require a fixed-electron space")
        rows = torch.as_tensor(reference)
        if rows.ndim == 1:
            rows = rows[None]
        if rows.ndim != 2 or not len(rows):
            raise ValueError("expected a nonempty reference [L] or [N,L]")
        limit = index(max_rows)
        if len(rows) > limit:
            raise MemoryError("reference bank exceeds max_rows")
        rows = space.check(rows).unique(dim=0)
        with torch.cuda.device_of(rows):
            provider = bind_rows(H, rows.device, "auto")
            capacity = provider.capacity
            if capacity is not None and len(rows) * (capacity + 1) > limit:
                raise MemoryError("reference and declared row capacity exceed max_rows")
            neighbors = provider.unpacked(rows).states
        if len(neighbors) + len(rows) > limit:
            raise MemoryError("reference and neighbors exceed max_rows")
        support = torch.cat((rows, neighbors)).unique(dim=0)
        jump = IndependentRule.from_model(space, support, model, chunk_size=chunk_size)
        single = FermionHopRule()
        moves = (single, DoubleExcitationRule(), single, jump)
        kwargs.setdefault("n_discard", max(16, 5 * len(space.dims)))
        return cls(space, rule=moves, **kwargs)

    @property
    def rank_local(self) -> bool:
        return self.sampling_power == 2

    def with_discard(self, sweeps: int) -> Self:
        """Return a sampler discarding the given sweeps on every draw."""
        sweeps = index(sweeps)
        if sweeps < 0:
            raise ValueError("n_discard_per_chain must be nonnegative")
        sampler = copy(self)
        sampler.n_discard = sampler.n_rethermalize = sweeps
        sampler._graph_cache = None
        return sampler

    @property
    def sampling_key(self) -> tuple[object, ...]:
        """Changes to the transition law invalidate a state's current draw."""
        return (
            id(self.space),
            id(self.rule),
            self.sampling_power,
            self.n_chains,
            self.sweep_size,
            self.n_discard,
            self.n_rethermalize,
        )

    def initial_state(
        self, configurations: _Configurations, *, device: torch.device | str
    ) -> SamplerState:
        """Copy one reference or one configuration per local chain into this sector."""
        x = torch.as_tensor(configurations, device=device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = self.space.check(x)
        if len(x) not in (1, self.n_chains):
            raise ValueError("expected one reference or one configuration per local chain")
        return SamplerState(
            x.expand(self.n_chains, -1).clone(memory_format=torch.contiguous_format)
        )

    def storage_rows(self, draws: int) -> int:
        """A partial final sweep retains storage for every chain."""
        return ((draws + self.n_chains - 1) // self.n_chains) * self.n_chains

    def sample_view(self, batch: SampleBatch) -> torch.Tensor:
        """View complete time-major sweeps as [chains, draws, sites] without copying."""
        x = batch.configurations
        if len(x) % self.n_chains:
            return x
        return x.unflatten(0, (len(x) // self.n_chains, self.n_chains)).transpose(0, 1)

    def graph_report(self) -> Mapping[str, object] | None:
        """Return bounded CUDA Graph cache statistics if initialized, else None."""
        cache = self._graph_cache
        return None if not cache else cache.report()

    def _initial(self, model, generator):
        x = self.space.random_states(self.n_chains, generator=generator)
        logs = wavefunction_values(model, x)
        for attempt in range(33):
            nodes = logs.real == -torch.inf
            if not torch.any(nodes):
                return x, logs
            if attempt == 32:
                break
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

    def _proposal(self, model, x, logs, generator, rule=None, evaluate=None):
        if rule is None:
            rule = self.rule
            if not callable(rule):
                raise TypeError("an ordered sweep requires an explicit step rule")
        proposed, correction = cast(MetropolisRule, rule)(self.space, x, generator=generator)
        _check_move(x, proposed, correction)
        legal = self.space.contains(proposed)
        candidate = torch.where(legal[:, None], proposed, x)
        values = None if evaluate is None else evaluate(x, logs, candidate)
        new_logs = (
            wavefunction_values(model, candidate)
            if values is None
            else check_wavefunction_values(values, candidate)
        )
        if new_logs.is_complex() and not logs.is_complex():
            raise ValueError("complex proposal phases require complex log amplitudes for all rows")
        return candidate, new_logs.to(logs.dtype), legal, correction

    def _trial(self, model, x, logs, generator, rule=None, evaluate=None, *, power=None):
        """Evaluate the log Hastings ratio, with zero weight for forbidden trials."""
        candidate, new_logs, legal, correction = self._proposal(
            model, x, logs, generator, rule, evaluate
        )
        valid = _valid_log(new_logs)
        invalid = (~valid).any()
        nonzero = valid & (new_logs.real != -torch.inf)
        delta = new_logs.real - logs.real
        if power is None:
            log_alpha = self.sampling_power * delta
        else:
            # A zero-temperature-exponent replica has uniform support, including nodes.
            nonzero |= valid & (power == 0)
            log_alpha = torch.where(power == 0, 0.0, power * delta)
        if correction is not None:
            correction_valid = torch.isfinite(correction) | (correction == -torch.inf)
            invalid |= (~correction_valid & legal).any()
            log_alpha = log_alpha + correction
            # A zero reverse probability is an unconditional rejection.
            nonzero &= correction_valid & (correction != -torch.inf)
        return candidate, new_logs, log_alpha, legal & nonzero, invalid

    def _transition(self, model, x, logs, generator, rule=None, evaluate=None):
        candidate, new_logs, log_ratio, allowed, invalid = self._trial(
            model, x, logs, generator, rule, evaluate
        )
        u = torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator)
        accept = allowed & (u.log() < log_ratio)
        return (
            torch.where(accept[:, None], candidate, x),
            torch.where(accept, new_logs, logs),
            invalid,
        )

    @torch.no_grad()
    def sample(
        self,
        model: _Wavefunction,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: SamplerState | None = None,
    ) -> tuple[SampleBatch, SamplerState | None]:
        """Return time-major SampleBatch and the updated persistent SamplerState."""
        n_samples = index(n_samples)
        if n_samples < 0:
            raise ValueError("sample count must be nonnegative")
        args = (model, n_samples, generator, state)
        if self.parallel.group is not None and not self.rank_local and not coordinated():
            with coordination_scope(self.parallel, generator.device):
                result = before_collective(self._draw, *args)
        else:
            result = before_collective(self._draw, *args)
        x, logs, invalid, before, new_state = result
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
                # A memory-managed state owns its bounded trajectory cache.
                if (
                    isinstance(cache, SamplerGraphCache)
                    or getattr(model, "cuda_graph_safe", False) is not True
                ):
                    if not isinstance(cache, SamplerGraphCache):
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
        evaluate = None
        prepare = prepare_metropolis.resolve(model)
        if (
            prepare is not None
            and precision_identity() is None
            and (not isinstance(model, torch.nn.Module) or has_plain_tree(model))
        ):
            evaluate = prepare(x)
        if (
            fused
            and evaluate is None
            and self._fp64_graph_enabled
            and use_row_amplitude_graph(x.device, len(x))
            and getattr(model, "cuda_graph_safe", False) is True
            and isinstance(model, torch.nn.Module)
        ):
            from nqs_torch._kernels.native.cuda.sampler_graph import RowAmplitudeGraph

            if self._graph_cache is None:
                self._graph_cache = RowAmplitudeGraph()
            if isinstance(self._graph_cache, RowAmplitudeGraph):
                evaluate = self._graph_cache.proposals(model, x)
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
                    next_x, logs, failure = self._transition(
                        model, x, logs, generator, rule, evaluate
                    )
                    invalid |= failure
                    if i >= discard:
                        count += (next_x != x).any(1).sum()
                else:
                    candidate, trial, legal, correction = self._proposal(
                        model, x, logs, generator, rule, evaluate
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


class ParallelTempering(MetropolisSampler):
    """Exchange neighboring inverse temperatures, retaining only beta=1.

    Each rank stores every replica in beta-major order. Acceptance counts
    measure local proposals across all replicas, excluding exchanges.
    """

    def __init__(
        self,
        space: Space,
        *,
        betas: Iterable[float],
        rule: _Sweep | None = None,
        **kwargs: Unpack[_ChainOptions],
    ) -> None:
        super().__init__(space, rule=rule, **kwargs)
        self.betas: tuple[float, ...] = tuple(map(float, betas))
        if (
            len(self.betas) < 2
            or self.betas[0] != 1
            or not all(a > b >= 0 for a, b in zip(self.betas, self.betas[1:], strict=False))
        ):
            raise ValueError("betas must decrease strictly from 1 to a nonnegative value")

    @property
    def sampling_key(self) -> tuple[object, ...]:
        return (*super().sampling_key, self.betas)

    def checkpoint_metadata(self) -> dict[str, float | tuple[float, ...]]:
        return dict(
            betas=self.betas,
            chains=self.n_chains,
            power=self.sampling_power,
            sweep_size=self.sweep_size,
            discard=self.n_discard,
            refresh=self.n_rethermalize,
        )

    def storage_rows(self, draws: int) -> int:
        return super().storage_rows(draws) + 3 * self.n_chains * len(self.betas)

    def initial_state(
        self, configurations: _Configurations, *, device: torch.device | str
    ) -> SamplerState:
        base = super().initial_state(configurations, device=device)
        return SamplerState(base.configurations.repeat(len(self.betas), 1))

    def _draw(self, model, n_samples, generator, state):
        if not n_samples:
            return super()._draw(model, n_samples, generator, state)
        n = self.n_chains
        r = len(self.betas)
        if state is None:
            x, logs = self._initial(model, generator)
            x, logs = x.repeat(r, 1), logs.repeat(r)
            sweep = 0
        else:
            x = self.space.check(state.configurations)
            if len(x) != n * r or x.device != torch.empty(0, device=generator.device).device:
                raise ValueError("persistent replicas do not match sampler and generator")
            logs = wavefunction_values(model, x)
            sweep = state.sweeps
        beta = torch.tensor(self.betas, device=x.device, dtype=torch.float64)
        power = self.sampling_power * beta.repeat_interleave(n)
        steps = -(-n_samples // n)
        discard = self.n_discard if not sweep else self.n_rethermalize
        count = x.new_zeros(())
        invalid = ~_valid_log(logs).all()
        rows, values = [], []
        for t in range(steps + discard):
            for rule in _sweep_rules(self.rule, self.sweep_size):
                y, new, ratio, allowed, bad = self._trial(
                    model, x, logs, generator, rule, power=power
                )
                invalid |= bad
                accept = allowed & (
                    torch.rand(
                        r * n, device=x.device, dtype=torch.float64, generator=generator
                    ).log()
                    < ratio
                )
                if t >= discard:
                    count += accept.sum()
                x = torch.where(accept[:, None], y, x)
                logs = torch.where(accept, new, logs)
            start = (sweep + t) % 2 if r > 2 else 0
            a = slice(start, r - 1, 2)
            b = slice(start + 1, r, 2)
            z = logs.view(r, n)
            states = x.view(r, n, -1)
            ratio = self.sampling_power * (beta[a] - beta[b])[:, None] * (z[b].real - z[a].real)
            swap = (
                torch.rand(
                    ratio.shape, device=x.device, dtype=torch.float64, generator=generator
                ).log()
                < ratio
            )
            for v, m in ((states, swap[..., None]), (z, swap)):
                v[a], v[b] = torch.where(m, v[b], v[a]), torch.where(m, v[a], v[b])
            if t >= discard:
                rows.append(x[:n].clone())
                values.append(logs[:n].clone())
                invalid |= (logs[:n].real == -torch.inf).any()
        if invalid:
            raise NumericalValueError("invalid tempered proposal or retained wavefunction node")
        before = sweep + discard
        result = SamplerState(x, before + steps, int(count), steps * n * r * self.sweep_size)
        return torch.cat(rows)[:n_samples], torch.cat(values)[:n_samples], invalid, before, result
