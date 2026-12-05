"""Monte Carlo state with rank-local chains and globally weighted observables."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property, partial, wraps
from operator import index

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._precision.policy import REFERENCE, PrecisionPolicy, as_policy
from nqs_torch._precision.runtime import (
    PrecisionExecution,
    precision_identity,
    reference_scope,
    uses_precision,
)
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.estimator._observations import Observations, observe_counts
from nqs_torch.gradient import energy_gradient
from nqs_torch.sampler import SampleBatch
from nqs_torch.wavefunction import _sampling_signature


def _precision_role(role):
    def decorate(operation):
        @wraps(operation)
        def call(self, *args, **kwargs):
            return self._precision_call(role, operation, self, *args, **kwargs)

        return call

    return decorate


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Rank-local rows and weights, plus the global average of the observable."""

    samples: SampleBatch
    values: torch.Tensor
    weights: torch.Tensor
    mean: torch.Tensor
    _centered: torch.Tensor | None = None

    m2_real: torch.Tensor | None = None
    m2_abs: torch.Tensor | None = None

    @property
    def centered_values(self):
        """Energy deviations evaluated before restoring the absolute energy offset."""
        return self.values - self.mean if self._centered is None else self._centered

    @cached_property
    def for_derivatives(self):
        """Combine equal center derivatives after independent row estimates are formed."""
        states = self.samples.configurations
        if len(states) <= 1:
            return self
        x, inverse = torch.unique(states, dim=0, return_inverse=True)
        if len(x) == len(states):
            return self
        mass = self.weights.new_zeros(len(x)).index_add_(0, inverse, self.weights)
        numerators = self.values.new_zeros(len(x)).index_add_(
            0, inverse, self.weights * self.centered_values
        )
        # Covariance and metric use the summed mass of each repeated center.
        centered = numerators / torch.where(mass > 0, mass, 1.0)
        return MonteCarloEstimate(SampleBatch(x), self.mean + centered, mass, self.mean, centered)


class MCState:
    """Sample a model against any compatible operator.

    n_samples is global and divided across the explicit process group.
    The sampler is configured with this rank's chain count. A new sample
    refreshes model-dependent values and advances persistent configurations.
    """

    def __init__(
        self,
        model,
        sampler,
        *,
        n_samples=8192,
        chunk_size=4096,
        seed=0,
        parallel=SampleParallel(),
        device=None,
        precision=None,
    ):
        self.model = model
        self.sampler = sampler
        self.parallel = parallel
        self.n_samples, self.chunk_size = map(index, (n_samples, chunk_size))
        if min(self.n_samples, self.chunk_size) < 1:
            raise ValueError("sample count and chunk size must be positive")
        device = model_device(model) if device is None else torch.device(device)
        self.seed = index(seed)
        seed_rank = (self.seed + 2 * parallel.rank) % (1 << 64)
        self.sampler_rng = torch.Generator(device=device).manual_seed(seed_rank)
        self.estimator_rng = torch.Generator(device=device).manual_seed((seed_rank + 1) % (1 << 64))
        self.sampler_state: object = None
        self._precision_explicit = precision is not None
        self._precision_resume = None
        self._set_precision(precision)

    def _set_precision(self, precision):
        with coordination_scope(self.parallel, self.sampler_rng.device):
            policy, execution = before_collective(self._resolve_precision, precision)
        self._check_precision_ranks(policy, execution)
        self._precision_policy = policy
        self._precision_execution = execution
        self._precision_fallback = None

    def _resolve_precision(self, precision):
        policy = as_policy(precision)
        execution = (
            None
            if policy == REFERENCE
            else PrecisionExecution(self.model, self.sampler_rng.device, policy)
        )
        return policy, execution

    def _check_precision_ranks(self, policy, execution):
        if self.parallel.group is not None:
            device = self.sampler_rng.device
            effective = {} if execution is None else execution.report()["effective"]
            signature = (policy.to_dict(), effective, device.type)
            root_signature = self.parallel.broadcast_object(signature)
            different = torch.tensor(signature != root_signature, device=device, dtype=torch.int32)
            if self.parallel.max_(different).item():
                raise ValueError("ranks must have the same requested and effective precision")

    def set_precision(self, precision):
        """Resolve a new policy and restart the chains for its target distribution."""
        self._set_precision(precision)
        self._precision_explicit = True
        self._precision_resume = None
        self.reset(chains=True)

    @property
    def precision(self):
        """The requested policy. Call set_precision to change numerical execution."""
        return self._precision_policy

    def precision_report(self):
        """Return the requested and effective wavefunction execution policy."""
        execution = self._precision_execution
        if execution is None:
            execution = PrecisionExecution(self.model, self.sampler_rng.device, REFERENCE)
        report = execution.report()
        report["requested"] = self.precision.to_dict()
        report["numerical_fallback"] = self._precision_fallback
        report["resume"] = self._precision_resume
        return report

    def _prepare_precision_resume(self, saved, *, changed_device):
        saved_policy = REFERENCE if saved is None else PrecisionPolicy.from_dict(saved["requested"])
        policy, execution = self._resolve_precision(
            self.precision if self._precision_explicit else saved_policy
        )
        plan = {} if execution is None else execution.report()["effective"]
        fallback = None if saved is None else saved["numerical_fallback"]
        changed = changed_device or policy != saved_policy
        if saved is not None:
            changed |= saved["device"] != str(self.sampler_rng.device)
            changed |= fallback is None and saved["effective"] != plan
            target = execution or PrecisionExecution(self.model, self.sampler_rng.device, REFERENCE)
            if fallback is None and "backend" in saved:
                changed |= saved["backend"] != target.report()["backend"]
        if not changed and fallback is not None:
            execution = None
        return policy, execution, None if changed else fallback, changed

    def _resume_precision(self, policy, execution, fallback, changed, *, changed_device):
        self._precision_policy, self._precision_execution, self._precision_fallback = (
            policy,
            execution,
            fallback,
        )
        self._precision_resume = {"changed_policy": changed, "rng_reinitialized": changed_device}
        self.reset(chains=changed)

    def invalidate_precision(self):
        """Invalidate compute copies and chains after out-of-band model changes."""
        self.set_precision(self.precision)

    def _precision_call(self, role, operation, *args, **kwargs):
        execution = self._precision_execution
        if execution is None and self._precision_fallback is None:
            if precision_identity() is not None:
                with reference_scope():
                    return operation(*args, **kwargs)
            return operation(*args, **kwargs)
        if execution is None or not execution.lowered:
            with self._precision_attempt(), reference_scope():
                return operation(*args, **kwargs)
        with self._precision_attempt(), execution.scope(role):
            return operation(*args, **kwargs)

    def _precision_attempt(self):
        execution = self._precision_execution
        if (
            self.parallel.group is not None
            and (
                self._precision_fallback is not None
                or (execution is not None and execution.lowered)
            )
            and not coordinated()
        ):
            return coordination_scope(self.parallel, self.sampler_rng.device)
        return nullcontext()

    def _retry_reference(self, error, *, seconds):
        execution = self._precision_execution
        if execution is None or not execution.lowered or self.precision.on_failure != "reference":
            return False
        self._precision_fallback = {
            "reason": str(error),
            "failed_attempt_seconds": seconds,
            "rng": "preserved after failed attempt",
            "retries": 1,
        }
        self._precision_execution = None
        self.reset(chains=True)
        return True

    @_precision_role("value")
    def sample(self):
        """Return this rank's share of the global batch at the current parameters."""
        _, n_local = self.parallel.partition(self.n_samples)
        samples, state = self._local_call(
            self.sampler.sample,
            self.model,
            state=self.sampler_state,
            n_samples=n_local,
            generator=self.sampler_rng,
        )
        self.sampler_state = state
        return samples

    def _local_call(self, fn, *args, **kwargs):
        if self.parallel.group is None or not getattr(self.sampler, "rank_local", False):
            return fn(*args, **kwargs)
        if coordinated():
            return before_collective(fn, *args, **kwargs)
        error = None
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            error = exc
        failed = torch.tensor(error is not None, device=self.sampler_rng.device, dtype=torch.int32)
        if self.parallel.max_(failed).item():
            raise RuntimeError("rank-local sample or estimate failed") from error
        return result

    @_precision_role("value")
    def _sample_for_estimate(self, estimator):
        # Only this private immediately-consumed sample can supply a center cache.
        self._fresh = None
        if (
            not getattr(self.model, "sample_log_reuse", False)
            or not getattr(self.sampler, "provides_sample_logs", False)
            or not getattr(estimator, "reuse_sample_logs", estimator is None)
        ):
            return self.sample()
        key = _sampling_signature(self.model, self.sampler_rng.device)
        batch = self.sample()
        if key is not None and batch.log_psi is not None:
            self._fresh = (batch, batch.configurations._version, batch.log_psi._version, key)
        return batch

    @torch.no_grad()
    @_precision_role("value")
    def estimate(self, H, *, estimator=None, samples=None):
        """Evaluate one observable with globally normalized sample weights."""
        if estimator is None:
            estimator = LocalEnergyEstimator(chunk_size=self.chunk_size)
        if samples is None:
            samples = self._sample_for_estimate(estimator)
        fresh = getattr(self, "_fresh", None)
        self._fresh = None
        known = None
        if (
            fresh is not None
            and fresh[0] is samples
            and fresh[1:3] == (samples.configurations._version, samples.log_psi._version)
            and fresh[3] == _sampling_signature(self.model, self.sampler_rng.device)
            and getattr(H, "space", None) is getattr(self.sampler, "space", None)
        ):
            known = samples.log_psi
        weights = samples.normalized_weights(self.parallel)
        if samples.counts is not None:
            positive = weights > 0
            if not positive.all():
                samples = SampleBatch(
                    samples.configurations[positive],
                    weights=None if samples.weights is None else samples.weights[positive],
                    counts=samples.counts[positive],
                    log_psi=None if samples.log_psi is None else samples.log_psi[positive],
                )
                known = None if known is None else known[positive]
                weights = weights[positive]

        def observe():
            batch_estimator = getattr(estimator, "estimate_batch", None)
            if samples.counts is None and known is None:
                obs = Observations(
                    estimator(H, self.model, samples.configurations, generator=self.estimator_rng)
                )
            elif batch_estimator is not None:
                obs = batch_estimator(
                    H,
                    self.model,
                    samples,
                    generator=self.estimator_rng,
                    chunk_size=self.chunk_size,
                    **({"known_logs": known} if known is not None else {}),
                )
            else:
                obs = observe_counts(
                    estimator, H, self.model, samples, self.estimator_rng, self.chunk_size
                )
            shape = (len(samples.configurations),)
            device = samples.configurations.device
            if (
                not isinstance(obs.values, torch.Tensor)
                or obs.values.shape != shape
                or obs.values.device != device
            ):
                raise ValueError("estimator must return [B] on the configuration device")
            if (obs.m2_real is None) != (obs.m2_abs is None) or any(
                t.shape != shape or t.device != device or not t.is_floating_point()
                for t in (obs.m2_real, obs.m2_abs)
                if t is not None
            ):
                raise ValueError(
                    "both within-row moments must be real [B] on the configuration device"
                )
            return obs

        obs = before_collective(observe) if coordinated() else self._local_call(observe)
        values = obs.values
        # Empty ranks and real/complex model outputs need agreement on collective dtype.
        values = values.to(torch.complex128)
        anchor = (
            torch.view_as_real(values).amax(0)
            if len(values)
            else values.real.new_full((2,), -torch.inf)
        )
        invalid = ~torch.isfinite(values).all()
        if obs.m2_real is not None:
            invalid |= ~(
                torch.isfinite(obs.m2_real)
                & torch.isfinite(obs.m2_abs)
                & (obs.m2_real >= 0)
                & (obs.m2_abs >= 0)
            ).all()
        checks = self.parallel.max_(torch.cat((anchor, invalid[None])))
        if checks[2]:
            raise NumericalValueError("estimator returned nonfinite sample values")
        # Remove a common offset before the reduction so a constant observable has zero force.
        anchor = torch.complex(checks[0], checks[1])
        offsets = values - anchor
        shift = self.parallel.sum_((weights * offsets).sum())
        return MonteCarloEstimate(
            samples, values, weights, anchor + shift, offsets - shift, obs.m2_real, obs.m2_abs
        )

    def expect(self, H, *, estimator=None):
        """Return the sample-weighted global expectation."""
        return self.estimate(H, estimator=estimator).mean

    def expect_and_grad(self, H, *, estimator=None):
        """Return the global mean and energy gradient estimated from the same samples."""
        return self.expectation_gradient(self.estimate(H, estimator=estimator))

    @_precision_role("derivative")
    def expectation_gradient(self, estimate):
        """Transform a frozen local-energy estimate into the global covariance gradient."""
        estimate = self._gradient_rows(estimate)
        derivatives = energy_gradient(
            self.model,
            estimate.samples.configurations,
            estimate.weights,
            estimate.centered_values,
            chunk_size=self.chunk_size,
            parallel=self.parallel,
        )
        return estimate.mean, derivatives

    def _gradient_rows(self, estimate):
        x = estimate.samples.configurations
        if (
            self.parallel.group is not None
            and x.device.type == "cuda"
            and uses_precision(self.model)
        ):
            from .._kernels.native.cuda.vjp_graph import eligible_execution

            # Preserve each weighted residual in the linear covariance VJP. The
            # normal rank batch can replay without a shape-changing unique pass.
            if eligible_execution(self.model, x, self.chunk_size):
                return estimate
        return estimate.for_derivatives

    def _fused_direction(self, preconditioner):
        # A fused covariance force is valid only for the standard state gradient.
        joint = getattr(preconditioner, "_direction_with_force", None)
        if joint is None or (
            getattr(self.expectation_gradient, "__func__", None) is not MCState.expectation_gradient
        ):
            return None
        return partial(
            self._precision_call,
            "derivative",
            joint,
            self.model,
            chunk_size=self.chunk_size,
            parallel=self.parallel,
        )

    def reset(self, *, chains=False):
        """Discard model-dependent data. Optionally discard persistent chains as well."""
        self._fresh = None
        if self._precision_execution is not None:
            self._precision_execution.invalidate()
        if chains:
            self.sampler_state = None
