"""Variational energy minimization using a user-selected state and optimizer."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from operator import index
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import torch

from nqs_torch._precision.failure import NumericalFailure, before_collective
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters
from nqs_torch.gradient._log_derivatives import unflatten
from nqs_torch.stats import EnergyStats, energy_statistics


class _InvalidUpdate(FloatingPointError, NumericalFailure):
    pass


@dataclass(frozen=True)
class VMCStep:
    """Pre-update energy and diagnostics from one optimization step."""

    iteration: int
    energy: float | complex
    gradient_norm: float
    seconds: float
    statistics: EnergyStats | None = None
    acceptance_rate: float | None = None
    stage_seconds: dict[str, float] | None = None
    peak_cpu_bytes: int | None = None
    peak_gpu_bytes: int | None = None
    solver_residual: float | None = None
    solver_iterations: int | None = None
    sampling: dict | None = None
    peak_gpu_reserved_bytes: int | None = None
    precision_fallback: dict | None = None
    solver_dual_residual: float | None = None


class VMC:
    """Compose independent variational state, estimator and PyTorch optimizer."""

    def __init__(self, H, *, state, optimizer, estimator=None, preconditioner=None):
        self.H = H
        self.state = state
        self.optimizer: torch.optim.Optimizer = optimizer
        self.estimator = estimator
        self.preconditioner = preconditioner
        self.iteration = 0
        if (estimator is not None or preconditioner is not None) and not hasattr(state, "estimate"):
            raise ValueError("row estimators and natural gradients require a sampled state")

    def step(self, *, diagnostics=True):
        """Compute and apply one variational gradient update."""
        device = model_device(self.state.model)
        parallel = getattr(self.state, "parallel", SampleParallel())
        timings = {}

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def stage(name, fn, *args, **kwargs):
            start = perf_counter()
            with torch.profiler.record_function(f"vmc::{name}"):
                value = fn(*args, **kwargs)
            if diagnostics:
                sync()
                timings[name] = perf_counter() - start
            return value

        if diagnostics:
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        parameters = trainable_parameters(self.state.model)
        if not parameters:
            raise ValueError("VMC needs at least one trainable parameter")
        self.optimizer.zero_grad(set_to_none=True)
        attempt_scope = getattr(self.state, "_precision_attempt", nullcontext)
        fallback = getattr(self.state, "_retry_reference", None)
        with attempt_scope():
            try:
                prepared = self._prepare_step(
                    stage, parameters, parallel, device, diagnostics, timings
                )
            except NumericalFailure as exc:
                if fallback is None or not fallback(exc, seconds=perf_counter() - start):
                    raise
                timings.clear()
                prepared = self._prepare_step(
                    stage, parameters, parallel, device, diagnostics, timings
                )
        energy, norm, direction, solver, statistics, acceptance_rate, sampling = prepared
        for parameter, derivative in zip(parameters, direction, strict=True):
            parameter.grad = derivative
        stage("update", self.optimizer.step)
        self.state.reset()
        invalid = ~torch.stack([torch.isfinite(p.detach()).all() for p in parameters]).all()
        if parallel.max_(invalid.to(torch.int32)):
            raise _InvalidUpdate(
                "VMC optimizer produced nonfinite parameters. Restore the last valid checkpoint."
            )
        self.iteration += 1
        seconds = perf_counter() - start
        peak_gpu, peak_cpu, reserved = None, None, None
        if diagnostics:
            timed = torch.tensor([*timings.values(), seconds], device=device, dtype=torch.float64)
            *times, seconds = parallel.max_(timed).tolist()
            timings = dict(zip(timings, times, strict=True))
            peak_cpu = getrusage(RUSAGE_SELF).ru_maxrss * 1024
            if device.type == "cuda":
                peak_gpu = torch.cuda.max_memory_allocated(device)
                reserved = torch.cuda.max_memory_reserved(device)
            peaks = torch.tensor(
                [peak_cpu, peak_gpu or 0, reserved or 0], device=device, dtype=torch.int64
            )
            peak_cpu, _peak_gpu, _reserved = parallel.max_(peaks).tolist()
            reserved = _reserved if device.type == "cuda" else None
            peak_gpu = _peak_gpu if device.type == "cuda" else None
        return VMCStep(
            self.iteration,
            energy.item(),
            norm.item(),
            seconds,
            statistics,
            acceptance_rate,
            timings if diagnostics else None,
            peak_cpu,
            peak_gpu,
            None if solver is None else solver.residual,
            None if solver is None else solver.iterations,
            sampling,
            reserved,
            getattr(self.state, "_precision_fallback", None),
            getattr(solver, "dual_residual", None),
        )

    def _prepare_step(self, stage, parameters, parallel, device, diagnostics, timings):
        statistics, acceptance_rate, solver = None, None, None
        sampling = None
        if hasattr(self.state, "estimate"):
            preconditioner = self.preconditioner
            if getattr(self.state, "memory", None) is not None:
                before_collective(self.state._plan_memory, self.H, optimizer=self.optimizer)
            draw = getattr(self.state, "_sample_for_estimate", None)
            samples = (
                stage("sample", self.state.sample)
                if draw is None
                else stage("sample", draw, self.estimator)
            )
            estimate = stage(
                "local_energy",
                self.state.estimate,
                self.H,
                estimator=self.estimator,
                samples=samples,
            )
            if getattr(self.state, "memory", None) is not None:
                preconditioner = self.state._solver_with_memory(preconditioner, estimate)
            fused_direction = getattr(self.state, "_fused_direction", None)
            joint = (
                fused_direction(preconditioner)
                if fused_direction is not None and preconditioner is not None
                else None
            )
            combined = None
            if joint is not None:
                combined = stage("natural_gradient", joint, estimate.for_derivatives)
            if combined is not None:
                solver, force = combined
                energy, gradient = estimate.mean, unflatten(force, parameters)
                if diagnostics:
                    timings["gradient"] = 0.0  # The force is included in natural_gradient.
            else:
                energy, gradient = stage("gradient", self.state.expectation_gradient, estimate)
                if preconditioner is not None:
                    solve = preconditioner.direction
                    execute = getattr(self.state, "_precision_call", None)
                    if execute is not None:
                        solve = partial(execute, "derivative", solve)
                    solver = stage(
                        "natural_gradient",
                        solve,
                        self.state.model,
                        estimate.for_derivatives,
                        gradient,
                        chunk_size=self.state.chunk_size,
                        parallel=parallel,
                    )
            if diagnostics:

                def summarize():
                    return energy_statistics(
                        estimate.samples,
                        estimate.values,
                        estimate.weights,
                        estimate.mean,
                        parallel=parallel,
                        m2_real=estimate.m2_real,
                        m2_abs=estimate.m2_abs,
                    )

                statistics = stage("statistics", summarize)
                sampler = getattr(self.state, "sampler", None)
                metrics = getattr(sampler, "diagnostics", None)
                if isinstance(metrics, dict) and "n_samples_local" in metrics:
                    batch = estimate.samples
                    unique = (
                        len(batch.configurations)
                        if batch.counts is not None
                        else len(batch.configurations.unique(dim=0))
                    )
                    local = metrics["n_samples_local"]
                    n, u = parallel.sum_(batch.configurations.new_tensor([local, unique])).tolist()
                    sampling = dict(
                        metrics,
                        n_samples_global=n,
                        n_unique_local=unique,
                        n_unique_local_sum=u,
                        compression_ratio=n / u if u else None,
                    )
                sampler_state = getattr(self.state, "sampler_state", None)
                if sampler_state is not None and hasattr(sampler_state, "attempts"):
                    counters = torch.tensor(
                        [sampler_state.accepted, sampler_state.attempts],
                        device=device,
                        dtype=torch.int64,
                    )
                    accepted, attempts = parallel.sum_(counters).tolist()
                    acceptance_rate = accepted / attempts if attempts else None
        else:
            energy, gradient = stage("rayleigh_gradient", self.state.expect_and_grad, self.H)
        norm = torch.stack([g.detach().norm() for g in gradient]).norm()
        direction = gradient if solver is None else unflatten(solver.direction, parameters)

        def valid():
            finite = torch.isfinite(energy) & torch.isfinite(norm)
            if solver is not None:
                finite &= torch.isfinite(solver.direction).all()
                # A finite FP64 direction can overflow when cast to model precision.
                for update in direction:
                    if update.dtype != solver.direction.dtype:
                        finite &= torch.isfinite(update).all()
            if not finite:
                raise _InvalidUpdate("VMC energy, gradient and direction must be finite")

        before_collective(valid)
        return energy, norm, direction, solver, statistics, acceptance_rate, sampling

    def run(self, n_steps, *, callback=None, log_every=1):
        """Run a fixed number of steps and observe the selected pre-update results."""
        n_steps, log_every = index(n_steps), index(log_every)
        if n_steps < 0 or log_every < 1:
            raise ValueError("n_steps must be nonnegative and log_every positive")
        result = None
        for step in range(n_steps):
            observe = self.iteration % log_every == 0 or step == n_steps - 1
            result = self.step(diagnostics=observe)
            if callback is not None and observe:
                callback(result)
        return result
