"""Variational energy minimization using a user-selected state and optimizer."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import torch

from nqs_torch._precision.failure import (
    NumericalFailure,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import SpectrumAudit
from nqs_torch.gradient import trainable_parameters
from nqs_torch.gradient._log_derivatives import unflatten
from nqs_torch.stats import EnergyStats, energy_statistics

from ._loop import (
    StepMonitor,
    apply_direction,
    audit_state,
    chain_acceptance,
    finite_direction,
    run_steps,
)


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
        stage = StepMonitor("vmc", device, diagnostics)
        parameters = trainable_parameters(self.state.model)
        if not parameters:
            raise ValueError("VMC needs at least one trainable parameter")
        self.optimizer.zero_grad(set_to_none=True)
        attempt_scope = getattr(self.state, "_precision_attempt", nullcontext)
        fallback = getattr(self.state, "_retry_reference", None)
        with attempt_scope():
            try:
                prepared = self._prepare_step(stage, parameters, parallel, device, diagnostics)
            except NumericalFailure as exc:
                if fallback is None or not fallback(exc, seconds=perf_counter() - stage.start):
                    raise
                stage.timings.clear()
                prepared = self._prepare_step(stage, parameters, parallel, device, diagnostics)
        energy, norm, direction, solver, statistics, acceptance_rate, sampling = prepared
        with coordination_scope(parallel, device):
            stage(
                "update", before_collective, apply_direction, self.optimizer, parameters, direction
            )
        self.state.reset()
        invalid = ~torch.stack([torch.isfinite(p.detach()).all() for p in parameters]).all()
        if parallel.max_(invalid.to(torch.int32)):
            raise _InvalidUpdate(
                "VMC optimizer produced nonfinite parameters. Restore the last valid checkpoint."
            )
        self.iteration += 1
        seconds, timings, peak_cpu, peak_gpu, reserved = stage.finish(parallel)
        return VMCStep(
            self.iteration,
            energy,
            norm,
            seconds,
            statistics,
            acceptance_rate,
            timings,
            peak_cpu,
            peak_gpu,
            None if solver is None else solver.residual,
            None if solver is None else solver.iterations,
            sampling,
            reserved,
            getattr(self.state, "_precision_fallback", None),
            getattr(solver, "dual_residual", None),
        )

    def _prepare_step(self, stage, parameters, parallel, device, diagnostics):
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
                    stage.timings["gradient"] = 0.0  # The force is included in natural_gradient.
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
                acceptance_rate = chain_acceptance(self.state, parallel, device)
        else:
            energy, gradient = stage("rayleigh_gradient", self.state.expect_and_grad, self.H)
        norm = torch.stack([g.detach().norm() for g in gradient]).norm()
        direction = gradient if solver is None else unflatten(solver.direction, parameters)

        def valid():
            finite = torch.isfinite(energy) & torch.isfinite(norm)
            if solver is not None:
                finite &= finite_direction(solver.direction, direction)
            # Copy metrics once, at the mandatory pre-update check.
            values = (
                (energy.real, energy.imag, norm, finite)
                if energy.is_complex()
                else (energy, norm, finite)
            )
            *parts, size, ok = torch.stack(values).tolist()
            if not ok:
                raise _InvalidUpdate("VMC energy, gradient and direction must be finite")
            return (complex(*parts) if len(parts) == 2 else parts[0]), size

        with nullcontext() if coordinated() else coordination_scope(parallel, device):
            mean, size = before_collective(valid)
        return mean, size, direction, solver, statistics, acceptance_rate, sampling

    def audit(
        self, *, sampling=None, n_samples: int | None = None, seed: int | None = None, **options
    ) -> SpectrumAudit:
        """Measure frozen physical roots with a separate RNG. See ``audit_subspace``."""
        return audit_state(
            self.H, self.state, sampling=sampling, n_samples=n_samples, seed=seed, **options
        )

    def run(self, n_steps, *, callback=None, log=None, log_every=1):
        """Run a fixed number of steps and observe the selected pre-update results."""
        return run_steps(self, n_steps, callback, log_every, log)
