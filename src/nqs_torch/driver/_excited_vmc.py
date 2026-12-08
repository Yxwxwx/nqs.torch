"""Unified excited-state VMC optimization driver composing Route A and Route B objectives."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from operator import index
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Any

import torch

from nqs_torch._precision.failure import NumericalFailure, before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import FrozenSnapshot
from nqs_torch.optimizer import solve_natural_gradient


class _InvalidExcitedUpdate(FloatingPointError, NumericalFailure):
    pass


@dataclass(frozen=True)
class ExcitedVMCStep:
    """Pre-update objective, energy, gradient, solver, and resource diagnostics for one step."""

    iteration: int
    loss: float
    physical_energy: float
    energy_imag: float
    gradient_norm: float
    seconds: float
    stage_seconds: dict[str, float] | None = None
    solver_residual: float | None = None
    solver_iterations: int | None = None
    solver_dual_residual: float | None = None
    acceptance_rate: float | None = None
    sampling: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    peak_cpu_bytes: int | None = None
    peak_gpu_bytes: int | None = None
    peak_gpu_reserved_bytes: int | None = None


class ExcitedVMC:
    """Single optimization loop composing MultiState, OverlapPenalty or NES, and any optimizer/SR.

    - Preserves explicit force/metric conventions: gradient descent applies
      ``d = (G + R)^{-1} g`` (or plain ``g`` when ``preconditioner=None``) directly to
      ``parameter.grad`` without extra sign, factor-of-2, or learning-rate duplication.
    - Supports transactional rollback (parameters, buffers, optimizer, sampler state,
      RNGs, and optional beta schedule) on bounded retries without dropping samples.
    """

    def __init__(
        self,
        H,
        *,
        state,
        objective,
        optimizer: torch.optim.Optimizer,
        preconditioner=None,
        max_retries: int = 0,
    ):
        self.H = H
        self.state = state
        self.objective = objective
        self.optimizer = optimizer
        self.preconditioner = preconditioner
        self.max_retries = index(max_retries)
        if self.max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self.iteration = 0
        self.root_history: list[dict[str, Any]] = []

    def _snapshot_transaction(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "model": FrozenSnapshot(self.state.model),
            "optimizer": deepcopy(self.optimizer.state_dict()),
            "sampler_state": (
                None if self.state.sampler_state is None else self.state.sampler_state.clone()
            ),
            "sampler_rng": self.state.sampler_rng.get_state(),
            "estimator_rng": self.state.estimator_rng.get_state(),
            "cpu_rng": torch.get_rng_state(),
        }
        if self.state.device.type == "cuda":
            snap["cuda_rng"] = torch.cuda.get_rng_state(self.state.device)
        sched = getattr(self.objective, "beta_schedule", None)
        if sched is not None:
            snap["beta_schedule"] = deepcopy(sched.state_dict())
        return snap

    def _restore_transaction(self, snap: dict[str, Any]) -> None:
        snap["model"].restore()
        self.optimizer.load_state_dict(snap["optimizer"])
        self.state.sampler_state = (
            None if snap["sampler_state"] is None else snap["sampler_state"].clone()
        )
        self.state.sampler_rng.set_state(snap["sampler_rng"])
        self.state.estimator_rng.set_state(snap["estimator_rng"])
        torch.set_rng_state(snap["cpu_rng"])
        if "cuda_rng" in snap:
            torch.cuda.set_rng_state(snap["cuda_rng"], self.state.device)
        sched = getattr(self.objective, "beta_schedule", None)
        if sched is not None and "beta_schedule" in snap:
            sched.load_state_dict(snap["beta_schedule"])

    def step(self, *, diagnostics: bool = True) -> ExcitedVMCStep:
        """Compute and apply one variational update for Route A or Route B."""
        device = self.state.device
        parallel: SampleParallel = getattr(self.state, "parallel", SampleParallel())
        timings: dict[str, float] = {}

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def stage(name: str, fn, *args, **kwargs):
            t0 = perf_counter()
            with torch.profiler.record_function(f"excited_vmc::{name}"):
                value = fn(*args, **kwargs)
            if diagnostics:
                sync()
                timings[name] = perf_counter() - t0
            return value

        if diagnostics:
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        t_start = perf_counter()

        self.optimizer.zero_grad(set_to_none=True)
        need_tangent = self.preconditioner is not None

        refs = getattr(self.objective, "references", ())
        if self.state.memory is not None:
            before_collective(
                self.state.plan_memory,
                self.H,
                references=refs,
                optimizer=self.optimizer,
                need_tangent=need_tangent,
            )

        snapshot = self._snapshot_transaction() if self.max_retries > 0 else None
        evaluation = None
        solver_res = None

        for attempt in range(self.max_retries + 1):
            try:
                with coordination_scope(parallel, device):
                    evaluation = stage(
                        "objective",
                        self.objective.evaluate,
                        self.H,
                        self.state,
                        need_tangent=need_tangent,
                    )
                    if evaluation.layout.n_parameters == 0:
                        raise ValueError("ExcitedVMC needs at least one trainable parameter")
                    solver_res = None
                    if self.preconditioner is not None:
                        budget = (
                            None
                            if self.state._memory_plan is None
                            else self.state._memory_plan.get("solver_budget_bytes")
                        )
                        solver_res = stage(
                            "natural_gradient",
                            solve_natural_gradient,
                            self.preconditioner,
                            force=evaluation.force,
                            tangent=evaluation.tangent,
                            target=evaluation.target,
                            parallel=parallel,
                            memory_budget_bytes=budget,
                        )

                    def _validate():
                        ok = (
                            torch.isfinite(evaluation.loss) & torch.isfinite(evaluation.force).all()
                        )
                        if solver_res is not None:
                            ok = ok & torch.isfinite(solver_res.direction).all()
                        if not bool(ok):
                            raise _InvalidExcitedUpdate(
                                "ExcitedVMC encountered nonfinite loss, force, or update direction"
                            )

                    before_collective(_validate)
                break
            except NumericalFailure:
                if snapshot is not None:
                    self._restore_transaction(snapshot)
                if attempt >= self.max_retries:
                    raise
                # Advance RNG strictly further on each retry (attempt + 1 draws) so retries never repeat
                torch.rand(attempt + 1, device=device, generator=self.state.sampler_rng)
                timings.clear()

        assert evaluation is not None
        params = evaluation.layout.parameters
        raw_dir = evaluation.force if solver_res is None else solver_res.direction
        direction_tensors = evaluation.layout.unflatten(raw_dir)
        grad_norm = float(evaluation.force.norm().item())

        for param, deriv in zip(params, direction_tensors, strict=True):
            param.grad = deriv.to(dtype=param.dtype)
        stage("update", self.optimizer.step)
        if evaluation.tangent is not None:
            evaluation.tangent.release_cache()
        self.iteration += 1

        seconds = perf_counter() - t_start
        acceptance_rate = None
        sampling_diag = None
        peak_cpu = peak_gpu = reserved = None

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
            peak_cpu, _pg, _res = parallel.max_(peaks).tolist()
            peak_gpu = _pg if device.type == "cuda" else None
            reserved = _res if device.type == "cuda" else None

            st = self.state.sampler_state
            if st is not None and hasattr(st, "attempts"):
                local_counters = [st.accepted, st.attempts, 1]
            else:
                local_counters = [0, 0, 0]
            counters = torch.tensor(local_counters, device=device, dtype=torch.int64)
            acc, att, has_st = parallel.sum_(counters).tolist()
            acceptance_rate = (acc / att) if (has_st and att) else None
            s_diag = getattr(self.state.sampling, "diagnostics", None)
            if isinstance(s_diag, dict) and s_diag:
                sampling_diag = dict(s_diag)

        return ExcitedVMCStep(
            iteration=self.iteration,
            loss=float(evaluation.loss.item()),
            physical_energy=float(evaluation.physical_energy.item()),
            energy_imag=float(evaluation.energy_imag.item()),
            gradient_norm=grad_norm,
            seconds=seconds,
            stage_seconds=timings if diagnostics else None,
            solver_residual=None if solver_res is None else float(solver_res.residual),
            solver_iterations=None if solver_res is None else int(solver_res.iterations),
            solver_dual_residual=(
                None if solver_res is None else getattr(solver_res, "dual_residual", None)
            ),
            acceptance_rate=acceptance_rate,
            sampling=sampling_diag,
            diagnostics=dict(evaluation.diagnostics),
            peak_cpu_bytes=peak_cpu,
            peak_gpu_bytes=peak_gpu,
            peak_gpu_reserved_bytes=reserved,
        )

    def run(self, n_steps: int, *, callback=None, log_every: int = 1) -> ExcitedVMCStep | None:
        """Run ``n_steps`` updates and return the final step record."""
        n_steps, log_every = index(n_steps), index(log_every)
        if n_steps < 0 or log_every < 1:
            raise ValueError("n_steps must be nonnegative and log_every positive")
        result = None
        for idx in range(n_steps):
            observe = self.iteration % log_every == 0 or idx == n_steps - 1
            result = self.step(diagnostics=observe)
            if callback is not None and observe:
                callback(result)
        return result
