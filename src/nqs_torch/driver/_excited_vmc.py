"""Variational optimization with a user-supplied multi-state objective."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from inspect import signature
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, Any, Literal, Unpack

import torch

from nqs_torch._dispatch import initial_moment_scope
from nqs_torch._precision.failure import NumericalFailure, before_collective, coordination_scope
from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import KramersAudit, SpectrumAudit
from nqs_torch.estimator._audit import _AuditOptions, _AuditSampling
from nqs_torch.estimator._jackknife import DEFAULT_DEGENERACY_GAP_TOL
from nqs_torch.gradient._amplitude import FrozenSnapshot
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.memory import _optimizer_tensors
from nqs_torch.optimizer import solve_natural_gradient

from ._loop import (
    StepMonitor,
    _Callback,
    _Log,
    apply_direction,
    audit_state,
    chain_acceptance,
    finite_direction,
    run_steps,
)

if TYPE_CHECKING:
    from nqs_torch.gradient._amplitude import AmplitudeTangentOperator
    from nqs_torch.local_energy._action import ActionMethod
    from nqs_torch.objective import ExcitedObjective
    from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
    from nqs_torch.optimizer._excited_solver import _TangentSolver
    from nqs_torch.sampler import PositivePairMetropolis, QuaternionicMetropolis
    from nqs_torch.vqs import MultiState

    type _Preconditioner = MatrixFreeSR | MinSR | SR | _TangentSolver[AmplitudeTangentOperator]


class _InvalidExcitedUpdate(FloatingPointError, NumericalFailure):
    pass


@torch.no_grad()
def _finite_flags(tensors: list[torch.Tensor]) -> torch.Tensor:
    """One flag per updated tensor, in input order on a single device."""
    if (
        tensors[0].is_cuda
        and len(tensors) > 1
        and all(
            t.dtype
            in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
                torch.complex64,
                torch.complex128,
            )
            and t.is_contiguous()
            and not t.is_conj()
            and not t.is_neg()
            for t in tensors
        )
    ):
        # The modulus of a finite complex value can overflow. Check components separately.
        values = [torch.view_as_real(t) if t.is_complex() else t for t in tensors]
        return torch.stack(torch.ops.aten._foreach_norm(values, float("inf"))).isfinite()
    if all(t.ndim == 0 for t in tensors):
        return torch.stack(tensors).isfinite()
    return torch.stack([torch.isfinite(t).all() for t in tensors])


def _validate_module_and_optimizer_finite(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> None:
    """Check all updated tensors with a single host read per device."""
    groups: dict[torch.device, list[tuple[str, object, torch.Tensor]]] = {}

    def check(kind, name, tensor):
        if tensor.numel() and (tensor.is_floating_point() or tensor.is_complex()):
            groups.setdefault(tensor.device, []).append((kind, name, tensor))

    for name, param in model.named_parameters():
        check("parameter", name, param)
    for name, buf in model.named_buffers():
        check("buffer", name, buf)
    for name, tensor in _optimizer_tensors(optimizer):
        check("optimizer state", name, tensor)

    for group in groups.values():
        valid = _finite_flags([t for _, _, t in group]).tolist()
        if not all(valid):
            kind, name, _ = group[valid.index(False)]
            raise _InvalidExcitedUpdate(f"post-update nonfinite {kind} {name!r}")


@dataclass(frozen=True)
class ExcitedVMCStep:
    """Committed step record with objective, energy, gradient, solver, and resource diagnostics."""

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
    attempts_used: int = 1
    atomic_step: bool = True


class ExcitedVMC[O: ExcitedObjective]:
    """Single optimization loop composing MultiState, OverlapPenalty or NES, and any optimizer/SR.

    - Preserves explicit force/metric conventions: gradient descent applies
      ``d = (G + R)^{-1} g`` (or plain ``g`` when ``preconditioner=None``) directly to
      ``parameter.grad`` without extra sign, factor-of-2, or learning-rate duplication.
    - Runs full atomic steps by default (``atomic_step=True``, even when ``max_retries=0``):
      any failure during sampling, objective, solver, optimizer update, or post-update finite
      validation rolls back parameters, buffers, gradients, optimizer state, sampler state,
      RNG streams, beta schedule, and driver history across all ranks before retrying
      (for ``NumericalFailure`` up to ``max_retries``) or re-raising.
    """

    def __init__(
        self,
        H: _ActionOperator | None,
        *,
        state: MultiState,
        objective: O,
        optimizer: torch.optim.Optimizer,
        preconditioner: _Preconditioner | None = None,
        max_retries: int = 0,
        atomic_step: bool = True,
    ) -> None:
        self.H: _ActionOperator | None = H
        self.state: MultiState = state
        self.objective: O = objective
        self.optimizer = optimizer
        self.preconditioner: _Preconditioner | None = preconditioner
        self.max_retries: int = index(max_retries)
        if self.max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self.atomic_step: bool = bool(atomic_step)
        if self.max_retries > 0 and not self.atomic_step:
            raise ValueError("max_retries > 0 requires atomic_step=True for safe rollback")
        self.iteration: int = 0
        self.root_history: list[dict[str, Any]] = []
        self._uncontinuable = False
        self._uncontinuable_reason: str | None = None
        self.last_failure_info: dict[str, Any] | None = None

    @property
    def uncontinuable(self) -> bool:
        return self._uncontinuable

    def _check_transactional_optimizer(self) -> None:
        if not (
            callable(getattr(self.optimizer, "state_dict", None))
            and callable(getattr(self.optimizer, "load_state_dict", None))
        ):
            raise TypeError(
                f"optimizer {type(self.optimizer).__name__} must implement state_dict() and "
                "load_state_dict() for atomic_step=True"
            )

    def _snapshot_transaction(self) -> dict[str, Any]:
        self._check_transactional_optimizer()
        opt_sd = deepcopy(self.optimizer.state_dict())
        grads = [
            None if p.grad is None else p.grad.detach().clone()
            for p in self.state.model.parameters()
        ]
        snap: dict[str, Any] = {
            "model": FrozenSnapshot(self.state.model),
            "optimizer": opt_sd,
            "grads": grads,
            "sampler_state": (
                None if self.state.sampler_state is None else self.state.sampler_state.clone()
            ),
            "sampler_rng": self.state.sampler_rng.get_state().clone(),
            "estimator_rng": self.state.estimator_rng.get_state().clone(),
            "cpu_rng": torch.get_rng_state().clone(),
            "iteration": int(self.iteration),
            "root_history": deepcopy(self.root_history),
            "n_samples": int(self.state.n_samples),
            "chunk_size": int(self.state.chunk_size),
            "memory_plan": (
                None if self.state._memory_plan is None else dict(self.state._memory_plan)
            ),
        }
        if self.state.device.type == "cuda":
            snap["cuda_rng"] = torch.cuda.get_rng_state(self.state.device).clone()
        sched = getattr(self.objective, "beta_schedule", None)
        if sched is not None:
            snap["beta_schedule"] = deepcopy(sched.state_dict())
        if hasattr(self.objective, "commit"):
            snap["objective_state"] = deepcopy(getattr(self.objective, "state_dict")())
        return snap

    def _restore_transaction(self, snap: dict[str, Any]) -> None:
        try:
            snap["model"].restore()
            for p, saved_g in zip(self.state.model.parameters(), snap["grads"], strict=True):
                if saved_g is None:
                    p.grad = None
                elif (
                    p.grad is not None
                    and p.grad.shape == saved_g.shape
                    and p.grad.dtype == saved_g.dtype
                ):
                    p.grad.detach().copy_(saved_g)
                else:
                    p.grad = saved_g.clone()
            if hasattr(self.optimizer, "state") and isinstance(self.optimizer.state, dict):
                self.optimizer.state.clear()
            self.optimizer.load_state_dict(deepcopy(snap["optimizer"]))
            self.state.sampler_state = (
                None if snap["sampler_state"] is None else snap["sampler_state"].clone()
            )
            self.state.sampler_rng.set_state(snap["sampler_rng"].clone())
            self.state.estimator_rng.set_state(snap["estimator_rng"].clone())
            torch.set_rng_state(snap["cpu_rng"].clone())
            if "cuda_rng" in snap:
                torch.cuda.set_rng_state(snap["cuda_rng"].clone(), self.state.device)
            sched = getattr(self.objective, "beta_schedule", None)
            if sched is not None and "beta_schedule" in snap:
                sched.load_state_dict(deepcopy(snap["beta_schedule"]))
            if "objective_state" in snap:
                getattr(self.objective, "load_state_dict")(snap["objective_state"])
            self.state._invalidate_values()
            self.iteration = int(snap["iteration"])
            self.root_history = deepcopy(snap["root_history"])
            self.state.n_samples = int(snap["n_samples"])
            self.state.chunk_size = int(snap["chunk_size"])
            self.state._memory_plan = (
                None if snap["memory_plan"] is None else dict(snap["memory_plan"])
            )
        except Exception as exc:
            self._uncontinuable = True
            self._uncontinuable_reason = f"rollback failed: {type(exc).__name__}: {exc}"
            raise RuntimeError(
                "ExcitedVMC transaction rollback failed; driver is marked uncontinuable — "
                "restart from the last valid persisted checkpoint"
            ) from exc

    def _record_failure(self, *, phase: str, attempt: int, exc: BaseException) -> None:
        self.last_failure_info = {
            "phase": phase,
            "attempt": int(attempt),
            "iteration": int(self.iteration),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "is_oom": isinstance(exc, (MemoryError, torch.OutOfMemoryError)),
            "is_numerical_failure": isinstance(exc, NumericalFailure),
            "uncontinuable": self._uncontinuable,
        }

    def step(self, *, diagnostics: bool = True, monitor_update: bool = False) -> ExcitedVMCStep:
        """Commit one variational update.

        With monitor_update, report the input direction and realized parameter
        displacement norms using the atomic step's rollback snapshot.
        """
        if monitor_update and not self.atomic_step:
            raise ValueError("monitor_update requires the atomic_step rollback snapshot")
        if self._uncontinuable:
            raise RuntimeError(
                f"ExcitedVMC driver is uncontinuable ({self._uncontinuable_reason}); "
                "restart from the last valid persisted checkpoint"
            )

        device = self.state.device
        parallel: SampleParallel = getattr(self.state, "parallel", SampleParallel())
        # A caller may replace the objective between steps.
        if getattr(self.objective, "mixing", None) is not None and self.preconditioner is not None:
            raise ValueError("Ritz mixing requires a first-order optimizer")
        evaluate = self.objective.evaluate
        try:
            reports = "diagnostics" in signature(evaluate).parameters
        except (TypeError, ValueError):
            reports = False
        stage = StepMonitor("excited_vmc", device, diagnostics)
        need_tangent = self.preconditioner is not None
        refs = getattr(self.objective, "references", ())
        phase = "preflight_memory"
        snapshot: dict[str, Any] | None = None
        evaluation = None
        solver_res = None
        attempts_used = 0

        initial = (
            type(self.optimizer) in (torch.optim.Adam, torch.optim.AdamW)
            and not self.optimizer.state
        )
        with coordination_scope(parallel, device), initial_moment_scope(initial):
            # Agree on feasibility before installing a shared memory plan.
            try:
                if self.state.memory is not None:
                    local_plan = before_collective(
                        self.state.prepare_memory_plan,
                        self.H,
                        references=refs,
                        optimizer=self.optimizer,
                        need_tangent=need_tangent,
                        atomic_step=self.atomic_step,
                        preconditioner=self.preconditioner,
                        objective=self.objective,
                    )
                    self.state.finalize_memory_plan(local_plan)
            except BaseException as exc:
                self._record_failure(phase="preflight_memory", attempt=0, exc=exc)
                raise

            phase = "snapshot"
            try:
                if self.atomic_step:
                    snapshot = before_collective(self._snapshot_transaction)
            except BaseException as exc:
                self._record_failure(phase="snapshot", attempt=0, exc=exc)
                raise

            for attempt in range(self.max_retries + 1):
                attempts_used = attempt + 1
                evaluation = None
                solver_res = None
                try:
                    phase = "objective"
                    before_collective(self.optimizer.zero_grad, set_to_none=True)
                    evaluation = stage(
                        "objective",
                        evaluate,
                        self.H,
                        self.state,
                        need_tangent=need_tangent,
                        **({"diagnostics": diagnostics} if reports else {}),
                    )

                    def _check_evaluation(result):
                        if result.layout.n_parameters == 0:
                            raise ValueError("ExcitedVMC needs at least one trainable parameter")
                        info = dict(result.diagnostics)
                        if diagnostics:
                            counts = getattr(result.measure, "local_support_counts", None)
                            if counts is not None:
                                info.update(counts())
                        return info

                    step_diagnostics = before_collective(_check_evaluation, evaluation)

                    if self.preconditioner is not None:
                        phase = "natural_gradient"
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

                        if getattr(solver_res, "estimated_primal_residual", None) is not None:
                            step_diagnostics.update(
                                estimated_primal_residual=solver_res.estimated_primal_residual,
                                independently_recomputed_residual=solver_res.independently_recomputed_residual,
                                residual_check_reason=solver_res.residual_check_reason,
                                diag_shift=getattr(self.preconditioner, "diag_shift", None),
                            )

                    phase = "pre_update_validate"

                    raw_dir = evaluation.force if solver_res is None else solver_res.direction

                    def _prepare_update(result):
                        gradients = result.layout.unflatten(raw_dir)
                        ok = torch.isfinite(result.force).all()
                        ok &= finite_direction(raw_dir, gradients)
                        # Publish the scalar summary with the mandatory validity fence.
                        summary = torch.stack(
                            (
                                result.loss,
                                result.physical_energy,
                                result.energy_imag,
                                result.force.norm(),
                                ok,
                            )
                        )
                        *metrics, valid = summary.tolist()
                        if not valid or not all(map(isfinite, metrics)):
                            raise _InvalidExcitedUpdate(
                                "ExcitedVMC encountered nonfinite loss, energy, force, or update direction"
                            )
                        return gradients, metrics

                    direction_tensors, (loss, physical_energy, energy_imag, grad_norm) = (
                        before_collective(_prepare_update, evaluation)
                    )
                    phase = "update_and_validate"

                    def _apply_update_and_validate(parameters):
                        # An optimizer hook can modify the gradient storage in place.
                        direction_norm = (
                            torch.linalg.vector_norm(raw_dir, dtype=torch.float64)
                            if monitor_update
                            else None
                        )
                        if (commit := getattr(self.objective, "commit", None)) is not None:
                            commit()
                        apply_direction(self.optimizer, parameters, direction_tensors)
                        self.state._invalidate_values()
                        _validate_module_and_optimizer_finite(self.state.model, self.optimizer)
                        if direction_norm is not None:
                            assert snapshot is not None
                            displacement = snapshot["model"].displacement_norm()
                            norms = torch.stack((direction_norm, displacement)).tolist()
                            step_diagnostics.update(
                                direction_norm=norms[0], displacement_norm=norms[1]
                            )

                    stage(
                        "update",
                        before_collective,
                        _apply_update_and_validate,
                        evaluation.layout.parameters,
                    )
                    break
                except BaseException as exc:
                    if evaluation is not None and evaluation.tangent is not None:
                        evaluation.tangent.release_cache()
                    self._record_failure(phase=phase, attempt=attempt, exc=exc)
                    if self.last_failure_info is not None and diagnostics:
                        self.last_failure_info["stage_seconds"] = dict(stage.timings)
                    if snapshot is not None:
                        # Roll back on ALL ranks; if rollback itself fails on any rank, mark uncontinuable
                        try:
                            before_collective(self._restore_transaction, snapshot)
                        except BaseException:
                            self._uncontinuable = True
                            if self._uncontinuable_reason is None:
                                self._uncontinuable_reason = (
                                    "transaction rollback failed on a cooperating rank"
                                )
                            raise
                    retryable = (
                        isinstance(exc, NumericalFailure)
                        and not isinstance(exc, (MemoryError, torch.OutOfMemoryError))
                        and attempt < self.max_retries
                    )
                    if not retryable:
                        raise
                    # Deterministic per-attempt RNG advancement for BOTH sampler and estimator streams
                    torch.rand(attempt + 1, device=device, generator=self.state.sampler_rng)
                    torch.rand(attempt + 1, device=device, generator=self.state.estimator_rng)
                    stage.timings.clear()
            else:
                raise RuntimeError("ExcitedVMC exhausted its update attempts without a result")

        # Commit only after every rank has validated its update.
        assert evaluation is not None
        if evaluation.tangent is not None:
            evaluation.tangent.release_cache()
        self.iteration += 1
        self.last_failure_info = None

        acceptance_rate = None
        sampling_diag = None
        if diagnostics:
            acceptance_rate = chain_acceptance(self.state, parallel, device)
            s_diag = getattr(self.state.sampling, "diagnostics", None)
            if isinstance(s_diag, dict) and s_diag:
                sampling_diag = dict(s_diag)

        seconds, timings, peak_cpu, peak_gpu, reserved = stage.finish(parallel)

        return ExcitedVMCStep(
            iteration=self.iteration,
            loss=loss,
            physical_energy=physical_energy,
            energy_imag=energy_imag,
            gradient_norm=grad_norm,
            seconds=seconds,
            stage_seconds=timings,
            solver_residual=None if solver_res is None else float(solver_res.residual),
            solver_iterations=None if solver_res is None else int(solver_res.iterations),
            solver_dual_residual=(
                None if solver_res is None else getattr(solver_res, "dual_residual", None)
            ),
            acceptance_rate=acceptance_rate,
            sampling=sampling_diag,
            diagnostics=step_diagnostics,
            peak_cpu_bytes=peak_cpu,
            peak_gpu_bytes=peak_gpu,
            peak_gpu_reserved_bytes=reserved,
            attempts_used=attempts_used,
            atomic_step=self.atomic_step,
        )

    def audit(
        self,
        *,
        sampling: _AuditSampling = None,
        n_samples: int | None = None,
        seed: int | None = None,
        **options: Unpack[_AuditOptions],
    ) -> SpectrumAudit:
        """Measure frozen physical roots with a separate RNG. See ``audit_subspace``."""
        return audit_state(
            self.H, self.state, sampling=sampling, n_samples=n_samples, seed=seed, **options
        )

    def audit_kramers(
        self,
        *,
        seed: int,
        groups: int = 12,
        n_chains: int = 96,
        n_discard: int = 40,
        sweeps: int = 8,
        sampling: QuaternionicMetropolis | PositivePairMetropolis | None = None,
        shape_solver: Literal["legacy", "self_dual"] | None = None,
        fit_multiplier: int | None = None,
        batch_groups: bool = False,
        degeneracy_gap_tol: float = DEFAULT_DEGENERACY_GAP_TOL,
        cluster_replicates: int = 256,
        action_method: ActionMethod | None = None,
        retain_observations: bool = False,
    ) -> KramersAudit:
        """Measure a frozen paired NES with fresh chains and delete-one-group refits.

        Each group has n_chains global walkers split equally across workers.
        n_chains * sweeps is the primary budget per group. Sampling overrides
        apply only to the frozen audit. An auxiliary pool is deleted together
        with its primary group. Reserve 2 * groups * world_size consecutive seeds
        starting at seed and their auxiliary (bit 30) or pilot (bit 29) streams.
        batch_groups uses separate per-group generators and vectorized proposals.
        It changes the draw order relative to serial groups.
        Unresolved adjacent doublets (gap within degeneracy_gap_tol or two
        jackknife standard errors) receive joint group bootstrap diagnostics.
        The default action matches training. 'exact' sums only sampled bra rows.
        """
        from ._kramers_audit import audit_pairs

        return audit_pairs(
            self.H,
            self.state,
            self.objective,
            seed=seed,
            groups=groups,
            sampling=sampling,
            shape_solver=shape_solver,
            fit_multiplier=fit_multiplier,
            batch_groups=batch_groups,
            degeneracy_gap_tol=degeneracy_gap_tol,
            cluster_replicates=cluster_replicates,
            n_chains=n_chains,
            n_discard=n_discard,
            sweeps=sweeps,
            action_method=action_method,
            retain_observations=retain_observations,
        )

    def run(
        self,
        n_steps: int,
        *,
        callback: _Callback[ExcitedVMCStep] | None = None,
        log: _Log[ExcitedVMCStep] | None = None,
        log_every: int = 1,
    ) -> ExcitedVMCStep | None:
        """Run ``n_steps`` updates and return the final step record.

        Callbacks run strictly on the post-commit boundary so a callback failure
        never rolls back or replays an already-committed step.
        """
        return run_steps(self, n_steps, callback, log_every, log)
