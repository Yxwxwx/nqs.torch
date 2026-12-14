"""Time-dependent variational principle (TDVP / tVMC) driver."""

from dataclasses import dataclass, field
from math import isfinite
from operator import index
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Any, Callable, Iterable, Literal

import torch

from nqs_torch._precision.failure import (
    NumericalFailure,
    before_collective,
    coordination_scope,
)
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.dynamics._protocols import (
    ActiveParameterLayout,
    LowESSError,
    ParameterSnapshot,
    StepRejectedError,
    TDVPContractError,
)
from nqs_torch.dynamics._tangent import (
    McLachlanRHS,
    MCTangentMap,
    compute_mc_raw_variance,
    projection_residual,
)
from nqs_torch.dynamics.integrators import RK4, ExplicitRK
from nqs_torch.dynamics.operators import as_operator_schedule
from nqs_torch.dynamics.sampling import ResampleEachStage, ReweightWithinStep
from nqs_torch.dynamics.solvers import MatrixFree, MinSR, Spectral
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.vqs._full_sum_state import FullSumState
from nqs_torch.vqs._mc_state import MCState

from ._loop import reporter


def _snapshot_sampler_state(sampler_state):
    """Clone persistent sampler state explicitly; reject opaque uncloneable user states."""
    if sampler_state is None:
        return None
    if isinstance(sampler_state, SamplerState):
        return SamplerState(
            configurations=sampler_state.configurations.detach().clone(),
            sweeps=sampler_state.sweeps,
            accepted=sampler_state.accepted,
            attempts=sampler_state.attempts,
        )
    if hasattr(sampler_state, "copy") and callable(sampler_state.copy):
        return sampler_state.copy()
    if hasattr(sampler_state, "get_state") and callable(sampler_state.get_state):
        return ("stateful", sampler_state.get_state())
    raise TDVPContractError(
        f"custom sampler state {type(sampler_state).__name__!r} must implement copy() "
        "or get_state()/set_state() for transactional TDVP rollback"
    )


def _restore_sampler_state(target_holder, saved):
    if saved is None:
        return None
    if isinstance(saved, tuple) and len(saved) == 2 and saved[0] == "stateful":
        if target_holder is None or not hasattr(target_holder, "set_state"):
            raise TDVPContractError("cannot restore custom sampler state without set_state()")
        target_holder.set_state(saved[1])
        return target_holder
    return saved


@dataclass(frozen=True)
class _FSALRecord:
    """Validated deterministic FullSum FSAL endpoint cache for RK23/RK45."""

    time: float
    segment_index: int
    operator_sig: tuple[int, Any]
    active_versions: tuple[int, ...]
    nonactive_sig: tuple[tuple[int, int], ...]
    buffer_sig: tuple[tuple[int, int], ...]
    payload: tuple[Any, ...]


@dataclass(frozen=True)
class _DriverSnapshot:
    params: ParameterSnapshot
    time: float
    step_index: int
    dt: float
    segment_index: int
    total_rhs_evals: int
    total_rejected_steps: int
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None
    sampler_state: Any
    sampler_rng: torch.Tensor | None
    estimator_rng: torch.Tensor | None
    measurement_rng: torch.Tensor
    measurement_estimator_rng: torch.Tensor
    measurement_sampler_state: Any
    validation_rng: torch.Tensor
    validation_estimator_rng: torch.Tensor
    validation_sampler_state: Any
    prev_velocity: torch.Tensor | None = None
    fsal_cache: _FSALRecord | None = None


@dataclass(frozen=True)
class _MeasurementSnapshot:
    """Lightweight diagnostic-stream snapshot for standalone TDVP.measure() rollback."""

    measurement_rng: torch.Tensor
    measurement_estimator_rng: torch.Tensor
    measurement_sampler_state: Any
    fresh: Any


def _optional_float(mapping: dict[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    return None if value is None else float(value)


@dataclass(frozen=True)
class TDVPStep:
    """Accepted-state record and diagnostics for one committed TDVP / tVMC step."""

    step: int
    time: float
    dt: float
    energy: float | None
    energy_imag: float | None
    variance: float | None
    projection_residual: float | None
    linear_residual: float | None
    rhs_evals: int
    rejected_steps: int
    resample_retries: int
    seconds: float
    effective_rank: int | None = None
    condition_number: float | None = None
    solver_iterations: int | None = None
    min_ess_fraction: float | None = None
    max_weight: float | None = None
    error_ratio: float | None = None
    observables: dict[str, Any] | None = None
    observable_kind: str = "endpoint"
    stage_average_observables: dict[str, Any] | None = None
    shadow_residual: float | None = None
    stage_seconds: dict[str, float] | None = None
    peak_cpu_bytes: int | None = None
    peak_gpu_bytes: int | None = None
    peak_gpu_reserved_bytes: int | None = None
    segment_index: int = 0
    active_parameters: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class TDVP:
    """Unified FullSum TDVP and Monte Carlo tVMC driver with transactional lifecycle."""

    def __init__(
        self,
        *,
        state: FullSumState | MCState,
        operator,
        propagation: Literal["real", "imag"] = "real",
        solver=None,
        integrator: ExplicitRK | None = None,
        sampling=None,
        estimator=None,
        rhs=None,
        t0: float = 0.0,
        measurement_seed: int | None = None,
        validation_seed: int | None = None,
        shadow_validation: bool = False,
        stage_observables: dict[str, Any] | None = None,
        use_amplitude: Literal["auto", True, False] = "auto",
        eval_mode: bool = False,
    ):
        if not isinstance(state, (FullSumState, MCState)):
            raise TypeError("TDVP state must be FullSumState or MCState")
        if propagation not in ("real", "imag"):
            raise ValueError("propagation must be 'real' or 'imag'")
        if not isfinite(t0):
            raise ValueError("t0 must be finite")

        self.state = state
        self.operator_schedule = as_operator_schedule(operator)
        self.propagation: Literal["real", "imag"] = propagation
        self.is_full_sum = isinstance(state, FullSumState)
        self.parallel: SampleParallel = getattr(state, "parallel", SampleParallel())
        self.device: torch.device = model_device(state.model)
        self.eval_mode = bool(eval_mode)
        self.shadow_validation = bool(shadow_validation)
        self.stage_observables = dict(stage_observables) if stage_observables else {}

        self.solver = Spectral() if solver is None else solver
        self.integrator = RK4(dt=1e-3) if integrator is None else integrator
        if not isinstance(self.integrator, ExplicitRK):
            raise TypeError("integrator must be an ExplicitRK instance")

        if sampling is None:
            self.sampling = None if self.is_full_sum else ResampleEachStage()
        else:
            self.sampling = sampling

        self.estimator = estimator
        self._validate_contracts()

        self.layout = ActiveParameterLayout(state.model)
        self.time: float = float(t0)
        self.step_index: int = 0
        self.dt: float = float(self.integrator.dt)
        self.segment_index: int = self.operator_schedule.segment_for_time(self.time, side="right")
        self.total_rhs_evals: int = 0
        self.total_rejected_steps: int = 0

        # Independent measurement and shadow validation RNG streams
        base_seed = getattr(state, "seed", 0)
        m_seed = (
            (base_seed + 100_003 + 2 * self.parallel.rank) % (1 << 64)
            if measurement_seed is None
            else (index(measurement_seed) + 2 * self.parallel.rank) % (1 << 64)
        )
        v_seed = (
            (base_seed + 200_003 + 2 * self.parallel.rank) % (1 << 64)
            if validation_seed is None
            else (index(validation_seed) + 2 * self.parallel.rank) % (1 << 64)
        )
        self.measurement_rng = torch.Generator(device=self.device).manual_seed(m_seed)
        self.measurement_estimator_rng = torch.Generator(device=self.device).manual_seed(
            (m_seed + 1) % (1 << 64)
        )
        self.validation_rng = torch.Generator(device=self.device).manual_seed(v_seed)
        self.validation_estimator_rng = torch.Generator(device=self.device).manual_seed(
            (v_seed + 1) % (1 << 64)
        )
        self.measurement_sampler_state: Any = None
        self.validation_sampler_state: Any = None
        self._prev_velocity: torch.Tensor | None = None
        self._fsal_cache: _FSALRecord | None = None

        self.rhs = (
            McLachlanRHS(
                state,
                self.operator_schedule,
                propagation=propagation,
                solver=self.solver,
                estimator=self.estimator,
                sampling_policy=self.sampling,
                stage_observables=self.stage_observables,
                use_amplitude=use_amplitude,
            )
            if rhs is None
            else rhs
        )

    def _invalidate_runtime_caches(self) -> None:
        """Clear non-checkpointed solver/integrator acceleration caches safely."""
        self._prev_velocity = None
        self._fsal_cache = None

    def _fsal_eligible(self) -> bool:
        """FSAL applies strictly to deterministic FullSum McLachlanRHS on FSAL tableaus."""
        return (
            self.is_full_sum
            and type(self.rhs) is McLachlanRHS
            and self.integrator.fsal
            and self.integrator.tableau.is_fsal
        )

    def _model_version_sigs(self):
        model = self.state.model
        active_v = tuple(p._version for p in self.layout.parameters)
        nonactive_sig = tuple(
            (id(p), p._version) for p in model.parameters() if not p.requires_grad
        )
        buffer_sig = tuple((id(b), b._version) for b in model.buffers())
        return active_v, nonactive_sig, buffer_sig

    def _valid_fsal_stage0(self, seg_idx: int):
        cache = self._fsal_cache
        if cache is None or not self._fsal_eligible():
            return None
        if cache.segment_index != seg_idx or abs(cache.time - self.time) > 1e-14:
            self._fsal_cache = None
            return None
        active_v, nonactive_sig, buffer_sig = self._model_version_sigs()
        if (
            active_v != cache.active_versions
            or nonactive_sig != cache.nonactive_sig
            or buffer_sig != cache.buffer_sig
        ):
            self._fsal_cache = None
            return None
        H_now = self.operator_schedule.operator_at(self.time, segment_index=seg_idx)
        op_sig = (id(H_now), getattr(H_now, "revision", None))
        if op_sig != cache.operator_sig:
            self._fsal_cache = None
            return None
        return cache.payload

    def _validate_contracts(self) -> None:
        """Enforce Phase-1 explicit rejection boundaries with no silent fallbacks."""
        if not self.is_full_sum:
            if self.integrator.adaptive:
                raise TDVPContractError(
                    "adaptive RK integration is not supported with MCState in Phase 1; "
                    "use fixed-step Euler, Heun, or RK4 for tVMC, or FullSumState for RK23/RK45"
                )
            if self.estimator is not None:
                if isinstance(self.estimator, LocalEnergyEstimator):
                    if self.estimator.method != "exact" or self.estimator.threshold != 0.0:
                        raise TDVPContractError(
                            "Phase 1 tVMC only supports exact LocalEnergyEstimator "
                            "(method='exact', threshold=0.0); direct/semistochastic estimators "
                            "are rejected"
                        )
            if isinstance(self.solver, Spectral) and self.solver.snr_tol > 0.0:
                if isinstance(self.sampling, ReweightWithinStep):
                    raise TDVPContractError(
                        "real-force SNR filtering cannot be combined with ReweightWithinStep in Phase 1"
                    )
                assert isinstance(self.state, MCState)
                if (
                    isinstance(self.state.sampler, MetropolisSampler)
                    and self.state.sampler.sampling_power < 2.0
                ):
                    raise TDVPContractError(
                        "real-force SNR filtering requires equal-weight Born draws "
                        "(sampling_power == 2.0)"
                    )
            if (
                isinstance(self.solver, (MinSR, MatrixFree))
                and getattr(self.solver, "snr_tol", 0.0) > 0
            ):
                raise TDVPContractError(
                    "real-force SNR filtering is only supported with the dense Spectral solver"
                )
        else:
            if isinstance(self.sampling, ReweightWithinStep):
                raise TDVPContractError(
                    "ReweightWithinStep applies only to MCState, not FullSumState"
                )
            if isinstance(self.solver, Spectral) and self.solver.snr_tol > 0.0:
                raise TDVPContractError(
                    "SNR filtering is undefined for deterministic FullSumState; set snr_tol=0.0"
                )
            if self.estimator is not None:
                raise TDVPContractError("row estimators apply only to MCState, not FullSumState")

    def _extra_memory_bytes(self, H) -> int:
        """Estimate TDVP live buffers: RK slopes, accepted/trial params, snapshots, and anchor."""
        p_bytes = self.layout.n_parameters * 8
        buf_bytes = sum(b.numel() * b.element_size() for b in self.state.model.buffers())
        total = (self.integrator.live_parameter_vectors + 1) * p_bytes + buf_bytes
        if isinstance(self.state, MCState) and isinstance(self.sampling, ReweightWithinStep):
            _, rows = self.parallel.partition(self.state.n_samples)
            space = getattr(H, "space", None) or getattr(self.state.sampler, "space", None)
            sites = len(space.dims) if space is not None else 1
            total += rows * (8 * sites + 48)
        return int(total)

    def _snapshot(self) -> _DriverSnapshot:
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        if isinstance(self.state, MCState):
            s_state = _snapshot_sampler_state(self.state.sampler_state)
            s_rng = self.state.sampler_rng.get_state()
            e_rng = self.state.estimator_rng.get_state()
        else:
            s_state = s_rng = e_rng = None
        return _DriverSnapshot(
            params=self.layout.snapshot(),
            time=self.time,
            step_index=self.step_index,
            dt=self.dt,
            segment_index=self.segment_index,
            total_rhs_evals=self.total_rhs_evals,
            total_rejected_steps=self.total_rejected_steps,
            cpu_rng=torch.get_rng_state(),
            cuda_rng=cuda_rng,
            sampler_state=s_state,
            sampler_rng=s_rng,
            estimator_rng=e_rng,
            measurement_rng=self.measurement_rng.get_state(),
            measurement_estimator_rng=self.measurement_estimator_rng.get_state(),
            measurement_sampler_state=_snapshot_sampler_state(self.measurement_sampler_state),
            validation_rng=self.validation_rng.get_state(),
            validation_estimator_rng=self.validation_estimator_rng.get_state(),
            validation_sampler_state=_snapshot_sampler_state(self.validation_sampler_state),
            prev_velocity=None if self._prev_velocity is None else self._prev_velocity.clone(),
            fsal_cache=self._fsal_cache,
        )

    def _restore(self, snap: _DriverSnapshot) -> None:
        self.layout.restore(snap.params)
        self.time = snap.time
        self.step_index = snap.step_index
        self.dt = snap.dt
        self.segment_index = snap.segment_index
        self.total_rhs_evals = snap.total_rhs_evals
        self.total_rejected_steps = snap.total_rejected_steps
        torch.set_rng_state(snap.cpu_rng)
        if self.device.type == "cuda" and snap.cuda_rng is not None:
            torch.cuda.set_rng_state(snap.cuda_rng, self.device)
        if isinstance(self.state, MCState):
            self.state.sampler_state = _restore_sampler_state(
                self.state.sampler_state, snap.sampler_state
            )
            assert snap.sampler_rng is not None and snap.estimator_rng is not None
            self.state.sampler_rng.set_state(snap.sampler_rng)
            self.state.estimator_rng.set_state(snap.estimator_rng)
            self.state.reset(chains=False)
        else:
            self.state.reset(operator=False)
        self.measurement_rng.set_state(snap.measurement_rng)
        self.measurement_estimator_rng.set_state(snap.measurement_estimator_rng)
        self.measurement_sampler_state = _restore_sampler_state(
            self.measurement_sampler_state, snap.measurement_sampler_state
        )
        self.validation_rng.set_state(snap.validation_rng)
        self.validation_estimator_rng.set_state(snap.validation_estimator_rng)
        self.validation_sampler_state = _restore_sampler_state(
            self.validation_sampler_state, snap.validation_sampler_state
        )
        self._prev_velocity = None if snap.prev_velocity is None else snap.prev_velocity.clone()
        self._fsal_cache = snap.fsal_cache

    def _snapshot_measurement(self) -> _MeasurementSnapshot:
        return _MeasurementSnapshot(
            measurement_rng=self.measurement_rng.get_state(),
            measurement_estimator_rng=self.measurement_estimator_rng.get_state(),
            measurement_sampler_state=_snapshot_sampler_state(self.measurement_sampler_state),
            fresh=getattr(self.state, "_fresh", None) if isinstance(self.state, MCState) else None,
        )

    def _restore_measurement(self, snap: _MeasurementSnapshot) -> None:
        self.measurement_rng.set_state(snap.measurement_rng)
        self.measurement_estimator_rng.set_state(snap.measurement_estimator_rng)
        self.measurement_sampler_state = _restore_sampler_state(
            self.measurement_sampler_state, snap.measurement_sampler_state
        )
        if isinstance(self.state, MCState):
            self.state._fresh = snap.fresh

    @torch.no_grad()
    def _measure_body(self, observe: dict[str, Any]) -> dict[str, Any]:
        """Evaluate endpoint observables inside an active coordination/transaction scope."""
        results: dict[str, Any] = {}
        if isinstance(self.state, FullSumState):
            for name, op in observe.items():
                if callable(op) and not hasattr(op, "connections"):
                    results[name] = before_collective(op, self.state)
                else:
                    results[name] = self.state.expect(op).item()
            return results

        assert isinstance(self.state, MCState)
        saved_fresh = getattr(self.state, "_fresh", None)
        saved_est_rng = self.state.estimator_rng
        samples, new_m_state = self.state._sample_stream(
            generator=self.measurement_rng,
            state=self.measurement_sampler_state,
            update_diagnostics=False,
        )
        self.measurement_sampler_state = new_m_state
        est_obj = (
            LocalEnergyEstimator(chunk_size=self.state.chunk_size)
            if self.estimator is None
            else self.estimator
        )
        self.state.estimator_rng = self.measurement_estimator_rng
        try:
            for name, op in observe.items():
                if callable(op) and not hasattr(op, "connections"):
                    results[name] = before_collective(op, self.state, samples)
                else:
                    est = self.state.estimate(op, estimator=est_obj, samples=samples)
                    results[name] = est.mean.item()
        finally:
            self.state.estimator_rng = saved_est_rng
            self.state._fresh = saved_fresh
        return results

    @torch.no_grad()
    def measure(self, observe: dict[str, Any] | None) -> dict[str, Any] | None:
        """Transactionally evaluate observables without disturbing production state or RNG.

        On failure, restores measurement RNG, measurement estimator RNG, and measurement
        sampler chains identically across all ranks without rolling back accepted steps.
        """
        if not observe:
            return None
        prev_training = self.state.model.training
        if self.eval_mode and prev_training:
            self.state.model.eval()
        snap = self._snapshot_measurement()
        error: Exception | None = None
        code = 0
        results: dict[str, Any] | None = None
        try:
            with coordination_scope(self.parallel, self.device):
                results = self._measure_body(observe)
        except Exception as exc:
            error = exc
            code = 1
        finally:
            if self.eval_mode and prev_training:
                self.state.model.train(prev_training)
        if self._sync_outcome(code) != 0:
            self._restore_measurement(snap)
            if error is not None:
                raise error
            raise RuntimeError("TDVP measurement failed on another rank")
        return results

    def _compute_shadow_residual(self, H, velocity: torch.Tensor) -> float | None:
        """Evaluate projection residual on an independent shadow batch without touching production RNG."""
        if not self.shadow_validation or not isinstance(self.state, MCState):
            return None
        saved_fresh = getattr(self.state, "_fresh", None)
        saved_est_rng = self.state.estimator_rng
        samples, new_v_state = self.state._sample_stream(
            generator=self.validation_rng,
            state=self.validation_sampler_state,
            update_diagnostics=False,
        )
        self.validation_sampler_state = new_v_state
        est_obj = (
            LocalEnergyEstimator(chunk_size=self.state.chunk_size)
            if self.estimator is None
            else self.estimator
        )
        self.state.estimator_rng = self.validation_estimator_rng
        try:
            raw_est = self.state.estimate(H, estimator=est_obj, samples=samples)
        finally:
            self.state.estimator_rng = saved_est_rng
            self.state._fresh = saved_fresh
        var_val = compute_mc_raw_variance(raw_est, self.parallel)
        deriv_est = raw_est.for_derivatives
        tangent = MCTangentMap(self.state, raw_est, deriv_est, chunk_size=self.state.chunk_size)
        delta_e = deriv_est.centered_values
        sample_target = (-1j * delta_e) if self.propagation == "real" else (-delta_e)
        target = deriv_est.weights.sqrt() * sample_target
        rhs_val = tangent.adjoint(target)
        res = projection_residual(var_val, velocity, rhs_val, tangent.metric_matvec)
        tangent.release_caches()
        return res

    def _sync_outcome(self, code: int) -> int:
        """Synchronize integer status across ranks so all ranks take identical branches."""
        if self.parallel.group is None:
            return code
        flag = torch.tensor(code, dtype=torch.int32, device=self.device)
        return int(self.parallel.max_(flag).item())

    def step(
        self,
        *,
        dt: float | None = None,
        max_time: float | None = None,
        observe: dict[str, Any] | None = None,
        diagnostics: bool = True,
        _observe_only_if_time: float | None = None,
    ) -> TDVPStep:
        """Perform one transactional accepted TDVP / tVMC step."""
        self.layout.verify(self.state.model)
        prev_training = self.state.model.training
        if self.eval_mode and prev_training:
            self.state.model.eval()
        try:
            return self._step_body(
                dt=dt,
                max_time=max_time,
                observe=observe,
                diagnostics=diagnostics,
                observe_only_if_time=_observe_only_if_time,
            )
        finally:
            if self.eval_mode and prev_training:
                self.state.model.train(prev_training)

    def _step_body(
        self,
        *,
        dt: float | None,
        max_time: float | None,
        observe: dict[str, Any] | None,
        diagnostics: bool,
        observe_only_if_time: float | None,
    ) -> TDVPStep:
        if diagnostics and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        t_wall_start = perf_counter()

        seg_idx = self.operator_schedule.segment_for_time(self.time, side="right")
        self.segment_index = seg_idx
        ceiling = max_time
        for bp in self.operator_schedule.breakpoints:
            if bp > self.time + 1e-12:
                ceiling = bp if ceiling is None else min(ceiling, bp)
                break

        base_dt = self.dt if dt is None else float(dt)
        if not isfinite(base_dt) or base_dt <= 0.0:
            raise ValueError("step dt must be finite and positive")

        if isinstance(self.state, MCState) and self.state.memory is not None:
            H_plan = self.operator_schedule.operator_at(self.time, segment_index=seg_idx)
            extra_bytes = self._extra_memory_bytes(H_plan)
            with coordination_scope(self.parallel, self.device):
                before_collective(self.state._plan_memory, H_plan, extra_resident_bytes=extra_bytes)

        snap = self._snapshot()
        theta_n = self.layout.flatten()

        rejections = 0
        resample_retries = 0
        rhs_evals_step = 0
        trial_dt = base_dt
        force_resample_retry = False
        stage_timings: dict[str, float] = {}
        attempt = None
        clipped = False
        can_fsal = self._fsal_eligible()
        stage0_reuse = self._valid_fsal_stage0(seg_idx) if can_fsal else None

        while True:
            step_dt = trial_dt
            clipped = False
            if ceiling is not None and self.time + step_dt >= ceiling - 1e-12:
                step_dt = ceiling - self.time
                clipped = True
            if step_dt <= 0.0:
                self._restore(snap)
                raise ValueError(f"nonpositive step size {step_dt} at t={self.time}")

            orig_policy = getattr(self.rhs, "sampling_policy", None)
            if force_resample_retry and hasattr(self.rhs, "sampling_policy"):
                self.rhs.sampling_policy = ResampleEachStage()

            context: dict[str, Any] = {
                "state": self.state,
                "layout": self.layout,
                "step_index": self.step_index,
                "segment_index": seg_idx,
                "stage_timings": stage_timings,
                "prev_accepted_velocity": self._prev_velocity,
                "fsal_stage0": stage0_reuse,
                "capture_fsal_next": can_fsal,
            }
            error: Exception | None = None
            outcome_code = 0  # 0=ok, 1=LowESS, 2=NumericalFailure, 3=OtherError
            try:
                with coordination_scope(self.parallel, self.device):
                    attempt = self.integrator.attempt(
                        self.rhs, self.time, theta_n, step_dt, context
                    )
            except LowESSError as exc:
                error = exc
                outcome_code = 1
            except NumericalFailure as exc:
                error = exc
                outcome_code = 2
            except Exception as exc:
                error = exc
                outcome_code = 3
            finally:
                if force_resample_retry and hasattr(self.rhs, "sampling_policy"):
                    self.rhs.sampling_policy = orig_policy

            global_code = self._sync_outcome(outcome_code)

            if global_code != 0:
                self._restore(snap)
                if (
                    global_code == 1
                    and isinstance(self.sampling, ReweightWithinStep)
                    and self.sampling.on_low_ess == "resample_step"
                    and resample_retries < self.sampling.max_resample_retries
                ):
                    resample_retries += 1
                    force_resample_retry = True
                    stage_timings.clear()
                    continue
                if error is not None:
                    raise error
                raise RuntimeError("TDVP trial failed on another rank")

            assert attempt is not None
            rhs_evals_step += attempt.rhs_evals

            acc_flag = 0 if attempt.accepted else 1
            global_rej = self._sync_outcome(acc_flag)
            if global_rej == 0:
                break

            # Rejected adaptive step: rollback to clean accepted state and shrink dt
            retry_stage0 = attempt.stage0_cache if can_fsal else None
            self._restore(snap)
            stage0_reuse = retry_stage0
            rejections += 1
            if rejections > self.integrator.max_rejections:
                raise StepRejectedError(
                    f"adaptive integrator exceeded max_rejections={self.integrator.max_rejections} "
                    f"at t={self.time:.6g} (last error_ratio={attempt.error_ratio})"
                )
            if attempt.dt_next <= self.integrator.min_dt and step_dt <= self.integrator.min_dt * (
                1 + 1e-12
            ):
                raise StepRejectedError(
                    f"adaptive step size reached min_dt={self.integrator.min_dt:.3e} at t={self.time:.6g}"
                )
            trial_dt = attempt.dt_next

        # Commit phase: shadow validation, endpoint binding, segment transition, endpoint
        # measurement, diagnostics sync, and TDVPStep construction ALL stay inside the
        # transactional rollback boundary so any failure restores snap identically on all ranks.
        post_error: Exception | None = None
        post_code = 0
        record: TDVPStep | None = None
        try:
            with coordination_scope(self.parallel, self.device):
                shadow_res = None
                if (
                    self.shadow_validation
                    and isinstance(self.state, MCState)
                    and attempt.stage0_velocity is not None
                ):
                    t_sh = perf_counter()
                    self.layout.bind(theta_n)
                    H_pre = before_collective(
                        self.operator_schedule.operator_at, self.time, segment_index=seg_idx
                    )
                    shadow_res = self._compute_shadow_residual(H_pre, attempt.stage0_velocity)
                    stage_timings["validation"] = stage_timings.get("validation", 0.0) + (
                        perf_counter() - t_sh
                    )

                # Bind candidate endpoint parameters & flush caches before endpoint measurement
                self.layout.bind(attempt.theta_next)
                if isinstance(self.state, MCState):
                    self.state.reset(chains=False)
                else:
                    self.state.reset(operator=False)

                new_time = (
                    ceiling if (clipped and ceiling is not None) else (self.time + attempt.dt_used)
                )
                new_seg = self.operator_schedule.segment_for_time(float(new_time), side="right")
                if new_seg != seg_idx:
                    if isinstance(self.state, FullSumState):
                        self.state.reset(operator=True)
                    else:
                        self.state.reset(chains=False)

                do_observe = observe is not None and (
                    observe_only_if_time is None
                    or abs(float(new_time) - observe_only_if_time) <= 1e-11
                )
                t_meas = perf_counter()
                observables = self._measure_body(observe) if (do_observe and observe) else None
                if do_observe and observe:
                    stage_timings["measurement"] = stage_timings.get("measurement", 0.0) + (
                        perf_counter() - t_meas
                    )

                if diagnostics and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                seconds = perf_counter() - t_wall_start

                peak_cpu = peak_gpu = reserved_gpu = None
                if diagnostics:
                    peak_cpu = getrusage(RUSAGE_SELF).ru_maxrss * 1024
                    if self.device.type == "cuda":
                        peak_gpu = torch.cuda.max_memory_allocated(self.device)
                        reserved_gpu = torch.cuda.max_memory_reserved(self.device)
                    if self.parallel.group is not None:
                        if stage_timings:
                            keys = list(stage_timings.keys())
                            vals = torch.tensor(
                                [stage_timings[k] for k in keys] + [seconds],
                                device=self.device,
                                dtype=torch.float64,
                            )
                            synced = self.parallel.max_(vals).tolist()
                            stage_timings = dict(zip(keys, synced[:-1], strict=True))
                            seconds = float(synced[-1])
                        else:
                            seconds = float(
                                self.parallel.max_(
                                    torch.tensor(seconds, device=self.device, dtype=torch.float64)
                                ).item()
                            )
                        peaks = torch.tensor(
                            [peak_cpu, peak_gpu or 0, reserved_gpu or 0],
                            device=self.device,
                            dtype=torch.int64,
                        )
                        peak_cpu, g_alloc, g_res = self.parallel.max_(peaks).tolist()
                        peak_gpu = g_alloc if self.device.type == "cuda" else None
                        reserved_gpu = g_res if self.device.type == "cuda" else None

                d0 = attempt.stage_diagnostics[0] if attempt.stage_diagnostics else {}
                ess_vals = [
                    d["ess_fraction"]
                    for d in attempt.stage_diagnostics
                    if "ess_fraction" in d and d["ess_fraction"] is not None
                ]
                max_w_vals = [
                    d["max_weight"]
                    for d in attempt.stage_diagnostics
                    if "max_weight" in d and d["max_weight"] is not None
                ]
                record = TDVPStep(
                    step=self.step_index + 1,
                    time=float(new_time),
                    dt=attempt.dt_used,
                    energy=_optional_float(d0, "energy"),
                    energy_imag=_optional_float(d0, "energy_imag"),
                    variance=_optional_float(d0, "variance"),
                    projection_residual=_optional_float(d0, "projection_residual"),
                    linear_residual=_optional_float(d0, "linear_residual"),
                    rhs_evals=rhs_evals_step,
                    rejected_steps=rejections,
                    resample_retries=resample_retries,
                    seconds=seconds,
                    effective_rank=d0.get("effective_rank"),
                    condition_number=d0.get("condition_number"),
                    solver_iterations=d0.get("solver_iterations"),
                    min_ess_fraction=min(ess_vals) if ess_vals else None,
                    max_weight=max(max_w_vals) if max_w_vals else None,
                    error_ratio=attempt.error_ratio,
                    observables=observables,
                    observable_kind="endpoint",
                    stage_average_observables=attempt.stage_average_observables,
                    shadow_residual=shadow_res,
                    stage_seconds=stage_timings if diagnostics else None,
                    peak_cpu_bytes=peak_cpu,
                    peak_gpu_bytes=peak_gpu,
                    peak_gpu_reserved_bytes=reserved_gpu,
                    segment_index=new_seg,
                    active_parameters=self.layout.n_parameters,
                )
        except Exception as exc:
            post_error = exc
            post_code = 1

        if self._sync_outcome(post_code) != 0:
            self._restore(snap)
            if post_error is not None:
                raise post_error
            raise RuntimeError("TDVP commit/measurement phase failed on another rank")

        assert record is not None
        # Final atomic commit of scalar driver state only after everything succeeded on all ranks
        self.time = record.time
        self.step_index = record.step
        self.segment_index = record.segment_index
        self.total_rhs_evals += rhs_evals_step
        self.total_rejected_steps += rejections
        if record.segment_index != seg_idx:
            self._prev_velocity = None
            self._fsal_cache = None
        else:
            vel_hint = (
                attempt.last_velocity
                if attempt.last_velocity is not None
                else attempt.stage0_velocity
            )
            self._prev_velocity = None if vel_hint is None else vel_hint.detach().clone()
            if can_fsal and attempt.fsal_next is not None:
                H_end = self.operator_schedule.operator_at(
                    record.time, segment_index=record.segment_index
                )
                active_v, nonactive_sig, buffer_sig = self._model_version_sigs()
                self._fsal_cache = _FSALRecord(
                    time=record.time,
                    segment_index=record.segment_index,
                    operator_sig=(id(H_end), getattr(H_end, "revision", None)),
                    active_versions=active_v,
                    nonactive_sig=nonactive_sig,
                    buffer_sig=buffer_sig,
                    payload=attempt.fsal_next,
                )
            else:
                self._fsal_cache = None
        if self.integrator.adaptive:
            if not clipped:
                self.dt = float(attempt.dt_next)
            else:
                self.dt = float(min(self.integrator.max_dt, max(trial_dt, attempt.dt_next)))
        elif dt is None:
            self.dt = float(self.integrator.dt)
        return record

    def run(
        self,
        t_end: float | None = None,
        *,
        n_steps: int | None = None,
        times: Iterable[float] | None = None,
        observe: dict[str, Any] | None = None,
        callback: Callable[[TDVPStep], None] | None = None,
        log=None,
        log_every: int = 1,
    ) -> list[TDVPStep]:
        """Integrate to t_end (or for n_steps), recording accepted-state endpoints."""
        if (t_end is None) == (n_steps is None):
            raise ValueError("specify exactly one of t_end or n_steps")
        log_every = index(log_every)
        if log_every < 1:
            raise ValueError("log_every must be positive")
        publish = reporter(self.state, callback, log)
        history: list[TDVPStep] = []

        if n_steps is not None:
            n_steps = index(n_steps)
            if n_steps < 0:
                raise ValueError("n_steps must be nonnegative")
            for k in range(n_steps):
                want_obs = (k % log_every == 0) or (k == n_steps - 1)
                rec = self.step(
                    observe=observe if want_obs else None,
                    diagnostics=want_obs,
                )
                history.append(rec)
                if want_obs:
                    publish(rec)
            return history

        assert t_end is not None
        t_end = float(t_end)
        if not isfinite(t_end) or t_end < self.time - 1e-12:
            raise ValueError("t_end must be finite and >= current time")
        if abs(t_end - self.time) <= 1e-12:
            return history

        stop_list: list[float] = []
        if times is not None:
            for t_req in times:
                tf = float(t_req)
                if tf > self.time + 1e-12 and tf <= t_end + 1e-12:
                    stop_list.append(min(tf, t_end))
        stop_list.append(t_end)
        stops = sorted(set(round(v, 14) for v in stop_list))
        stop_queue = []
        for s in stops:
            if not stop_queue or s - stop_queue[-1] > 1e-12:
                stop_queue.append(t_end if abs(s - t_end) <= 1e-12 else s)

        stop_idx = 0
        while self.time < t_end - 1e-12:
            while stop_idx < len(stop_queue) and stop_queue[stop_idx] <= self.time + 1e-12:
                stop_idx += 1
            next_stop = stop_queue[stop_idx] if stop_idx < len(stop_queue) else t_end
            if times is not None:
                # Measurement happens inside step()'s transactional boundary only if next_stop is reached
                rec = self.step(
                    max_time=next_stop,
                    observe=observe,
                    diagnostics=True,
                    _observe_only_if_time=next_stop,
                )
                reached = abs(rec.time - next_stop) <= 1e-11
                history.append(rec)
                if reached:
                    publish(rec)
                if reached:
                    stop_idx += 1
            else:
                step_will_hit = self.time + self.dt >= next_stop - 1e-12
                want_obs = (self.step_index % log_every == 0) or step_will_hit
                rec = self.step(
                    max_time=next_stop,
                    observe=observe if want_obs else None,
                    diagnostics=True,
                )
                reached = abs(rec.time - next_stop) <= 1e-11
                history.append(rec)
                if want_obs:
                    publish(rec)
                if reached:
                    stop_idx += 1
        return history

    def manifest(self) -> dict[str, Any]:
        """Return structured metadata describing this TDVP configuration."""
        return {
            "driver": "TDVP",
            "backend": "full_sum" if self.is_full_sum else "mc",
            "propagation": self.propagation,
            "principle": "projective_mclachlan",
            "time": self.time,
            "step_index": self.step_index,
            "dt": self.dt,
            "segment_index": self.segment_index,
            "integrator": self.integrator.manifest(),
            "operator": self.operator_schedule.manifest(),
            "sampling": None if self.sampling is None else self.sampling.manifest(),
            "solver": {
                "type": type(self.solver).__name__,
                **{
                    k: v
                    for k, v in getattr(self.solver, "__dict__", {}).items()
                    if not isinstance(v, torch.Tensor)
                },
            },
            "active_layout": self.layout.metadata(),
            "world_size": self.parallel.size,
            "device": str(self.device),
        }
