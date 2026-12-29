"""Build the TDVP right-hand side on full and sampled measures."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Literal

import torch

from nqs_torch._precision.failure import NumericalSolverError, before_collective
from nqs_torch.vqs._full_sum_state import FullSumState
from nqs_torch.vqs._mc_state import MCState, _Estimator

from ._protocols import RHSResult, TangentProblem, TangentSolver
from ._tangent import (
    FullSumTangentMap,
    MCTangentMap,
    compute_mc_raw_variance,
    projection_residual,
    projection_residual_tensor,
)
from .operators import _observable_callback, _Schedule
from .sampling import ResampleEachStage, ReweightWithinStep


class McLachlanRHS[S: FullSumState | MCState, H]:
    """Standard projective McLachlan TDVP RHS for FullSumState and MCState."""

    def __init__(
        self,
        state: S,
        operator_schedule: _Schedule[H],
        *,
        propagation: Literal["real", "imag"] = "real",
        solver: TangentSolver,
        estimator: _Estimator | None = None,
        sampling_policy: ResampleEachStage | ReweightWithinStep | None = None,
        stage_observables: dict[str, Any] | None = None,
        use_amplitude: Literal["auto", True, False] = "auto",
    ) -> None:
        if propagation not in ("real", "imag"):
            raise ValueError("propagation must be 'real' or 'imag'")
        self.state: S = state
        self.operator_schedule: _Schedule[H] = operator_schedule
        self.propagation: Literal["real", "imag"] = propagation
        self.solver: TangentSolver = solver
        self.estimator: _Estimator | None = estimator
        self.sampling_policy: ResampleEachStage | ReweightWithinStep | None = sampling_policy
        self.stage_observables: dict[str, Any] = stage_observables or {}
        self.use_amplitude: Literal["auto", True, False] = use_amplitude
        self._fullsum_graph = None

    def graph_report(self) -> dict[str, Any] | None:
        """Return FullSum CUDA Graph execution statistics if initialized, else None."""
        return None if self._fullsum_graph is None else self._fullsum_graph.report()

    def evaluate(
        self,
        time: float,
        parameters: torch.Tensor,
        context: dict[str, Any],
    ) -> RHSResult:
        layout = context["layout"]
        layout.bind(parameters)
        segment_index = context.get("segment_index")
        H = before_collective(self.operator_schedule.operator_at, time, segment_index=segment_index)
        timings = context.setdefault("stage_timings", {})

        if isinstance(self.state, FullSumState):
            return self._evaluate_full_sum(H, context, timings)
        if isinstance(self.state, MCState):
            return self._evaluate_mc(H, context, timings)
        raise TypeError(f"unsupported variational state for TDVP: {type(self.state).__name__}")

    def _evaluate_full_sum(self, H, context, timings) -> RHSResult:
        state = self.state
        assert isinstance(state, FullSumState)
        keep_metric = bool(context.get("retain_stage0_metric", False))

        # Optional bounded pure-tensor CUDA Graph fast path for single-rank Dense FullSum stages.
        if (
            self.use_amplitude is not True
            and not self.stage_observables
            and hasattr(self.solver, "_solve_fullsum_deferred")
            and state.parallel.group is None
        ):
            t_g = perf_counter()
            if self._fullsum_graph is None:
                from ._fullsum_graph import FullSumStageGraphCache

                self._fullsum_graph = FullSumStageGraphCache()
            captured = self._fullsum_graph.run_dense_stage(
                state=state,
                H=H,
                solver=self.solver,
                propagation=self.propagation,
                keep_metric=keep_metric,
            )
            if captured is not None:
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t_g)
                return captured

        t0 = perf_counter()
        evaluation = state.rayleigh_data(H)
        timings["local_energy"] = timings.get("local_energy", 0.0) + (perf_counter() - t0)

        t1 = perf_counter()
        tangent = FullSumTangentMap(
            state,
            evaluation,
            use_amplitude=self.use_amplitude,
            snapshot_state=keep_metric,
            retain_raw_metric=keep_metric,
        )
        delta_psi = evaluation.applied - evaluation.energy * evaluation.state
        target = (-1j * delta_psi) if self.propagation == "real" else (-delta_psi)
        timings["derivatives"] = timings.get("derivatives", 0.0) + (perf_counter() - t1)

        attempt_state = context.get("attempt_state")
        warm_guess = None
        if isinstance(attempt_state, dict) and "last_velocity" in attempt_state:
            warm_guess = attempt_state["last_velocity"]
        elif "prev_accepted_velocity" in context:
            warm_guess = context["prev_accepted_velocity"]

        problem = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=self.propagation,
            energy=evaluation.energy,
            variance=evaluation.variance,
            metadata={
                "backend": "full_sum",
                "has_node": evaluation.has_node,
                "tangent_mode": tangent.mode,
                "n_parameters": tangent.n_parameters,
                "warm_start_velocity": warm_guess,
            },
        )
        e_imag_t = (
            evaluation.energy.imag
            if evaluation.energy.is_complex()
            else torch.zeros_like(evaluation.energy.real)
        )
        max_w_t = (
            evaluation.state.abs().square().max()
            if len(evaluation.state)
            else evaluation.variance.new_zeros(())
        )

        with tangent.frozen_context():
            t2 = perf_counter()
            if (deferred := getattr(self.solver, "_solve_fullsum_deferred", None)) is not None:
                sol, rhs_raw, gv_raw, lin_res_t, info_t = deferred(problem)
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t2)
                proj_res_t = projection_residual_tensor(evaluation.variance, sol, rhs_raw, gv_raw)
                vel_bad_t = ~torch.isfinite(sol).all()
                (
                    info_val,
                    vel_bad_val,
                    lin_res_val,
                    proj_res_val,
                    e_re_val,
                    e_im_val,
                    var_val,
                    max_w_val,
                ) = torch.stack(
                    (
                        info_t.to(torch.float64),
                        vel_bad_t.to(torch.float64),
                        lin_res_t,
                        proj_res_t,
                        evaluation.energy.real,
                        e_imag_t,
                        evaluation.variance.real,
                        max_w_t,
                    )
                ).tolist()
                if int(info_val) != 0:
                    raise NumericalSolverError(f"QGT factorization failed at pivot {int(info_val)}")
                velocity = sol.to(torch.float64)
                solver_iters = 1
                eff_rank = None
                cond_num = None
            else:
                solve_res, rhs_raw = self.solver.solve(problem)
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t2)
                gv_raw = tangent.metric_matvec(solve_res.direction)
                proj_res_t = projection_residual_tensor(
                    evaluation.variance, solve_res.direction, rhs_raw, gv_raw
                )
                vel_bad_t = ~torch.isfinite(solve_res.direction).all()
                (
                    vel_bad_val,
                    proj_res_val,
                    e_re_val,
                    e_im_val,
                    var_val,
                    max_w_val,
                ) = torch.stack(
                    (
                        vel_bad_t.to(torch.float64),
                        proj_res_t,
                        evaluation.energy.real,
                        e_imag_t,
                        evaluation.variance.real,
                        max_w_t,
                    )
                ).tolist()
                velocity = solve_res.direction.to(torch.float64)
                lin_res_val = float(solve_res.residual)
                solver_iters = int(solve_res.iterations)
                eff_rank = solve_res.effective_rank
                cond_num = solve_res.condition_number
        # Release materialized Jacobian/design caches immediately; keep budgeted raw G0 if requested.
        tangent.release_caches()

        stage_obs = {}
        if self.stage_observables:
            for name, op in self.stage_observables.items():
                if _observable_callback(op):
                    stage_obs[name] = op(state)
                else:
                    stage_obs[name] = state.expect(op).item()

        diagnostics = {
            "energy": float(e_re_val),
            "energy_imag": float(e_im_val),
            "variance": float(var_val),
            "projection_residual": float(proj_res_val),
            "linear_residual": float(lin_res_val),
            "solver_iterations": solver_iters,
            "effective_rank": eff_rank,
            "condition_number": cond_num,
            "has_node": evaluation.has_node,
            "tangent_mode": tangent.mode,
            "ess_fraction": 1.0,
            "max_weight": float(max_w_val),
        }
        if isinstance(attempt_state, dict):
            attempt_state["last_velocity"] = velocity.detach()
        return RHSResult(
            velocity=velocity,
            diagnostics=diagnostics,
            raw_metric_matvec=tangent.metric_matvec if keep_metric else None,
            stage_observables=stage_obs if stage_obs else None,
            velocity_finite=not bool(vel_bad_val),
        )

    def _evaluate_mc(self, H, context, timings) -> RHSResult:
        state = self.state
        assert isinstance(state, MCState)
        sampling_policy = self.sampling_policy
        assert sampling_policy is not None
        state.reset(chains=False)
        t0 = perf_counter()
        samples, sample_meta = sampling_policy.stage_samples(
            state, context=context, estimator=self.estimator
        )
        timings["sampling"] = timings.get("sampling", 0.0) + (perf_counter() - t0)

        t1 = perf_counter()
        raw_estimate = state.estimate(H, estimator=self.estimator, samples=samples)
        timings["local_energy"] = timings.get("local_energy", 0.0) + (perf_counter() - t1)

        raw_variance = compute_mc_raw_variance(raw_estimate, state.parallel)
        deriv_estimate = raw_estimate.for_derivatives

        keep_metric = (
            bool(context.get("retain_stage0_metric", False)) and context.get("stage_index", 0) == 0
        )
        t2 = perf_counter()
        tangent = MCTangentMap(
            state,
            raw_estimate,
            deriv_estimate,
            chunk_size=state.chunk_size,
            snapshot_state=keep_metric,
        )
        delta_e = deriv_estimate.centered_values
        sample_target = (-1j * delta_e) if self.propagation == "real" else (-delta_e)
        # Unified Euclidean residual target r = sqrt(W) y (zero-weight safe, matches tangent.jvp/adjoint)
        target = deriv_estimate.weights.sqrt() * sample_target
        timings["derivatives"] = timings.get("derivatives", 0.0) + (perf_counter() - t2)

        attempt_state = context.get("attempt_state")
        warm_guess = None
        if isinstance(attempt_state, dict) and "last_velocity" in attempt_state:
            warm_guess = attempt_state["last_velocity"]
        elif "prev_accepted_velocity" in context:
            warm_guess = context["prev_accepted_velocity"]

        problem = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=self.propagation,
            energy=raw_estimate.mean,
            variance=raw_variance,
            metadata={
                "backend": "mc",
                "sample_meta": sample_meta,
                "n_parameters": tangent.n_parameters,
                "sampler": state.sampler,
                "warm_start_velocity": warm_guess,
            },
        )
        with tangent.frozen_context():
            t3 = perf_counter()
            solve_res, rhs_raw = self.solver.solve(problem)
            timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t3)

            proj_res = projection_residual(
                raw_variance, solve_res.direction, rhs_raw, tangent.metric_matvec
            )
        # Release materialized QGT/Jacobian/linearization caches immediately after stage solve.
        tangent.release_caches()

        stage_obs = {}
        if self.stage_observables:
            for name, op in self.stage_observables.items():
                if _observable_callback(op):
                    stage_obs[name] = op(state, samples)
                else:
                    est = state.estimate(op, estimator=self.estimator, samples=samples)
                    stage_obs[name] = est.mean.item()

        local_max_w = (
            raw_estimate.weights.max()
            if len(raw_estimate.weights)
            else raw_estimate.weights.new_zeros(())
        )
        global_max_w = float(state.parallel.max_(local_max_w.clone()).item())
        diagnostics = {
            "energy": float(raw_estimate.mean.real.item()),
            "energy_imag": float(raw_estimate.mean.imag.item())
            if raw_estimate.mean.is_complex()
            else 0.0,
            "variance": float(raw_variance.real.item()),
            "projection_residual": proj_res,
            "sampled_residual": proj_res,
            "linear_residual": float(solve_res.residual),
            "solver_iterations": int(solve_res.iterations),
            "effective_rank": solve_res.effective_rank,
            "condition_number": solve_res.condition_number,
            "ess_fraction": sample_meta.get("ess_fraction", 1.0),
            "max_weight": global_max_w,
        }
        vel_mc = solve_res.direction.to(torch.float64)
        if isinstance(attempt_state, dict):
            attempt_state["last_velocity"] = vel_mc.detach()
        return RHSResult(
            velocity=vel_mc,
            diagnostics=diagnostics,
            raw_metric_matvec=tangent.metric_matvec if keep_metric else None,
            stage_observables=stage_obs if stage_obs else None,
        )
