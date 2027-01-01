"""Natural Excited States with exact sums, determinant Born sampling or guided sampling."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Literal

import torch

from nqs_torch._precision.failure import (
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import (
    frozen_family,
    global_amplitude_dtype,
    global_column_scales,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.local_energy._action import (
    apply_operator,
    nes_operator_rows,
)
from nqs_torch.local_energy._polar import shared_polar_rows
from nqs_torch.memory import _inference_workspace

from ._marginal import marginal_rows
from ._nes_born import evaluate_born
from ._nes_common import TupleAction
from ._nes_guided import evaluate_guided
from ._nes_subspace import evaluate_subspace
from ._paired import (
    auxiliary_pool,
    center_values,
    check_pair_policy,
    fit_directions,
    paired_marginal,
    paired_observations,
)
from ._protocols import ObjectiveEvaluation, _rank_tolerance

if TYPE_CHECKING:
    from nqs_torch.vqs import MultiState


class NES:
    """Natural Excited States joint multi-state objective: E_NES = Tr(S^{-1} H).

    - In FullSum (``ExactSum``), enumerates ONLY the physical basis D x K (never D^K)
      and builds the exact joint subspace tangent T_mu = (I - P_sub) d_mu Psi S^{-1/2}
      without materializing D x D projectors.
    - In Monte Carlo (``NESMetropolis``), supports both the pure determinant Born path
      (when non-nodal support holds) and the general node-safe guided amplitude path
      with exact cofactor/row-replacement determinant action and polynomial derivatives.
    - ``born_estimator="marginal"`` integrates the other replica rows using
      estimated leverage scores for determinant Born sampling. This is a
      ratio estimator with finite-sample bias. The overlap must be
      identifiable up to one global scale.
    - ``adaptive_draws=True`` redistributes systematic weak draws toward
      smaller physical rows for the marginal Born estimator.
    - ``marginal_diagnostics=True`` reports global physical-row coverage and
      scale-free Tyler curvature when diagnostics are enabled. This readout
      does not affect the fit or checkpoint compatibility.
    - ``root_weights`` gives positive weights in ascending physical energy order.
    - ``energy_reduction='sum'`` (default) sums weighted roots; ``'mean'`` divides
      objective, force, and metric consistently by K (matching Grassmann normalization).
    - ``coalesce_tuples=True`` evaluates repeated unweighted Born tuples once with their count.
      Semistochastic action then shares the stochastic draw across occurrences of a tuple.
    - ``coalesce_rows=True`` compresses repeated marginal derivatives after the action,
      preserving independent weak draws and the SR normal equations.
    """

    root_weights: tuple[float, ...] | None
    rank_tol: float

    def __init__(
        self,
        *,
        energy_reduction: Literal["sum", "mean"] = "sum",
        rank_tol: float = 1e-12,
        coalesce_tuples: bool = False,
        coalesce_rows: bool = False,
        born_estimator: Literal["tuple", "marginal"] = "tuple",
        root_weights: Iterable[float] | torch.Tensor | None = None,
        adaptive_draws: bool = False,
        marginal_diagnostics: bool = False,
        mirror_pairs: bool = True,
    ):
        if energy_reduction not in ("sum", "mean"):
            raise ValueError("NES energy_reduction must be 'sum' or 'mean'")
        self.energy_reduction = energy_reduction
        self.rank_tol = _rank_tolerance(rank_tol)
        self.coalesce_tuples = coalesce_tuples
        if not isinstance(coalesce_rows, bool):
            raise TypeError("coalesce_rows must be a bool")
        self.coalesce_rows = coalesce_rows
        if born_estimator not in ("tuple", "marginal"):
            raise ValueError("born_estimator must be 'tuple' or 'marginal'")
        self.born_estimator = born_estimator
        if not isinstance(adaptive_draws, bool):
            raise TypeError("adaptive_draws must be a bool")
        if adaptive_draws and born_estimator != "marginal":
            raise ValueError("adaptive_draws requires marginal Born NES")
        self.adaptive_draws = adaptive_draws
        if not isinstance(marginal_diagnostics, bool):
            raise TypeError("marginal_diagnostics must be a bool")
        if marginal_diagnostics and born_estimator != "marginal":
            raise ValueError("marginal_diagnostics requires marginal Born NES")
        self.marginal_diagnostics = marginal_diagnostics
        if not isinstance(mirror_pairs, bool):
            raise TypeError("mirror_pairs must be a bool")
        self.mirror_pairs = mirror_pairs

        self.root_weights = None
        self._count = None
        if root_weights is not None:
            if isinstance(root_weights, torch.Tensor):
                if root_weights.ndim != 1:
                    raise ValueError("root_weights must be a vector")
                root_weights = root_weights.tolist()
            w = tuple(root_weights)
            if not w or any(
                isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0
                for v in w
            ):
                raise ValueError("root_weights must contain finite positive real numbers")
            self._count = len(w)
            if any(v != 1 for v in w):
                self.root_weights = tuple(map(float, w))

    def checkpoint_config(self) -> dict[str, object]:
        """Return non-default estimator options needed to restore the objective."""
        config: dict[str, object] = {}
        if self.born_estimator == "marginal":
            config["born_estimator"] = self.born_estimator
        if not self.mirror_pairs:
            config["mirror_pairs"] = False
        if self.adaptive_draws:
            config["adaptive_draws"] = True
        if self.coalesce_rows:
            config["coalesce_rows"] = True
        if self.root_weights is not None:
            config["root_weights"] = list(self.root_weights)
        return config

    def _reduction_factor(self, k: int) -> float:
        if self._count is not None and self._count != k:
            raise ValueError("root_weights must have one entry per state")
        return 1.0 if self.energy_reduction == "sum" else 1.0 / float(k)

    def evaluate(
        self,
        H: _ActionOperator,
        state: MultiState,
        *,
        need_tangent: bool = False,
        diagnostics: bool = True,
    ) -> ObjectiveEvaluation:
        """Evaluate NES objective, joint force, and optional joint Grassmann/wedge metric."""
        if self.coalesce_rows and self.born_estimator != "marginal":
            raise ValueError("coalesce_rows requires marginal Born NES")
        scope = (
            coordination_scope(state.parallel, state.device)
            if state.parallel.group is not None and not coordinated()
            else nullcontext()
        )
        with scope:
            if getattr(state.model, "kramers_paired", False) and getattr(
                state.sampling, "mode", None
            ) not in ("quaternionic", "positive_pairs"):
                from nqs_torch.kramers import check_kramers_hamiltonian

                before_collective(check_kramers_hamiltonian, H)
            if getattr(state.sampling, "is_exact_sum", False):
                return self._evaluate_fullsum(H, state, need_tangent=need_tangent)
            return self._evaluate_mc(H, state, need_tangent=need_tangent, diagnostics=diagnostics)

    def _evaluate_fullsum(
        self, H: _ActionOperator, state: MultiState, *, need_tangent: bool
    ) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        self._reduction_factor(k)

        batch, _ = state.draw_physical_batch(family)
        x = batch.configurations

        with torch.no_grad(), state.value_scope():
            col_scales, probe_logs = global_column_scales(family, x, chunk_size, parallel)

            def _local_fullsum_fwd():
                psi_loc = frozen_family(family, x, col_scales, chunk_size, probe_logs)
                with _inference_workspace(getattr(state, "_neighbor_workspace", None)):
                    h_loc = apply_operator(
                        H,
                        family,
                        x,
                        log_scale=col_scales[None, :],
                        chunk_size=chunk_size,
                        execution=state.execution,
                        method="exact",
                    )
                return psi_loc, h_loc

            psi_det, h_psi = before_collective(_local_fullsum_fwd)
            work_dtype = global_amplitude_dtype(parallel, psi_det, h_psi)
            psi_det = psi_det.to(work_dtype)
            h_psi = h_psi.to(work_dtype)

        return evaluate_subspace(
            self,
            family,
            layout,
            x,
            col_scales,
            psi_det,
            h_psi,
            parallel,
            chunk_size,
            batch,
            need_tangent,
        )

    def _check_paired(self, H, state) -> None:
        self._reduction_factor(state.n_states)
        if (
            self.born_estimator != "marginal"
            or self.energy_reduction != "mean"
            or self.root_weights is not None
            or self.adaptive_draws
            or self.coalesce_tuples
        ):
            raise ValueError(
                "quaternionic sampling requires equal-weight marginal NES with mean reduction, fixed draws and unmerged tuples"
            )
        check_pair_policy(H, state)

    def _evaluate_mc(
        self, H: _ActionOperator, state: MultiState, *, need_tangent: bool, diagnostics: bool
    ) -> ObjectiveEvaluation:
        family = state.model
        k = int(getattr(family, "n_states", 1))
        parallel: SampleParallel = state.parallel
        chunk_size = state.chunk_size
        layout = RealParameterLayout(family)
        scale_factor = self._reduction_factor(k)

        sampling_mode = getattr(state.sampling, "mode", "guided")
        paired = sampling_mode in ("quaternionic", "positive_pairs")
        if paired:
            before_collective(self._check_paired, H, state)
        elif self.born_estimator == "marginal" and sampling_mode != "born":
            raise ValueError("marginal NES requires Born sampling")
        adapt = (
            self.adaptive_draws and state.action_method != "exact" and state.action_threshold > 0
        )
        if adapt and state.action_method != "systematic":
            raise ValueError("adaptive_draws requires systematic sampling for weak edges")
        raw_batch = state.draw_tuple_batch()
        batch = raw_batch
        if self.coalesce_tuples and sampling_mode == "born":
            batch = before_collective(
                lambda: raw_batch.coalesce() if raw_batch.weights is None else raw_batch
            )
        weights = batch.normalized_weights(parallel)

        def prepare_batch():
            if batch.n_states != k:
                raise ValueError(f"TupleBatch has K={batch.n_states}, expected model n_states={k}")
            if batch.weights is None and batch.counts is None:
                return batch.configurations, weights, batch.log_measure
            # Exclude zero-mass rows before scale probes and determinant evaluation.
            active = weights > 0
            if (
                paired
                and batch.counts is not None
                and state.action_method != "exact"
                and state.action_threshold > 0
                and bool((batch.counts[active] > 1).any())
            ):
                raise ValueError("independent weak draws require unmerged Kramers tuples")
            return batch.configurations[active], weights[active], batch.log_measure[active]

        x_tuples, weights, log_u = before_collective(prepare_batch)
        b, _, n_sites = x_tuples.shape
        device = x_tuples.device
        log_u = log_u.to(torch.float64)
        flat_x = x_tuples.reshape(b * k, n_sites)
        if paired:
            counts = flat_x.new_zeros(2) if diagnostics and self.marginal_diagnostics else None
            policy = state.sampling
            primary = before_collective(
                center_values,
                state,
                x_tuples,
                log_u,
                mirror=self.mirror_pairs,
                guide=batch.positive,
            )
            pool = auxiliary_pool(state, batch)
            multiplier = getattr(policy, "fit_multiplier", 1)
            solver = getattr(
                policy, "shape_solver", "none" if batch.positive is not None else "legacy"
            )
            fit = fit_directions(
                primary,
                weights,
                parallel,
                solver=solver,
                multiplier=multiplier,
                auxiliary=pool,
                diagnostics=counts is not None,
            )
            rows = before_collective(
                paired_observations,
                H,
                state,
                x_tuples,
                log_u,
                mirror=self.mirror_pairs,
                event_counts=counts,
                primary=primary,
            )
            phi, action, scales, info = paired_marginal(
                rows,
                weights,
                parallel,
                fit=fit,
                pool=pool,
                multiplier=multiplier,
                diagnostic_rows=flat_x if diagnostics and self.marginal_diagnostics else None,
            )
            if counts is not None:
                strong, weak = counts.tolist()
                info.update(strong_events_local=strong, weak_events_local=weak)
            info.update(
                n_action_centers_local=b * (k // 2 if self.mirror_pairs else k),
                mirror_pairs=self.mirror_pairs,
                shape_solver=solver,
                fit_multiplier=multiplier,
                n_fit_tuples_local=0
                if batch.positive is not None
                else b + (0 if pool is None else len(pool.phi)),
            )
            return evaluate_subspace(
                self,
                family,
                layout,
                flat_x,
                scales,
                phi,
                action,
                parallel,
                chunk_size,
                raw_batch,
                need_tangent,
                marginal=info,
                factor_workspace=state._factor_workspace,
                diagnostics=diagnostics,
            )
        with torch.no_grad(), state.value_scope():
            col_scales, probe_logs = global_column_scales(family, flat_x, chunk_size, parallel)
            col_scale_sum = col_scales.sum()

            # Evaluate Phi [B, K, K] and raw multi-column action B_{ia} inside before_collective
            def _local_mc_fwd_action(share):
                phi_loc = frozen_family(family, flat_x, col_scales, chunk_size, probe_logs)
                phi_loc, act_loc, row_offsets, col_offsets = nes_operator_rows(
                    H,
                    family,
                    flat_x,
                    phi_loc,
                    col_scales,
                    chunk_size,
                    execution=state.execution,
                    method=state.action_method,
                    adaptive_draws=adapt,
                    threshold=state.action_threshold,
                    n_draws=state.action_draws,
                    generator=state.estimator_rng,
                    neighbor_chunk_size=getattr(state, "_neighbor_chunk_size", None),
                    neighbor_workspace=getattr(state, "_neighbor_workspace", None),
                    neighbor_extra_bytes=getattr(state, "_neighbor_extra_bytes", 0),
                    share=share,
                )
                if row_offsets is None:
                    return phi_loc, act_loc, col_scales, col_scale_sum, None
                assert col_offsets is not None
                row_offsets = row_offsets.reshape(b, k)
                return (
                    phi_loc,
                    act_loc,
                    col_scales + row_offsets[:, :, None] + col_offsets[:, None, :],
                    col_scale_sum + row_offsets.sum(dim=1) + col_offsets.sum(dim=1),
                    col_offsets,
                )

            phi_flat, act_flat, tuple_scales, col_scale_sum, col_offsets = before_collective(
                shared_polar_rows, _local_mc_fwd_action, parallel, device
            )
            work_dtype = global_amplitude_dtype(parallel, phi_flat, act_flat)
            Phi_det = phi_flat.to(work_dtype).reshape(b, k, k)
            B_det = act_flat.to(work_dtype).reshape(b, k, k)

        if self.born_estimator == "marginal":
            phi, action, scales, info = marginal_rows(
                Phi_det,
                B_det,
                tuple_scales,
                col_offsets,
                weights,
                parallel,
                diagnostic_rows=flat_x if diagnostics and self.marginal_diagnostics else None,
            )
            return evaluate_subspace(
                self,
                family,
                layout,
                flat_x,
                scales,
                phi,
                action,
                parallel,
                chunk_size,
                raw_batch,
                need_tangent,
                marginal=info,
                factor_workspace=getattr(state, "_factor_workspace", 0),
                diagnostics=diagnostics,
            )

        action = TupleAction(x_tuples, Phi_det, B_det, tuple_scales, col_offsets, weights)
        if sampling_mode == "born":
            return evaluate_born(
                self,
                action,
                raw_batch,
                layout,
                parallel,
                chunk_size,
                scale_factor,
                need_tangent=need_tangent,
                diagnostics=diagnostics,
                factor_workspace=getattr(state, "_factor_workspace", 0),
            )

        return evaluate_guided(
            self,
            action,
            batch,
            layout,
            parallel,
            chunk_size,
            scale_factor,
            need_tangent=need_tangent,
            sampling_mode=sampling_mode,
            col_scale_sum=col_scale_sum,
            log_u=log_u,
        )
