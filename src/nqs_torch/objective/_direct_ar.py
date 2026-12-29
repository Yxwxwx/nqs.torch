"""Direct physical-row subspace integration with a known normalized proposal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.local_energy import apply_operator
from nqs_torch.local_energy._polar import _eval_family_scaled_grad
from nqs_torch.memory import _inference_workspace

from ._nes import NES
from ._nes_subspace import evaluate_subspace
from ._protocols import ObjectiveEvaluation

if TYPE_CHECKING:
    from nqs_torch.vqs import MultiState


class DirectAR(NES):
    """Equal-weight Grassmann objective on iid rows from a uniform AR mixture.

    Use GuidedMixture(mode="ar_mixture", guide_strength=0). The sample count
    refers to individual determinants. Each occurrence has integration weight
    1 / (global_draws * q(x)). No determinant tuples or shape fit are used.
    """

    physical_columns = True
    sampling = "mixture"

    def __init__(
        self,
        *,
        energy_reduction: Literal["sum", "mean"] = "sum",
        rank_tol: float = 1e-12,
        coalesce_rows: bool = False,
    ):
        super().__init__(
            energy_reduction=energy_reduction, rank_tol=rank_tol, coalesce_rows=coalesce_rows
        )

    def evaluate(
        self,
        H: _ActionOperator,
        state: MultiState,
        *,
        need_tangent: bool = False,
        diagnostics: bool = True,
    ) -> ObjectiveEvaluation:
        """Integrate the subspace on physical rows drawn from the AR mixture."""
        sampler = state.sampling
        if (
            getattr(sampler, "mode", None) != "ar_mixture"
            or getattr(sampler, "guide_strength", None) != 0
            or getattr(sampler, "component_weights", None) is not None
        ):
            raise ValueError("DirectAR requires a uniform ar_mixture with guide_strength=0")
        family, parallel = state.model, state.parallel
        layout = RealParameterLayout(family)
        chunk = state.chunk_size
        with coordination_scope(parallel, state.device):
            batch, _ = state.draw_physical_batch(family)
            weights = batch.normalized_weights(parallel)

            def rows():
                active = weights > 0
                x = batch.configurations[active]
                log_q = batch.log_measure[active].double()
                if not log_q.isfinite().all():
                    raise NumericalValueError("nonfinite direct AR log density")
                scales = 0.5 * (log_q - weights[active].log())[:, None]
                scales = scales.expand(-1, state.n_states)
                phi = _eval_family_scaled_grad(family, x, scales, chunk)
                with _inference_workspace(getattr(state, "_neighbor_workspace", None)):
                    action = apply_operator(
                        H,
                        family,
                        x,
                        log_scale=scales,
                        chunk_size=chunk,
                        execution=state.execution,
                        method=state.action_method,
                        threshold=state.action_threshold,
                        n_draws=state.action_draws,
                        generator=state.estimator_rng,
                    )
                return x, scales, phi, action

            with torch.no_grad(), state.value_scope():
                x, scales, phi, action = before_collective(rows)
                is_complex = bool(
                    parallel.max_(
                        torch.tensor(
                            int(len(x) > 0 and (phi.is_complex() or action.is_complex())),
                            device=x.device,
                        )
                    )
                )
                dtype = torch.complex128 if is_complex else torch.float64
            return evaluate_subspace(
                self,
                family,
                layout,
                x,
                scales,
                phi.to(dtype),
                action.to(dtype),
                parallel,
                chunk,
                batch,
                need_tangent,
                direct=True,
                diagnostics=diagnostics,
            )
