"""Single-state shifted variational principle in transformed-state geometry."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

from nqs_torch._precision.failure import before_collective, coordinated, coordination_scope
from nqs_torch.estimator._shifted import shifted_rows, validate_shift
from nqs_torch.gradient._amplitude import AmplitudeTangentOperator, realify_residual
from nqs_torch.gradient._linear import LinearDerivatives

from ._protocols import ObjectiveEvaluation


@dataclass(frozen=True)
class ShiftedTarget:
    """Minimize Re <psi|omega-H|psi> / (||(omega-H)psi||² + eta² ||psi||²).

    For eta=0 choose a shift in the gap immediately below the desired level.
    A positive eta can change the selected root. Only exact row actions are supported.
    """

    omega: float
    eta: float = 0.0

    def __post_init__(self):
        validate_shift(self.omega, self.eta)
        object.__setattr__(self, "omega", float(self.omega))
        object.__setattr__(self, "eta", float(self.eta))

    @property
    def residual_channels(self):
        return 1 + int(self.eta > 0)

    def checkpoint_metadata(self):
        return dict(
            omega=self.omega,
            eta=self.eta,
            metric="transformed_fs_v1",
            force_estimator="zv_complex",
            action_method="exact",
        )

    def _channels(self, center, action):
        return torch.stack((action, self.eta * center)) if self.eta else action.unsqueeze(0)

    def _pair(self, channels):
        center = self.eta * channels[1] if self.eta else torch.zeros_like(channels[0])
        return torch.stack((center, channels[0]))

    @torch.no_grad()
    def evaluate(self, H, state, *, need_tangent=False):
        with coordination_scope(state.parallel, state.device):
            plan = state._memory_plan
            if state.memory is not None and (
                plan is None
                or plan.get("residual_channels") != self.residual_channels
                or (need_tangent and not plan["need_tangent"])
            ):
                state.plan_memory(H, objective=self, need_tangent=need_tangent, atomic_step=False)
            data = shifted_rows(H, state, self.omega, self.eta)
            # Complex centering is essential on a finite physical batch.
            r1 = (data.v * data.f - data.z.conj() * data.error) / data.d
            residual = self._channels(data.error / data.d, r1)
            denominator = data.mass * data.d
            derivative = LinearDerivatives(data.operator, data.layout, data.scale, data.f.dtype)
            force = state.parallel.sum_(
                before_collective(derivative.pullback, self._pair(2 * residual / denominator))
            )
            tangent = target = None
            if need_tangent:
                norm = denominator.sqrt()
                phi = self._channels(data.f, data.a) / norm
                target = realify_residual(2 * residual / norm)
                tangent = self._tangent(
                    data, derivative, phi, norm, state.parallel, state._memory_plan
                )

                def verify_design():
                    plan = state._memory_plan
                    if plan is not None:
                        if target.numel() > plan["design_rows_local"]:
                            raise MemoryError("realified tangent exceeds planned row count")
                        plan["actual_design_rows_local"] = target.numel()
                        plan["actual_complex_residual"] = phi.is_complex()

                before_collective(verify_design)
            before_collective(data.verify)
            return ObjectiveEvaluation(
                loss=data.z.real / data.d,
                physical_energy=self.omega - data.z.real,
                energy_imag=-data.imag,
                force=force,
                layout=data.layout,
                tangent=tangent,
                target=target,
                measure=data.batch,
                diagnostics={
                    **data.diagnostics,
                    "force_estimator": "zv_complex",
                    "ad_paths": derivative.ad_paths,
                },
                revision=data.revision,
            )

    def _tangent(self, data, derivative, phi, norm, parallel, plan):
        def scope():
            # Standalone products can be requested outside the driver or a solver.
            if parallel.group is None or coordinated():
                return nullcontext()
            return coordination_scope(parallel, phi.device)

        def project(value):
            # A complex projection for each parameter column, before realification.
            flat = value.reshape(phi.numel(), *value.shape[2:])
            unit = phi.flatten()
            inner = parallel.sum_(unit.conj() @ flat)
            component = unit * inner if flat.ndim == 1 else unit[:, None] * inner
            return ((flat - component) / norm).reshape_as(value)

        def apply(local, *args):
            def build_local():
                data.verify()
                pair = local(*args)
                data.verify()
                return self._channels(*pair.unbind())

            with scope():
                return project(before_collective(build_local))

        def push(vector):
            return apply(derivative.push, vector)

        def pull(residual):
            with scope():
                pair = self._pair(project(residual.to(phi.dtype)))
                result = parallel.sum_(before_collective(derivative.pullback, pair))
                before_collective(data.verify)
                return result

        def local_design():
            if plan is not None and peak > plan["solver_budget_bytes"]:
                raise MemoryError("shifted design exceeds the solver budget, use MatrixFreeSR")
            return derivative.design()

        def design():
            matrix = apply(local_design).flatten(0, 1)
            return torch.cat((matrix.real, matrix.imag)) if matrix.is_complex() else matrix

        p = data.layout.n_parameters
        n = phi.numel() * (2 if phi.is_complex() else 1)
        columns = min(64, p)
        peak = (8 * n * 6 + 64 * derivative.jacobian_chunk + 32) * p

        def blocks(width):
            # Tight budgets can split even a single large parameter tensor.
            vec = norm.new_zeros(p)
            for start in range(0, p, width):
                result = norm.new_empty((n, min(p - start, width)))
                for col in range(result.shape[1]):
                    vec[start + col] = 1
                    result[:, col] = realify_residual(push(vec))
                    vec[start + col] = 0
                yield result

        return AmplitudeTangentOperator(
            layout=data.layout,
            parallel=parallel,
            device=phi.device,
            jvp_fn=push,
            adjoint_fn=pull,
            design_fn=design,
            residual_shape=tuple(phi.shape),
            complex_residual=phi.is_complex(),
            design_rows_local=n,
            design_construction_peak_bytes=peak,
            design_blocks_fn=blocks if columns else None,
            design_block_columns=columns,
            design_block_min_columns=1,
            design_block_peak_bytes=8 * (n * 6 + 4) * columns if columns else None,
        )
