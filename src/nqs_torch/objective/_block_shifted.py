"""Opt-in direct block trace on a frozen physical quadrature."""

from dataclasses import dataclass
from typing import Literal

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch.estimator._shifted import _physical_layout, _validate_batch, validate_shift
from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.gradient._grassmann import cross, herm, thin_factor, whiten

from ._protocols import ObjectiveEvaluation


def _trace(x, y, group):
    # Compute the cotangents in a whitened frame. No inverse of H or differentiation of the SVD.
    zx, sx = whiten(x, group=group)
    poles = torch.linalg.svdvals(thin_factor(y @ zx, group))
    if poles[-1] <= 1e-12 * poles[0].clamp_min(1):
        raise NumericalValueError("unresolved transformed rank or pole")
    zy, sy = whiten(y, group=group)
    u, q = x @ zy, y @ zy
    b = herm(cross(u, q, group))
    pair = torch.stack((q @ zy.mH, (u - 2 * q @ b) @ zy.mH))
    return (
        b.trace().real,
        pair,
        zx,
        zy,
        dict(physical_singular=sx, shifted_singular=sy, poles=poles),
    )


def _measure(x, y, zx, zy, omega, parallel, batch):
    group = parallel.group
    q = x @ zx
    aq = y @ zx
    a = cross(q, aq, group)
    physical = herm(a)
    delta, rot = torch.linalg.eigh(-physical)
    r = (-aq + q @ physical) @ rot
    gram = herm(cross(r, r, group))
    resolution = 1e-12 * delta.abs().amax().clamp_min(1)
    rho = None
    if delta.abs().amin() > resolution:
        rho = torch.linalg.svdvals(thin_factor(r / delta, group))[0]
    leverage = torch.stack([u.abs().square().sum(1) / u.shape[1] for u in (q, y @ zy)])
    counts = 1 if batch.counts is None else batch.counts.clamp_min(1)
    ess = parallel.sum_((leverage.square() / counts).sum(1)).reciprocal()
    maximum = parallel.max_((leverage / counts).amax(1) if len(x) else leverage.new_zeros(2))
    return dict(
        ritz=omega + delta,
        variance=gram.diagonal().real,
        residual_norm=torch.linalg.eigvalsh(gram)[-1].clamp_min(0).sqrt(),
        skew=(a - a.mH).norm() / 2,
        rho=rho,
        moment_defect=(cross(aq @ rot, aq @ rot, group) - torch.diag(delta.square()) - gram).norm(),
        raw_singular=torch.stack([torch.linalg.svdvals(thin_factor(u, group)) for u in (x, y)]),
        leverage_ess=ess,
        max_leverage=maximum,
    )


@dataclass(frozen=True)
class BlockShiftedTarget:
    """Minimize the projected inverse trace on the transformed block.

    For weighted physical and shifted columns X and Y the trace is
    Re Tr[(Y†Y)⁻¹ X†Y]. The physical summary is the sum of physical Ritz energies.
    Both geometries use the complete derivative of the same frozen physical batch.
    All heads need differentiable amplitudes at nodes and real trainable parameters.
    """

    omega: float
    metric: Literal["physical", "shifted"] = "shifted"
    channels_per_state = 1

    def __post_init__(self):
        validate_shift(self.omega, 0)
        object.__setattr__(self, "omega", float(self.omega))
        if self.metric not in ("physical", "shifted"):
            raise ValueError("metric must be physical or shifted")

    def checkpoint_metadata(self):
        return dict(
            omega=self.omega,
            metric=self.metric,
            loss="block_trace_sum_v1",
            force_estimator="frozen_two_channel",
            action_method="exact",
        )

    def _linearize(self, rows, pair, base, need_tangent):
        physical = self.metric == "physical"
        force = rows.parallel.sum_(before_collective(rows.pull, pair))
        tangent = rows.tangent(base, physical) if need_tangent else None
        return force, tangent

    @torch.no_grad()
    def evaluate(self, H, state, *, need_tangent=False, diagnostics=True):
        parallel = state.parallel
        with coordination_scope(parallel, state.device):
            if state.action_method != "exact":
                raise ValueError("BlockShiftedTarget requires exact one-hop action")
            plan = state._memory_plan
            if state.memory is not None and (
                plan is None
                or plan.get("residual_channels") != state.n_states
                or (need_tangent and not plan["need_tangent"])
            ):
                state.plan_memory(H, objective=self, need_tangent=need_tangent, atomic_step=False)
                plan = state._memory_plan
            layout = before_collective(_physical_layout, state)
            revision = layout.version_signature()
            components = [state.model.state_view(i) for i in range(state.n_states)]
            if state._fixed_measure_batch is not None or getattr(
                state.sampling, "is_exact_sum", False
            ):
                batch, exact = before_collective(state.draw_physical_batch, components)
            else:
                batch, exact = state.draw_physical_batch(components)
            before_collective(_validate_batch, state, batch)
            weights = batch.normalized_weights(parallel)
            rows = BlockRows(H, state, batch, weights, self.omega, layout)
            x, y = rows.forward()
            try:
                loss, pair, zx, zy, info = _trace(x, y, parallel.group)
            except ArithmeticError as err:
                raise NumericalValueError(str(err)) from err
            base = x if self.metric == "physical" else y
            force, tangent = self._linearize(rows, pair, base, need_tangent)
            trace = cross(x @ zx, y @ zx, parallel.group).trace()
            if diagnostics:
                info.update(_measure(x, y, zx, zy, self.omega, parallel, batch))
            info.update(
                metric=self.metric,
                exact_sum=exact,
                ad_paths=rows.paths,
                work=rows.stats,
                column_log_scales=rows.scale,
            )

            def verify():
                layout.verify()
                if layout.version_signature() != revision:
                    raise RuntimeError("model changed during block evaluation")
                if plan is not None and tangent is not None:
                    if tangent.design_rows_local > plan["design_rows_local"]:
                        raise MemoryError("block tangent exceeds planned rows")
                    plan["actual_design_rows_local"] = tangent.design_rows_local
                    plan["actual_complex_residual"] = tangent.complex_residual

            before_collective(verify)
            return ObjectiveEvaluation(
                loss=loss,
                physical_energy=self.omega * state.n_states - trace.real,
                energy_imag=-trace.imag if trace.is_complex() else trace.new_zeros(()),
                force=force,
                layout=layout,
                tangent=tangent,
                measure=batch,
                diagnostics=info,
                revision=revision,
            )
