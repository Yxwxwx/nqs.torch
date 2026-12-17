"""Opt-in direct block trace on a frozen physical quadrature."""

from dataclasses import dataclass, field
from typing import Literal

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch.estimator._shifted import _physical_layout, _validate_batch, validate_shift
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.gradient._grassmann import Metric, cross, herm, thin_factor, whiten

from ._protocols import ObjectiveEvaluation


def _support_size(batch, weights, parallel):
    # Count configurations, not draws or rank-local uniques.
    local = before_collective(lambda: batch.configurations[weights > 0].unique(dim=0))
    if parallel.size == 1:
        return len(local)
    counts = parallel.row_counts(local.numel(), local.device)
    rows = parallel.gather_vector(local.flatten(), counts)
    return len(rows.reshape(-1, local.shape[1]).unique(dim=0))


def _trace(x, y, group, *, horizontal=False):
    # Compute the cotangents in a whitened frame. No inverse of H or differentiation of the SVD.
    zx, sx = whiten(x, group=group)
    poles = torch.linalg.svdvals(thin_factor(y @ zx, group))
    if poles[-1] <= 1e-12 * poles[0].clamp_min(1):
        raise NumericalValueError("unresolved transformed rank or pole")
    zy, sy = whiten(y, group=group)
    shifted = Metric(y, group=group, whitening=zy)
    u, q = x @ zy, shifted.q
    assert q is not None
    c = cross(q, u, group)
    residual = None
    if horizontal:
        # A sampled invariant block has U = Q C even when C is not Hermitian.
        residual = shifted.remove_vertical(u - q @ c)
        pair = torch.stack((torch.zeros_like(x), 2 * residual @ zy.mH))
    else:
        pair = torch.stack((q @ zy.mH, (u - 2 * q @ herm(c)) @ zy.mH))
    return (
        c.trace().real,
        pair,
        zx,
        shifted,
        dict(physical_singular=sx, shifted_singular=sy, poles=poles),
        residual,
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
    mass = torch.stack([u.abs().square() for u in (q, y @ zy)])
    leverage = mass.mean(2)
    counts = 1 if batch.counts is None else batch.counts.clamp_min(1)
    masses = torch.cat((leverage[..., None], mass), dim=2)
    per_draw = masses if batch.counts is None else masses / batch.counts.clamp_min(1)[None, :, None]
    ess = parallel.sum_((masses * per_draw).sum(1)).reciprocal()
    maximum = parallel.max_((leverage / counts).amax(1) if len(x) else leverage.new_zeros(2))
    return dict(
        ritz=omega + delta,
        variance=gram.diagonal().real,
        residual_norm=torch.linalg.eigvalsh(gram)[-1].clamp_min(0).sqrt(),
        skew=(a - a.mH).norm() / 2,
        rho=rho,
        moment_defect=(cross(aq @ rot, aq @ rot, group) - torch.diag(delta.square()) - gram).norm(),
        raw_singular=torch.stack([torch.linalg.svdvals(thin_factor(u, group)) for u in (x, y)]),
        leverage_ess=ess[:, 0],
        column_ess=ess[:, 1:],
        max_leverage=maximum,
    )


@dataclass(frozen=True)
class BlockShiftedTarget:
    """Minimize the projected inverse trace on the transformed block.

    For weighted physical and shifted columns X and Y the trace is
    Re Tr[(Y†Y)⁻¹ X†Y]. The physical summary is the sum of physical Ritz energies.
    The default differentiates the frozen batch. The horizontal estimator uses
    full-space self-adjointness before sampling and vanishes on invariant blocks.
    Its finite-sample force need not be the derivative of the reported scalar.
    All heads need differentiable amplitudes at nodes and real trainable parameters.
    """

    omega: float
    metric: Literal["physical", "shifted"] = "shifted"
    force_estimator: Literal["frozen_two_channel", "horizontal_zv"] = field(
        default="frozen_two_channel", kw_only=True
    )
    channels_per_state = 1

    def __post_init__(self):
        validate_shift(self.omega, 0)
        if self.force_estimator not in ("frozen_two_channel", "horizontal_zv"):
            raise ValueError("unknown Block ST force_estimator")
        object.__setattr__(self, "omega", float(self.omega))
        if self.metric not in ("physical", "shifted"):
            raise ValueError("metric must be physical or shifted")

    def checkpoint_metadata(self):
        return dict(
            omega=self.omega,
            metric=self.metric,
            loss="block_trace_sum_v1",
            force_estimator=self.force_estimator,
            action_method="exact",
        )

    def _linearize(self, rows, pair, base, need_tangent, metric, target):
        physical = self.metric == "physical"
        force = rows.parallel.sum_(before_collective(rows.pull, pair, False))
        tangent = (
            rows.tangent(base, physical, metric, general_rhs=target is None)
            if need_tangent
            else None
        )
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
            horizontal = self.force_estimator == "horizontal_zv"
            support = None
            if horizontal and not exact:
                support = _support_size(batch, weights, parallel)
                if support <= state.n_states:
                    raise NumericalValueError(
                        f"support_saturated: {support} distinct positive rows for {state.n_states} heads"
                    )
            rows = BlockRows(H, state, batch, weights, self.omega, layout)
            x, y = rows.forward()
            try:
                loss, pair, zx, shifted, info, residual = _trace(
                    x, y, parallel.group, horizontal=horizontal
                )
            except ArithmeticError as err:
                raise NumericalValueError(str(err)) from err
            physical = self.metric == "physical"
            base = x if physical else y
            metric = Metric(x, group=parallel.group, whitening=zx) if physical else shifted
            target = None
            if residual is not None and not physical and need_tangent:
                target = realify_residual(2 * residual)
            force, tangent = self._linearize(rows, pair, base, need_tangent, metric, target)
            trace = cross(x @ zx, y @ zx, parallel.group).trace()
            if diagnostics:
                info.update(_measure(x, y, zx, shifted.z, self.omega, parallel, batch))
            info.update(
                metric=self.metric,
                force_estimator=self.force_estimator,
                positive_support=support,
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
                target=target,
                measure=batch,
                diagnostics=info,
                revision=revision,
            )
