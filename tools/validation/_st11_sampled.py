"""Validation-only A1/A2 objectives for a single process.

SampledTrial(omega, threshold=1e-3, draws=256, analytic=True) keeps the
forward action exact. Set forward_draws=256 for an independent A2 pilot.
Use analytic=True only with _st_direct.family.
Otherwise generic AD supports FP64/complex128. Use an unfolded physical pool
and state.action_method='exact'. All linear solves use one frozen PSD design.

The driver stores and rolls back state.estimator_rng. Manual calls must restore
that generator and state.sampler_rng separately. A2 energies and variances are
pilot diagnostics. Evaluate frozen endpoints with the original exact action.
This reference implementation still enumerates H connections per center.
"""

from __future__ import annotations

import math
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.estimator._shifted import _physical_layout, _validate_batch
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.hamiltonian._local_rows import _row_capacity
from nqs_torch.local_energy._api import _unique_state_rows
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.local_energy._sampling import event_terms, row_events
from nqs_torch.objective._block_shifted import BlockShiftedTarget, _measure, _support_size, _trace
from nqs_torch.objective._protocols import ObjectiveEvaluation


@cache
def _direct_module():
    """Legacy _st_direct imports shifted_full from its script directory."""
    import sys

    path = str(Path(__file__).resolve().parent)
    if path in sys.path:
        return import_module("_st_direct")
    sys.path.insert(0, path)
    try:
        return import_module("_st_direct")
    finally:
        sys.path.remove(path)


def _stencil(rows, x, w, threshold, draws, rng, stage):
    """Coalesce repeated weak draws before sorting by bra for _affine_design."""
    dims = rows.h.space.dims
    centers, order = _unique_state_rows(x, dims, rows.execution)
    if rows.execution == "auto":
        conn = rows.h.connections(centers)
    else:
        conn = rows.h.connections(centers, execution=rows.execution)
    n = len(centers)
    total = len(conn[3])
    # Same coalesced provider contract as OneHop. Bound event expansion too.
    upper = n + total + (n * draws if threshold else 0)
    if rows.workspace is not None and upper * (32 * x.shape[1] + 256) > rows.workspace:
        raise MemoryError("sampled one-hop events exceed the connection workspace")
    diag, strong, weak = row_events(conn, threshold, draws, rng)
    bra, dst, values, logs = event_terms(strong, weak, draws)
    states, index = _unique_state_rows(torch.cat((centers, dst)), dims, rows.execution)
    ket = index[n:]
    if logs is not None:
        # Each repeated hit of this (bra, ket) has the same multiplier.
        # Select its coefficient once and multiply by the count exactly once.
        key = bra * len(states) + ket
        perm = key.argsort(stable=True)
        packed, count = key[perm].unique_consecutive(return_counts=True)
        take = perm[count.cumsum(0) - count]
        values = values[take] * (logs[take] + count.double().log()).exp()
        bra = packed // len(states)
        ket = packed % len(states)
    if not values.isfinite().all():
        raise NumericalValueError("nonfinite sampled coefficients")
    for key, delta in dict(
        full_edges=total,
        strong_edges=len(strong.values),
        weak_draws=0 if weak is None else len(weak.values),
        sampled_edges=len(values),
        tile_kets=len(states),
    ).items():
        name = f"{stage}_{key}"
        rows.stats[name] = rows.stats.get(name, 0) + delta
    return OneHop(index[:n], diag, bra, ket, values, w, order, states)


class _EdgeTable:
    """One coalesced CSR and one integer weak CDF for both independent streams."""

    def __init__(self, rows, x, w):
        from nqs_torch.hamiltonian._proposal import log_magnitude, quantile_levels

        self.rows, self.w = rows, w
        self.centers, self.order = _unique_state_rows(x, rows.h.space.dims, rows.execution)
        options = {} if rows.execution == "auto" else dict(execution=rows.execution)
        self.diag, offsets, self.dst, self.values = rows.h.connections(self.centers, **options)
        n = len(self.centers)
        self.bra = torch.arange(n, device=x.device).repeat_interleave(
            offsets.diff(), output_size=len(self.values)
        )
        fixed = self.values.abs() >= rows.threshold
        self.strong = fixed.nonzero().flatten()
        self.weak = (~fixed & self.values.ne(0)).nonzero().flatten()
        if not len(self.weak):
            return
        active, sizes = self.bra[self.weak].unique_consecutive(return_counts=True)
        width = int(sizes.max())
        starts = sizes.cumsum(0) - sizes
        logp = log_magnitude(self.values[self.weak])
        self.buckets = []
        # Preserve the generic row_events draw order, including RNG counter
        # boundaries between degree buckets. The common one-bucket path avoids
        # transferring per-row metadata back to Python.
        if int(sizes.min()).bit_length() == width.bit_length():
            groups = (slice(None),)
        else:
            bucket = sizes.double().log2().floor().long()
            groups = (bucket == b for b in bucket.unique(sorted=True))
        for mask in groups:
            count = sizes[mask]
            if not len(count):
                continue
            first = starts[mask]
            j = torch.arange(int(count.max()), device=x.device)
            valid = j[None, :] < count[:, None]
            padded = logp[(first[:, None] + j).clamp_max_(len(logp) - 1)].masked_fill_(
                ~valid, -torch.inf
            )
            mass = (padded - padded.amax(1, keepdim=True)).exp()
            self.buckets.append((first, quantile_levels(mass, valid)))

    def draw(self, n_draws, rng, stage):
        from nqs_torch.hamiltonian._proposal import RNG_STEPS, categorical

        hits = 0
        if not n_draws:
            ix = (
                self.bra.new_tensor([])
                if not len(self.values)
                else torch.arange(len(self.values), device=self.bra.device)
            )
            values = self.values
        elif not len(self.weak):
            ix = self.strong
            values = self.values[ix]
        else:
            events, probabilities = [], []
            for starts, cdf in self.buckets:
                u = torch.randint(
                    RNG_STEPS, (len(starts), n_draws), device=self.bra.device, generator=rng
                )
                k, log_probs = categorical(cdf, u)
                hits += k.numel()
                events.append((starts[:, None] + k).flatten())
                probabilities.append(log_probs.flatten())
            sampled = self.weak[torch.cat(events)]
            lp = torch.cat(probabilities)
            # A CSR slot has a single proposal probability, irrespective of multiplicity.
            perm = sampled.argsort(stable=True)
            unique, count = sampled[perm].unique_consecutive(return_counts=True)
            logp = lp.flatten()[perm[count.cumsum(0) - count]]
            factors = (count.double().log() - math.log(n_draws) - logp).exp()
            ix, sort = torch.cat((self.strong, unique)).sort()
            values = torch.cat((self.values[self.strong], self.values[unique] * factors))[sort]
        if not values.isfinite().all():
            raise NumericalValueError("nonfinite sampled coefficients")
        states, index = _unique_state_rows(
            torch.cat((self.centers, self.dst[ix])), self.rows.h.space.dims, self.rows.execution
        )
        for key, delta in dict(
            full_edges=len(self.values),
            strong_edges=len(self.strong),
            weak_draws=hits,
            sampled_edges=len(values),
            tile_kets=len(states),
        ).items():
            name = f"{stage}_{key}"
            self.rows.stats[name] = self.rows.stats.get(name, 0) + delta
        n = len(self.centers)
        return OneHop(
            index[:n], self.diag, self.bra[ix], index[n:], values, self.w, self.order, states
        )


def _join_stencils(blocks, dims, execution):
    """Share ket evaluation across tiles without changing each bra's row measure."""
    if len(blocks) == 1:
        return blocks[0]
    states, index = _unique_state_rows(
        torch.cat([block.states for block in blocks]), dims, execution
    )
    ids = index.split([len(block.states) for block in blocks])
    centers, bra, ket, order = [], [], [], []
    offset = 0
    for block, idx in zip(blocks, ids, strict=True):
        centers.append(idx[block.centers])
        ket.append(idx[block.ket])
        bra.append(block.bra + offset)
        order.append(block.order + offset)
        offset += len(block.centers)
    return OneHop(
        torch.cat(centers),
        torch.cat([b.diag for b in blocks]),
        torch.cat(bra),
        torch.cat(ket),
        torch.cat([b.values for b in blocks]),
        torch.cat([b.scale for b in blocks]),
        torch.cat(order),
        states,
    )


class _SampledRows(BlockRows):
    """Bind the tangent and all its adjoints to the same immutable derivative blocks."""

    def sampled(self, threshold, draws, rng, stage):
        # The ordinary planner covers exact CSR blocks. Split the centers
        # further to leave room for weak events and retained derivative blocks.
        degree = _row_capacity(self.h)
        size = 32 * self.x.shape[1] + 256
        held = start = 0
        while start < len(self.x):
            tile = self.tile
            if self.workspace is not None and degree is not None:
                cost = (1 + degree + (draws if threshold else 0)) * size
                tile = min(tile, (self.workspace - held) // cost)
                if tile < 1:
                    raise MemoryError("sampled one-hop table exceeds the connection workspace")
            sl = slice(start, start + tile)
            block = _stencil(self, self.x[sl], self.weights[sl], threshold, draws, rng, stage)
            if self.workspace is not None:
                storage = {v.untyped_storage() for v in vars(block).values()}
                if stage == "pilot":
                    held = 0
                held += sum(item.nbytes() for item in storage)
                del storage
                if held > self.workspace:
                    raise MemoryError("retained sampled rows exceed the connection workspace")
            yield block
            start += tile

    def blocks(self):
        if self.frozen is not None:
            yield from self.frozen
        elif self.pilot_draws:
            yield from self.sampled(self.threshold, self.pilot_draws, self.pilot_rng, "pilot")
        else:
            yield from super().blocks()

    @torch.no_grad()
    def _shared_forward(self, draws, deriv_rng):
        degree = _row_capacity(self.h)
        n = len(self.x)
        if not n or degree is None:
            return None
        # Include the full rows, two stencils, padded CDF and sort/gather temporaries.
        event_bytes = 64 * self.x.shape[1] + 640
        bound = (degree + draws + self.pilot_draws + 1) * n * event_bytes
        tile = self.tile
        max_kets = n * (degree + 1)
        if self.workspace is not None:
            # Construction scratch is released *before* the Jacobian is built.
            # Only the compact derivative stencil persists into the solve.
            temporary = self.plan["solver_budget_bytes"] if self.plan else 0
            retained = max_kets * (8 * self.x.shape[1] + 128)
            if bound > self.workspace + temporary or retained > self.workspace:
                return None
            event_cost = (degree + max(draws, self.pilot_draws) + 1) * (32 * self.x.shape[1] + 256)
            tile = min(tile, max(1, self.workspace // event_cost))
            if self.plan:
                stage = self.plan["stage_peaks_bytes"]
                stage["edge_table"] = stage["objective"] + max(0, bound - self.workspace)
                self.plan["planned_peak_bytes"] = max(stage.values())
                fixed = 6 * n * self.scale.numel() * self.layout.n_parameters * 8 + (256 << 20)
                max_kets = max(0, (temporary - fixed) // (8 * 4096))
                tile = min(tile, max(1, max_kets // (degree + 1)))
        pilot, derivative = [], []
        for start in range(0, n, tile):
            sl = slice(start, start + tile)
            table = _EdgeTable(self, self.x[sl], self.weights[sl])
            pilot.append(table.draw(self.pilot_draws, self.pilot_rng, "pilot"))
            derivative.append(table.draw(draws, deriv_rng, "derivative"))
            del table
        dims = self.h.space.dims
        fwd = _join_stencils(pilot, dims, self.execution)
        if sum(len(block.states) for block in derivative) <= max_kets:
            self.frozen = (_join_stencils(derivative, dims, self.execution),)
        else:
            self.frozen = tuple(derivative)
        self.stats.update(
            shared_csr_tiles=len(pilot),
            edges=len(fwd.values),
            kets=len(fwd.states),
            forward_rows=len(fwd.states),
        )
        del pilot, derivative
        # Only signed real, analytically calibrated SA-NNBFs use this path. Reconstruct
        # the forward values once from their signed logs. The derivative uses cofactors.
        model = self.layout.model
        logs = torch.cat([model(x) for x in fwd.states.split(self.chunk)])
        self.scale = logs.real.amax(0, keepdim=True)
        if not self.scale.isfinite().all():
            raise NumericalValueError("unresolved affine forward scale")
        amps = (logs.real - self.scale).exp()
        if logs.is_complex():
            amps = amps * logs.imag.cos()
        pair = fwd.apply(amps, self.shift)
        if not pair.isfinite().all():
            raise NumericalValueError("nonfinite shared forward")
        return pair

    @staticmethod
    def _seeds(state):
        # Both streams consume a fixed two-seed parent transaction regardless
        # of the pilot budget. Solver matvecs never touch the generator.
        return torch.randint(
            0,
            1 << 31,
            (2,),
            generator=state.estimator_rng,
            device=state.estimator_rng.device,
        ).tolist()

    def prepare(self, threshold, draws, pilot_draws, state, *, shared=False):
        seeds = self._seeds(state)
        self.threshold = threshold
        self.pilot_draws = pilot_draws
        self.pilot_rng = torch.Generator(device=self.x.device).manual_seed(seeds[0])
        deriv_rng = torch.Generator(device=self.x.device).manual_seed(seeds[1] + (1 << 31))
        self.frozen = None
        pair = self._shared_forward(draws, deriv_rng) if shared else None
        if pair is None:
            x, y = self.forward()
            self.cache = None
            self.frozen = tuple(self.sampled(threshold, draws, deriv_rng, "derivative"))
            self.stats["shared_csr_tiles"] = 0
        else:
            x, y = pair
        assert self.frozen is not None
        self.stats.update(
            tile_rows=self.tile,
            workspace_bytes=self.workspace,
            forward_kets=self.stats["kets"],
            derivative_kets=sum(len(s.states) for s in self.frozen),
            derivative_seed=seeds[1] + (1 << 31),
            pilot_seed=seeds[0],
        )
        return x, y


class SampledTrial(BlockShiftedTarget):
    """Shifted horizontal force with sampled neighbor derivatives, fixed per solve."""

    def __init__(self, omega, *, threshold, draws, forward_draws=0, analytic=False):
        super().__init__(omega, "shifted", force_estimator="horizontal_zv")
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("nonnegative finite threshold required")
        if (
            type(draws) is not int
            or draws <= 0
            or type(forward_draws) is not int
            or forward_draws < 0
        ):
            raise ValueError("use positive derivative draws and nonnegative pilot draws")
        self.threshold = float(threshold)
        self.draws = draws
        self.forward_draws = forward_draws
        self.analytic = analytic

    def checkpoint_metadata(self):
        return dict(
            **super().checkpoint_metadata(),
            sampled_variant="A2" if self.forward_draws else "A1",
            threshold=self.threshold,
            derivative_draws=self.draws,
            pilot_draws=self.forward_draws,
            analytic=self.analytic,
        )

    def _linearize(self, rows, pair, base, need_tangent, metric, target):
        if self.analytic and need_tangent and rows.plan is not None and not base.is_complex():
            # Frozen tables cannot be silently discarded and resampled by
            # DirectTrial's on-demand factor tiling. Fall back to generic
            # pull/push when its fixed design cannot fit the preflight.
            kets = max(len(block.states) for block in rows.frozen)
            peak = 6 * base.numel() * rows.layout.n_parameters * 8 + (256 << 20) + kets * 8 * 4096
            if (
                peak <= rows.plan["solver_budget_bytes"]
                and rows.plan["preconditioner"] != "MatrixFreeSR"
            ):
                fast = _direct_module().DirectTrial(self.omega, force_estimator="horizontal_zv")
                previous = rows.stats["kets"]
                rows.stats["kets"] = kets
                try:
                    return fast._linearize(rows, pair, base, need_tangent, metric, target)
                finally:
                    rows.stats["kets"] = previous
        return super()._linearize(rows, pair, base, need_tangent, metric, target)

    @torch.no_grad()
    def evaluate(self, H, state, *, need_tangent=False, diagnostics=True):
        if state.parallel.size != 1 or state.action_method != "exact":
            raise ValueError("use single-process exact provider with separate edge sampling")
        plan = state._memory_plan
        if state.memory is not None and (
            plan is None
            or plan.get("residual_channels") != state.n_states
            or (need_tangent and not plan["need_tangent"])
        ):
            state.plan_memory(H, objective=self, need_tangent=need_tangent, atomic_step=False)
            plan = state._memory_plan
        layout = _physical_layout(state)
        revision = layout.version_signature()
        components = [state.model.state_view(i) for i in range(state.n_states)]
        batch, exact = state.draw_physical_batch(components)
        _validate_batch(state, batch)
        weights = batch.normalized_weights(state.parallel)
        support = _support_size(batch, weights, state.parallel)
        if support <= state.n_states:
            raise NumericalValueError("support_saturated")
        if self.analytic:
            direct = _direct_module()
            model: Any = layout.model
            heads = (
                model.module.heads
                if isinstance(model, direct.SharedBackboneStates)
                else getattr(model, "states", ())
            )
            if not len(heads) or not all(
                isinstance(head, direct.SpinAdaptedNNBF)
                and isinstance(head.backbone, direct.SpatialOrbitals)
                for head in heads
            ):
                raise ValueError("analytic validation requires the affine SA-NNBF family")
        rows = _SampledRows(H, state, batch, weights, self.omega, layout)
        x, y = rows.prepare(
            self.threshold,
            self.draws,
            self.forward_draws,
            state,
            shared=self.analytic and getattr(layout.model, "real_amplitudes", False),
        )
        loss, pair, zx, shifted, info, residual = _trace(x, y, None, horizontal=True)
        assert residual is not None
        target = realify_residual(2 * residual) if need_tangent else None
        force, tangent = self._linearize(rows, pair, y, need_tangent, shifted, target)
        trace = ((x @ zx).mH @ (y @ zx)).trace()
        if diagnostics:
            info.update(_measure(x, y, zx, shifted.z, self.omega, state.parallel, batch))
        info.update(
            metric=self.metric,
            force_estimator=self.force_estimator,
            positive_support=support,
            exact_sum=exact and self.forward_draws == 0,
            exact_centers=exact,
            forward_exact=self.forward_draws == 0,
            ad_paths=rows.paths,
            work=rows.stats,
            column_log_scales=rows.scale,
            edge_variant="A2" if self.forward_draws else "A1",
        )
        layout.verify()
        if layout.version_signature() != revision:
            raise RuntimeError("model changed during sampled evaluation")
        if plan is not None and tangent is not None:
            if tangent.design_rows_local > plan["design_rows_local"]:
                raise MemoryError("sampled design exceeds planned rows")
            plan["actual_design_rows_local"] = tangent.design_rows_local
            plan["actual_complex_residual"] = tangent.complex_residual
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
