"""Physical block inverse iteration, independent of the optimizer and model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.estimator._shifted import _physical_layout, _validate_batch, validate_shift
from nqs_torch.gradient._amplitude import parameter_jacobian_rows
from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.gradient._grassmann import cross, herm, total, whiten
from nqs_torch.gradient._ipi import horizontal_system, partition_mask
from nqs_torch.gradient._ipi_affine import contract_affine
from nqs_torch.gradient._ipi_guard import KetSource
from nqs_torch.hamiltonian._local_rows import split_constant

from ._protocols import ObjectiveEvaluation


def _collect(tensor, counts, parallel):
    if parallel.size == 1:
        return tensor
    width = tensor.shape[1:].numel()
    sizes = tuple(n * width for n in counts)
    return parallel.gather_vector(tensor.flatten(), sizes).reshape(sum(counts), *tensor.shape[1:])


@torch.no_grad()
def _design(rows, x, jacobian, source, retain_kets, guard_rows=None):
    """Use the same unique kets for both channels. Bound the edge gather."""
    p = rows.layout.n_parameters
    width = x.shape[1] * p
    pair = x.new_empty((2, len(x), width))
    module = getattr(rows.layout.model, "module", rows.layout.model)
    stream = getattr(module, "amplitude_jacobian_blocks", None)
    if stream is not None:
        pair.zero_()
    start = 0
    for block in rows.blocks():
        source.states.append(block.states)
        stop = start + len(block.order)
        if stream is not None:
            # Each yielded block spans one state and a slice of the real parameter axis.
            # Apply H before whitening. No edge-by-parameter or full ket-by-m-by-p array.
            view = pair[:, start:stop].view(2, stop - start, x.shape[1], p)
            factors = getattr(module, "amplitude_jacobian_factors", None)
            if factors is not None and len(block.states) * p * x.element_size() > 128 << 20:
                contract_affine(
                    rows, block, view, factors, source, guard_rows if retain_kets else None
                )
                rows.stats["jvp_rows"] += len(block.states)
                start = stop
                continue
            op = x.new_zeros((len(block.centers), len(block.states)))
            op[torch.arange(len(op), device=x.device), block.centers] = (
                rows.shift - block.diag
            ).to(x.dtype)
            op.index_put_((block.bra, block.ket), -block.values.to(x.dtype), accumulate=True)
            for j, cols, d in stream(block.states, rows.scale, rows.layout, rows.chunk):
                d = d.to(x.dtype)
                view[0, :, j, cols] = d[block.centers[block.order]] * block.scale[:, None]
                view[1, :, j, cols] = (op @ d)[block.order] * block.scale[:, None]
                if retain_kets:
                    source.capture(block, j, cols, d)
                del d
            rows.stats["jvp_rows"] += len(block.states)
            start = stop
            continue
        if rows.plan is not None:
            requested = 4 * x.element_size() * len(block.states) * width
            if requested > rows.plan["solver_budget_bytes"]:
                raise MemoryError("unique-ket IPI derivative exceeds the memory plan")
        derivatives = jacobian(rows, block).to(x.dtype)
        rows.stats["jvp_rows"] += len(block.states)
        # Small stencils have many shared kets. Contract columns by GEMM
        # without materializing an edge-by-parameter tensor.
        size = len(block.centers) * len(block.states) * x.element_size()
        if size <= 8 << 20:
            op = x.new_zeros((len(block.centers), len(block.states)))
            op[torch.arange(len(op), device=x.device), block.centers] = (
                rows.shift - block.diag
            ).to(x.dtype)
            op.index_put_((block.bra, block.ket), -block.values.to(x.dtype), accumulate=True)
            pair[0, start:stop] = derivatives[block.centers[block.order]] * block.scale[:, None]
            pair[1, start:stop] = (op @ derivatives)[block.order] * block.scale[:, None]
        else:
            tile = max(1, (8 << 20) // (x.element_size() * max(1, len(block.bra))))
            for j in range(0, width, tile):
                pair[:, start:stop, j : j + tile] = block.apply(
                    derivatives[:, j : j + tile], rows.shift
                )
        start = stop
    return pair.view(2, *x.shape, p)


@dataclass(frozen=True)
class BlockIPI:
    """Track a known branch or cluster using an explicit signed tangent solve.

    The Ritz shift uses the Hermitian physical Ritz matrix on the right.
    Loss monitors mean squared block residual. Force is the physical
    half-gradient of the energy trace. Neither quantity establishes identity.
    """

    shift: float | Literal["ritz"] = "ritz"
    channels_per_state = 1
    ipi_method = "projected"

    def __post_init__(self):
        if self.shift != "ritz":
            validate_shift(self.shift, 0)
            object.__setattr__(self, "shift", float(self.shift))

    def checkpoint_metadata(self):
        return dict(shift=self.shift, equation="physical_horizontal_v1", action_method="exact")

    @property
    def _groups(self) -> tuple[int, ...]:
        return ()

    def _jacobian(self, rows, block):
        """Differentiate raw amplitudes even at nodes."""
        return parameter_jacobian_rows(
            lambda x: rows._values(rows.layout.model, x),
            block.states,
            rows.layout,
            chunk_size=rows.chunk,
            functional_eval=rows._values,
        ).reshape(len(block.states), -1)

    @torch.no_grad()
    def evaluate(self, H, state, *, need_tangent=True, diagnostics=True, retain_kets=False):
        """Freeze one quadrature, including repeated rows and their full neighborhoods."""
        parallel = state.parallel
        with coordination_scope(parallel, state.device):
            if state.action_method != "exact":
                raise ValueError("BlockIPI requires exact one-hop action")
            if state.memory is not None and not (state._memory_plan or {}).get(
                "ipi_workspace_bytes"
            ):
                state.plan_memory(H, objective=self, need_tangent=need_tangent, atomic_step=False)
            layout = before_collective(_physical_layout, state)
            if not layout.n_parameters:
                raise ValueError("IPI needs trainable real parameters")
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
            _, sigma = split_constant(H)
            rows = BlockRows(H, state, batch, weights, sigma, layout)
            x, y = rows.forward()
            mask = partition_mask(x, self._groups)
            if mask is None:
                z, s = whiten(x, rtol=1e-8, group=parallel.group)
            else:
                frames, spectra = zip(
                    *(
                        whiten(part, rtol=1e-8, group=parallel.group)
                        for part in x.split(self._groups, dim=1)
                    ),
                    strict=True,
                )
                z, s = torch.block_diag(*frames), torch.cat(spectra).sort(descending=True).values
            q = x @ z
            small = cross(q, y @ z, parallel.group)
            if mask is not None:
                small = small * mask
            energies = sigma - torch.linalg.eigvalsh(herm(small)).flip(0)
            trace = small.trace()
            counts = parallel.row_counts(len(x), state.device)
            system = None
            if need_tangent:
                source = KetSource(rows, state.space.dims, getattr(self, "guard_seed", 0))
                dx, dy = before_collective(
                    _design,
                    rows,
                    x,
                    self._jacobian,
                    source,
                    retain_kets,
                    getattr(self, "guard_rows", None),
                )
                a, b, da, db = (_collect(v, counts, parallel) for v in (x, y, dx, dy))
                system = before_collective(
                    horizontal_system,
                    a,
                    b,
                    da,
                    db,
                    z,
                    sigma,
                    self.shift,
                    exact=exact,
                    layout=layout,
                    groups=self._groups,
                )
                system = replace(system, guard=partial(source.build, z, system.vertical))
                loss = system.r.square().sum()
                force = system.force
            else:
                residual = q @ small - y @ z
                loss = total(residual.abs().square().sum(), parallel.group)
                force = x.real.new_empty(0)
                rows.stats["node_residual_sq"] = total(
                    (residual.abs().square().sum(1) * (q.abs().sum(1) == 0)).sum(), parallel.group
                )

            def check_revision():
                if revision != layout.version_signature():
                    raise RuntimeError("model changed while constructing IPI system")

            before_collective(check_revision)
            info = dict(
                ritz_energies=energies,
                physical_singular=s,
                log_scale=rows.scale,
                row_scales=rows.weights,
                shift=self.shift,
                exact_sum=exact,
                observations=sum(counts),
                hj_columns=layout.n_parameters if need_tangent else 0,
                **rows.stats,
            )
            return ObjectiveEvaluation(
                loss=loss / state.n_states,
                physical_energy=energies.sum(),
                energy_imag=-trace.imag if trace.is_complex() else trace.new_zeros(()),
                force=force,
                layout=layout,
                diagnostics=info,
                measure=batch,
                revision=revision,
                ipi=system,
            )
