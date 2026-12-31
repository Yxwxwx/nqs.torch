"""Independent-column Jacobian tiles for real parameters and complex residuals."""

from collections.abc import Callable, Iterator
from functools import partial
from itertools import accumulate
from typing import TypedDict

import torch

from nqs_torch._backend import is_volta
from nqs_torch._dispatch import use_wide_gram
from nqs_torch._precision.failure import before_collective, optional_collective
from nqs_torch._wavefunction import scaled_wavefunction
from nqs_torch.gradient._amplitude import (
    RealParameterLayout,
    ReplicatedGram,
    parameter_jacobian_rows,
)
from nqs_torch.linalg import _symmetric_gram
from nqs_torch.memory import _forward_row_bytes
from nqs_torch.wavefunction import scaled_amplitude_basis, state_columns


def independent_columns(family, layout, k):
    heads = state_columns(family)
    if heads is None or len(heads) != k:
        return None
    parts = [RealParameterLayout(head) for head in heads]
    # Tied parameters need cross-column terms in the sample-space Gram.
    if tuple(id(p) for part in parts for p in part.parameters) != tuple(map(id, layout.parameters)):
        return None
    return tuple(
        (i, head, part)
        for i, (head, part) in enumerate(zip(heads, parts, strict=True))
        if part.n_parameters
    )


def parameter_panels(parameters, width):
    if width is None or parameters.n_parameters <= width:
        yield parameters
        return
    start = total = 0
    for end, size in enumerate(parameters.sizes):
        if total and total + size > width:
            yield RealParameterLayout(parameters.model, parameter_names=parameters.names[start:end])
            start, total = end, 0
        total += size
    yield RealParameterLayout(parameters.model, parameter_names=parameters.names[start:])


class _DesignPanels(TypedDict, total=False):
    design_blocks_fn: Callable[[int | None], Iterator[torch.Tensor]]
    design_block_peak_bytes: int
    design_block_columns: int
    design_block_min_columns: int


def design_panels(layout, build, scale, bytes_per_column, heads=()) -> _DesignPanels:
    """Accumulate the same realified design by parameter, optionally isolating heads."""
    if not layout.n_parameters:
        return {}
    groups = heads or ((None, layout.model, layout),)
    width = max(part.n_parameters for _, _, part in groups)

    def panels(max_columns=None):
        for i, _, parameters in groups:
            for part in parameter_panels(parameters, max_columns):
                block = build(part) if i is None else build(part, i)
                if scale != 1.0:
                    block.mul_(scale)
                yield block
                del block

    return _DesignPanels(
        design_blocks_fn=panels,
        design_block_peak_bytes=bytes_per_column * width,
        design_block_columns=width,
        design_block_min_columns=max(layout.sizes),
    )


def _balanced_columns(columns, workers):
    # A single leftover equal-sized head would serialize a full extra backward pass.
    if len(columns) % workers != 1 or len({p.n_parameters for _, _, p in columns}) != 1:
        yield from columns
        return
    yield from columns[:-1]
    c, head, part = columns[-1]
    offsets = list(accumulate(part.sizes, initial=0))
    start = 0
    for rank in range(1, workers + 1):
        target = part.n_parameters * rank
        end = min(range(start, len(offsets)), key=lambda i: abs(offsets[i] * workers - target))
        if offsets[end] > offsets[start]:
            yield c, head, RealParameterLayout(head, parameter_names=part.names[start:end])
        start = end


def _mix(grams, whitening, counts, reduction, panel):
    """Realify right multiplication by W in rank, real/imag, row, column order."""
    k, twice, _ = grams.shape
    n = twice // 2
    r, i = whitening.real, whitening.imag
    mult = torch.stack((torch.stack((r, i), 1), torch.stack((-i, r), 1)), 1)
    outer = torch.einsum("cpia,cqjb->cpqiajb", mult, mult).reshape(4 * k, 4 * k * k)
    outer.mul_(reduction)
    result = grams.new_empty((twice * k, twice * k))
    grams = grams.view(k, 2, n, 2, n)
    start = 0
    for count in counts:
        for lo in range(start, start + count, panel):
            rows = min(panel, start + count - lo)
            part = grams[:, :, lo : lo + rows].permute(2, 4, 0, 1, 3).reshape(-1, 4 * k)
            mixed = (part @ outer).view(rows, n, 2, k, 2, k)
            dst = result[2 * k * start : 2 * k * (start + count)].view(2, count, k, -1)
            dst = dst[:, lo - start : lo - start + rows]
            off = 0
            for width in counts:
                if width:
                    tile = dst[..., 2 * k * off : 2 * k * (off + width)].unflatten(
                        -1, (2, width, k)
                    )
                    tile.copy_(mixed[:, off : off + width].permute(2, 0, 3, 4, 1, 5))
                off += width
            del mixed, part
        start += count
    return result


def _one_panel(gram, head, params, rows, scales, basis, chunk, *, compress=False):
    def full_values(module, ids):
        return scaled_wavefunction(module, rows.index_select(0, ids), scales.index_select(0, ids))

    factors = scaled_amplitude_basis(head, rows, log_scale=scales) if compress else None
    n = len(rows)
    if factors is not None:
        matrix, values = factors
        n = matrix.shape[1]
    else:
        values = full_values
    capacity = n
    if gram.is_cuda and 256 <= n < len(rows):
        # Reuse large allocations as the basis rank fluctuates. The plan covers len(rows).
        capacity = min(len(rows), (n + 63) // 64 * 64)
    jac = gram.new_empty((2 * capacity, params.n_parameters))[: 2 * n]
    ids = torch.arange(n, device=rows.device)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        block = parameter_jacobian_rows(
            partial(values, head), ids[lo:hi], params, chunk_size=chunk, functional_eval=values
        ).detach()
        jac[lo:hi].copy_(block.real)
        if block.is_complex():
            jac[n + lo : n + hi].copy_(block.imag)
        else:
            jac[n + lo : n + hi].zero_()
        del block
    if factors is not None:
        # Project the reconstruction map, keeping both components and all row cross terms.
        # The panel plan budgets 24 bytes per complex entry. Its realified Jacobian uses 16.
        small = _symmetric_gram(jac, workspace=4 * jac.numel())
        del jac
        lift = torch.block_diag(factors[0], factors[0])
        lift.addmm_(basis, basis.T @ lift, alpha=-1)
        gram.addmm_(lift @ small, lift.T)
        return
    jac.addmm_(basis, basis.T @ jac, alpha=-1)
    if jac.is_cuda and (is_volta(jac.device) or use_wide_gram(jac)):
        _symmetric_gram(jac, out=gram, accumulate=True)
    else:
        gram.addmm_(jac, jac.T)


def complex_column_gram(family, layout, x, scales, psi, whitening, reduction, parallel, chunk):
    """Compute XXᵀ by projecting one head at a time, mixing only small Gram matrices.

    All ranks see the same physical rows. Each parameter participates on exactly
    one rank. The only large collective is a sum of per-head 2N by 2N matrices.
    """
    k = psi.shape[1]

    def prepare(counts, budget):
        sizes = [count // (2 * k) for count in counts]
        n = sum(sizes)
        m = 2 * n * k
        # The dense dual, its factor and preservation space must fit at solve time.
        if not n or 24 * m * m > budget:
            return None
        columns, _ = optional_collective(
            partial(independent_columns, family, layout, k), parallel, x.device
        )
        if not columns:
            return None
        # Gather padding, basis, the three small row fields and per-head Gram storage.
        row_memory = 8 * max(sizes) * parallel.size * (3 * x.shape[1] + 28 * k)
        free = budget - row_memory - 32 * k * n * n
        panel = min(n, (free - 8 * m * m - 128 * k**3) // (32 * n * k * (k + 1)))
        # Bound the optional basis, grouping indices, realified lift and Gram products.
        extra = 160 * n * n + 256 * n * (x.shape[1] + 1)
        compress = (
            n >= 256
            and extra < free // 4
            and all(scaled_amplitude_basis.resolve(head) is not None for _, head, _ in columns)
        )
        # Reserve the panel itself, a Jacobian tile with AD intermediates, and projections.
        workspace = max(_forward_row_bytes(head, x.shape[1]) for _, head, _ in columns)
        for use_basis in (True, False) if compress else (False,):
            available = free - (extra if use_basis else 0)
            width = available // (24 * n + 64 * k)
            largest = min(width, max(part.n_parameters for _, _, part in columns))
            if width < max(max(part.sizes) for _, _, part in columns):
                continue
            tile = min(
                chunk, (available - 16 * (n + k) * largest) // (96 * largest + 12 * workspace)
            )
            if tile >= 1 and panel >= 1:
                break
        else:
            return None

        rows, gauges, amplitudes = (
            parallel.gather_rows(a, sizes, prepare=before_collective) for a in (x, scales, psi)
        )

        def build():
            q = amplitudes @ whitening
            basis = torch.cat((torch.cat((q.real, -q.imag), 1), torch.cat((q.imag, q.real), 1)))
            grams = q.real.new_zeros((k, 2 * n, 2 * n))
            tasks = [
                (c, head, part)
                for c, head, params in _balanced_columns(columns, parallel.size)
                for part in parameter_panels(params, width)
            ]
            load = [0] * parallel.size
            for c, head, params in sorted(tasks, key=lambda task: -task[2].n_parameters):
                owner = load.index(min(load))
                load[owner] += params.n_parameters
                if owner == parallel.rank:
                    _one_panel(
                        grams[c], head, params, rows, gauges[:, c], basis, tile, compress=use_basis
                    )
            return grams

        grams = parallel.sum_(before_collective(build))
        return before_collective(_mix, grams, whitening, sizes, reduction, panel), None

    return ReplicatedGram(prepare)
