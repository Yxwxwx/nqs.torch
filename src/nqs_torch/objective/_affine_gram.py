"""Replicated dual Grams from independent real amplitude factors."""

from functools import partial

import torch

from nqs_torch._dispatch import (
    use_column_gram,
    use_gram_products,
    use_nvidia_triton,
    use_triton_gram_mix,
)
from nqs_torch._precision.failure import before_collective, optional_collective
from nqs_torch._wavefunction_factors import (
    _factor_gram_kernel,
    _parameter_layout,
    _write_factor_adjoint,
)
from nqs_torch.gradient._amplitude import ColumnGram, ReplicatedGram
from nqs_torch.memory import _inference_workspace
from nqs_torch.wavefunction import amplitude_derivative_factors, state_columns


def _mix_gram(grams, whitening, reduction, fused):
    # Whitening mixes head derivatives even for independent heads.
    k, n, _ = grams.shape
    outer = whitening[:, :, None] * whitening[:, None, :]
    if fused:
        from nqs_torch._kernels.triton.linalg.gram import mix_gram

        return mix_gram(grams, outer, reduction)
    mixed = grams.flatten(1).T @ outer.flatten(1)
    return mixed.view(n, n, k, k).transpose(1, 2).contiguous().view(n * k, n * k).mul_(reduction)


def _project(gram, q):
    # Project on both sides with I - QQ^T, including cross-rank rows.
    gram.addmm_(q, q.T @ gram, alpha=-1)
    gram.addmm_(gram @ q, q.T, alpha=-1)


def _tuple_gram(grams, inverse, weights, reduction):
    """Contract each head's physical rows into tuple scores, then center globally."""
    b, k = len(weights), len(grams)
    root = weights.sqrt()
    # Scale before squaring large inverse entries on low-probability tuples.
    scores = inverse.view(b, k, k) * root[:, None, None]
    matrix = grams.new_zeros(b, b)
    for h, gram in enumerate(grams):
        # d log det(Phi_b) = sum_ih inverse[b,i,h] d Phi[b,i,h].
        col = scores[:, :, h]
        left = torch.bmm(col[:, None, :], gram.view(b, k, b * k)).view(b, b, k)
        matrix.add_((left * col[None]).sum(2))
    _project(matrix, root[:, None])
    matrix.mul_(reduction)

    def pullback(v):
        adj = (v - root * (root @ v)) * reduction**0.5
        return (scores * adj[:, None, None]).flatten(0, 1)

    return matrix, pullback


def _subspace_gram(grams, psi, whitening, reduction, fused, structured):
    q = psi @ whitening
    if structured and grams.is_cuda and len(q) % 512 == 0:
        from nqs_torch._kernels.triton.linalg.gram import project_blocks_

        project_blocks_(grams, q)
    else:
        for gram in grams:
            _project(gram, q)
    if structured:
        dense = partial(_mix_gram, grams, whitening, reduction, fused)
        matrix = ColumnGram(grams, whitening, reduction, dense)
    else:
        matrix = _mix_gram(grams, whitening, reduction, fused)

    def pullback(v):
        c = v.view_as(q)
        return ((c - q @ (q.T @ c)) @ whitening.T) * reduction**0.5

    return matrix, pullback


def affine_gram(
    family,
    layout,
    x,
    scales,
    coefficients,
    reduction,
    parallel,
    chunk,
    *,
    whitening: torch.Tensor | None = None,
    tuple_weights: torch.Tensor | None = None,
):
    """Exact XX^T from independent affine layers, or decline for general models.

    Tuple coefficients are inverse transposes at the frozen amplitude scales.
    Subspace coefficients are the scaled physical columns before whitening.
    """
    if (whitening is None) == (tuple_weights is None):
        raise ValueError("expected either a whitening matrix or tuple weights")
    k = coefficients.shape[1]
    tuples = tuple_weights is not None
    cached = None

    def panel_bytes(available):
        if available > 0 and use_gram_products(x.device) and use_nvidia_triton(x.device):
            return available
        return 0

    def plan():
        states = state_columns(family)
        if states is None or len(states) != k:
            return None
        heads = []
        for state in states:
            head = amplitude_derivative_factors(state)
            if head is None or head.components != 1:
                return None
            heads.append(head)
        blocks = [pair for h in heads for pair in h.parameters]
        widths = [width for h in heads for width in h.widths]
        slices = _parameter_layout(layout.parameters, blocks, widths)
        if slices is None:
            return None  # shared parameters have cross-column terms
        width = k + int(tuples) + sum(a + b for head in heads for a, b, _ in head.widths)
        return heads, slices, width

    def pack(heads, width, workspace):
        rows = coefficients.new_empty((len(x), width))
        for lo in range(0, len(x), chunk):
            sl = slice(lo, lo + chunk)
            start = 0
            for i, head in enumerate(heads):
                with _inference_workspace(workspace):
                    result = head.evaluate(x[sl], log_scale=scales[sl, i])
                if result is None:
                    return None
                factors, _ = result
                for (a, delta), (left, right, _) in zip(factors, head.widths, strict=True):
                    count = len(x[sl])
                    if a.shape != (count, left) or delta.shape != (count, 1, right):
                        raise ValueError("amplitude derivative factors disagree with their layout")
                    if a.is_complex() or delta.is_complex():
                        return None
                    for part in (a, delta[:, 0]):
                        stop = start + part.shape[1]
                        rows[sl, start:stop].copy_(part)
                        start = stop
            rows[sl, start : start + k].copy_(coefficients[sl])
        if tuple_weights is not None:
            rows[:, -1].view(-1, k).copy_(tuple_weights[:, None])
        return rows

    def blocks(data, heads, slices):
        params = iter(slices)
        start = 0
        for head in heads:
            column = []
            for left, right, _ in head.widths:
                end = start + left + right
                column.append(
                    (
                        data[:, start : start + left],
                        data[:, None, start + left : end],
                        *next(params),
                    )
                )
                start = end
            yield column

    @torch.no_grad()
    def local_force(cotangent, budget):
        # Only retain the compact, private row buffer for the next Gram query.
        nonlocal cached
        if not 0 < len(x) <= chunk or torch.are_deterministic_algorithms_enabled():
            return None
        planned = plan()
        if planned is None:
            return None
        heads, slices, width = planned
        peak = 8 * (3 * len(x) * width + 4 * layout.n_parameters)
        if peak > budget:
            return None
        rows = pack(heads, width, budget - peak)
        if rows is None:
            return None
        result = coefficients.new_empty(layout.n_parameters)
        panel = panel_bytes(budget - peak)
        for i, column in enumerate(blocks(rows, heads, slices)):
            _write_factor_adjoint(result, column, cotangent[:, i : i + 1], panel_bytes=panel)
        cached = rows
        return result

    @torch.no_grad()
    def compute(counts, budget):
        nonlocal cached
        saved, cached = cached, None
        physical = [c * k if tuples else c // k for c in counts]
        n = sum(physical)
        # Include padded exchange buffers, per-head Grams, mixing and layout
        # conversion. Cholesky reuses the allocation after these buffers die.
        solve_bytes = 24 * sum(counts) ** 2
        if budget < solve_bytes:
            return None
        # A declined structured solve retains its blocks during the dense retry.
        blocks_bytes = 8 * k * n * n
        planned, flags = optional_collective(
            plan,
            parallel,
            x.device,
            metadata=(
                int(torch.are_deterministic_algorithms_enabled()),
                int(use_triton_gram_mix(coefficients, n, k)),
                int(
                    not tuples
                    and solve_bytes + blocks_bytes <= budget
                    and use_column_gram(coefficients, n, k)
                ),
            ),
        )
        if planned is None:
            return None
        heads, slices, width = planned
        fused = all(eligible for _, eligible, _ in flags)
        structured = all(eligible for _, _, eligible in flags)
        if structured:
            solve_bytes += blocks_bytes
        padded = max(physical) * parallel.size
        copies = 1 if tuples else (1 if fused else 2) * k * k
        peak = 8 * (6 * padded * width + n * n * (copies + k + 3) + 2 * k**3)
        retained = solve_bytes + 8 * n * (width + 4 * k)

        def local_rows():
            if budget < peak:
                return None
            if saved is not None and saved.shape[1] == width:
                return saved
            return pack(heads, width, budget - peak)

        rows, sizes = optional_collective(
            local_rows,
            parallel,
            x.device,
            metadata=(width, panel_bytes(budget - max(peak, retained))),
        )
        saved = None
        if rows is None or any(size != width for size, _ in sizes):
            return None
        # Replicas lift the coefficients independently and must choose the same arithmetic.
        panel = min(available for _, available in sizes)
        data = parallel.gather_vector(
            rows.flatten(), [c * width for c in physical], prepare=before_collective
        ).view(n, width)
        del rows
        # Two feature products coexist. The third matrix allowance can hold a panel.
        add_factor = (
            _factor_gram_kernel(n, x.device, parallel, panel_bytes=8 * n * n + budget - peak)
            if fused
            else None
        )

        def assemble():
            grams = data.new_zeros((k, n, n))
            # The same factors implement the transpose after the dual solve.
            # Only keep their backing storage if it fits alongside Cholesky.
            keep = retained <= budget and not any(flag for flag, _, _ in flags)
            columns = list(blocks(data, heads, slices))
            for column, head, gram in zip(columns, heads, grams, strict=True):
                for (a, delta, _, _), (_, _, bias) in zip(column, head.widths, strict=True):
                    d = delta[:, 0]
                    if add_factor is not None and add_factor(gram, a, d, bias):
                        continue
                    if a.shape[1]:
                        gram.addcmul_((a @ a.T).add_(bias), d @ d.T)
                    else:
                        gram.addmm_(d, d.T, alpha=bias)
            if whitening is None:
                matrix, pullback = _tuple_gram(
                    grams, data[:, -k - 1 : -1], data[::k, -1], reduction
                )
            else:
                matrix, pullback = _subspace_gram(
                    grams, data[:, -k:], whitening, reduction, fused, structured
                )

            @torch.no_grad()
            def lift(coefficients):
                # Every worker owns all rows in rank order. Apply X^T once
                # without a second determinant backward or parameter reduction.
                cot = pullback(coefficients)
                result = cot.new_empty(layout.n_parameters)
                for i, column in enumerate(columns):
                    _write_factor_adjoint(result, column, cot[:, i : i + 1], panel_bytes=panel)
                return result

            return matrix, lift if keep else None

        return before_collective(assemble)

    return ReplicatedGram(compute), local_force
