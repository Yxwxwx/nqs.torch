"""Apply a workspace-bounded determinant sum to independent orbital tables."""

import torch

from ._determinant import (
    _cofactors,
    accumulate_terms,
    determinant_sum,
    finish_sum,
    signed_log,
    term_polar,
    tile_capacity,
    weight_derivative,
)


def _gather(orbitals, rows):
    return orbitals[:, rows, :].transpose(0, 1)


# PyTorch supplies one tangent or gradient per actual forward argument at runtime.
class _TiledSum(torch.autograd.Function):
    """Save the orbital tables and row indices; reconstruct tiles for first derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def forward(orbitals, weights, rows, log_scale, chunk, execution):
        total = weights.new_zeros(len(rows))
        peak = weights.real.new_full((len(rows), 1), -torch.inf)
        for group, coeff in zip(orbitals.split(chunk), weights.split(chunk), strict=True):
            total, peak = accumulate_terms(total, peak, _gather(group, rows), coeff, execution)
        return finish_sum(total, peak, log_scale)

    @staticmethod
    def setup_context(ctx, inputs, output):
        orbitals, weights, rows, log_scale, chunk, _ = inputs
        _, peak = output
        ctx.mark_non_differentiable(peak)
        scale = peak if log_scale is None else log_scale.reshape(-1, 1)
        ctx.save_for_backward(orbitals, weights, rows, scale)
        ctx.save_for_forward(orbitals, weights, rows, scale)
        ctx.chunk = chunk

    @staticmethod
    def backward(ctx, grad, _grad_peak):  # pyright: ignore[reportIncompatibleMethodOverride]
        orbitals, weights, rows, scale = ctx.saved_tensors
        d_orbitals, d_weights = [], []
        for group, coeff in zip(orbitals.split(ctx.chunk), weights.split(ctx.chunk), strict=True):
            matrix = _gather(group, rows)
            if ctx.needs_input_grad[0]:
                cofactor = _cofactors(matrix, coeff.expand(matrix.shape[:2]), scale)
                step = cofactor.conj() * grad[:, None, None, None]
                # An orbital can appear in many samples. Sum its contributions
                # in [terms, spin orbitals, columns], with no dense one-hot rows.
                d_orbitals.append(
                    torch.zeros_like(group).index_add(
                        1, rows.flatten(), step.transpose(0, 1).flatten(1, 2)
                    )
                )
            if ctx.needs_input_grad[1]:
                signs, logs, _ = term_polar(matrix, coeff, "torch")
                d_weights.append(weight_derivative(signs.conj(), logs, scale, grad[:, None]).sum(0))
        return (
            torch.cat(d_orbitals) if d_orbitals else None,
            torch.cat(d_weights) if d_weights else None,
            None,
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, d_orbitals, d_weights, *_):  # pyright: ignore[reportIncompatibleMethodOverride]
        orbitals, weights, rows, scale = ctx.saved_tensors
        total = weights.new_zeros(len(rows))
        for group, coeff, d_group, d_coeff in zip(
            orbitals.split(ctx.chunk),
            weights.split(ctx.chunk),
            d_orbitals.split(ctx.chunk),
            d_weights.split(ctx.chunk),
            strict=True,
        ):
            matrix = _gather(group, rows)
            cofactor = _cofactors(matrix, coeff.expand(matrix.shape[:2]), scale)
            signs, logs, _ = term_polar(matrix, coeff, "torch")
            d_matrix = (cofactor * _gather(d_group, rows)).sum(dim=(-1, -2))
            total = total + (d_matrix + weight_derivative(signs, logs, scale, d_coeff)).sum(1)
        return total, None


def multislater(orbitals, weights, rows, log_scale, chunk, memory_budget_bytes, execution):
    """Gather ascending Fock rows and retain at most one tile of matrices for AD."""
    capacity = tile_capacity(orbitals.shape[-1], memory_budget_bytes)
    terms = len(weights)
    if terms <= chunk and len(rows) * terms <= capacity:
        return determinant_sum(
            _gather(orbitals, rows), weights, log_scale=log_scale, execution=execution
        )
    chunk = min(terms, chunk, capacity)
    dtype = torch.promote_types(orbitals.dtype, weights.dtype)
    orbitals, weights = orbitals.to(dtype), weights.to(dtype)
    scale = (
        None
        if log_scale is None
        else torch.as_tensor(log_scale, dtype=orbitals.real.dtype, device=orbitals.device).detach()
    )
    result = []
    batch_size = capacity // chunk
    for start, batch in enumerate(rows.split(batch_size)):
        shift = scale
        if scale is not None and scale.ndim:
            shift = scale[start * batch_size : (start + 1) * batch_size]
        total, peak = _TiledSum.apply(orbitals, weights, batch, shift, chunk, execution)
        result.append(signed_log(total, peak[:, 0]) if scale is None else total)
    return result[0] if len(result) == 1 else torch.cat(result)
