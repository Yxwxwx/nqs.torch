"""Sparse occupation changes and capability checks for CPU neighbor evaluation."""

import torch
from torch.nn.modules import module as nn_module

from ._occupation import occupation_bits


def has_plain_forward(model):
    """Prepared amplitudes are valid only for the original unhooked forward."""
    return (
        not nn_module._global_forward_hooks
        and not nn_module._global_forward_pre_hooks
        and not model._forward_hooks
        and not model._forward_pre_hooks
        and model._compiled_call_impl is None
        and "forward" not in vars(model)
    )


def supports_cpu_neighbors(model, x, parameter, *, minimum_neighbors, n_neighbors):
    """Keep modified forward methods and their hooks on the ordinary path."""
    return (
        x.device.type == "cpu"
        and parameter.dtype == torch.float64
        and n_neighbors >= minimum_neighbors
        and has_plain_forward(model)
    )


def sparse_changes(x, y, bits):
    """Return up to four changed visible indices and ±2 encoded deltas per row."""
    before, after = occupation_bits(x, bits), occupation_bits(y, bits)
    rows, modes = (after != before).nonzero(as_tuple=True)
    counts = torch.bincount(rows, minlength=len(y))
    starts = counts.cumsum(0) - counts
    within = torch.arange(len(rows), device=y.device) - starts[rows]
    keep = within < 4
    rows, modes, within = rows[keep], modes[keep], within[keep]
    indices = y.new_zeros((len(y), 4))
    changes = y.new_zeros(indices.shape)
    indices[rows, within] = modes
    changes[rows, within] = 2 * (after[rows, modes] - before[rows, modes])
    return indices, changes, counts
