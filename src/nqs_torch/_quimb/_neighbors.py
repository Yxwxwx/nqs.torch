"""Single-layer center environments for absolute amplitudes of compact MPS neighbors."""

import torch
from torch.nn.functional import pad

from nqs_torch._wavefunction import _require
from nqs_torch.wavefunction import PreparedNeighbors

from ._contraction import polar, rescale
from ._mps import advance, matrix_bank, site_matrices


def _device_intervals(model, matrices, left, right, center):
    """Gather at most two adjacent selected slices per row in one device batch."""
    width = max(max(a.shape[1:]) for a, _ in matrices)
    dim = max(a.shape[0] for a, _ in matrices)

    def fill(t, padding):
        return pad(t, padding) if any(padding) else t

    bank = torch.stack(
        [
            fill(a, (0, width - a.shape[2], 0, width - a.shape[1], 0, dim - a.shape[0]))
            for a, _ in matrices
        ]
    )
    lognorm = torch.stack([fill(s, (0, dim - len(s))) for _, s in matrices])

    def pack(layers):
        return (
            torch.stack([fill(v, (0, width - v.shape[1])) for v, _ in layers]),
            torch.stack([scale for _, scale in layers]),
        )

    before, ls = pack(left[:-1])
    after, rs = pack(right[1:])

    def evaluate(parent, states, different, first, last):
        row = torch.arange(len(states), device=states.device)
        changed = different.any(1)
        last = torch.where(changed, last, first)
        second = last != first

        def step(v, site):
            symbol = states[row, site]
            v, scale = rescale((v[:, None] @ bank[site, symbol]).squeeze(1))
            return v, scale + lognorm[site, symbol]

        v, scale = step(before[first, parent], first)
        v2, increment = step(v, last)
        v = torch.where(second[:, None], v2, v)
        scale = (
            scale
            + ls[first, parent]
            + rs[last, parent]
            + torch.where(second, increment, 0.0)
            + model._exponent
        )
        result = polar((v * after[last, parent]).sum(1), scale)
        result = torch.where(changed, result, center[parent])
        # Long intervals share the ordinary batched evaluator, including their phase.
        long = (last - first > 1).nonzero().flatten()
        if len(long):
            result[long] = model(states[long])
        return result

    return evaluate


def prepare(model, x, *, n_neighbors):
    length = len(model._mps_axes)
    if torch.is_grad_enabled() or not len(x) or n_neighbors < 4 * len(x) or length < 4:
        return None
    size = 16 if model._complex else 8
    shared = model._fixed_bytes + 2 * len(x) * sum(
        8 + size * max(left, right) for _, left, right in model._mps_shapes
    )
    # Reserve the selected rows, output order, center environments and a complete
    # fallback contraction. Upstream allocation caches are outside this cap.
    per_row = model._plan.row_bytes + 48 * length + 128
    device_schedule = x.device.type == "cuda"
    if device_schedule:
        width = max(max(shape[1:]) for shape in model._mps_shapes)
        dim = max(model.space.dims)
        shared += (
            2 * length * (size * (dim * width**2 + 2 * len(x) * width) + 8 * (dim + 2 * len(x)))
        )
        per_row += 4 * size * width**2
    capacity = (model.memory_budget_bytes - shared - 32 * n_neighbors) // per_row
    if capacity < max(1, len(x)):
        return None
    _require(model.space.contains(x, execution="torch").all(), "illegal MPS centers")
    matrices = [rescale(a) for a in site_matrices(model._arrays(), model._mps_axes)]
    forward = [matrix_bank(a) for a, _ in matrices]
    rows = torch.arange(len(x), device=x.device)
    one = matrices[0][0].new_ones((len(x), 1))
    zero = one.real[:, 0] * 0.0

    def sweep(order, reverse):
        layers = [(one, zero)]
        for i in order:
            a, s = matrices[i]
            bank = matrix_bank(a.transpose(1, 2)) if reverse else forward[i]
            vec, total = layers[-1]
            token = x[:, i]
            vec, shift = advance(vec, bank, token, rows, a.shape[0])
            layers.append((vec, total + shift + s[token]))
        return layers[::-1] if reverse else layers

    left = sweep(range(length), False)
    right = sweep(reversed(range(length)), True)
    center = polar(left[-1][0][:, 0], left[-1][1] + model._exponent)

    device_evaluate = (
        _device_intervals(model, matrices, left, right, center) if device_schedule else None
    )

    def evaluate(parent, states):
        if not len(states):
            return center[:0]
        if len(states) > capacity:
            return torch.cat(
                [
                    evaluate(p, y)
                    for p, y in zip(parent.split(capacity), states.split(capacity), strict=True)
                ]
            )
        _require(model.space.contains(states, execution="torch").all(), "illegal MPS neighbors")
        different = (x[parent] != states).long()
        lo = different.argmax(1)
        hi = length - 1 - different.flip((1,)).argmax(1)
        if device_evaluate is not None:
            return device_evaluate(parent, states, different, lo, hi)
        key = torch.where(different.any(1), lo * length + hi, length * length)
        keys, perm = key.sort()
        keys, counts = torch.unique_consecutive(keys, return_counts=True)
        # Transfer the short interval schedule together. Each group then uses dense
        # shared GEMMs on its actual bond dimensions, including distant excitations.
        schedule = torch.stack((keys, counts)).mT.tolist()
        if len(schedule) > 2 * length:
            return model(states)
        result = center.new_empty(len(states))
        start = 0
        for code, count in schedule:
            ids = perm[start : start + count]
            start += count
            origins = parent[ids]
            if code == length * length:
                result[ids] = center[origins]
                continue
            first, last = divmod(code, length)
            vec = left[first][0][origins]
            scale = left[first][1][origins] + right[last + 1][1][origins] + model._exponent
            row = torch.arange(count, device=states.device)
            for i in range(first, last + 1):
                token = states[ids, i]
                a, s = matrices[i]
                vec, shift = advance(vec, forward[i], token, row, a.shape[0])
                scale = scale + shift + s[token]
            value = (vec * right[last + 1][0][origins]).sum(1)
            result[ids] = polar(value, scale)
        return result

    return PreparedNeighbors(center, evaluate)
