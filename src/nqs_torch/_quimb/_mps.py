"""Exact single-layer contractions in the leg order of an open-boundary quimb MPS."""

import torch

from ._contraction import rescale


def mps_axes(tensors, physical):
    """Find a chain in the declared physical order, including a single physical vector."""
    if len(tensors) != len(physical):
        return None
    owners = {p: j for j, t in enumerate(tensors) for p in t.inds if p in physical}
    order = [owners[p] for p in physical]
    if len(set(order)) != len(order):
        return None
    labels = [tensors[j].inds for j in order]
    bonds = []
    for a, b in zip(labels, labels[1:]):
        common = set(a) & set(b)
        if len(common) != 1:
            return None
        bonds.append(common.pop())
    if len(set(bonds)) != len(bonds):
        return None
    result = []
    for i, (ix, p) in enumerate(zip(labels, physical, strict=True)):
        expected = (p, *bonds[max(0, i - 1) : i + 1])
        if len(expected) != len(ix) or set(expected) != set(ix):
            return None
        result.append((order[i], tuple(ix.index(name) for name in expected)))
    return tuple(result)


def site_matrices(arrays, axes):
    """Expose views in [physical, left, right] order without changing tensor gauges."""
    result = []
    for i, (tid, order) in enumerate(axes):
        a = arrays[tid].permute(order)
        if i == 0:
            a = a.unsqueeze(1)
        if i == len(axes) - 1:
            a = a.unsqueeze(-1)
        result.append(a)
    return result


def matrix_bank(a):
    """Arrange all physical slices as one [left, physical*right] GEMM operand."""
    return a.permute(1, 0, 2).reshape(a.shape[1], -1)


def advance(left, bank, token, rows, dim):
    # All configurations share one bank. Selecting after GEMM avoids B copies of D².
    values = (left @ bank).reshape(len(left), dim, -1)[rows, token]
    return rescale(values)


class MPSContraction:
    def __init__(self, axes, shapes, element_bytes):
        self.axes = axes
        self.row_bytes = 128 * len(shapes) + 8 * element_bytes * sum(
            physical * right + left + right for physical, left, right in shapes
        )
        self.fixed_bytes = (
            6 * element_bytes * sum(physical * left * right for physical, left, right in shapes)
        )

    def __call__(self, arrays, x, exponent):
        left = arrays[0].new_ones((len(x), 1))
        rows = torch.arange(len(x), device=x.device)
        scale = exponent
        for i, a in enumerate(site_matrices(arrays, self.axes)):
            a, normalization = rescale(a)
            token = x[:, i]
            left, incr = advance(left, matrix_bank(a), token, rows, a.shape[0])
            scale = scale + normalization[token] + incr
        return left[:, 0], scale


def canonical_banks(mps, dims, device):
    """Right gauge on a copy, with the physical legs in quimb's chain order."""
    import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]

    if not isinstance(mps, qtn.MatrixProductState) or mps.cyclic or mps.L != len(dims):
        raise ValueError("expected a dense open quimb MPS with one tensor per site")
    if any(hasattr(t.data, "blocks") for t in mps):
        raise TypeError("MPSRNN requires dense site tensors")
    state = mps.right_canonicalize()
    tensors = tuple(state.tensor_map.values())
    axes = mps_axes(tensors, state.site_inds)
    if axes is None:
        raise ValueError("expected an open chain in site order")
    arrays = [torch.as_tensor(t.data, device=device).detach() for t in tensors]
    dtype = torch.complex128 if any(a.is_complex() for a in arrays) else torch.float64
    matrices = site_matrices([a.to(dtype) for a in arrays], axes)
    if tuple(a.shape[0] for a in matrices) != dims:
        raise ValueError("MPS physical dimensions differ from Space")
    # Fix the free scalar gauge so globally rescaled seeds have identical
    # derivative conditioning, even when the norm would overflow in FP64.
    peak = matrices[0].abs().max()
    if not torch.isfinite(peak) or peak == 0:
        raise ValueError("MPS seed must have a finite nonzero norm")
    center = matrices[0] / peak
    matrices[0] = center / center.norm()
    return [matrix_bank(a).contiguous().clone() for a in matrices]
