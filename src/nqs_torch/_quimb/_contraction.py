"""Batch physical selections using the exact binary contractions planned by cotengra."""

from math import prod
from typing import cast

import torch


def rescale(value):
    """Keep an independent natural-log scale for each configuration, including zero rows."""
    with torch.no_grad():
        magnitude = value.abs().reshape(len(value), -1).amax(1)
        scale = torch.where(magnitude == 0, 1.0, magnitude)
    divisor = scale.reshape((-1,) + (1,) * (value.ndim - 1))
    return value / divisor, scale.log()


def polar(value, scale):
    value = value.to(torch.complex128)
    return torch.complex(value.abs().log() + scale, torch.where(value == 0, 0.0, value.angle()))


class DenseContraction:
    def __init__(self, tensors, site_inds, optimize, element_bytes):
        import cotengra as ctg  # pyright: ignore[reportMissingImports]
        from cotengra.contract import extract_contractions  # pyright: ignore[reportMissingImports]

        sites = {ind: i for i, ind in enumerate(site_inds)}
        inputs, shapes, selections = [], [], []
        for tensor in tensors:
            physical = tuple(i for i, name in enumerate(tensor.inds) if name in sites)
            bonds = tuple(i for i in range(tensor.ndim) if i not in physical)
            inputs.append(tuple(tensor.inds[i] for i in bonds))
            shapes.append(tuple(tensor.shape[i] for i in bonds))
            selections.append((physical + bonds, tuple(sites[tensor.inds[i]] for i in physical)))
        self.selections = tuple(selections)
        tree = cast(
            ctg.ContractionTree,
            ctg.array_contract_tree(inputs, (), shapes=shapes, optimize=optimize),
        )
        if tree.sliced_inds:
            raise ValueError("sliced contraction plans need a separate workspace policy")
        self.steps = []
        for parent, left, right, _, eq, _ in extract_contractions(tree, prefer_einsum=True):
            # Ellipses carry the occurrence axis, including tensors with several physical legs.
            lhs, rhs = eq.split("->")
            expr = ",".join("..." + term for term in lhs.split(",")) + "->..." + rhs
            self.steps.append((parent, left, right, expr))
        elements = sum(prod(shape) for shape in shapes) + int(tree.total_write()) + 1
        self.row_bytes = 8 * (2 * len(site_inds) + 8 * len(inputs)) + 4 * element_bytes * elements

    def __call__(self, arrays, x, exponent, corrections=None):
        terms = {}
        for i, (a, (perm, sites)) in enumerate(zip(arrays, self.selections, strict=True)):
            t = a.permute(perm)
            selected = (
                t[tuple(x[:, site] for site in sites)] if sites else t.expand(len(x), *t.shape)
            )
            if corrections is not None:
                delta = corrections[i].reshape(len(x), *a.shape).permute(0, *(j + 1 for j in perm))
                if sites:
                    delta = delta[
                        (torch.arange(len(x), device=x.device), *(x[:, j] for j in sites))
                    ]
                selected = selected + delta
            terms[i] = rescale(selected)
        for parent, left, right, equation in self.steps:
            a, scale = terms.pop(parent if left is None else left)
            if right is None:
                value = torch.einsum(equation, a)
            else:
                b, other_scale = terms.pop(right)
                value = torch.einsum(equation, a, b)
                scale = scale + other_scale
            value, increment = rescale(value)
            terms[parent] = value, scale + increment
        ((value, scale),) = terms.values()
        return value, scale + exponent
