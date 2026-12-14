"""Geometry helpers independent of local degrees of freedom and Hamiltonian terms."""

from collections.abc import Iterable
from math import prod
from numbers import Integral

import numpy as np

__all__ = ["grid_bonds"]


def grid_bonds(shape: Iterable[int], *, periodic: bool | Iterable[bool] = False) -> np.ndarray:
    """Return unique undirected nearest-neighbor pairs in a row-major rectangular grid.

    Use one boundary flag for all axes or one per axis. Axes of length one
    add no loops, and a periodic axis of length two adds each bond once.
    """
    shape = tuple(shape)
    if not shape or any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in shape):
        raise ValueError("shape must contain positive integer lengths")
    shape = tuple(map(int, shape))
    if isinstance(periodic, (bool, np.bool_)):
        periodic = (periodic,) * len(shape)
    else:
        periodic = tuple(periodic)
    if len(periodic) != len(shape) or not all(
        isinstance(flag, (bool, np.bool_)) for flag in periodic
    ):
        raise ValueError("periodic must be a boolean or one boolean per axis")
    sites = np.arange(prod(shape), dtype=np.int64).reshape(shape)
    bonds = []
    for axis, (length, wrap) in enumerate(zip(shape, periodic, strict=True)):
        if length < 2:
            continue
        lines = np.moveaxis(sites, axis, -1)
        bonds.append(np.column_stack((lines[..., :-1].ravel(), lines[..., 1:].ravel())))
        if wrap and length > 2:
            bonds.append(np.column_stack((lines[..., 0].ravel(), lines[..., -1].ravel())))
    if not bonds:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate(bonds)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
