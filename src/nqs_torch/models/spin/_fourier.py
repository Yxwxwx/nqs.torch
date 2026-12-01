"""Exact fixed-M expansion by a root-of-unity transform on compact CG blocks."""

from math import comb, prod

import numpy as np

from ._cg_tree import blocks, compact, string_coefficient


def fourier(tree, two_sz, max_terms, budget):
    tree = compact(tree)
    sizes = blocks(tree)
    omitted = sizes.index(max(sizes))
    axes = [j for j in range(len(sizes)) if j != omitted]
    shape = tuple(sizes[j] + 1 for j in axes)
    terms = prod(shape)
    if terms > max_terms or terms * (32 * tree.slots + 64) > budget:
        raise MemoryError(
            f"exact Fourier spin plan needs {terms} terms; increase its budget or explicitly use CP"
        )
    n_beta = (tree.slots - two_sz) // 2
    target = np.zeros(shape)
    multiplicity = np.zeros(shape)
    for entry in np.ndindex(shape):
        last = n_beta - sum(entry)
        if 0 <= last <= sizes[omitted]:
            counts = list(entry)
            counts.insert(omitted, last)
            _, target[entry] = string_coefficient(tree, iter(counts))
            multiplicity[entry] = prod(comb(m, k) for m, k in zip(sizes, counts, strict=True))
    coefficients = np.fft.fftn(target).reshape(-1) / terms if axes else target.reshape(-1)
    partners = np.arange(terms).reshape(shape)
    for axis, width in enumerate(shape):
        partners = np.take(partners, -np.arange(width) % width, axis=axis)
    partners = partners.reshape(-1)
    # Enforce exact conjugate pairing in the computed representation.
    coefficients = (coefficients + coefficients[partners].conj()) / 2
    recovered = (np.fft.ifftn(coefficients.reshape(shape)) * terms).real if axes else target
    loss = float(np.sum(multiplicity * (recovered - target) ** 2))
    factors = np.ones((terms, tree.slots, 2), dtype=coefficients.dtype)
    start = 0
    grid = np.indices(shape).reshape(len(axes), terms) if axes else ()
    axis = 0
    for group, size in enumerate(sizes):
        if group != omitted:
            width = size + 1
            frequency = np.arange(width)
            positive = np.minimum(frequency, width - frequency)
            roots = np.exp(2j * np.pi * positive / width)
            roots[0] = 1
            if width % 2 == 0:
                roots[width // 2] = -1
            roots = np.where(frequency == positive, roots, roots.conj())
            factors[:, start : start + size, 1] = roots[grid[axis], None]
            axis += 1
        start += size
    if not np.any(factors.imag) and not np.any(coefficients.imag):
        factors, coefficients = factors.real.copy(), coefficients.real.copy()
    return factors, coefficients, loss, partners
