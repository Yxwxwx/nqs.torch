"""Real product expansion of an ordered one- or two-leaf spin function."""

from math import comb, sqrt

import numpy as np

from ._cg_tree import Couple, Spin, compact, string_coefficient


def real_interpolation(tree, two_sz, max_terms, budget):
    tree = compact(tree)
    n_beta = (tree.slots - two_sz) // 2
    if isinstance(tree, Spin):
        if 32 * tree.slots + 96 > budget:
            raise MemoryError("real interpolation needs one term; increase its spin plan budget")
        _, coefficient = string_coefficient(tree, iter((n_beta,)))
        return np.ones((1, tree.slots, 2)), np.asarray([coefficient]), 0.0
    if not isinstance(tree.left, Spin) or not isinstance(tree.right, Spin):
        raise ValueError("real_interpolation requires at most two symmetric spin leaves")

    sizes = (tree.left.slots, tree.right.slots)
    axis = 0 if sizes[0] < sizes[1] else 1
    count = sizes[axis] + 1
    if count > max_terms or count * (32 * tree.slots + 64 + 32 * count) > budget:
        raise MemoryError(f"real interpolation needs {count} terms; increase its spin plan budget")
    nodes = np.cos(np.pi * (np.arange(count) + 0.5) / count)
    vander = nodes[None, :] ** np.arange(count)[:, None]
    target = np.zeros(count)
    multiplicity = np.zeros(count)
    for k in range(count):
        counts = [n_beta - k, n_beta - k]
        counts[axis] = k
        if 0 <= counts[1 - axis] <= sizes[1 - axis]:
            _, target[k] = string_coefficient(tree, iter(counts))
            multiplicity[k] = sqrt(comb(sizes[0], counts[0]) * comb(sizes[1], counts[1]))

    weights = np.linalg.solve(vander, target)
    residual = np.linalg.norm(multiplicity * (vander @ weights - target))
    error_bound = (
        count
        * np.finfo(np.float64).eps
        * np.linalg.norm(multiplicity * (np.abs(vander) @ np.abs(weights)))
    )
    if not np.isfinite(weights).all() or max(residual, error_bound) > 1e-11:
        cond = np.linalg.cond(vander)
        raise ValueError(
            f"real interpolation is too ill-conditioned (cond={cond:.3g}, residual={residual:.3g}); "
            "use decomposition='fourier'"
        )

    start = 0 if axis == 0 else sizes[0]
    factors = np.ones((count, tree.slots, 2))
    factors[:, start : start + sizes[axis], 1] = nodes[:, None]
    return factors, weights, float(residual**2)


def singlet_quadrature(tree, two_sz, max_terms, budget):
    """Integrate the rotated product of two opposite symmetric spin blocks."""
    tree = compact(tree)
    if (
        tree.two_s
        or two_sz
        or (
            tree.slots
            and not (
                isinstance(tree, Couple)
                and isinstance(tree.left, Spin)
                and isinstance(tree.right, Spin)
            )
        )
    ):
        raise ValueError("singlet_quadrature requires two symmetric blocks coupled to a singlet")
    n = tree.slots // 2
    count = n // 2 + 1
    if count > max_terms or count * (32 * tree.slots + 128 + 64 * count) > budget:
        raise MemoryError(f"singlet quadrature needs {count} terms; increase its spin plan budget")
    # At fixed M=0 a string with k beta spins on the left contributes
    # (-t)^k (1-t)^(n-k). Gauss-Legendre integrates all n+1 strings exactly.
    z, w = np.polynomial.legendre.leggauss(count)
    c, s = np.sqrt((1 - z) / 2), np.sqrt((1 + z) / 2)
    factors = np.empty((count, tree.slots, 2))
    factors[:, :n] = np.stack((c, -s), axis=-1)[:, None, :]
    factors[:, n:] = np.stack((s, c), axis=-1)[:, None, :]
    weights = w * (sqrt(n + 1) / 2)
    # Certify the normalized coefficients, including the string multiplicity.
    masses = np.zeros(n + 1)
    # Evaluate each Bernstein polynomial from its nearer endpoint.
    t = np.minimum(c, s) ** 2
    u = np.maximum(c, s) ** 2
    probs = u**n
    for k in range(n + 1):
        masses[k] += weights @ np.where(s <= c, probs, 0.0)
        masses[n - k] += weights @ np.where(s > c, probs, 0.0)
        if k < n:
            probs *= (t / u) * ((n - k) / (k + 1))
    error = np.linalg.norm(masses - 1 / sqrt(n + 1))
    if not np.isfinite(error) or error > 1e-11:
        raise ValueError("unstable singlet quadrature; use decomposition='fourier'")
    return factors, weights, float(error**2)
