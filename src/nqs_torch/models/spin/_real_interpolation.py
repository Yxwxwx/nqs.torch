"""Real product expansion of an ordered one- or two-leaf spin function."""

from math import comb, sqrt

import numpy as np

from ._cg_tree import Couple, Spin, clebsch, compact, string_coefficient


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


def _opposite_spinors(a, b, c, s):
    factors = np.empty((len(c), a + b, 2))
    factors[:, :a] = np.stack((c, -s), axis=-1)[:, None, :]
    factors[:, a:] = np.stack((s, c), axis=-1)[:, None, :]
    return factors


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
    return _opposite_spinors(n, n, c, s), weights, float(error**2)


def spin_quadrature(tree, two_sz, max_terms, budget):
    """Exact real Gauss-Jacobi products in a fixed spin-projection sector."""
    tree = compact(tree)
    if not tree.two_s:
        return singlet_quadrature(tree, two_sz, max_terms, budget)
    if isinstance(tree, Spin):
        return real_interpolation(tree, two_sz, max_terms, budget)
    if not isinstance(tree.left, Spin) or not isinstance(tree.right, Spin):
        raise ValueError("spin_quadrature requires at most two symmetric spin blocks")
    a, b = tree.left.slots, tree.right.slots
    if abs(two_sz) != tree.two_s and tree.two_s != abs(a - b):
        raise ValueError(
            "spin_quadrature requires |M| = S or minimum total spin for the two blocks; "
            "use decomposition='fourier' for other projections"
        )
    k = (a + b - tree.two_s) // 2
    count = k // 2 + 1
    if count > max_terms or count * (32 * tree.slots + 128 + 64 * count) > budget:
        raise MemoryError(f"spin quadrature needs {count} terms; increase its spin plan budget")

    from scipy.special import eval_jacobi, roots_jacobi

    # The left beta count ranges from lo to lo+k. A string at lo+j contributes
    # (-1)^(lo+j) s^p c^q t^j (1-t)^(k-j), with t=s². Jacobi uses (1-z)^q (1+z)^p.
    beta = (a + b - two_sz) // 2
    lo = max(0, beta - b)
    p, q = abs(b - beta), abs(a - beta)
    message = "unstable spin quadrature; use decomposition='fourier'"
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z, _ = roots_jacobi(count, q, p)
            c, s = np.sqrt((1 - z) / 2), np.sqrt((1 + z) / 2)
            # Relative Jacobi weights are 1 / ((1-z²) P'(z)²). Normalize in the
            # spin basis to avoid large beta functions and preserve tiny endpoint weights.
            derivative = eval_jacobi(count - 1, q + 1, p + 1, z)
            weights = (-1) ** lo / ((1 - z**2) * derivative**2 * s**p * c**q)
            actual, target = np.empty(k + 1), np.empty(k + 1)
            for j in range(k + 1):
                left, right = lo + j, beta - lo - j
                term = (-1) ** left * s ** (left + b - right) * c ** (a - left + right)
                actual[j] = (weights @ term) * sqrt(comb(a, left) * comb(b, right))
                target[j] = clebsch(a, a - 2 * left, b, b - 2 * right, tree.two_s)
            norm = np.linalg.norm(actual)
            weights /= norm
            error = np.linalg.norm(actual / norm - target)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(error) or error > 1e-11 or not np.isfinite(weights).all():
        raise ValueError(message)
    return _opposite_spinors(a, b, c, s), weights, float(error**2)
