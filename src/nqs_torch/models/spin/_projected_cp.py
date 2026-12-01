"""Fixed-M CP fitting with beta-count Gram contractions and a CG tensor tree."""

from math import comb, sqrt

import numpy as np

from ._cg_tree import Spin, blocks, clebsch, compact, string_coefficient


def _prepare_tree(tree, start=0):
    if isinstance(tree, Spin):
        return slice(start, start + tree.slots), np.array(
            [1 / sqrt(comb(tree.slots, count)) for count in range(tree.slots + 1)]
        )
    left, right = tree.left.two_s, tree.right.two_s
    couplings = []
    for total in range(tree.two_s, -tree.two_s - 1, -2):
        i = np.arange(
            max(0, (left - right - total) // 2), min(left, (left + right - total) // 2) + 1
        )
        j = (left + right - total) // 2 - i
        c = np.array(
            [
                clebsch(left, left - 2 * int(a), right, right - 2 * int(b), tree.two_s)
                for a, b in zip(i, j, strict=True)
            ]
        )
        couplings.append((i, j, c))
    return (
        _prepare_tree(tree.left, start),
        _prepare_tree(tree.right, start + tree.left.slots),
        couplings,
    )


def _overlaps(plan, factors):
    """Contract <Theta_m|product spinor> for every component at a tree node."""
    if len(plan) == 2:
        slots, normalization = plan
        counts = np.ones((len(factors), 1), dtype=factors.dtype)
        for alpha, beta in factors[:, slots].transpose(1, 2, 0):
            updated = np.zeros((len(factors), counts.shape[-1] + 1), dtype=counts.dtype)
            updated[:, :-1] = counts * alpha[:, None]
            updated[:, 1:] += counts * beta[:, None]
            counts = updated
        return counts * normalization
    left_plan, right_plan, couplings = plan
    left, right = _overlaps(left_plan, factors), _overlaps(right_plan, factors)
    return np.stack([(left[:, i] * right[:, j] * c).sum(axis=1) for i, j, c in couplings], axis=1)


def _start(rank, n_beta, dtype):
    result = np.zeros((n_beta + 1, rank, rank), dtype=dtype)
    result[0] = 1
    return result


def _gram_update(counts, slot):
    # Coefficient of z^k in Π_j (a*_rj a_tj + z b*_rj b_tj).
    outer = slot.conj()[:, None, :] * slot[None, :, :]
    result = counts * outer[..., 0]
    result[1:] += counts[:-1] * outer[..., 1]
    return result


def _loss(plan, projection, n_beta, factors, weights):
    # Use extended precision for the final subtraction near zero fitting loss.
    dtype = (
        np.clongdouble if np.iscomplexobj(factors) or np.iscomplexobj(weights) else np.longdouble
    )
    factors, weights = factors.astype(dtype), weights.astype(dtype)
    counts = _start(len(weights), n_beta, dtype)
    for slot in factors.transpose(1, 0, 2):
        counts = _gram_update(counts, slot)
    gram = counts[n_beta]
    overlap = _overlaps(plan, factors)[:, projection]
    norm = np.vdot(weights, gram @ weights).real
    result = 1 + norm - 2 * np.dot(weights, overlap).real
    return float(max(result, 0)) if np.isfinite(result) else float("inf")


def projected_loss(tree, two_sz, factors, weights):
    """Evaluate the projected squared L2 error without enumerating spin strings."""
    return _loss(
        _prepare_tree(compact(tree)),
        (tree.two_s - two_sz) // 2,
        (tree.slots - two_sz) // 2,
        factors,
        weights,
    )


def _least_squares(gram, target):
    norm = np.sqrt(np.maximum(gram.diagonal(), 0))
    norm = np.where(norm > 0, norm, 1.0)
    scaled = gram / norm[:, None] / norm[None, :]
    return (
        np.linalg.lstsq(scaled, target / norm, rcond=8 * len(norm) * np.finfo(float).eps)[0] / norm
    )


def _sweep(plan, projection, n_beta, factors):
    rank, slots, _ = factors.shape
    initial = _start(rank, n_beta, factors.dtype)
    suffix = [None] * slots + [initial]
    for j in range(slots - 1, -1, -1):
        suffix[j] = _gram_update(suffix[j + 1], factors[:, j])
    prefix = initial
    both = np.tile(factors, (2, 1, 1))
    weights = np.ones(rank)
    for j in range(slots):
        both[:rank, j], both[rank:, j] = (1, 0), (0, 1)
        target = _overlaps(plan, both)[:, projection].reshape(2, rank)
        updated = np.zeros((rank, 2))
        for spin in range(min(1, n_beta) + 1):
            count = n_beta - spin
            gram = (prefix[: count + 1] * suffix[j + 1][count::-1]).sum(axis=0)
            updated[:, spin] = _least_squares(gram, target[spin])
        weights = np.linalg.norm(updated, axis=1)
        factors[:, j] = np.divide(
            updated,
            weights[:, None],
            out=np.full_like(updated, 2**-0.5),
            where=weights[:, None] != 0,
        )
        prefix = _gram_update(prefix, factors[:, j])
        both[:rank, j] = both[rank:, j] = factors[:, j]
    return weights


def _two_block_seed(tree, n_beta, rank):
    """Initialize minimal-spin two-block targets by beta-moment quadrature."""
    if not isinstance(tree.left, Spin) or not isinstance(tree.right, Spin):
        return None
    sizes = blocks(tree)
    large, small = max(sizes), min(sizes)
    if tree.two_s != large - small:
        return None
    large_index = sizes.index(large)
    # At minimal total spin the string coefficient for k beta spins in
    # the larger block is proportional to (-1)^k / binom(large, k).
    # The reciprocal binomial is (large+1) times a beta integral, whose
    # quadrature nodes give normalized real product spinors.
    k = n_beta - small
    counts = [small, small]
    counts[large_index] = k
    _, amplitude = string_coefficient(tree, iter(counts))
    normalization = amplitude * (-1) ** k * comb(large, k) * (large + 1)
    grid, weights = np.polynomial.legendre.leggauss(rank)
    t = (1 + grid) / 2
    spinors = np.stack((1 - t, -t), axis=1)
    lengths = np.linalg.norm(spinors, axis=1)
    factors = np.full((rank, tree.slots, 2), 2**-0.5)
    active = slice(0, large) if large_index == 0 else slice(small, tree.slots)
    factors[:, active] = (spinors / lengths[:, None])[:, None, :]
    weights = 0.5 * weights * normalization * lengths**large * 2 ** (small / 2)
    return factors, weights


def _fit_rank(tree, projection, n_beta, rank, rng, spin_tol):
    plan = _prepare_tree(tree)
    best = float("inf"), None, None
    seed = _two_block_seed(tree, n_beta, rank)
    for restart in range(2):
        if restart == 0 and seed is not None:
            factors, weights = seed
            loss = _loss(plan, projection, n_beta, factors, weights)
            best = loss, factors.copy(), weights.copy()
            if loss <= spin_tol:
                return best
        elif restart == 0:
            # Initialize terms symmetrically on each compact block; ALS still
            # allows every slot to vary independently, including custom trees.
            sizes = blocks(tree)
            factors = np.repeat(rng.normal(size=(rank, len(sizes), 2)), sizes, axis=1)
            factors /= np.linalg.norm(factors, axis=-1, keepdims=True)
        else:
            factors = rng.normal(size=(rank, tree.slots, 2))
            factors /= np.linalg.norm(factors, axis=-1, keepdims=True)
        previous = float("inf")
        for _ in range(48):
            weights = _sweep(plan, projection, n_beta, factors)
            loss = _loss(plan, projection, n_beta, factors, weights)
            if loss < best[0]:
                best = loss, factors.copy(), weights.copy()
            if loss <= spin_tol:
                return best
            if abs(loss - previous) <= 1e-13 * max(loss, spin_tol):
                break
            previous = loss
    return best


def projected_cp(tree, two_sz, ranks, seed, spin_tol, budget):
    tree = compact(tree)
    slots, projection = tree.slots, (tree.two_s - two_sz) // 2
    n_beta = (slots - two_sz) // 2
    rng = np.random.default_rng(seed)
    best = float("inf")
    last_rank = 0
    for rank in ranks:
        check_cp_budget(slots, n_beta, rank, budget)
        last_rank = rank
        if isinstance(tree, Spin):
            # Within a fixed count a symmetric spin function is constant.
            factors = np.full((rank, slots, 2), 2**-0.5)
            weights = np.zeros(rank)
            weights[0] = 2 ** (slots / 2) / sqrt(comb(slots, n_beta))
            loss = projected_loss(tree, two_sz, factors, weights)
        else:
            loss, factors, weights = _fit_rank(tree, projection, n_beta, rank, rng, spin_tol)
        if loss <= spin_tol:
            return factors, weights, loss
        best = min(best, loss)
    raise ValueError(
        f"projected CP did not reach spin_tol={spin_tol:g}: best loss {best:.6g} through rank {last_rank}; increase spin_rank/max_spin_rank or import a verified plan"
    )


def check_cp_budget(slots, n_beta, rank, budget):
    # Rank-squared count tables are retained along the backward ALS sweep.
    if 8 * (slots + 8) * (n_beta + 1) * rank**2 + 64 * rank * slots > budget:
        raise MemoryError(f"projected CP rank {rank} exceeds the spin setup workspace budget")
