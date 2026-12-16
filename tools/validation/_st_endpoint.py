"""Independent, common-row diagnostics of a sealed set of physical wavefunctions."""

from __future__ import annotations

import numpy as np
from scipy.stats import t


def guard_defect(candidate, target, lower, upper, *, rtol=1e-10):
    """Partition cluster mismatch on common sqrt-weighted rows after sealing.

    A finite quadrature need not make distinct reference states orthogonal.
    Condition on the target first. Attribute the squared Frobenius loss to
    the two guard blocks by averaging both orders of orthogonalization.
    Report their order dependence. The part outside all three reference
    blocks is unique. None of these traces is a probability per state.
    """
    blocks = (candidate, target, lower, upper)
    if (
        not 0 < rtol < 1
        or any(
            a.ndim != 2
            or not a.shape[1]
            or len(a) != len(candidate)
            or a.dtype not in (np.float64, np.complex128)
            or not np.isfinite(a).all()
            for a in blocks
        )
        or candidate.shape != target.shape
    ):
        raise ValueError("expected matching clusters and guard blocks on common FP64 rows")

    def basis(a):
        scale = np.abs(a).max(axis=0)
        if not scale.all():
            raise ArithmeticError("zero column in cluster or guard")
        v = a / scale
        u, s, _ = np.linalg.svd(v / np.linalg.norm(v, axis=0), full_matrices=False)
        if len(s) != v.shape[1] or s[-1] <= rtol * s[0]:
            raise ArithmeticError("unresolved cluster or guard rank")
        return u

    def remove(q, v):
        for _ in range(2):
            v = v - q @ (q.conj().T @ v)
        return v

    q, t0, lo, hi = map(basis, blocks)
    # Check the joint rank before normalizing any projected differences.
    basis(np.column_stack((t0, lo, hi)))
    lo, hi = basis(remove(t0, lo)), basis(remove(t0, hi))
    error = remove(t0, q)
    singular = np.linalg.svd(error, compute_uv=False)
    outside = remove(basis(np.column_stack((lo, hi))), error)

    def shares(a, b):
        first = np.linalg.norm(a.conj().T @ error) ** 2
        last = np.linalg.norm(basis(remove(b, a)).conj().T @ error) ** 2
        return float((first + last) / 2), float(abs(first - last))

    low, variation = shares(lo, hi)
    high, _ = shares(hi, lo)
    return dict(
        defect=float(singular @ singular),
        worst=float(singular[0] ** 2),
        lower=low,
        upper=high,
        order_spread=variation,
        outside=float(np.linalg.norm(outside) ** 2),
    )


def _whiten(columns, cutoff):
    norms = np.linalg.norm(columns, axis=0)
    if not np.isfinite(norms).all() or not norms.all():
        raise ValueError("zero or nonfinite column on a retained set")
    f = columns / norms
    gram, rotation = np.linalg.eigh(f.conj().T @ f)
    keep = gram > cutoff * gram[-1]
    return f, gram, rotation[:, keep] / np.sqrt(gram[keep])


def _spectrum(data, reference, clusters, cutoff):
    psi, action, spin = data
    norm = np.linalg.norm(psi, axis=0)
    f, g, w = _whiten(psi, cutoff)
    h = action / norm
    s = spin / norm
    q = f @ w
    hq = h @ w
    b = q.conj().T @ hq
    e, u = np.linalg.eigh((b + b.conj().T) / 2)
    q = q @ u
    hq = hq @ u
    sq = s @ w @ u
    diag = np.sum(f.conj() * h, axis=0)
    result = {
        "gram": g,
        "antihermitian": np.linalg.norm(b - b.conj().T),
        "energy": diag.real,
        "imaginary": diag.imag,
        "gap": diag.real - diag.real[0],
        "ritz": e,
        "ritz_gap": e - e[0],
        "rotation": abs(q.conj().T @ f) ** 2,
    }
    for prefix, x, y, z, values in (("raw", f, h, s, diag.real), ("rotated", q, hq, sq, e)):
        spin_diag = np.sum(x.conj() * z, axis=0).real
        result[prefix + "_sigma"] = np.linalg.norm(y - x * values, axis=0)
        result[prefix + "_spin"] = spin_diag
        result[prefix + "_spin_sigma"] = np.linalg.norm(z - x * spin_diag, axis=0)
    if reference is not None:
        r, rg, wr = _whiten(reference, cutoff)
        result["reference_gram"] = rg
        result["reference_rank"] = wr.shape[1]
        for label, cols in (("raw", f), ("rotated", q)):
            result[label + "_overlap"] = abs(cols.conj().T @ r) ** 2
    for name, (indices, targets) in clusters.items():
        for prefix, x, y in (("raw", f, h), ("rotated", q, hq)):
            key = name + "_" + prefix
            if max(indices) >= x.shape[1]:
                result[key + "_rank"] = 0
                continue
            block, _, transform = _whiten(x[:, indices], cutoff)
            result[key + "_rank"] = transform.shape[1]
            if transform.shape[1] != len(indices):
                continue
            a = block @ transform
            image = (y[:, indices] / np.linalg.norm(x[:, indices], axis=0)) @ transform
            result[key + "_residual"] = np.linalg.norm(image - a @ (a.conj().T @ image), ord=2)
            if reference is not None:
                p, _, v = _whiten(reference[:, targets], cutoff)
                if v.shape[1] == len(targets):
                    result[key + "_weakest"] = (
                        np.linalg.svd(a.conj().T @ (p @ v), compute_uv=False)[-1] ** 2
                    )
    return q.shape[1], result


def evaluate(data, core, *, reference=None, clusters=None, cutoff=1e-10):
    """Score weighted (ψ,Hψ,S²ψ) and optional independent amplitudes.

    Every column has the same row weights. The core has unit weight and the IID
    tail already includes 1 / sqrt(m q). Each deletion repeats whitening, the
    generalized eigenproblem, all overlaps and all gap differences. Intervals
    are descriptive until calibrated against independent repeats.
    """
    data = np.asarray(data)
    if data.ndim != 3 or data.shape[0] != 3 or not np.isfinite(data).all() or not 0 < cutoff < 1:
        raise ValueError("invalid physical action")
    rows, n = data.shape[1:]
    if n == 0 or (
        reference is not None
        and (reference.ndim != 2 or reference.shape[0] != rows or not reference.shape[1])
    ):
        raise ValueError("reference and physical rows must align")
    tail = rows - core
    if core < 0 or tail < 32 or tail % 16:
        raise ValueError("reserve sixteen equal tail blocks")
    clusters = clusters or {}
    for indices, targets in clusters.values():
        if (
            len(indices) != len(targets)
            or not len(indices)
            or len(set(indices)) != len(indices)
            or len(set(targets)) != len(targets)
            or min(indices) < 0
            or max(indices) >= n
            or min(targets) < 0
            or (reference is not None and max(targets) >= reference.shape[1])
        ):
            raise ValueError("expected matching distinct output and reference columns")

    def score(factor):
        ref = None if reference is None else reference * factor
        return _spectrum(data * factor, ref, clusters, cutoff)

    rank, central = score(np.ones((rows, 1)))
    replicas = []
    ranks = [rank]
    for i in range(16):
        factor = np.ones((rows, 1))
        factor[core:] *= np.sqrt(16 / 15)
        factor[core + i * (tail // 16) : core + (i + 1) * (tail // 16)] = 0
        try:
            rank, d = score(factor)
        except ValueError:
            rank, d = 0, {}
        replicas.append(d)
        ranks.append(rank)
    stable = all(r == n for r in ranks)
    if reference is not None:
        stable &= all(d.get("reference_rank") == reference.shape[1] for d in [central, *replicas])
    estimates = {}
    family = sum(np.size(v) for v in central.values())
    critical = t.ppf(1 - 0.025 / family, 15)
    for key, value in central.items():
        row = dict(value=np.asarray(value).tolist())
        if all(key in d and np.shape(d[key]) == np.shape(value) for d in replicas):
            error = np.std([d[key] for d in replicas], axis=0) * np.sqrt(15)
            row.update(
                radius=(error * t.ppf(0.975, 15)).tolist(), joint=(error * critical).tolist()
            )
        else:
            stable = False
        if key.endswith("_rank"):
            stable &= all(d.get(key) == value for d in replicas)
        estimates[key] = row
    return dict(stable=stable, ranks=ranks, family=family, estimates=estimates)


def restricted_overlap_bound(columns, reference):
    """Ceiling on weakest squared overlap from any subset of *unique* rows.

    Supply unweighted rows of a candidate bank and the same rows of globally
    orthonormal reference states. Every vector in the bank has its restriction
    in the span of columns. Allowing arbitrary completions on omitted rows
    enlarges that space, hence gives an upper bound for every readout.
    No empirical normalization, importance weights or tail model enter.
    """
    b, r = np.asarray(columns), np.asarray(reference)
    if (
        b.ndim != 2
        or r.ndim != 2
        or not len(b)
        or len(b) != len(r)
        or not b.shape[1]
        or not r.shape[1]
    ):
        raise ValueError("expected two nonempty banks on identical rows")
    if not np.isfinite(b).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite restricted amplitudes")
    if np.linalg.norm(r, ord=2) > 1 + 1e-9:
        raise ValueError("incompatible restriction of orthonormal references")
    # Keep all QR columns including any extra null-space completions. A
    # numerical rank cutoff would discard possible readouts and could turn
    # an upper bound into an unjustified rejection.
    q = np.linalg.qr(b, mode="reduced")[0]
    defect = r - q @ (q.conj().T @ r)
    return float(1 - np.linalg.norm(defect, ord=2) ** 2)


def spin_restriction(rows, amplitudes, two_s, *, max_group=256):
    """Strengthen a restriction to distinct *unweighted* rows of highest-weight states.

    Apply the same linear map to neural and reference columns before
    restricted_overlap_bound. Applies only to spin-pure S = Ms in the
    interleaved spatial basis, with known global reference normalization.
    For restriction R and spin projector P, (R P R†)^(-1/2) R P has norm
    at most one on the supported modes. Every resolved eigenvalue below
    one can therefore recover some omitted spin norm. Retain unit gain
    for unresolved modes and large groups. This is a one-sided diagnostic,
    never a replacement for physical quadrature.
    """
    from math import comb

    x = np.asarray(rows)
    a = np.asarray(amplitudes)
    if (
        x.ndim != 2
        or not x.size
        or not np.issubdtype(x.dtype, np.integer)
        or np.any((x < 0) | (x > 3))
        or a.ndim != 2
        or len(a) != len(x)
        or a.dtype not in (np.float64, np.complex128)
        or not np.isfinite(a).all()
        or not isinstance(two_s, int)
        or two_s < 0
        or max_group < 1
    ):
        raise ValueError("expected spatial rows, finite amplitudes and a spin sector")
    beta = x == 2
    alpha = (x == 1).sum(axis=1)
    down = beta.sum(axis=1)
    if np.any(alpha - down != two_s):
        raise ValueError("expected highest-weight spin rows")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("expected distinct rows")
    _, group, counts = np.unique(
        (x & 1) + (x >> 1), axis=0, return_inverse=True, return_counts=True
    )
    result = a.copy()
    order = group.ravel().argsort()
    for ids in np.split(order, counts.cumsum()[:-1]):
        if len(ids) > max_group:
            continue
        up = int(alpha[ids[0]])
        n = int(down[ids[0]])
        dimension = comb(up + n, n)
        if len(ids) == dimension:
            continue
        # A single spin exchange gives a factor -1/up relative to
        # the diagonal. More generally d exchanges give (-1)^d/C(up,d).
        diag = (two_s + 1) / (up + 1)
        if len(ids) == 1:
            result[ids] /= np.sqrt(diag)
            continue
        mask = beta[ids].astype(np.int64)
        distance = n - mask @ mask.T
        table = np.array([diag * (-1) ** d / comb(up, d) for d in range(n + 1)])
        values, u = np.linalg.eigh(table[distance])
        gain = np.ones_like(values)
        resolved = (values > 1.0e-9) & (values < 1)
        gain[resolved] = 1 / np.sqrt(values[resolved])
        result[ids] = u @ (gain[:, None] * (u.T @ a[ids]))
    return result


def prefix_witnesses(columns, reference, widths, *, coefficient_limit):
    """Check nested trial spaces on a common contraction of physical rows.

    Reference columns are restrictions of globally orthonormal states. Use
    distinct, unweighted rows or a contraction such as spin_restriction.
    Keep the full QR completion even on numerical rank loss. For each prefix
    measure the leakage of an explicit left witness against the input itself.

    For ||a|| <= L in restriction-normalized columns B, a unit witness w and
    the unit reference combination maximizing |w† V c| give a distance of at
    least max(0, ||w† V|| - L ||w† B||). The resulting squared-overlap ceiling
    is conditional on that coefficient limit for the global projection.
    This is a post-seal check, never a prescription for selecting a readout.
    """
    import math
    import operator

    import torch

    widths = tuple(operator.index(n) for n in widths)
    if (
        columns.ndim != 2
        or reference.ndim != 2
        or not len(columns)
        or len(reference) != len(columns)
        or not reference.size(1)
        or not widths
        or min(widths) < 1
        or max(widths) > columns.size(1)
        or columns.dtype not in (torch.float64, torch.complex128)
        or reference.dtype != columns.dtype
        or reference.device != columns.device
        or not 0 < coefficient_limit < math.inf
    ):
        raise ValueError("expected compatible row banks, prefix widths and a finite positive limit")
    if not torch.isfinite(columns).all() or not torch.isfinite(reference).all():
        raise ValueError("nonfinite restricted amplitudes")
    if torch.linalg.matrix_norm(reference, ord=2) > 1 + 1e-9:
        raise ValueError("incompatible restriction of orthonormal references")

    # A zero column cannot constrain a completion. Normalize in two stages
    # to avoid overflowing a norm when the amplitudes have a large gauge.
    bank = columns[:, : max(widths)]
    scale = bank.abs().amax(0)
    bank = bank / torch.where(scale == 0, 1.0, scale)
    bank = bank / bank.norm(dim=0).clamp_min(1.0)
    q, r = torch.linalg.qr(torch.cat((bank, reference), 1), mode="reduced")
    result = []
    for n in widths:
        signal = leakage = 0.0
        if n < q.size(1):
            tail = r[n:, bank.size(1) :]
            u = torch.linalg.svd(tail, full_matrices=False).U
            w = q[:, n:] @ u[:, 0]
            w = w / w.norm()
            signal = float((w.conj() @ reference).norm())
            leakage = float((w.conj() @ bank[:, :n]).norm())
        distance = max(0.0, signal - coefficient_limit * leakage)
        result.append(dict(width=n, signal=signal, leakage=leakage, ceiling=1 - distance**2))
    return result
