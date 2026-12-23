"""Offline unequal active-space enclosures, with FP64 product quadrature."""

import numpy as np
import torch

from .bath_angle import _quadrature
from .bath_isolation import _low_strings


def table(h, rows, energy, window, device):
    e, u = np.linalg.eigh(h[1, 1:])
    bottom = e[:, 0]
    centers = h[1, 0].diagonal()[::2] + bottom.sum() + 0.46165
    t, w, e1, e2 = _quadrature(
        min(centers) - energy - window, max(centers) - energy + window + sum(e[:, -1] - bottom), 32
    )
    kernels = []
    for a in range(len(bottom)):
        v = np.exp(-np.outer(t, e[a] - bottom[a]))
        kernels.append(((u[a] * v[:, None, :]) @ u[a].T).transpose(1, 2, 0))
    kernels = torch.tensor(np.stack(kernels), device=device)
    selected = torch.tensor(rows.T.copy(), device=device, dtype=torch.long)
    t = torch.as_tensor(t, device=device)
    w = torch.as_tensor(w, device=device)
    nr = len(rows)

    def sample(cut):
        assert abs(cut - energy) <= window + 1e-13
        gap = centers - cut
        wt = w * torch.exp(-torch.as_tensor(gap, device=device)[:, None] * t)
        coeff = torch.cat([wt, wt * t]).T.contiguous()
        result = torch.empty((coeff.shape[1], nr, nr), dtype=torch.double, device=device)
        for start in range(0, nr, 32):
            stop = min(start + 32, nr)
            width = min(((stop + 511) // 512) * 512, nr)
            work = torch.ones((stop - start, width, len(t)), device=device, dtype=torch.double)
            for k, r in zip(kernels, selected, strict=True):
                work.mul_(k[r[start:stop, None], r[:width]])
            block = (work @ coeff).permute(2, 0, 1)
            result[:, start:stop, :stop] = block[:, :, :stop]
            result[:, :start, start:stop] = block[:, :, :start].mT
        return gap, *result.chunk(2)

    def cross(cut, outer):
        # A rectangular upper resolvent block on passive words omitted
        # from every active space. Tile over both passive row indices.
        weights = w * torch.exp(-torch.as_tensor(centers - cut, device=device)[:, None] * t)
        target = torch.as_tensor(outer.T.copy(), device=device, dtype=torch.long)
        for start in range(0, len(outer), 256):
            part = target[:, start : start + 256]
            out = weights.new_empty((len(weights), part.shape[1], nr))
            for j in range(0, nr, 256):
                x = selected[:, j : j + 256]
                work = weights.new_ones((part.shape[1], x.shape[1], len(t)))
                for k, a, r in zip(kernels, part, x, strict=True):
                    work.mul_(k[a[:, None], r])
                out[:, :, j : j + 256] = (work @ weights.T).permute(2, 0, 1)
            yield start, out

    return sample, cross, (e1, e2)


def _exterior(h, v, tau, cut, floors):
    gap = h[1, 0].diagonal()[::2] + np.linalg.eigh(h[1, 1:])[0][:, 0].sum() + 0.46165 - cut
    if gap.min() <= 0:
        raise ArithmeticError("upper surface is not isolated")
    odd = h[0, 0].diagonal()[1::2] - 0.46165 - cut
    B = tau * v[::2, 1::2]
    C = np.diag(odd + floors) - B.T @ (B / gap[:, None])
    eta = float(np.linalg.eigvalsh(C)[0])
    if not eta > 0:
        raise ArithmeticError("unresolved eliminated sector")
    return B, C, eta


def form(h, v, tau, rows, counts, low_count, cut, sample, exterior, errors, outer=None):
    gap, R, R2 = sample(cut)
    odd = h[0, 0].diagonal()[1::2] - 0.46165 - cut
    assert len(odd) == len(counts) == len(low_count)
    L = np.diagonal(h[0, 1:], axis1=1, axis2=2)
    floors = []
    for n, p in zip(counts, low_count, strict=True):
        prefix, floor = _low_strings(L, p, 0)
        if not set(map(tuple, prefix)) <= set(map(tuple, rows[:n])):
            raise ValueError("missing low passive product")
        floors.append(floor)
    B, C, eta = _exterior(h, v, tau, cut, floors)
    # Rows beyond the maximal retained prefix omit all active coordinates.
    # The compression with C^{-1} there uses the resolvent identity.
    K = B @ np.linalg.solve(C, B.T)
    dims = np.cumsum([0, *counts])
    index = [slice(a, b) for a, b in zip(dims, dims[1:])]
    M = R.new_zeros((dims[-1], dims[-1]))
    D = torch.zeros_like(M)
    diagonal = L[np.arange(len(L)), rows].sum(1)
    for a, block_slice in enumerate(index):
        M[block_slice, block_slice].diagonal().copy_(
            torch.as_tensor(odd[a] + diagonal[: counts[a]])
        )
    for i, g in enumerate(gap):
        for a in np.flatnonzero(B[i]):
            for b in np.flatnonzero(B[i]):
                M[index[a], index[b]].add_(R[i, : counts[a], : counts[b]], alpha=-B[i, a] * B[i, b])
        for j in range(i + 1):
            cov = R2[i].clone() if i == j else (R[i] - R[j]) / (gap[j] - g)
            cov.addmm_(R[i], R[j], alpha=-1)
            for a in np.flatnonzero(B[i]):
                for b in np.flatnonzero(B[j]):
                    f = B[i, a] * B[j, b] * K[i, j]
                    D[index[a], index[b]].add_(cov[: counts[a], : counts[b]], alpha=f)
                    if i != j:
                        D[index[b], index[a]].add_(cov[: counts[a], : counts[b]].T, alpha=f)
    # Partial omissions inside the maximal prefix have a different inverse
    # principal block for each group of words with the same active cutoff.
    pristine = M.clone()

    def tighten(X, d, k):
        # G_QQ lies between diagonal minus the constant resolvent
        # majorant, and diagonal. Both bounds respect the omitted set.
        base = odd[k:][None, :] + d[:, None]
        if not np.all(base > 0):
            raise ArithmeticError("invalid diagonal bound")
        weighted = torch.as_tensor(1 / base.T, device=X.device)
        high = X * weighted[:, :, None]
        M.addmm_(X.flatten(0, 1).T, high.flatten(0, 1), alpha=-1)
        D.addmm_(X.flatten(0, 1).T, high.flatten(0, 1), alpha=-1)
        small = C[None, k:, k:] + (d[:, None] - np.array(floors[k:]))[:, :, None] * np.eye(
            len(odd) - k
        )
        assert np.all(d[:, None] >= np.asarray(floors[k:])[None, :] - 1.0e-13)
        inv = torch.as_tensor(np.linalg.inv(small), device=X.device)
        return (inv @ X.transpose(0, 1)).transpose(0, 1)

    for k in range(1, len(counts)):
        lo, hi = counts[k], counts[k - 1]
        if lo == hi:
            continue
        for start in range(lo, hi, 256):
            stop = min(hi, start + 256)
            block = R.new_zeros((len(counts) - k, stop - start, len(M)))
            for a in range(k, len(counts)):
                for j in np.flatnonzero(B[:, a]):
                    for b in np.flatnonzero(B[j]):
                        block[a - k, :, index[b]].add_(
                            R[j, start:stop, : counts[b]], alpha=-B[j, a] * B[j, b]
                        )
            d = tighten(block, diagonal[start:stop], k)
            D.addmm_(block.flatten(0, 1).T, d.reshape(-1, len(M)))
    del R, R2
    if outer is not None:
        energy = L[np.arange(len(L)), outer].sum(1)
        ci = torch.as_tensor(np.linalg.inv(C), device=M.device)
        for start, cross in exterior(cut, outer):
            n = cross.shape[1]
            block = M.new_zeros((len(counts), n, len(M)))
            for a in range(len(counts)):
                for j in np.flatnonzero(B[:, a]):
                    for b in np.flatnonzero(B[j]):
                        block[a, :, index[b]].add_(
                            cross[j, :, : counts[b]], alpha=-B[j, a] * B[j, b]
                        )
            d = tighten(block, energy[start : start + n], 0)
            d = d.reshape(-1, len(M)) - (ci @ block.flatten(1)).reshape(-1, len(M))
            D.addmm_(block.flatten(0, 1).T, d)
    e1, e2 = errors
    cov_error = max(e2, 2 * e1 / min(np.diff(gap))) + 2 * e1 / min(gap) + e1**2
    bn = np.linalg.norm(B, 2)
    pad = 1.0e-8 + bn**2 * (
        e1 + np.abs(K).sum() * cov_error + 6 * bn**2 * e1 * (2 / min(gap) + e1) / eta
    )
    for a in (M, D):
        assert (a - a.T).abs().max() < 1e-9
        a.copy_((a + a.T) * 0.5)
    D.neg_().add_(M)
    D.diagonal().sub_(pad)
    M.diagonal().add_(pad)
    return D, M, eta, float(1 / min(gap)), float(np.linalg.norm(B / gap[:, None], 2)), pristine


def _validate(h, v, tau, rows, counts, prefix, outer):
    if not (
        0 <= tau <= 1
        and v.ndim == 2
        and len(v) >= 4
        and len(v) % 2 == 0
        and v.shape[1] == len(v)
        and h.ndim == 4
        and h.shape[0] == 2
        and h.shape[1] > 1
        and h.shape[-2:] == v.shape
        and h.dtype == v.dtype == np.float64
        and np.isfinite(h).all()
        and np.isfinite(v).all()
        and np.allclose(h, h.swapaxes(-1, -2), atol=1e-12, rtol=0)
        and np.allclose(v, v.T, atol=1e-12, rtol=0)
    ):
        raise ValueError("invalid real oscillator matrices")
    diagonal = np.concatenate([h[0], h[1, :1]])
    if (
        np.abs(diagonal[:, ~np.eye(len(v), dtype=bool)]).max() > 1e-12
        or np.abs(v[::2, ::2]).max() > 1e-12
        or np.abs(v[1::2, 1::2]).max() > 1e-12
        or (np.diff(h[1, 0].diagonal()[::2]) <= 0).any()
    ):
        raise ValueError("unsupported oscillator basis or parity")
    if (
        len(counts) != len(v) // 2
        or len(prefix) != len(counts)
        or any(
            not isinstance(x, (int, np.integer)) or x < 1 for seq in (counts, prefix) for x in seq
        )
        or any(y > x for x, y in zip(counts, prefix, strict=True))
        or counts[0] != len(rows)
        or any(x < y or y < 1 for x, y in zip(counts, counts[1:]))
    ):
        raise ValueError("invalid active cutoffs")
    seen = set()
    for words in [rows] if outer is None else [rows, outer]:
        if (
            words.ndim != 2
            or words.shape[1] != h.shape[1] - 1
            or not np.issubdtype(words.dtype, np.integer)
            or (words < 0).any()
            or (words >= len(v)).any()
        ):
            raise ValueError("invalid passive words")
        size = len(seen)
        seen.update(map(tuple, words))
        if len(seen) != size + len(words):
            raise ValueError("overlapping passive words")


def bracket_pair(
    h, v, tau, rows, counts, prefix, center, index, device, outer=None, *, window=0.001
):
    """Enclose two consecutive ordinal energies independently of any fitted ket.

    For the positive parity bath, S'(E) <= -I after Schur reduction.
    Each cut gives a bracket from the corresponding sorted eigenvalues.
    The two extra cuts refine those brackets without assuming a gap.
    A lower gap bound of zero means the order is unresolved at this budget.
    """
    _validate(h, v, tau, rows, counts, prefix, outer)
    if not (
        0 <= index < sum(counts) - 1 and np.isfinite(center) and np.isfinite(window) and window > 0
    ):
        raise ValueError("invalid target pair or energy window")
    q = table(h, rows, center, window, device)
    cuts = []

    def assess(e):
        lo, hi, eta, *_ = form(h, v, tau, rows, counts, prefix, e, *q, outer)
        take = slice(index, index + 2)
        a = eigvals(lo)[take].cpu().numpy() - 1e-10
        b = eigvals(hi)[take].cpu().numpy() + 1e-10
        if not (np.isfinite(a).all() and np.isfinite(b).all() and (a <= b).all()):
            raise ArithmeticError("invalid Schur ordering")
        cuts.append(dict(energy=e, eta=eta, left=a.tolist(), right=b.tolist()))
        return e + np.minimum(a, 0.0), e + np.maximum(b, 0.0)

    lo, hi = assess(center)
    for trial in (lo + hi) * 0.5:
        if abs(trial - center) > window:
            raise ArithmeticError("pair escapes energy window")
        a, b = assess(float(trial))
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    if (lo > hi).any() or lo.min() < center - window or hi.max() > center + window:
        raise ArithmeticError("unresolved energy window")
    # Verify that the eliminated block remains positive through the upper bound.
    levels = np.diagonal(h[0, 1:], axis1=1, axis2=2)
    floors = np.array([_low_strings(levels, p, 0)[1] for p in prefix])
    _exterior(h, v, tau, hi.max(), floors)
    return dict(
        index=index,
        roots=np.stack((lo, hi), 1).tolist(),
        gap=[max(0.0, lo[1] - hi[0]), hi[1] - lo[0]],
        cuts=cuts,
    )


def enclose(h, v, tau, rows, counts, prefix, energy, rho, values, index, device, outer=None):
    """Bound one real, positive-parity ray after sealing its neural amplitudes.

    Each odd active occupation i retains rows[:counts[i]] and must cover
    the lowest prefix[i] passive products. Values concatenate these slices
    in active-major order. Outer words tighten both bounds without adding
    dense coordinates. Energies and the full residual upper bound use eV.
    This is a numerical enclosure conditional on FP64 and the input bound.
    """
    if not (
        0 <= tau <= 1
        and np.isfinite(energy)
        and np.isfinite(rho)
        and rho >= 0
        and np.shape(values) == (sum(counts),)
        and np.isrealobj(values)
        and np.isfinite(values).all()
        and np.any(values)
        and 0 <= index < sum(counts) - 1
        and v.ndim == 2
        and len(v) % 2 == 0
        and len(v) >= 4
    ):
        raise ValueError("invalid real ray or root window")
    _validate(h, v, tau, rows, counts, prefix, outer)
    window = 0.001
    sample, exterior, errors = table(h, rows, energy, window, device)

    def pair(cut):
        return form(h, v, tau, rows, counts, prefix, cut, sample, exterior, errors, outer)

    low, high = pair(energy)[:2]
    le = eigvals(low)
    re = eigvals(high)
    lo = min(0.0, float(le[index])) - 1e-10
    hi = max(0.0, float(re[index])) + 1e-10
    del low, high
    if not -window < lo < hi < window:
        raise ArithmeticError("wide root")
    upper = pair(energy + lo)[1]
    lower, high, eta, inv, coupling, nominal = pair(energy + hi)
    del high
    span = float(nominal.sub_(lower).abs_().sum(1).max()) + 1e-8 + (hi - lo) * (1 + coupling**2)
    del nominal
    if (index and eigvals(upper)[index - 1] >= -1e-10) or eigvals(lower)[index + 1] <= 1e-10:
        raise ArithmeticError("root not isolated")
    W = (upper - lower) * 0.5
    # The cone inequality and elimination of a common energy shift follow bath_angle.
    M = upper.sub_(W)
    del lower, upper

    p = torch.as_tensor(values, dtype=torch.double, device=device)
    p = p / p.abs().max()
    p = p / p.norm()
    L = torch.linalg.cholesky(W)
    T = torch.linalg.solve_triangular(L, p[:, None], upper=False)[:, 0]
    Z = torch.linalg.solve_triangular(L, M, upper=False)
    del L, M
    z = Z.T @ (T / T.norm())
    A = Z.T @ Z - W
    del Z, W
    A.addr_(p, p, alpha=(hi - lo) * 0.5)
    A.addr_(z, z, alpha=-1.0)
    a = p.clone()
    a[0] += 1 if p[0] >= 0 else -1
    a /= a.norm()
    b = A @ a
    b -= a * (a @ b)
    A.addr_(a, b, alpha=-2.0)
    A.addr_(b, a, alpha=-2.0)
    restricted = A[1:, 1:]
    lam = float(eigvals(restricted)[0])
    if lam <= 1e-10:
        raise ArithmeticError("ambiguous cone")
    rhs = A[1:, 0]
    c = torch.linalg.cholesky(restricted)
    y = -torch.cholesky_solve(rhs[:, None], c)[:, 0]
    err = float((restricted @ y + rhs).norm())
    val = float(A[0, 0] + y @ rhs)
    if not (val <= 0 and err < 1e-6):
        raise ArithmeticError("unresolved projection error")
    radius = float(np.sqrt((-val + err**2 / lam + 1e-10) / lam))
    du = float(y.norm()) + radius + err / lam
    dev = rho + max(hi, -lo)
    lost = np.sqrt(span / eta) * du + np.hypot(1, coupling) * dev / eta
    lowerr = np.hypot(du, lost)
    uppererr = inv * dev + coupling * lowerr
    if not np.isfinite(uppererr + lowerr):
        raise ArithmeticError("nonfinite angular error")
    return dict(
        lo=lo,
        hi=hi,
        span=span,
        eta=eta,
        coupling=coupling,
        lam=lam,
        offset=float(y.norm()),
        radius=radius,
        retained=du,
        mismatch=err,
        lost=lost,
        upper=uppererr,
        conditional_F=max(0.0, 1 - lowerr**2 - uppererr**2),
    )


def eigvals(matrix):
    # Free cached tiles before cuSOLVER's contiguous workspace allocation.
    if matrix.is_cuda:
        with torch.cuda.device(matrix.device):
            torch.cuda.empty_cache()
    return torch.linalg.eigvalsh(matrix)
