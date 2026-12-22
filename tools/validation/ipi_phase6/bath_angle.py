"""Independent eigenvector enclosure for a finite linear vibrational bath.

Eliminate the upper surface analytically. Enclose the Schur matrix of
the lower surface on a selected set of passive strings. Retain the
correlation of its errors across all coordinates of a single eigenvector.
Only the reference process uses this calculation.
"""

import math

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve, solve_triangular
from scipy.special import roots_legendre

from .bath_ci import local
from .bath_isolation import _low_strings


def _quadrature(lo, hi, order):
    if lo <= 0 or hi < lo or order < 8:
        raise ValueError("need an isolated upper surface")
    end = 48 / lo
    z, w = roots_legendre(order)
    t = []
    weights = []
    a = 0.0
    b = 1 / hi
    while a < end:
        b = min(b, end)
        t.extend((a + b) / 2 + (b - a) / 2 * z)
        weights.extend(w * (b - a) / 2)
        a, b = b, 2 * b
    # Midpoint Taylor of degree 2p-1 is integrated exactly, as is the
    # same polynomial times t if degree is lowered by 1. On all but the
    # first panel max x^k exp(-ax)=(k/ae)^k and b-a<=a. The initial
    # panel has width 1/hi. Positivity bounds the combined errors.
    tail = math.exp(-lo * end) / lo
    err = 2 * end * 2.0 ** (-2 * order) + tail
    err2 = 2 * end * end * 2.0 ** (1 - 2 * order) + (end + 1 / lo) * tail
    return np.array(t), np.array(weights), err, err2


def _tables(h, rows, highest, lowest, order):
    eig, u = np.linalg.eigh(h[1, 1:])
    bottoms = eig[:, 0]
    centers = h[1, 0].diagonal()[::2] + bottoms.sum() + 0.46165
    lo = centers.min() - highest
    hi = centers.max() - lowest + (eig[:, -1] - bottoms).sum()
    t, w, e1, e2 = _quadrature(lo, hi, order)
    idx = np.tril_indices(len(rows))
    tab = np.ones((len(t), len(idx[0])))
    for i, r in enumerate(rows.T):
        vals = np.exp(-np.outer(t, eig[i] - bottoms[i]))
        kernel = (u[i] * vals[:, None, :]) @ u[i].T
        for j in range(0, len(idx[0]), 32768):
            sub = slice(j, j + 32768)
            tab[:, sub] *= kernel[:, r[idx[0][sub]], r[idx[1][sub]]]

    def sample(cut):
        if cut < lowest or cut > highest:
            raise ValueError("unplanned cut")
        gap = centers - cut
        law = w[None, :] * np.exp(-np.outer(gap, t))
        m = np.concatenate((law, law * t)) @ tab
        a = np.empty((len(m), len(rows), len(rows)))
        a[:, idx[0], idx[1]] = m
        a[:, idx[1], idx[0]] = m
        return gap, *np.split(a, 2)

    return sample, dict(nodes=len(t), lo=float(lo), hi=float(hi), quadrature=[float(e1), float(e2)])


def _envelope(h, v, tau, rows, floor, cut, table, diag_info):
    gap, R, R2 = table(cut)
    active = h[0, 0].diagonal()[1::2] - 0.46165 - cut
    B = tau * v[::2, 1::2]
    C = np.diag(active + floor) - B.T @ (B / gap[:, None])
    eta = float(np.linalg.eigvalsh(C)[0])
    if eta <= 0:
        raise ArithmeticError("discarded lower surface is not separated")
    L = np.diagonal(h[0, 1:], axis1=1, axis2=2)
    diagonal = L[np.arange(len(L)), rows].sum(1)
    nr = len(rows)
    dim = len(active) * nr
    G = -np.einsum("ka,kb,kij->aibj", B, B, R, optimize=True).reshape(dim, dim)
    G[np.diag_indices(dim)] += (active[:, None] + diagonal).ravel()
    # Inertia of the full shifted H equals inertia of the lower Schur
    # complement. Its remote block dominates C tensor I. Its coupling is
    # entirely through the upper resolvent across the P,Q boundary.
    K = B @ np.linalg.solve(C, B.T)
    off = R2 - R @ R
    # Exact compression of the C inverse bound via resolvent identities.
    D = np.zeros_like(G)
    for j in range(len(gap)):
        for k in range(j + 1):
            if j == k:
                cov = off[j]
            else:
                cov = (R[j] - R[k]) / (gap[k] - gap[j]) - R[j] @ R[k]
            for a in np.flatnonzero(B[j]):
                for b in np.flatnonzero(B[k]):
                    term = (B[j, a] * B[k, b] * K[j, k]) * cov
                    ia = slice(a * nr, (a + 1) * nr)
                    ib = slice(b * nr, (b + 1) * nr)
                    D[ia, ib] += term
                    if k != j:
                        D[ib, ia] += term.T
    e1, e2 = diag_info["quadrature"]
    delta = np.diff(gap).min() if len(gap) > 1 else 1.0
    cov_error = max(e2, 2 * e1 / delta) + 2 * e1 / min(gap) + e1**2
    pad = 1.0e-8 + np.linalg.norm(B, 2) ** 2 * (e1 + np.abs(K).sum() * cov_error)
    if not (np.abs(G - G.T).max() < 1e-9 and np.abs(D - D.T).max() < 1e-9):
        raise ArithmeticError("loss of Schur symmetry")
    G = (G + G.T) * 0.5
    D = (D + D.T) * 0.5
    low = G - D
    low[np.diag_indices(dim)] -= pad
    G[np.diag_indices(dim)] += pad
    return low, G, eta, float(1 / min(gap)), float(np.linalg.norm(B / gap[:, None], 2))


def _eigen(A, index):
    return float(eigvalsh(A, subset_by_index=[index, index])[0])


def enclose(
    modes, levels, tau, *, index, energy, residual_upper, passive, lower, low_count, window
):
    """Enclose a positive-parity root and its conditional squared overlap.

    All energies in eV. Supply distinct passive words including the first
    low_count lower products, and the *exact* neural amplitudes on those
    words for each odd active occupation. Shape (words, levels // 2), in
    the local basis of bath_ci.local. Their global scale is immaterial.
    residual_upper bounds ||(H-energy)psi||/||psi|| on the FULL state.
    window is a half width for the search around energy.

    The result is conditional on the residual estimate and floating point
    accuracy. No interval arithmetic. Use only after freezing the state.
    Memory is quadratic in retained rows and independent of full dimension.
    """
    if not (
        2 <= modes <= 24
        and 2 <= levels <= 256
        and 0 <= tau <= 1
        and 0 < window
        and residual_upper >= 0
        and np.isfinite([energy, residual_upper, window]).all()
    ):
        raise ValueError("invalid finite bath, energy or uncertainty")
    rows = np.asarray(passive)
    values = np.asarray(lower)
    if (
        rows.ndim != 2
        or rows.shape[1] != modes - 1
        or not np.issubdtype(rows.dtype, np.integer)
        or (rows < 0).any()
        or (rows >= levels).any()
        or len(np.unique(rows, axis=0)) != len(rows)
        or not 0 < low_count <= len(rows)
        or values.shape != (len(rows), levels // 2)
        or not np.isfinite(values).all()
        or not np.any(values)
        or values.size < 2
        or not 0 <= index < values.size
    ):
        raise ValueError("invalid passive support, lower amplitudes or index")
    h, v, _ = local(modes, levels)
    required, floor = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), low_count, 0)
    if not set(map(tuple, required)) <= set(map(tuple, rows)):
        raise ValueError("retained rows do not include the entire low prefix")
    k, E, rho = index, energy, residual_upper
    p = values.T.ravel().astype(np.complex128 if np.iscomplexobj(values) else np.float64)
    p /= np.abs(p).max()
    table, stats = _tables(h, rows, E + window, E - window, 32)
    low, high, *_ = _envelope(h, v, tau, rows, floor, E, table, stats)
    # S'(x) <= -I throughout this interval. Its k-th eigenvalue crosses
    # zero between E+lo and E+hi. All bounds use the same passive set.
    lo = min(0.0, _eigen(low, k)) - 1.0e-10
    hi = max(0.0, _eigen(high, k)) + 1.0e-10
    if not -window < lo < hi < window:
        raise ArithmeticError("root enclosure escapes the supplied window")
    del low, high
    _, upper, *_ = _envelope(h, v, tau, rows, floor, E + lo, table, stats)
    lower, _, eta, inv, coupling = _envelope(h, v, tau, rows, floor, E + hi, table, stats)
    if (k and _eigen(upper, k - 1) >= -1e-10) or (
        k + 1 < len(lower) and _eigen(lower, k + 1) <= 1e-10
    ):
        raise ArithmeticError("neighboring root is not isolated")
    M = (upper + lower) * 0.5
    W = (upper - lower) * 0.5
    del lower, upper
    Z = solve_triangular(cholesky(W, lower=True), M, lower=True)
    K = Z.T @ Z - W
    del Z, M
    # S=M+W^(1/2) C W^(1/2) with ||C|| <= 1. Sx=0 implies
    # x^H K x <= 0. Strict positivity on p-perp ensures p^H x != 0.
    # Householder transform to impose p^T x=1 without building a basis.
    p = p / np.linalg.norm(p)
    a = p.copy()
    a[0] += p[0] / abs(p[0]) if p[0] != 0 else 1.0
    if np.iscomplexobj(a):
        K = K.astype(np.complex128)
    a /= np.linalg.norm(a)
    b = K @ a
    b -= a * np.vdot(a, b).real
    K -= 2 * (a[:, None] * b.conj() + b[:, None] * a.conj())
    restricted = K[1:, 1:]
    lam = _eigen(restricted, 0)
    if not lam > 1e-10:
        raise ArithmeticError("projection does not separate the requested root")
    y0 = -solve(restricted, K[1:, 0], assume_a="pos")
    mismatch = float(np.linalg.norm(restricted @ y0 + K[1:, 0]))
    val = float((K[0, 0] + np.vdot(y0, K[1:, 0])).real)
    if not (val <= 0 and mismatch < 1e-6):
        raise ArithmeticError("inconsistent angular enclosure")
    # bound the numerical error of the minimizer and round outwards
    radius = np.sqrt((-val + mismatch**2 / lam + 1.0e-10) / lam)
    du = float(np.linalg.norm(y0) + radius + mismatch / lam)
    # D=G-S is controlled by the interval width. Apply the full
    # electronic elimination to the DIFFERENCE of the two states.
    span = 2 * _eigen(W, len(W) - 1)
    err = rho + max(hi, -lo)
    outside = np.sqrt(span / eta) * du + np.hypot(1.0, coupling) * err / eta
    lowerr = np.hypot(du, outside)
    uppererr = inv * err + coupling * lowerr
    return dict(
        lo=lo,
        hi=hi,
        floor=eta,
        inverse=inv,
        coupling=coupling,
        span=span,
        lam=lam,
        offset=float(np.linalg.norm(y0)),
        radius=radius,
        mismatch=mismatch,
        retained=du,
        lost=outside,
        upper=uppererr,
        conditional_F=max(0.0, 1 - lowerr**2 - uppererr**2),
    )
