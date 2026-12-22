"""Signed vibration readout with independent tanh features and operator enrichment."""

import numpy as np
from numpy.linalg import norm

from .features import image, remove


def initial(sys, seed):
    rng = np.random.default_rng(seed)
    n = sys.occ
    # Nonvanishing envelope, including at all zeros of the anchor.
    x = np.column_stack([np.ones(len(n)), n / np.sqrt(1 + n)])
    tail = np.tanh(x @ rng.normal(size=(x.shape[1], 8))) / (1 + n.sum(1)[:, None])
    src = np.column_stack([sys.f, sys.witnesses, tail])
    return append(sys, np.empty((len(n), 0)), np.empty(0, int), src)


def append(sys, V, signs, candidates):
    for p in (1, -1):
        x = image(remove(V, sys.parity(candidates, p)))
        V = np.column_stack([V, x])
        signs = np.r_[signs, np.full(x.shape[1], p)]
    return V, signs


def enrich(sys, V, signs, state, A, B, budget=360):
    """Rank by ||Rz|| after symmetry projection, then accept via real physical action."""
    if V.shape[1] >= budget:
        return V, signs
    cols = [state.v]
    h = sys.h0
    for _, op, _, _ in sys.terms:
        b = op @ state.v
        cols.extend([b, h @ b - op @ (h @ state.v)])
    # Compressed normal residual. Only factors enter the QR and thin SVD.
    ra = np.linalg.qr(A, mode="r")
    outside = remove(V, B)
    q, r = np.linalg.qr(outside, mode="reduced")
    _, s, right = np.linalg.svd(ra @ r.T, full_matrices=False)
    residual = q @ right[s > 1e-12].T
    cols.extend(
        [residual, residual / (0.05 + np.maximum(0, h.diagonal() - sys.f @ (h @ sys.f)))[:, None]]
    )
    cols = np.column_stack(cols)
    choices = []
    for p in (1, -1):
        z = remove(V, sys.parity(cols, p))
        sizes = norm(z, axis=0)
        z = z[:, sizes > 1e-10] / sizes[sizes > 1e-10]
        scores = norm(ra @ (B.T @ z), axis=0)
        choices.extend((v, p, b) for v, b in zip(scores, z.T, strict=True) if v > 1e-12)
    used = 0
    for _, p, z in sorted(choices, key=lambda a: -a[0]):
        w = remove(V, z)
        if norm(w) < 1e-8 or norm(ra @ (B.T @ w)) < 1e-12 * norm(w):
            continue
        V = np.column_stack([V, w / norm(w)])
        signs = np.r_[signs, p]
        used += 1
        if V.shape[1] >= budget or used >= 24:
            break
    return V, signs
