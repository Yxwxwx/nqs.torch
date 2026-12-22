"""Count positive-parity bath levels independently of the trained state.

P contains complete flipping-mode ladders for low passive strings. In Q=1-P
the lower surface has a known passive energy floor from the heap frontier.
Bound the upper surface by its separable passive minimum. The resulting
matrix C on one active ladder bounds H_QQ from below. For E below C,

    A - E - beta V.T V <= Schur(H-E) <= A - E,

where A=H_PP, V=H_QP and beta is the norm of the upper-surface compression
of (C-E)^-1. Only that surface connects P and Q. Equality of the negative
counts brackets the full count. These are floating point checks, without
interval arithmetic. The finite-operator truncation has a separate bound.
"""

import argparse
import json
import os
from heapq import heappop, heappush
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .bath_bound import ground_bounds
from .bath_ci import local
from .bath_selected import assemble
from .seal import digest


def _low_strings(diagonal, count, neighbors):
    n, levels = diagonal.shape
    if not 0 <= neighbors <= count or not 0 < count < levels**n:
        raise ValueError("need a nonempty retained and discarded space")
    origin = (0,) * n
    heap = [(diagonal[:, 0].sum(), origin)]
    seen = {origin}
    rows = []
    for _ in range(count):
        _, x = heappop(heap)
        rows.append(x)
        for j, k in enumerate(x):
            if k + 1 < levels:
                y = (*x[:j], k + 1, *x[j + 1 :])
                if y not in seen:
                    seen.add(y)
                    heappush(heap, (diagonal[np.arange(n), y].sum(), y))
    # Enlarging P can only raise the true floor on its complement.
    retained = set(rows)
    for x in rows[:neighbors]:
        for j, k in enumerate(x):
            if k + 1 < levels:
                retained.add((*x[:j], k + 1, *x[j + 1 :]))
    return np.array(sorted(retained), dtype=np.uint8), heap[0][0]


def _inertia(matrix, shift):
    """Use sparse LDLᵀ signs only after checking the symmetric factorization."""
    shifted = (matrix - shift * sparse.eye(matrix.shape[0])).tocsc()
    lu = splu(
        shifted,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True, "Equil": False},
    )
    pivots = lu.U.diagonal()
    mismatch = float(abs(lu.U - sparse.diags(pivots) @ lu.L.T).max())
    minimum = float(np.min(abs(pivots)))
    if not (
        np.array_equal(lu.perm_r, lu.perm_c)
        and np.isfinite(pivots).all()
        and minimum > 1e-10
        and mismatch < 1e-9
    ):
        raise ArithmeticError("unstable symmetric factorization")
    return dict(count=int((pivots < 0).sum()), min_pivot=minimum, disagreement=mismatch)


def counts(n, levels, tau, cuts, *, count, neighbors) -> dict[str, Any]:
    """Bound the number of levels strictly below every requested energy (eV)."""
    if not (2 <= n <= 24 and 2 <= levels <= 256 and 0 <= tau <= 1):
        raise ValueError("invalid finite oscillator model")
    if not len(cuts) or not np.isfinite(cuts).all():
        raise ValueError("expected finite spectral cuts")
    h, v, _ = local(n, levels)
    passive, floor = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), count, neighbors)
    rows = np.empty((len(passive), levels, n), dtype=np.uint8)
    rows[:, :, 0] = np.arange(levels)
    rows[:, :, 1:] = passive[:, None, :]
    a, exterior, coupling, drop = assemble(rows.reshape(-1, n), h, v, tau)
    if (exterior[:, 0] % 2).any():
        raise ArithmeticError("unexpected exterior edge on the diagonal surface")
    # The truncated operator drops small local terms. Allow their norm both
    # in C and when shifting the cuts back to the original operator.
    pad = drop + 1e-8
    upper_floor = np.linalg.eigvalsh(h[1, 1:])[:, 0].sum()
    active = np.diag(
        np.where(
            np.arange(levels) % 2,
            h[0, 0].diagonal() + floor - 0.46165,
            h[1, 0].diagonal() + upper_floor + 0.46165,
        )
    )
    limit = max(cuts) + 2 * pad
    c = active + tau * v - limit * np.eye(levels)
    gap = float(np.linalg.eigvalsh(c)[0])
    if gap <= 0:
        raise ArithmeticError("discarded space not separated at the highest cut")
    # Inverse monotonicity permits the same correction for every lower cut.
    beta = float(np.linalg.eigvalsh(np.linalg.solve(c, np.eye(levels))[::2, ::2])[-1])
    corrected = a - beta * (coupling.T @ coupling)
    results = []
    for cut in cuts:
        low = _inertia(a, cut - pad)
        high = _inertia(corrected, cut + pad)
        if high["count"] < low["count"]:
            raise ArithmeticError("inconsistent inertia bounds")
        results.append(dict(cut_eV=cut, lower=low, upper=high))
    return dict(dimension=a.shape[0], exterior_gap_eV=gap, beta=beta, pad_eV=pad, cuts=results)


def verify(ref, n, levels, index, radius, count, neighbors):
    """Recompute exterior residuals before applying the two-sided Temple bound."""
    if not (index > 0 and radius > 0 and np.isfinite(radius)):
        raise ValueError("expected an interior level and positive isolation radius")
    h, v, rotation = local(n, levels)
    with np.load(ref, allow_pickle=False) as data:
        if not np.allclose(rotation, data["rotation"], atol=1e-12, rtol=1e-12):
            raise ValueError("reference rotation mismatch")
        rows = data["rows"]
        q = data["amplitudes"]
        e = data["e"]
    if not (rows.shape == (len(q), n) and q.shape == (len(rows), 2) and len(e) == index + 2):
        raise ValueError("wrong CI shapes")
    if not np.allclose(q.T @ q, np.eye(2), atol=1e-10, rtol=0):
        raise ValueError("nonorthonormal reference")
    a, _, ext, drop = assemble(rows, h, v, 1.0)
    image = a @ q
    energy = (q * image).sum(0) / (q * q).sum(0)
    if not np.allclose(energy, e[[0, index]], atol=1e-9, rtol=0):
        raise ValueError("inconsistent energy in CI reference")
    radius_ev = radius * 1e-3
    error = np.hypot(np.linalg.norm(image - q * energy, axis=0), np.linalg.norm(ext @ q, axis=0))
    error = error / np.linalg.norm(q, axis=0) + drop
    cuts = [float(energy[1] + sign * radius_ev) for sign in (-1, 1)]
    spectral = counts(n, levels, 1.0, cuts, count=count, neighbors=neighbors)
    result: dict[str, Any] = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        n=n,
        levels=levels,
        index=index,
        reference=digest(ref),
        energy_eV=energy.tolist(),
        residual_meV=(1000 * error).tolist(),
        drop_eV=drop,
        spectral=spectral,
        status="unresolved",
    )
    if not all(
        r["lower"]["count"] == r["upper"]["count"] == index + j
        for j, r in enumerate(spectral["cuts"])
    ):
        return result
    gap = radius_ev - drop
    if error[1] >= gap:
        return result
    ground = ground_bounds(n, levels, 1.0, energy_upper=energy[0] + drop, rho_upper=error[0])
    ground_pad = drop + ground["energy_bias_upper_eV"]
    target_pad = drop + error[1] ** 2 / gap
    result.update(
        status="numerically_isolated",
        ground=ground,
        excited_infidelity_upper=float((error[1] / gap) ** 2),
        uncertainty_meV=[
            float(1000 * x) for x in (ground_pad, target_pad, ground_pad + target_pad)
        ],
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ref", type=Path)
    p.add_argument("n", type=int)
    p.add_argument("levels", type=int)
    p.add_argument("index", type=int)
    p.add_argument("--radius", type=float, required=True, help="half-width in meV")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--neighbors", type=int, required=True)
    print(json.dumps(verify(**vars(p.parse_args())), allow_nan=False))
