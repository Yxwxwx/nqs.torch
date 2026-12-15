"""Frozen occupied space reduction for canonical real ROHF orbitals, in parent order."""

from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np
import torch

from nqs_torch import HamiltonianDriver


def frozen_potential(h, g, filled):
    """Return the frozen closed-shell field and electronic constant in chemist order."""
    v = np.zeros_like(h)
    for i in filled:
        v += 2 * g[:, :, i, i] - g[:, i, i, :]
    return v, float((2 * h + v).diagonal()[list(filled)].sum())


def active_space(parent, active):
    """Extract an electron CAS without recomputing or rephasing orbitals."""
    h = parent["h1e"]
    n = len(h)
    occ = parent["mo_occ"]
    order = list(active)
    if (
        h.shape != (n, n)
        or occ.shape != (n,)
        or not np.isfinite(h).all()
        or not np.isrealobj(h)
        or not np.isrealobj(parent["g2e"])
        or order != sorted(set(order))
        or not order
        or order[0] < 0
        or order[-1] >= n
        or not np.isin(occ, [0, 1, 2]).all()
    ):
        raise ValueError("invalid canonical orbital list")
    outside = sorted(set(range(n)) - set(order))
    if any(occ[i] == 1 for i in outside):
        raise ValueError("singly occupied orbital removed")
    filled = [i for i in outside if occ[i] == 2]

    def pair(i, j):
        u = np.maximum(i, j)
        return u * (u + 1) // 2 + np.minimum(i, j)

    p = pair(*np.indices((n, n)))
    g = parent["g2e"][pair(p[:, :, None, None], p[None, None, :, :])]
    field, constant = frozen_potential(h, g, filled)
    return dict(
        h=(h + field)[np.ix_(order, order)],
        g=g[np.ix_(*([order] * 4))],
        core=float(parent["ecore"]) + constant,
        orb=np.zeros(len(order), dtype=np.int64),
        ne=int(occ[order].sum()),
        ms2=int((occ == 1).sum()),
        occ=occ[order],
        coeff=parent["mo_coeff"][:, order],
        mo=parent["mo_energy"][order],
        order=np.asarray(order),
    )


def orbital_hash(a):
    return hashlib.sha256(
        a["order"].tobytes() + a["coeff"].tobytes() + a["occ"].tobytes()
    ).hexdigest()


def electron_problem(a, *, two_s, order_sha, hf_energy):
    n = len(a["occ"])
    ne, ms = int(a["ne"]), int(a["ms2"])
    if (
        not np.isfinite(hf_energy)
        or not np.isin(a["occ"], [0, 1, 2]).all()
        or not two_s == ms == int((a["occ"] == 1).sum())
        or ne != int(a["occ"].sum())
        or np.any(a["orb"])
        or orbital_hash(a) != order_sha
        or a["coeff"].shape[1] != n
        or not all(np.isrealobj(v) and np.isfinite(v).all() for v in a.values())
    ):
        raise ValueError("incompatible C1 orbital frame or high-spin sector")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(ne, ms))
    h = driver.get_qc_hamiltonian(h1e=a["h"], g2e=a["g"], ecore=float(a["core"]))
    start = bytes(3 if i == 2 else int(i) for i in a["occ"])
    hf = torch.tensor([list(start)], dtype=torch.long)
    h.space.check(hf)
    if abs(float(h.connections(hf)[0][0]) - hf_energy) > 1e-9:
        raise ValueError("incorrect core or ROHF energy")
    return h, start


def excitation_seeds(start, degree=1):
    """Spin-conserving singles or doubles before spin-complete closure."""
    if degree not in (1, 2):
        raise ValueError("choose singles or singles and doubles")
    filled = [i for i in range(2 * len(start)) if start[i // 2] & (1 << (i % 2))]
    empty = sorted(set(range(2 * len(start))) - set(filled))
    rows = [start]
    for k in range(1, degree + 1):
        for src in combinations(filled, k):
            for dst in combinations(empty, k):
                if sum(i % 2 for i in src) != sum(i % 2 for i in dst):
                    continue
                row = bytearray(start)
                for i in src + dst:
                    row[i // 2] ^= 1 << (i % 2)
                rows.append(bytes(row))
    return sorted(rows)


def _projection(p):
    return dict(status=p.status, history=p.history, cost=p.costs)


def guarded_target(h, hf, k, budget, *, two_s, protected_budget=None):
    """Empirical intersection check for a fixed ordinal in a high-spin electron basis.

    Both CI searches share the same input and their residuals are diagnostics,
    not certified eigenvalue enclosures.
    """
    from _st_ground import solve_ground
    from _st_policy import Guard
    from _st_prior import TargetRequest, resolve
    from _st_tracking import principal
    from _st_witness import Witness

    if k < 1 or h.space.fermion_layout[2] != two_s:
        raise ValueError("expected a positive ordinal and highest-weight sector")
    initial = excitation_seeds(hf)
    project = solve_ground(h, budget, initial=initial, two_s=two_s, joint_root=k, tolerance=1e-5)
    if protected_budget is None:
        independent = resolve(
            h, TargetRequest(root=k), initial, budget, method="sci_norm", two_s=two_s, early=False
        )
    else:
        from _st_location import project_roots

        independent = project_roots(h, initial, k, two_s, protected_budget, "protected")
    rec: dict = dict(
        first=_projection(project), second=_projection(independent), status="window_unresolved"
    )
    if project.status != "stopped_candidate" or independent.status not in (
        "ready",
        "no_independent_columns",
    ):
        return rec, None
    if project.vectors is None or independent.vectors is None:
        return rec, None
    if min(project.vectors.shape[1], independent.vectors.shape[1]) <= k + 1:
        return rec, None
    labels = project.history[-1]["roots"]
    lo, mid, hi = [project.history[-1]["levels"][labels.index(j)] for j in (k - 1, k, k + 1)]
    gap = mid - lo
    from _st_location import local_evidence, spaces

    union, x, y = spaces(project, independent, k)
    # Probe every lower direction, including degenerate partners. Both are low-budget CI.
    match = principal(x[:, :k], y[:, :k])
    overlap = float(abs(x[:, k] @ y[:, k]) ** 2)
    rec.update(lower=match, overlap=overlap)
    if protected_budget is not None:
        # A common low-root omission cannot be excluded by agreement alone.
        # Permit a diagnostic window without promoting the ordinal witness.
        evidence = local_evidence(x, y, k)
        rec["protected"] = evidence
        if not evidence.get("geometric_match"):
            return rec, None
    if match["ranks"] != [k, k] or min(match["cosines"]) < 0.9 or overlap < 0.9:
        return rec, None
    estimates = []
    for p in (project, independent):
        last = p.history[-1]
        ids = last.get("roots", list(range(len(last["levels"]))))
        vals = np.array([last["levels"][ids.index(j)] for j in (k - 1, k, k + 1)])
        sig = np.array([last["sigma"][ids.index(j)] for j in (k - 1, k, k + 1)])
        estimates.append((vals, sig))
    lower = np.min([v - 2 * s for v, s in estimates], axis=0)
    upper = np.max([v + 2 * s for v, s in estimates], axis=0)
    guard = Guard(float(upper[0]), float(lower[1]), max(0.05 * gap, 1e-8))
    interval = guard.interval()
    rec.update(lower_Eh=lower.tolist(), upper_Eh=upper.tolist(), interval=interval)
    if not interval or upper[1] + 2 * guard.pad >= lower[2]:
        return rec, None

    def col(m, j):
        return dict(zip(union, m[:, j].tolist(), strict=True))

    rec.update(status="ready", omega=sum(interval) / 2, gap=gap)
    return rec, Witness(
        guard,
        gap,
        mid,
        col(x, k),
        protected_budget is None,
        False,
        col(y, k),
        tuple((float(v[0]), float(v[1]), float(s[1])) for v, s in estimates),
        (col(y, k - 1), col(y, k + 1)),
    )
