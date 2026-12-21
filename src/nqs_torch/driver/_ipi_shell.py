"""Highest-weight configuration functions in complete independent-particle shells."""

from hashlib import sha256

import torch


def _levels(eps, ne, count):
    """Retain the lowest distinct subset sums at each particle count."""

    def distinct(values):
        kept = []
        for value in sorted(values):
            if not kept or value - kept[-1] > 1e-9:
                kept.append(value)
                if len(kept) == count:
                    break
        return kept

    sums = [[0.0]] + [[] for _ in range(max(ne))]
    for level in sorted(eps):
        for k in range(len(sums) - 1, 0, -1):
            sums[k] = distinct(sums[k] + [x + level for x in sums[k - 1]])
    return distinct([x + y for x in sums[ne[0]] for y in sums[ne[1]]])


def _highest_weight(rows):
    # Interleaved spin orbitals give a positive sign for every on-site S+.
    raised = {}
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            if value == 2:
                partner = row[:j] + (1,) + row[j + 1 :]
                raised.setdefault(partner, []).append(i)
    if not raised:
        return torch.eye(len(rows), dtype=torch.float64)
    mat = torch.zeros((len(raised), len(rows)), dtype=torch.float64)
    for j, columns in enumerate(raised.values()):
        mat[j, columns] = 1
    _, s, vh = torch.linalg.svd(mat, full_matrices=True)
    return vh[int((s > 1e-9).sum()) :].T


def coupled_support(path, roots):
    """Resolve each shell separately and remove the whole retained block from its response."""
    from ._ipi_path import IPICluster, IPISupport, _ranked_groups, _shell, _shell_mixing

    if not roots or tuple(sorted(set(roots))) != roots or roots[0] < 0:
        raise ValueError("expected increasing nonnegative same-spin ordinals")
    shells = []
    anchors = []
    for value in _levels(path.eps, path.ne, roots[-1] + 2):
        lower, rows = _shell(path.eps, sum(path.ne), path.ms, value, coupled=True)
        if lower > roots[-1]:
            break
        basis = _highest_weight(rows)
        which = [k - lower for k in roots if lower <= k < lower + basis.shape[1]]
        if which:
            shells.append((len(anchors), value + path.c0, lower, basis, which))
            anchors.extend(rows)
    if sum(len(s[-1]) for s in shells) != len(roots):
        raise ValueError("anchor_unresolved: missing coupled shell")
    core = torch.tensor(anchors, dtype=torch.long)
    target = IPICluster(tuple(anchors), roots)
    states, v, loc, edges = path._source(core, torch.eye(len(core), dtype=torch.float64))
    q0 = v.new_zeros((len(core), len(roots)))
    first_order = v.new_zeros((len(states), len(roots)))
    info = []
    slopes = []
    energies = []
    start = 0
    for offset, energy, lower, basis, which in shells:
        rows = slice(offset, offset + len(basis))
        cols = slice(start, start + len(which))
        small = basis.mH @ v[loc[rows], rows] @ basis
        s, u = torch.linalg.eigh(small)
        u = basis @ u
        q0[rows, cols] = u[:, which]
        slopes.extend(s[which].tolist())
        energies.extend([energy] * len(which))
        denom = energy - path.diagonal(states)
        denom[loc[rows]] = 1.0
        if (denom.abs() <= 1e-9).any():
            raise ValueError("anchor_unresolved: omitted spin partner")
        external = v[:, rows] @ u[:, which] / denom[:, None]
        external[loc[rows]] = 0
        external[loc[rows]] = _shell_mixing(v[:, rows], u, s, which, external)
        first_order[:, cols] = external
        info.append(
            dict(lower=lower, energy=energy, slopes=s.tolist(), which=which, rows=len(basis))
        )
        start += len(which)
    first_order[loc] -= q0 @ (q0.mH @ first_order[loc])
    r = v @ q0
    r[loc] -= q0 @ (q0.mH @ r[loc])
    ranked = _ranked_groups(states, r)
    first = ranked[:4096]
    identity = sha256(
        path.fingerprint.encode() + repr((target, first, info)).encode() + q0.numpy().tobytes()
    )
    metadata = dict(
        sha256=identity.hexdigest(),
        lower=roots[0],
        shells=info,
        energies=energies,
        slopes=slopes,
        first_groups=len(first),
        first_kets=len(states),
        first_edges=edges,
    )
    return IPISupport(
        path,
        target,
        core,
        q0,
        torch.tensor(slopes, dtype=torch.float64),
        first,
        [],
        set(map(tuple, states.tolist())),
        states,
        first_order,
        metadata,
    )
