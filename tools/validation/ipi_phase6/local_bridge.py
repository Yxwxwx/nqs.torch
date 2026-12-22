"""Post-seal four-mode check in original oscillator coordinates, never used by transport."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from ..ipi_phase4.common import reference
from ..ipi_phase4.judge import compare
from .bath_ci import solve_sparse
from .frame_replay import restore
from .ledger import emit


def tensor_hamiltonian(levels):
    """Build the positive joint parity block directly on the four finite oscillators."""
    x = np.indices((levels,) * 4).reshape(4, -1).T
    side = x[:, 0] % 2
    w = np.array([0.09357, 0.074, 0.1273, 0.1568])
    force = np.array([[0, 0.1194, 0.2012, 0.0484], [0, -0.0964, 0.047, 0.1594]])
    h = sp.diags((x + 0.5) @ w + 0.46165 * (1 - 2 * side), format="csr")
    v = sp.csr_matrix(h.shape)
    for i in range(4):
        j = np.flatnonzero(x[:, i])
        c = force[side[j], i] if i else 0.1825
        part = sp.csr_matrix(
            (c * np.sqrt(0.5 * x[j, i]), (j, j - levels ** (3 - i))), shape=h.shape
        )
        if i:
            h += part + part.T
        else:
            v = part + part.T
    return x, h, v


def spectrum(h):
    e, q = solve_sparse(
        h, k=5, which="SA", v0=np.random.default_rng(8560).normal(size=h.shape[0]), tol=1e-12
    )
    if np.linalg.norm(h @ q - q * e, axis=0).max() > 1e-10:
        raise ArithmeticError("four-mode ED failed")
    return e, q


def bridge(base, levels):
    x, h, v = tensor_hamiltonian(levels)
    y = reference("pyra4").occ(28)
    ref, hop, s = reference("pyrazine").setup(28)
    intersect = (y < levels).all(1)
    ids = np.ravel_multi_index(y[intersect].T, (levels,) * 4)
    for a, b in ((h, ref), (v, hop)):
        if sp.linalg.norm(a.tocsr()[ids][:, ids] - b.tocsr()[intersect][:, intersect]) > 1e-11:
            raise ArithmeticError("operator mismatch on common configurations")
    data = np.load(base / "ed-pyra/28-1.0.npz")
    if (
        not np.array_equal(data["side"], s)
        or np.linalg.norm((ref + hop) @ data["u"] - data["u"] * data["e"]) > 1e-9
    ):
        raise ArithmeticError("inconsistent original frame archive")
    e, q = spectrum(h + v)
    for i, k in enumerate([0, 2]):
        row = dict(
            job=os.environ["SLURM_JOB_ID"],
            levels=levels,
            k=k,
            E_eV=e[k],
            gap=e[k] - e[0],
            S2=(q[x[:, 0] % 2 == 0, k] ** 2).sum(),
            condon=q[0, k] ** 2,
        )
        row.update(
            original_delta_meV=(e[k] - data["e"][k]) * 1000,
            original_F=(q[ids, k] @ data["u"][intersect, k]) ** 2,
            original_missing=1 - np.sum(data["u"][intersect, k] ** 2),
            box_missing=1 - np.sum(q[ids, k] ** 2),
        )
        ci = np.load(base / "ci4/15-1.0.npz")
        z = np.zeros((levels,) * 4)
        z[tuple(ci["rows"].T)] = ci["amplitudes"][:, i]
        for axis, u in enumerate(ci["rotation"]):
            z = np.moveaxis(np.tensordot(u, z, axes=([1], [axis])), 0, axis)
        psi = z.ravel()
        if abs(psi @ psi - 1) > 1e-11:
            raise ArithmeticError("CI normalization failed")
        row.update(
            vci_F=(psi @ q[:, k]) ** 2,
            vci_delta_meV=(ci["e"][k] - e[k]) * 1000,
            vci_residual_meV=np.linalg.norm((h + v) @ psi - ci["e"][k] * psi) * 1000,
        )
        yield row


@torch.no_grad()
def audit(folder):
    cfg, summary, seal, model, times, params = restore(folder)
    if (cfg["family"], cfg["n"], cfg["levels"]) != ("pyra", 4, 16):
        raise ValueError("local four-mode checkpoints only")
    k = {"plus0": 0, "nu1": 2}[cfg["target"]]
    x, h, v = tensor_hamiltonian(16)
    for t, theta in zip(times, params, strict=True):
        psi = torch.cat(
            [model.amplitude(r, theta) for r in torch.from_numpy(x).split(2048)]
        ).numpy()
        psi /= np.linalg.norm(psi)
        op = h + t * v
        e, q = spectrum(op)
        yield dict(
            job=os.environ["SLURM_JOB_ID"],
            train_job=summary["job"],
            seal=seal,
            tau=t,
            **compare(psi, op @ psi, e, q, k),
            S2=(psi[x[:, 0] % 2 == 0] ** 2).sum(),
            condon=psi[0] ** 2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--reference", action="store_true")
    args = p.parse_args()
    result = list(bridge(args.path, 16) if args.reference else audit(args.path))
    emit(args.out, result)
    print(json.dumps(result[-1], allow_nan=False))
