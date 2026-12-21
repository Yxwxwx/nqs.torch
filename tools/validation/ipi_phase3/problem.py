"""Construct the same electronic H(1) as the Born comparator, with a separate H(0)."""

import json
from pathlib import Path

import numpy as np
import torch

from nqs_torch.driver import IPICluster, MolecularPath
from nqs_torch.driver._ipi_centers import CenterPanels
from tools.validation.shifted_full import molecular_problem


def prepare(directory: Path, case: str):
    final, spec = molecular_problem(directory, case)
    side = json.loads((directory / f"{case}.path.json").read_text())
    if side["physical_sha"] != spec["npz_sha256"] or side["order"] != "native":
        raise ValueError("misaligned orbitals")
    ne, ms = spec["n_electrons"], spec["two_sz"]
    with np.load(directory / f"{case}.npz", allow_pickle=False) as src:
        path = MolecularPath(
            eps=side["eps"],
            ne=((ne + ms) // 2, (ne - ms) // 2),
            c0=side["c0"],
            h1e=src["h1e"],
            g2e=src["g2e"],
            ecore=float(src["ecore"]),
        )
    roots = tuple(range(1, spec["n_states"]))
    support = (
        path.prepare(IPICluster(path.first_shell(), roots)) if case == "O2" else path.coupled(roots)
    )
    for got, want in zip(
        path(1.0).connections(support.core), final.connections(support.core), strict=True
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    return support, spec


def build(support, spec, seed, n, device, guard=512, *, groups=None):
    measure = support.sampling(n, first=n - len(support.core) - max(1, n // 8), capacity=4096)
    measure = CenterPanels.create(support, measure, groups, device)
    shape = spec["ansatz"]
    return support.driver(
        measure,
        seed=seed,
        device=device,
        shared=False,
        width=shape["hidden_sizes"][0],
        sets=shape["n_orbital_sets"],
        lift="sampled_ket",
        guard_rows=guard,
        guard_ridge_rel=0.03,
        floor=0.0001,
        rcond=1e-3,
    )
