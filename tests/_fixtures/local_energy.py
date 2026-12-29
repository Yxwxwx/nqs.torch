"""Small Hamiltonians and independent RNGs for local-energy tests."""

from typing import TypedDict

import numpy as np
import torch

from nqs_torch import HamiltonianDriver


def one_site(matrix):
    # Repeated cyclic factors do not identify a spin, molecule, or electron number.
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("Z3", "Z3", "U1")
    q = driver.Q(1, 2, 1)
    driver.initialize_system(1, target=q)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(q, len(matrix))]], [{"": np.eye(len(matrix)), "A": matrix}]
    )
    return driver.get_hamiltonian(driver.expr_builder().add_term("A", [0], 1).finalize())


def constant_log(x):
    return torch.zeros(len(x), device=x.device, dtype=torch.float64)


def rng(seed=17, device: str | torch.device = "cpu"):
    return torch.Generator(device=device).manual_seed(seed)


def rhf(n, h1, g2, *, sector=None, labels=None):
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1", *(() if labels is None else ("AbelianPG",)))
    d.initialize_system(n, sector={0: n, 1: 0} if sector is None else sector, orb_sym=labels)
    return d.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.65)


class _Options(TypedDict, total=False):
    method: str
    n_draws: int
    execution: str
    threshold: float
    chunk_size: int
