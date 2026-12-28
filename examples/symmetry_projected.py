"""Project a 2x3 periodic Hubbard wavefunction onto 1D lattice momentum irreps.

    python examples/symmetry_projected.py

Demonstrates:
  1. Coherent C3 translation projection (k = 0 and complex k = 2*pi/3) with exact SZ fermionic signs.
  2. Sector weight w_chi, projected energy, and independent exterior-sign covariance verification.
  3. SHA-256 verified checkpoint save and reload.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import projected_energy_diagnostic
from nqs_torch.lattice import grid_bonds
from nqs_torch.models import SpinAdaptedNNBF, SymmetryProjected
from nqs_torch.models.spin import Couple, Spin


def build_hubbard_2x3(t: float = 1.0, u: float = 4.0):
    shape = (2, 3)
    n_sites = 6
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    Q = drv.Q
    drv.initialize_system(n_sites=n_sites, target=Q(6, 0))
    basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
    up = np.zeros((4, 4))
    down = np.zeros((4, 4))
    up[1, 0] = up[3, 2] = down[2, 0] = 1.0
    down[3, 1] = -1.0
    ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T, "N": np.diag([0, 0, 0, 1])}
    drv.ghamil = drv.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)
    bonds = grid_bonds(shape, periodic=True)
    directed = np.concatenate((bonds, bonds[:, ::-1]))
    terms = drv.expr_builder()
    terms.add_term("cd", directed, -t)
    terms.add_term("CD", directed, -t)
    terms.add_term("N", range(n_sites), u)
    return drv.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))


def make_sannbf(space) -> SpinAdaptedNNBF:
    return SpinAdaptedNNBF(
        space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(12,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(3), Spin(3), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )


def sz_permutation_signs(y: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Independent fermionic permutation sign (-1)^{# single-occupancy site inversions}."""
    singly = ((y == 1) | (y == 2)).to(torch.int64)
    idx = torch.arange(len(perm), device=y.device)
    inv = ((idx[:, None] < idx[None, :]) & (perm[:, None] > perm[None, :])).to(torch.int64)
    inversions = torch.einsum("bi,ij,bj->b", singly, inv, singly)
    return torch.where(
        (inversions & 1) == 0,
        torch.ones(len(y), dtype=torch.float64, device=y.device),
        -torch.ones(len(y), dtype=torch.float64, device=y.device),
    )


def main() -> None:
    # A. Build the 2x3 half-filled periodic Hubbard Hamiltonian and bare singlet SA-NNBF.
    torch.manual_seed(17)
    H = build_hubbard_2x3()
    all_x = H.space.index.unrank(torch.arange(H.space.index.dimension, dtype=torch.int64))
    model = make_sannbf(H.space)

    perms_c3 = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [1, 2, 0, 4, 5, 3],
            [2, 0, 1, 5, 3, 4],
        ],
        dtype=torch.int64,
    )

    bare_diag = projected_energy_diagnostic(
        H, SymmetryProjected(model, permutations=[[0, 1, 2, 3, 4, 5]], layout="sz"), exact=True
    )
    print(f"[Bare 2x3 Hubbard] E = {bare_diag['energy_Eh']:.6f} t (dim={len(all_x)})")

    # B. Project onto k = 0 and complex k = 2*pi/3 and check U_1 (P f) == chi[1] (P f).
    for k_idx, label in ((0, "k=0"), (1, "k=2pi/3")):
        t0 = perf_counter()
        chi = torch.exp((2j * np.pi * k_idx / 3.0) * torch.arange(3, dtype=torch.float64))
        proj = SymmetryProjected(
            model, permutations=perms_c3, characters=chi, layout="sz", group_chunk_size=2
        )
        diag = projected_energy_diagnostic(H, proj, commuting=True, exact=True)
        amp = proj.amplitude(all_x)
        y1 = all_x[:, perms_c3[1]]
        s1 = sz_permutation_signs(y1, perms_c3[1])
        cov_err = float((s1 * proj.amplitude(y1) - chi[1] * amp).abs().max().item())
        dt = perf_counter() - t0
        print(
            f"[Projected {label:7s}] w_chi={diag['w_chi']:.5f} E={diag['energy_Eh']:.6f} t "
            f"cov_err={cov_err:.2e} cross_den_diff={diag['cross_den_diff']:.2e} ({dt:.3f}s)"
        )

    # C. Save and reload with SHA-256 deploy_digest verification.
    chi1 = torch.exp((2j * np.pi / 3.0) * torch.arange(3, dtype=torch.float64))
    proj1 = SymmetryProjected(model, permutations=perms_c3, characters=chi1, layout="sz")
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "sym_hubbard.pt"
        proj1.save(ckpt)
        reloaded = SymmetryProjected.load(
            ckpt, model=lambda: make_sannbf(H.space), space=H.space, verify=True
        )
        diff = float((proj1.amplitude(all_x) - reloaded.amplitude(all_x)).abs().max().item())
        print(f"[Reload verified   ] digest={reloaded.deploy_digest()[:16]}... max_diff={diff:.2e}")


if __name__ == "__main__":
    main()
