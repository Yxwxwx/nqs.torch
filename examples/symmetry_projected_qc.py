"""Quantum-chemistry point-group and spin-flip projections with SymmetryProjected.

    python examples/symmetry_projected_qc.py

Uses fixed minimal-basis H₂ (STO-3G, R = 1.4 Bohr) integrals (no PySCF required) to show:
  1. H₂ canonical MO (g, u) pure-diagonal orbital-phase projection and AbelianPG equivalence.
  2. H₂ localized-orbital inversion permutation on the rotated localized-orbital Hamiltonian.
  3. Discrete Sz = 0 spin-flip projection (F = -1 singlet vs F = +1 triplet for N_e = 2).
  4. Projected energies and sector weights via ``projected_energy_diagnostic``.
"""

from __future__ import annotations

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import projected_energy_diagnostic
from nqs_torch.models import NNBF, SymmetryProjected


def _h2_canonical_integrals() -> tuple[np.ndarray, np.ndarray, float]:
    """Fixed H2 STO-3G (R = 1.4 Bohr) canonical (g, u) MO chemist integrals (in Eh)."""
    ecore = 0.7151043390810812
    h1 = np.array(
        [
            [-1.2533097866459773, 0.0],
            [0.0, -0.4750688487721778],
        ],
        dtype=np.float64,
    )
    g2 = np.zeros((2, 2, 2, 2), dtype=np.float64)
    g2[0, 0, 0, 0] = 0.6744931662114957
    g2[1, 1, 1, 1] = 0.6973970584632666
    g2[0, 0, 1, 1] = g2[1, 1, 0, 0] = 0.6634721013155718
    g2[0, 1, 0, 1] = g2[1, 0, 1, 0] = g2[0, 1, 1, 0] = g2[1, 0, 0, 1] = 0.1812888082114961
    return h1, g2, ecore


def _rotate_integrals(
    h1: np.ndarray, g2: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transform chemist integrals by orthogonal orbital rotation U (new = old @ U)."""
    h1_rot = u.T @ h1 @ u
    g2_rot = np.einsum("pa,qb,rc,sd,pqrs->abcd", u, u, u, u, g2, optimize=True)
    return h1_rot, g2_rot


def _build_h2_hamiltonian(h1: np.ndarray, g2: np.ndarray, ecore: float):
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    Q = drv.Q
    drv.initialize_system(n_sites=2, target=Q(2, 0))
    return drv.get_qc_hamiltonian(
        h1e=h1,
        g2e=g2,
        ecore=ecore,
        orbital_layout="spatial",
        orbital_charges=[Q(1, s) for _ in range(2) for s in (1, -1)],
        integral_layout="general_s1",
    )


def main() -> None:
    torch.manual_seed(7)
    h1_mo, g2_mo, ecore = _h2_canonical_integrals()
    H_mo = _build_h2_hamiltonian(h1_mo, g2_mo, ecore)

    # Localized left/right orbitals: |L> = (|g> + |u>)/sqrt(2), |R> = (|g> - |u>)/sqrt(2)
    rot = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0)
    h1_loc, g2_loc = _rotate_integrals(h1_mo, g2_mo, rot)
    H_loc = _build_h2_hamiltonian(h1_loc, g2_loc, ecore)

    # Verify both bases represent the exact same physical spectrum before neural projection.
    spec_diff = float(
        (
            H_mo.diagonalize(k=4, representation="dense").eigenvalues
            - H_loc.diagonalize(k=4, representation="dense").eigenvalues
        )
        .abs()
        .max()
        .item()
    )
    assert spec_diff < 1e-12

    model_mo = NNBF(H_mo.space, hidden_sizes=(8,), dtype=torch.float64)
    model_loc = NNBF(H_loc.space, hidden_sizes=(8,), dtype=torch.float64)

    # 1. Canonical MO (g, u): pure-diagonal Ci orbital-phase projection == AbelianPG([0, 1])
    proj_g = SymmetryProjected(
        model_mo,
        permutations=[[0, 1], [0, 1]],
        orbital_phases=[[1.0, 1.0], [1.0, -1.0]],
        characters=[1.0, 1.0],
        layout="sz",
    )
    proj_g_ab = SymmetryProjected.from_abelian_irreps(
        model_mo, orbital_irreps=[0, 1], target_irrep=0, layout="sz"
    )
    all_x = H_mo.space.index.unrank(torch.arange(H_mo.space.index.dimension, dtype=torch.int64))
    ab_diff = float((proj_g.amplitude(all_x) - proj_g_ab.amplitude(all_x)).abs().max().item())

    diag_g = projected_energy_diagnostic(H_mo, proj_g, commuting=True, exact=True)
    proj_u = SymmetryProjected.from_abelian_irreps(
        model_mo, orbital_irreps=[0, 1], target_irrep=1, layout="sz"
    )
    diag_u = projected_energy_diagnostic(H_mo, proj_u, commuting=True, exact=True)
    print(
        f"[Canonical MO Ci] gerade: w={diag_g['w_chi']:.4f} E={diag_g['energy_Eh']:.6f} Eh "
        f"(AbelianPG diff={ab_diff:.2e})"
    )
    print(f"[Canonical MO Ci] ungerade: w={diag_u['w_chi']:.4f} E={diag_u['energy_Eh']:.6f} Eh")

    # 2. Localized orbitals: inversion acts as spatial orbital swap [1, 0]
    proj_loc_g = SymmetryProjected(
        model_loc, permutations=[[0, 1], [1, 0]], characters=[1.0, 1.0], layout="sz"
    )
    proj_loc_u = SymmetryProjected(
        model_loc, permutations=[[0, 1], [1, 0]], characters=[1.0, -1.0], layout="sz"
    )
    d_loc_g = projected_energy_diagnostic(H_loc, proj_loc_g, commuting=True, exact=True)
    d_loc_u = projected_energy_diagnostic(H_loc, proj_loc_u, commuting=True, exact=True)
    print(f"[Localized swap ] gerade: w={d_loc_g['w_chi']:.4f} E={d_loc_g['energy_Eh']:.6f} Eh")
    print(f"[Localized swap ] ungerade: w={d_loc_u['w_chi']:.4f} E={d_loc_u['energy_Eh']:.6f} Eh")

    # 3. Discrete Sz=0 spin-flip: for N_e=2, F = -1 selects S=0 singlet, F = +1 selects S=1 triplet
    proj_sing = SymmetryProjected.from_spin_flip(model_mo, parity=-1)
    proj_trip = SymmetryProjected.from_spin_flip(model_mo, parity=+1)
    d_sing = projected_energy_diagnostic(H_mo, proj_sing, commuting=True, exact=True)
    d_trip = projected_energy_diagnostic(H_mo, proj_trip, commuting=True, exact=True)
    print(
        f"[Spin-flip Ms=0 ] singlet (F=-1): w={d_sing['w_chi']:.4f} E={d_sing['energy_Eh']:.6f} Eh"
    )
    print(
        f"[Spin-flip Ms=0 ] triplet (F=+1): w={d_trip['w_chi']:.4f} E={d_trip['energy_Eh']:.6f} Eh"
    )


if __name__ == "__main__":
    main()
