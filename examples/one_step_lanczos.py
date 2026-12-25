"""Standalone CPU demonstration of OneStepLanczos on a small fermionic system.

Demonstrates:
  1. Exact FullSum one-step Lanczos refinement (returning a deterministic LanczosWavefunction)
  2. Non-enumerating MC centers + exact row action with strict A/V/B isolation
  3. SHA-256 verified save/load and parity verification
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import LanczosWavefunction, OneStepLanczos
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin


def build_h4_ring():
    """Build a small 4-orbital spinful fermionic Hamiltonian (dim=36)."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 4))
    h1 = 0.5 * (a + a.T)
    g2 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        g2[i, i, i, i] = 0.5
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(4, target=drv.Q(4, 0))
    return drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=-1.0)


def main() -> None:
    torch.manual_seed(11)
    H = build_h4_ring()
    model = SpinAdaptedNNBF(
        H.space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(8,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )

    # 1. Exact full-sector reference
    ex_solver = OneStepLanczos(H, method="exact", chunk_size=128)
    ex_out = ex_solver.solve(model, seed=101, exact=True)
    print(
        f"[Exact] selected={ex_out.selected} status={ex_out.status} "
        f"bare={ex_out.bare_energy_Eh:.6f} -> lanczos={ex_out.candidate_energy_Eh:.6f} Eh "
        f"(gain={1000.0 * (ex_out.bare_energy_Eh - ex_out.candidate_energy_Eh):+.3f} mEh)"
    )

    # 2. Non-enumerating MC centers + exact row action (strict A / V / B)
    mc_solver = OneStepLanczos(
        H,
        method="exact",
        chunk_size=128,
        n_centers_a=256,
        n_centers_v=512,
        n_centers_b=512,
        v_groups=8,
        b_groups=8,
        n_chains=4,
        n_discard=64,
        thin=4,
        max_group_mass=0.35,
        max_rhat=1.20,
        min_bulk_ess=32.0,
        min_tail_ess=16.0,
    )
    mc_out = mc_solver.solve(model, seed=202, exact=False)
    print(
        f"[MC   ] selected={mc_out.selected} status={mc_out.status} reason={mc_out.reason} "
        f"B_bare={mc_out.bare_energy_Eh:.6f} -> B_cand={mc_out.candidate_energy_Eh:.6f} Eh"
    )

    # 3. SHA-256 verified save & reload
    all_x = H.space.index.unrank(torch.arange(H.space.index.dimension, dtype=torch.int64))
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "lanczos_h4.pt"
        ex_out.save(ckpt)
        reloaded = LanczosWavefunction.load(
            ckpt,
            H=H,
            model=lambda: SpinAdaptedNNBF(
                H.space,
                two_s=0,
                two_sz=0,
                hidden_sizes=(8,),
                n_orbital_sets=1,
                spin_tree=Couple(Spin(2), Spin(2), 0),
                decomposition="fourier",
                representation="hole",
                dtype=torch.float64,
            ),
            verify=True,
        )
        max_diff = float(
            (ex_out.state.amplitude(all_x) - reloaded.amplitude(all_x)).abs().max().item()
        )
        print(f"[Reload] digest={reloaded.deploy_digest()[:16]}... max_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
