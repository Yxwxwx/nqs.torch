"""Opt-in model-space Rayleigh–Ritz refinement (ModelSpaceRefinement) for VMC and NES states.

    python examples/model_space_refinement.py

Demonstrates post-VMC readout on a 4-orbital, 4-electron singlet Hamiltonian (no PySCF required):
  1. Thin spin-complete CSF reference space ``SparseBasis.from_patterns``.
  2. Single-state ground-state refinement ``[T, f]`` (exact and non-enumerating MC).
  3. Multi-state refinement ``[T, F]`` and optional explicit anchor ``[T, Z0, F]``.
  4. Self-verifying SHA-256 checkpoint save and reload.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis
from nqs_torch.models import RefinedWavefunction, SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import FullSumState, MultiState


def build_h4_hamiltonian(seed: int = 17):
    rng = np.random.default_rng(seed)
    n = 4
    h1 = rng.normal(scale=0.35, size=(n, n))
    h1 = 0.5 * (h1 + h1.T) - np.diag([1.4, 1.1, 0.3, 0.1])
    raw = rng.normal(scale=0.12, size=(n, n, n, n))
    g2 = (
        raw
        + raw.transpose(1, 0, 2, 3)
        + raw.transpose(0, 1, 3, 2)
        + raw.transpose(1, 0, 3, 2)
        + raw.transpose(2, 3, 0, 1)
        + raw.transpose(3, 2, 0, 1)
        + raw.transpose(2, 3, 1, 0)
        + raw.transpose(3, 2, 1, 0)
    ) / 8.0
    drv = HamiltonianDriver()
    drv.set_symmetry_groups("U1Fermi", "U1")
    drv.initialize_system(n, target=drv.Q(4, 0))
    return drv.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.75)


def make_sannbf(space, seed: int) -> SpinAdaptedNNBF:
    torch.manual_seed(seed)
    return SpinAdaptedNNBF(
        space,
        two_s=0,
        two_sz=0,
        hidden_sizes=(16,),
        n_orbital_sets=1,
        spin_tree=Couple(Spin(2), Spin(2), 0),
        decomposition="fourier",
        representation="hole",
        dtype=torch.float64,
    )


def main() -> None:
    H = build_h4_hamiltonian(seed=17)

    # A. Construct a thin spin-complete CSF model space T.
    T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0], [2, 1, 1, 0]], two_s=0)
    refiner = ModelSpaceRefinement(
        H,
        reference=T,
        method="semistochastic",
        threshold=0.05,
        n_draws=64,
        n_centers_a=128,
        n_centers_v=128,
        n_centers_b=128,
        v_groups=8,
        b_groups=8,
        n_chains=16,
        n_discard=32,
    )

    # B. Single-state ground-state refinement [T, f] (exact small-space & MC).
    net = make_sannbf(H.space, seed=101)
    ground_ex = refiner.solve(FullSumState(H.space, net), seed=123)
    ground_mc = refiner.solve(net, seed=123, exact=False)
    print(
        f"[Single-state exact] selected={ground_ex.selected} status={ground_ex.status} "
        f"bare={ground_ex.a_fits['subspaces']['bare']['energies_Eh'][0]:.6f} -> "
        f"ref={ground_ex.a_fits['subspaces']['reference']['energies_Eh'][0]:.6f} Eh"
    )
    print(
        f"[Single-state MC   ] selected={ground_mc.selected} status={ground_mc.status} "
        f"reason={ground_mc.reason} "
        f"B_E={ground_mc.b_audit['candidates'][ground_mc.selected]['energies_Eh'][0]:.6f} Eh"
    )

    # C. Multi-state refinement [T, F] and optional explicit anchor [T, Z0, F].
    nes_state = MultiState(
        H.space,
        model=StateCollection([make_sannbf(H.space, s) for s in (201, 202, 203)]),
        sampling=ExactSum(),
    )
    multi = refiner.solve(nes_state, n_roots=3, seed=456, exact=True)
    e_multi = ", ".join(
        f"{e:.6f}" for e in multi.a_fits["subspaces"][multi.selected]["energies_Eh"]
    )
    print(f"[Multi-state T only] selected={multi.selected} status={multi.status} E=[{e_multi}] Eh")

    all_rows = H.space.index.unrank(torch.arange(int(H.space.index.dimension), dtype=torch.int64))
    z0_vals = torch.randn(10, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    Z0 = SparseBasis.from_arrays(H.space, all_rows[:10], z0_vals, orthonormalize=True)
    with_anchor = refiner.solve(nes_state, anchors=Z0, n_roots=3, seed=456, exact=True)
    e_anc = ", ".join(
        f"{e:.6f}" for e in with_anchor.a_fits["subspaces"][with_anchor.selected]["energies_Eh"]
    )
    print(
        f"[Multi-state + Z0  ] selected={with_anchor.selected} status={with_anchor.status} E=[{e_anc}] Eh"
    )

    # D. Self-verifying save and reload.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "refined_ground.pt"
        ground_mc.save(out)
        reloaded = RefinedWavefunction.load(out, H.space, network=copy.deepcopy(net), verify=True)
        diff = float(
            (ground_mc.state.amplitude(all_rows) - reloaded.amplitude(all_rows)).abs().max()
        )
        assert diff < 1e-13
        print(f"[Reload verified   ] digest={reloaded.deploy_digest()[:16]}... max_diff={diff:.2e}")


if __name__ == "__main__":
    main()
