"""Use a common spatial basis and compare exact and fitted singlet backflow."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from nqs_torch.vqs import FullSumState


def main():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2 = np.zeros((3,) * 4)
    sites = np.arange(3)
    g2[sites, sites, sites, sites] = 2.0
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2)
    reference = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(f"Three-site Hubbard chain, exact ground energy {reference:+.8f}")

    singlet = Couple(Spin(1), Spin(1), two_s=0)
    for method in ("fourier", "projected_cp"):
        plan = prepare_spin_expansion(2, two_s=0, two_sz=0, spin_tree=singlet, decomposition=method)
        torch.manual_seed(13)
        model = SpinAdaptedNNBF(
            H.space, two_s=0, decomposition=method, spin_expansion=plan, hidden_sizes=(8,)
        )
        state = FullSumState(H.space, model)
        vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.015))
        before = state.expect(H).real.item()
        vmc.run(n_steps=60)
        print(
            f"{method:12s} terms={model.n_spin_terms} spin loss={model.spin_loss:.3g} "
            f"energy {before:+.8f} → {state.expect(H).real.item():+.8f}"
        )


if __name__ == "__main__":
    main()
