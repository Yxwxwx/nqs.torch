"""Optimize built-in wavefunctions on small Ising and Hubbard Hamiltonians."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import RBM, Jastrow, MultiSlater, Slater
from nqs_torch.vqs import FullSumState


def optimize(H, models):
    reference = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(f"Exact ground energy: {reference:+.8f}")
    for model in models:
        state = FullSumState(H.space, model, execution="torch")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        vmc = VMC(H, state=state, optimizer=optimizer)
        before = state.expect(H).real.item()
        vmc.run(n_steps=40)
        print(f"{type(model).__name__:12s} {before:+.8f} → {state.expect(H).real.item():+.8f}")


def main():
    torch.manual_seed(79)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(3)
    basis = [(driver.Q(), 2)]
    ops = {
        "": np.eye(2),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]]),
        "Z": np.diag([-1.0, 1.0]),
    }
    driver.ghamil = driver.get_custom_hamiltonian([basis] * 3, [ops] * 3)
    expr = driver.expr_builder().add_term("ZZ", [0, 1, 1, 2], -0.6)
    expr.add_term("X", [0, 1, 2], -1.0)
    ising = driver.get_hamiltonian(expr.finalize())
    print("Three-site transverse-field Ising chain")
    optimize(ising, (RBM(ising.space, alpha=2), Jastrow(ising.space)))

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(2, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0], [-1.0, 0.0]])
    g2 = np.zeros((2, 2, 2, 2))
    g2[0, 0, 0, 0] = g2[1, 1, 1, 1] = 2.0
    hubbard = driver.get_qc_hamiltonian(h1e=h1, g2e=g2)
    print("\nTwo-site Hubbard model")
    optimize(hubbard, (Slater(hubbard.space), MultiSlater(hubbard.space)))


if __name__ == "__main__":
    main()
