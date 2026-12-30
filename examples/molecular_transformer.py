"""Train a four-state molecular Transformer at fixed electron number and spin projection.

    python examples/molecular_transformer.py

Uses a causal four-state spatial-orbital Transformer (0=empty, 1=alpha, 2=beta, 3=double)
paired with a separate full-configuration ``MLPPhase`` network and exact suffix symmetry
masking, then compares the VMC energy against exact diagonalization.
"""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import MLPPhase, Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState


def main():
    torch.manual_seed(6151)

    # A. Build a half-filled 4-orbital Hubbard chain in chemist integral order.
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    hopping = -np.diag(np.ones(3), 1)
    repulsion = np.zeros((4,) * 4)
    i = np.arange(4)
    repulsion[i, i, i, i] = 4.0
    H = driver.get_qc_hamiltonian(h1e=hopping + hopping.T, g2e=repulsion, ecore=0.0)

    # B. Pair a 4-head causal Transformer with a global MLPPhase network and tree sampling.
    phase = MLPPhase(H.space.dims, hidden_sizes=(32,) * 4, activation="relu")
    model = Transformer(
        H.space, d_model=32, n_layers=2, n_heads=4, dim_feedforward=128, phase_model=phase
    )
    sampler = AutoregressiveSampler(H.space, method="tree")
    state = MCState(sampler, model, n_samples=1024, seed=7151)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
    loop = VMC(H, state=state, optimizer=opt)

    # C. Run 10 VMC updates and compare against the exact sector ground-state energy.
    for _ in range(10):
        step = loop.step()
        print(f"Step {step.iteration:2d}   VMC energy {step.energy.real:+.8f} t")
    exact = H.diagonalize(k=1, representation="dense").eigenvalues[0].item()
    print(f"Exact sector minimum   {exact:+.8f} t")


if __name__ == "__main__":
    main()
