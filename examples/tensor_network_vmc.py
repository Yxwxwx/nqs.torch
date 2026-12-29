"""Jointly train a quimb MPS and a neural correlator on an open transverse-field chain.

    python examples/tensor_network_vmc.py

Requires ``pip install 'nqs-torch[tensor-network]'``. Combines a differentiable
``TensorNetworkWavefunction`` with a custom PyTorch ``nn.Module`` via ``ProductWavefunction``.
"""

import numpy as np
import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState


class Correlator(nn.Module):
    def __init__(self, length):
        super().__init__()
        output = nn.Linear(16, 2)
        self.net = nn.Sequential(nn.Linear(length, 16), nn.Tanh(), output).double()
        nn.init.zeros_(output.weight)
        assert output.bias is not None
        nn.init.zeros_(output.bias)

    def forward(self, x):
        modulus, phase = self.net(2 * x.double() - 1).unbind(1)
        return torch.complex(modulus, phase)


def main():
    torch.manual_seed(42)

    # A. Build an open 6-site transverse-field Ising Hamiltonian.
    length = 6
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(length)
    basis = [(driver.Q(), 2)]
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * length, [ops] * length)
    bonds = [j for i in range(length - 1) for j in (i, i + 1)]
    terms = driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(length), -1.0)
    H = driver.get_hamiltonian(terms.finalize())

    # B. Multiply a trainable quimb MPS by a zero-initialized neural correlator.
    mps = qtn.MPS_rand_state(length, 4, dtype="float64", seed=7)
    mps.apply_to_arrays(abs)  # Start with positive amplitudes for this sign-free Hamiltonian.
    sites = mps.site_inds
    assert sites is not None
    tn = TensorNetworkWavefunction(H.space, mps, site_inds=sites, trainable=True)
    model = ProductWavefunction(tn, Correlator(length))
    sampler = MetropolisSampler(H.space, n_chains=32, n_discard=4)
    state = MCState(sampler, model, n_samples=256, seed=42)
    vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
    step = vmc.run(10)

    # C. Compare the hybrid TN × NN energy with the exact ground-state eigenvalue.
    assert step is not None and step.statistics is not None
    exact = H.diagonalize(k=1, representation="dense").eigenvalues.item()
    print(
        f"Step {step.iteration}   TN×NN {step.energy.real:.8f} ± {step.statistics.standard_error:.3g}   "
        f"ED {exact:.8f}"
    )


if __name__ == "__main__":
    main()
