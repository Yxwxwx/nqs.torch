"""Evaluate a user-defined neural backflow wavefunction on a molecular Hamiltonian."""

import argparse

import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.linalg import slogdet


class NeuralBackflow(nn.Module):
    """Sum two determinants of occupied rows in neural-backflow orbitals."""

    M: torch.Tensor
    W1: torch.Tensor
    b1: torch.Tensor
    W2: torch.Tensor
    orbitals: torch.Tensor

    def __init__(self, weights, *, spin=False):
        super().__init__()
        self.spin = spin
        for name in ("M", "W1", "b1", "W2"):
            self.register_buffer(name, torch.as_tensor(weights[name], dtype=torch.float64))
        _, modes, self.electrons = self.M.shape
        self.register_buffer("orbitals", torch.arange(modes))

    def forward(self, x):
        # Molecular site IDs 0, 1, 2, 3 pack the alpha and beta occupations.
        occupation = x if self.spin else torch.stack((x & 1, x >> 1), dim=-1).flatten(1)
        hidden = nn.functional.gelu(
            nn.functional.linear(2 * occupation.to(self.M.dtype) - 1, self.W1, self.b1)
        )
        matrices = self.M + (hidden @ self.W2.T).reshape(len(x), *self.M.shape)
        occupied = torch.where(occupation != 0, self.orbitals, len(self.orbitals))
        occupied = occupied.topk(self.electrons, dim=1, largest=False).values
        index = occupied[:, None, :, None].expand(-1, self.M.shape[0], -1, self.electrons)
        sign, logabs = slogdet(matrices.gather(2, index))

        # Sum signed determinants before taking the log, keeping nodes at -inf.
        scale = logabs.amax(dim=1, keepdim=True)
        scale = torch.where(scale == -torch.inf, 0, scale)
        amplitude = (sign * (logabs - scale).exp()).sum(1)
        phase = torch.pi * (amplitude < 0).to(amplitude.dtype)
        return torch.complex(scale.squeeze(1) + amplitude.abs().log(), phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # A. Define the integrals in Hartree and select the two-electron irrep-1 sector.
    h1e = np.array([[-1.1, 0.0, 0.0], [0.0, -0.7, -0.2], [0.0, -0.2, -0.47]])
    g2e = np.zeros(21)  # s8 packing for three spatial orbitals
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    Q = driver.Q
    driver.initialize_system(n_sites=3, target=Q(2, 0, 1), orb_sym=[0, 1, 1])
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=0.25)

    # B. Define an independent user wavefunction with fixed demonstration weights.
    rng = np.random.default_rng(144)
    weights = {
        "M": rng.normal(0, 0.5, (2, 6, 2)),
        "W1": rng.normal(0, 0.4, (5, 6)),
        "b1": rng.normal(0, 0.15, (5,)),
        "W2": rng.normal(0, 0.01, (24, 5)),
    }
    model = NeuralBackflow(weights).to(args.device)

    # C. Evaluate the local energy of each input configuration.
    x = torch.tensor([[1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], device=args.device)
    energies = local_energy(H, model, x)
    for state, energy in zip(x.tolist(), energies.tolist(), strict=True):
        print(f"{state}  E_loc = {energy:.12g} Eh")


if __name__ == "__main__":
    main()
