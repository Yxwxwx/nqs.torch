"""Evaluate the same custom Hamiltonian through portable and packed row providers."""

import torch

from nqs_torch import Q, exact, local_energy
from nqs_torch.hamiltonian import (
    Connections,
    PackedConnections,
    PackedRows,
    PreparedRows,
    prepare_rows,
)
from nqs_torch.hilbert import Space


class TransverseField:
    dtype = torch.float64

    def __init__(self, sites):
        self.sites = sites
        self.space = Space([(Q(), Q())] * sites)

    def row_data(self, x):
        diagonal = 0.25 * (1 - 2 * x).sum(dim=1, dtype=self.dtype)
        offsets = self.sites * torch.arange(len(x) + 1, device=x.device)
        values = x.new_full((len(x) * self.sites,), -1, dtype=self.dtype)
        return diagonal, offsets, values

    def connections(self, x):
        diagonal, offsets, values = self.row_data(x)
        flips = torch.eye(self.sites, dtype=x.dtype, device=x.device)
        targets = (x[:, None, :] ^ flips).reshape(-1, self.sites)
        return Connections(diagonal, offsets, targets, values)


@prepare_rows.register(TransverseField)
def prepare_field_rows(h, *, device, execution):
    if h.sites > 64:
        return None
    masks = 1 << torch.arange(h.sites, device=device)

    def evaluate(x):
        diagonal, offsets, values = h.row_data(x)
        centers = (x * masks).sum(dim=1)
        targets = (centers[:, None] ^ masks).flatten()
        return PackedRows(centers, PackedConnections(diagonal, offsets, targets, values), bits=1)

    return PreparedRows(evaluate, capacity=h.sites)


def log_psi(x):
    return 0.1 * x.sum(dim=1, dtype=torch.float64)


if __name__ == "__main__":
    h = TransverseField(sites=4)
    x = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
    reference = local_energy(h, log_psi, x, execution="torch")
    energy = local_energy(h, log_psi, x)
    torch.testing.assert_close(energy, reference)
    print("Local energies", energy.tolist())
    print("Ground energy", exact.diagonalize(h).eigenvalues.item())
