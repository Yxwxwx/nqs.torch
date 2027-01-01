"""Independent creation-string and integral checks for the adjacent Kramers gauge."""

from itertools import combinations

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import Q, Space
from nqs_torch.kramers import check_kramers_hamiltonian, time_reverse
from nqs_torch.models import KramersAdaptedNNBF


def _qc(h, g, electrons=3):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(len(h), target=driver.Q(electrons))
    return driver.get_qc_hamiltonian(h1e=h, g2e=g)


def test_creation_string_phases_and_broken_time_reversal():
    rows = [sorted(s) for s in combinations(range(6), 3)]
    x = torch.zeros(len(rows), 6, dtype=torch.long).scatter_(1, torch.tensor(rows), 1)
    tx, phases = time_reverse(x)
    for j, occ in enumerate(rows):
        permuted = [p ^ 1 for p in occ]
        swaps = sum(p > q for p, q in combinations(permuted, 2))
        assert phases[j] == (-1) ** (sum(occ) + swaps)
        assert tx[j].nonzero().flatten().tolist() == sorted(permuted)
    xx, other = time_reverse(tx)
    assert torch.equal(xx, x) and (phases * other == -1).all()

    h = np.zeros((6, 6), complex)
    h[0, 2] = h[3, 1] = 1j
    h += h.T.conj()
    g = np.zeros((6,) * 4, complex)
    check_kramers_hamiltonian(_qc(h, g))
    with pytest.raises(ValueError, match="h1e"):
        check_kramers_hamiltonian(_qc(h + np.diag([1, -1, 0, 0, 0, 0]), g))
    h[0, 2] *= -1
    h[2, 0] *= -1
    with pytest.raises(ValueError, match="h1e"):
        check_kramers_hamiltonian(_qc(h, g))
    g[0, 0, 2, 2] = g[2, 2, 0, 0] = 1
    with pytest.raises(ValueError, match="g2e"):
        check_kramers_hamiltonian(_qc(0 * h, g))
    with pytest.raises(ValueError, match="odd N"):
        check_kramers_hamiltonian(_qc(0 * h, 0 * g, 2))

    groups = ("U1Fermi", "U1")
    empty, up, down = [Q(*v, groups=groups) for v in ((0, 0), (1, 1), (1, -1))]
    sites = [[empty, up], [empty, down]] * 3
    for sector in (Space(sites, sector={0: 3, 1: 1}), Space(sites[:-1], sector={0: 3})):
        with pytest.raises(ValueError, match="odd N"):
            KramersAdaptedNNBF(sector, n_pairs=1)
