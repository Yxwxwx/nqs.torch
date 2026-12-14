"""Inspect a Slater determinant on a 4 x 4 lattice with five spinless fermions."""

import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.lattice import grid_bonds
from nqs_torch.models import Slater
from nqs_torch.sampler import MetropolisFermionHop
from nqs_torch.vqs import MCState

torch.manual_seed(0)
basis = [Q(n, groups=("U1Fermi",)) for n in (0, 1)]
space = Space([basis] * 16, sector={0: 5})
bonds = grid_bonds((4, 4))

model = Slater(space)
sampler = MetropolisFermionHop(space, bonds=bonds, n_chains=16, sweep_size=16)
state = MCState(sampler, model, n_samples=2**12, n_discard_per_chain=16)

# Each row is one configuration. The first two axes label chain and time.
print(state.samples.shape)
print(state.samples[0, 0])
assert state.samples.shape == (16, 256, 16)
assert (state.samples.sum(dim=-1) == 5).all()
print(state.sampling_statistics(lambda x: x[:, 0]))

# For orthonormal occupied orbitals the exact occupation is the projector diagonal.
occupation = state.samples[:, :, 0].double().mean()
exact = model.orbitals[0].detach().square().sum()
print(f"Site 0 occupation = {occupation:.5f}, exact = {exact:.5f}")
