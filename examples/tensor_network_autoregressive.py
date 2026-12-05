"""Draw compressed independent Born samples from an MPS projected onto fixed magnetization."""

import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import TensorNetworkWavefunction
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.wavefunction import log_born_normalizer

length = 8
site = [Q(s, groups=("U1",)) for s in (-1, 1)]
space = Space([site] * length, target=Q(0, groups=("U1",)))
mps = qtn.MPS_rand_state(length, bond_dim=4, dtype="complex128", seed=21)
model = TensorNetworkWavefunction(space, mps, site_inds=mps.site_inds)
sampler = AutoregressiveSampler(space, method="tree", validate=True)
batch, _ = sampler.sample(model, n_samples=2048, generator=torch.Generator().manual_seed(23))

print(
    f"log Z in the projected sector = {log_born_normalizer(model, space=space, device='cpu'):.8f}"
)
print(f"{batch.counts.sum()} independent samples, {len(batch.counts)} distinct configurations")
for row, count, logpsi in zip(batch.configurations[:5], batch.counts[:5], batch.log_psi[:5]):
    print(row.tolist(), "count", int(count), "raw log amplitude", complex(logpsi))
