"""Sample fixed-magnetization spins using a user-defined conditional table."""

import torch
from torch import nn

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import Autoregressive
from nqs_torch.sampler import AutoregressiveSampler


class TransitionTable(nn.Module):
    def __init__(self):
        super().__init__()
        # Row 2 is BOS. Each earlier spin selects a row for the next spin.
        self.logits = nn.Parameter(
            torch.tensor([[0.3, -0.2], [-0.1, 0.6], [0.0, 0.0]], dtype=torch.float64)
        )

    def forward(self, tokens):
        return self.logits[tokens]


spin = (Q(-1, groups=("U1",)), Q(1, groups=("U1",)))
space = Space([spin] * 6, sector={0: 0})
model = Autoregressive(space, TransitionTable())
sampler = AutoregressiveSampler(space, method="tree")
batch, _ = sampler.sample(model, n_samples=1000, generator=torch.Generator().manual_seed(7))
for row, count, logpsi in zip(batch.configurations, batch.counts, batch.log_psi, strict=True):
    print(f"{row.tolist()}  count={count.item():3d}  Born probability={(2 * logpsi).exp():.6f}")
