"""Optional invariant charge and local oscillator factors for separable models."""

import torch
from torch import nn


class MirrorCharge(nn.Module):
    """Reflection-even quadratic charge readout, including on-site terms."""

    def __init__(self, sites, *, device=None, dtype=torch.float64):
        super().__init__()
        if sites < 1:
            raise ValueError("expected a positive number of sites")
        i, j = torch.triu_indices(sites, sites, device=device)
        self.sites = sites
        keep = i + j < sites
        self.register_buffer("first", i[keep])
        self.register_buffer("second", j[keep])
        self.weight = nn.Parameter(torch.zeros_like(i[keep], dtype=dtype))

    def features(self, x):
        if x.ndim != 2 or x.shape[1] != 2 * self.sites:
            raise ValueError("expected two spin strings")
        q = x.unflatten(1, (2, self.sites)).sum(1).to(self.weight.dtype) - 1
        r = q.flip(1)
        return 0.5 * (q[:, self.first] * q[:, self.second] + r[:, self.first] * r[:, self.second])

    def forward(self, x):
        return self.features(x) @ self.weight


class PairCreation(nn.Module):
    r"""Evaluate exp(sum a_i b_i† + sum c_i b_i† b_{i+1}†) on occupation rows.

    The transfer index counts creations on the bond. The local occupation
    left after both bonds is supplied by the single-mode exponential.
    For M modes and cutoff K this costs O(batch M (K+1)^2) without a table
    of oscillator words. No division by amplitudes or trainable parameters.
    """

    counts: torch.Tensor
    factorial: torch.Tensor

    def __init__(self, alpha, beta, cutoff):
        super().__init__()
        if alpha.ndim != 1 or not len(alpha) or beta.shape != (len(alpha) - 1,) or cutoff < 0:
            raise ValueError("inconsistent chain or oscillator cutoff")
        if alpha.device != beta.device or alpha.dtype != beta.dtype:
            raise ValueError("inconsistent creation coefficients")
        self.single = nn.Parameter(alpha.detach().clone())
        self.pair = nn.Parameter(beta.detach().clone())
        self.register_buffer("counts", torch.arange(cutoff + 1, device=alpha.device))
        self.register_buffer("factorial", self.counts.to(alpha.real.dtype).clamp_min(1).cumprod(0))

    def forward(self, n):
        if n.ndim != 2 or n.shape[1] != len(self.single) or n.dtype != torch.int64:
            raise ValueError("expected int64 oscillator occupations")
        r = self.counts

        def coefficients(a):
            # Avoid 0**0 and singular complex power derivatives at zero.
            powers = [torch.ones_like(a)]
            for _ in range(1, len(r)):
                powers.append(powers[-1] * a)
            return torch.stack(powers, dim=1) / self.factorial

        singles, pairs = coefficients(self.single), coefficients(self.pair)
        # Unlike advanced indexing, index_select cannot wrap negative occupations.
        scale = self.factorial.sqrt().index_select(0, n.flatten()).view_as(n)
        value = (r == 0).to(self.single.dtype).expand(len(n), -1)
        total = r[:, None] + r
        for i, occ in enumerate(n.unbind(1)):
            rest = occ[:, None, None] - total
            local = torch.where(rest >= 0, singles[i, rest.clamp_min(0)], 0)
            value = (value[:, :, None] * local).sum(1) * scale[:, i, None]
            if i < len(self.pair):
                value = value * pairs[i]
        return value[:, 0]
