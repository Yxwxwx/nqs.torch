"""Shared fixed sectors and sampling laws."""

from nqs_torch.hilbert import Q, Space
from nqs_torch.sampler import GuidedMixture


def _space(n, spin):
    if spin:
        return Space([(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * n, target=Q(2, 0, 0))
    basis = tuple(Q(i, groups=("U1Fermi",)) for i in range(2))
    return Space([basis] * n, sector={0: 2})


def direct():
    return GuidedMixture(mode="ar_mixture", guide_strength=0.0)
