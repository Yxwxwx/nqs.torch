"""Exact occupation-basis observables for an entangled fermion pair."""

from math import log

import pytest
import torch

from nqs_torch.estimator import (
    ConfigurationDistribution,
    SpinCorrelationOperator,
    SpinSquaredOperator,
)
from nqs_torch.hilbert import Q, Space


@pytest.mark.distributed
def test_singlet_triplet_and_charge_entropy(distributed_device):
    space = Space([(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * 2, target=Q(2, 0, 0))
    x = torch.tensor([[1, 2], [2, 1], [3, 0], [0, 3]], device=distributed_device)
    v = torch.tensor([1j, -1j, 0, 0], device=distributed_device, dtype=torch.complex128)
    stats = ConfigurationDistribution(space, x, v)
    assert stats.ipr.item() == pytest.approx(0.5)
    assert stats.entropy.item() == pytest.approx(log(2))
    assert stats.renyi2([0]).item() == pytest.approx(log(2))
    assert stats.renyi2([0, 1]).item() == 0
    torch.testing.assert_close(stats.occupations(), v.real.new_full((4,), 0.5))
    for op, expected in [
        (SpinCorrelationOperator(space, [0], [1]), (-0.75, 0.25)),
        (SpinSquaredOperator(space), (0.0, 2.0)),
    ]:
        rows = op.connections(x)
        assert torch.equal(rows.states, x[[1, 0]])
        dense = rows.diagonal.diag().to(v)
        dense[[0, 1], [1, 0]] = rows.values.to(v)
        for sign, energy in zip((-1, 1), expected, strict=True):
            v[1] = v.new_tensor(sign * 1j)
            torch.testing.assert_close(dense @ v, energy * v, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="distinct"):
        ConfigurationDistribution(space, x[[1, 1]], v[:2])
    with pytest.raises(MemoryError, match="matrix"):
        ConfigurationDistribution(space, x, v, memory_budget_bytes=1300).renyi2([0])
    with pytest.raises(ValueError, match="disjoint"):
        SpinCorrelationOperator(space, [1], [1])
