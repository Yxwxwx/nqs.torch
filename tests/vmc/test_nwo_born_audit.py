"""Frozen-column multi-state B diagnostic checks. No C certification."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.validation.nwo_phase3_repair.born_audit import (
    Independence,
    chains,
    local_move,
    moments,
    summarize,
)


def _system():
    class AllPairs:
        dimension = 9

        def unrank(self, r):
            idx = torch.arange(3)
            return (idx == (r // 3)[:, None]).long() + 2 * (idx == (r % 3)[:, None]).long()

        def rank(self, x):
            assert torch.all((x & 1).sum(1) == 1) and torch.all((x >> 1).sum(1) == 1)
            return (x & 1).argmax(1) * 3 + (x >> 1).argmax(1)

    idx = AllPairs()
    ref = SimpleNamespace(
        space=SimpleNamespace(index=idx), core_keys=torch.tensor([0, 4]), device=torch.device("cpu")
    )
    z = SimpleNamespace(
        keys=torch.tensor([2, 3, 8]),
        values=torch.tensor([[1.0, 2.0], [3.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
    )
    return idx, Independence(ref, z)


def test_born_global_and_local_transitions():
    idx, p = _system()
    x = idx.unrank(torch.arange(9))
    prob = p.log_prob(x).exp()
    expected = torch.full((9,), 0.15 / 9, dtype=torch.float64)
    expected[[0, 4]] += 0.15
    expected[[2, 3, 8]] += torch.tensor([5.0, 9.0, 1.0], dtype=torch.float64) * (0.55 / 15)
    torch.testing.assert_close(prob, expected, rtol=1e-12, atol=1e-13)
    rng = torch.Generator().manual_seed(701)
    counts = torch.bincount(idx.rank(p.draw(100000, rng)))
    assert float((counts / 100000 - prob).abs().max()) < 0.01
    for kind in (1, 2, 3):
        rep = x.repeat_interleave(2000, 0)
        rows = idx.rank(rep)
        cols = idx.rank(local_move(rep, kind, rng))
        hist = torch.bincount(rows * 9 + cols, minlength=81).reshape(9, 9) / 2000
        assert float((hist - hist.T).abs().max()) < 0.06


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_joint_born_linear_moments_at_nodes(dtype):
    rng = torch.Generator().manual_seed(103)
    x = torch.randn(10, 3, dtype=dtype, generator=rng)
    h = torch.randn(10, 10, dtype=dtype, generator=rng)
    h = h + h.mH
    x[0, 0] = 0
    x[1] = 0
    w = x.abs().square().sum(1)
    g, k = moments(x[w > 0], (h @ x)[w > 0])
    torch.testing.assert_close((w[w > 0, None, None] * g).sum(0), x.mH @ x)
    torch.testing.assert_close((w[w > 0, None, None] * k).sum(0), x.mH @ h @ x)
    with pytest.raises(ValueError, match="common node"):
        moments(x, h @ x)


def test_born_mh_stationarity_and_paired_covariance():
    idx, p = _system()
    rng = torch.Generator().manual_seed(9270)
    psi = torch.randn(9, 3, generator=rng, dtype=torch.float64)
    psi[1] = 0.0
    x, moved, attempts = chains(
        lambda y: psi[idx.rank(y)], p, count=96, burn=60, samples=200, thin=2, generator=rng
    )
    assert sum(attempts) == 400 and np.all(moved.sum(1) > 0)
    ids = idx.rank(x.reshape(-1, 3)).reshape(96, 200)
    target = psi.square().sum(1) / psi.square().sum()
    assert (torch.bincount(ids.flatten()) / ids.numel() - target).abs().max() < 0.03
    energy = torch.arange(9, dtype=torch.float64) / 10
    g, k = moments(psi[ids], (energy[:, None] * psi)[ids])
    stats = summarize(g.numpy(), k.numpy(), {})
    true = (energy[:, None] * psi.square()).sum(0) / psi.square().sum(0)
    np.testing.assert_allclose(stats["B_energies_Eh"], true, atol=0.025)
    cov = stats["B_covariance_mEh2"]
    np.testing.assert_allclose(
        stats["B_gap_se_mEh"][0] ** 2, cov[0, 0] + cov[1, 1] - 2 * cov[1, 0], atol=1e-8
    )


def test_sparse_physical_independence_guide_includes_external_rows():
    idx, p = _system()
    z = SimpleNamespace(keys=torch.tensor([2, 3, 8]), values=torch.ones(3, 2, dtype=torch.float64))
    psi = torch.arange(1, 19, dtype=torch.float64).reshape(9, 2)
    guided = Independence(p.ref, z, amplitudes=lambda x: psi[idx.rank(x)], chunk=2)
    target = psi.square().sum(1)
    target[[1, 5, 6, 7]] = 0.0
    prob = guided.log_prob(idx.unrank(torch.arange(9))).exp()
    torch.testing.assert_close(prob, 0.15 / 9 + 0.85 * target / target.sum())
    assert (prob > 0).all()
