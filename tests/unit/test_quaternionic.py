"""Small exhaustive quaternionic laws and persistent walker contracts."""

from itertools import combinations

import pytest
import torch

from nqs_torch.kramers import time_reverse
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.sampler import QuaternionicMetropolis
from nqs_torch.sampler._quaternionic import _density
from nqs_torch.vqs import MultiState

from .test_kramers_models import _space


@torch.no_grad()
def test_complex_volume_partition_and_marginals():
    space = _space()
    x = space.index.unrank(torch.arange(20))
    other = space.index.rank(time_reverse(x)[0])
    ids = torch.where(torch.arange(20) < other)[0]
    for k in (1, 2, 3):
        torch.manual_seed(80 + k)
        model = KramersAdaptedNNBF(space, n_pairs=k, hidden_sizes=(5,))
        y = model.amplitude(x)
        idx = torch.tensor(list(combinations(range(len(ids)), k)))
        rows = ids[idx]
        full = torch.stack((rows, other[rows]), -1).flatten(1)
        for beta in (0.0, 0.85, 1.0):
            measure = QuaternionicMetropolis(beta=beta).measure
            t = (y.abs().square().sum(-1) + measure.row_floor) ** (-beta)
            s = y.mH @ (t[:, None] * y)
            expected = t[ids] * ((y[ids] @ torch.linalg.inv(s)) * y[ids].conj()).sum(1).real
            value, _ = _density(measure, x[rows], model(x)[rows])
            direct = torch.linalg.det(y[full]).abs() * t[rows].prod(1)
            torch.testing.assert_close(value, direct.log(), rtol=0, atol=1e-10)
            torch.testing.assert_close(
                value.logsumexp(0), torch.linalg.slogdet(s).logabsdet / 2, rtol=0, atol=1e-10
            )
            actual = torch.zeros_like(expected).scatter_add_(
                0, idx.flatten(), value.softmax(0).repeat_interleave(k)
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
            torch.testing.assert_close(
                (actual / (2 * k)).repeat_interleave(2).sum(), actual.new_ones(())
            )
            if k > 1:
                dup = rows[:1].clone()
                dup[:, 1] = other[dup[:, 0]]
                assert _density(measure, x[dup], model(x)[dup])[0].isneginf().all()


def test_measure_identity_and_persistent_replay():
    space = _space()
    sampler = QuaternionicMetropolis(beta=0.85, n_chains=5, n_discard=3, n_rethermalize=2)
    model = KramersAdaptedNNBF(space, n_pairs=2)
    state = MultiState(space, model=model, sampling=sampler, n_samples=14)
    batch = state.draw_tuple_batch()
    assert batch.quaternionic == sampler.measure and batch.chain_ids is not None
    assert batch.coalesce().quaternionic == sampler.measure
    assert sampler.diagnostics["sweeps_discarded"] == 3
    assert state.sampler_state is not None
    rng, walkers = state.sampler_rng.get_state(), state.sampler_state.clone()
    b = state.draw_tuple_batch()
    assert sampler.diagnostics["sweeps_discarded"] == 2
    state.sampler_rng.set_state(rng)
    state.sampler_state = walkers
    c = state.draw_tuple_batch()
    assert torch.equal(b.configurations, c.configurations) and torch.equal(
        b.log_measure, c.log_measure
    )
    wrong = torch.zeros_like(batch.configurations[:1])
    state.sampler_state = sampler.initial_state(wrong, device=wrong.device)
    with pytest.raises(ValueError, match="charge sector"):
        state.draw_tuple_batch()
    state.sampler_state = walkers
    state.sampling = QuaternionicMetropolis(beta=0.0, n_chains=5)
    with pytest.raises(ValueError, match="walker measure"):
        state.draw_tuple_batch()
    for beta, floor in ((1.1, 1.0), (0.0, 0.0), (0.5, float("inf"))):
        with pytest.raises(ValueError):
            QuaternionicMetropolis(beta=beta, row_floor=floor)
