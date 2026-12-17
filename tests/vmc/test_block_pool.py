"""Common rows, inclusion probabilities and forward-only Block ST measurements."""

import pytest
import torch

from nqs_torch.gradient._block_rows import BlockRows
from nqs_torch.sampler import MeasureBatch
from nqs_torch.vqs import MultiState
from tools.validation._st_pool import (
    CandidatePool,
    core_proxy,
    inclusion,
    measure_block_values,
    scores_for,
    systematic,
)

from .test_block_horizontal import _target
from .test_block_shifted import C, R, _check, _system


def test_systematic_masses_and_certainty(monkeypatch):
    scores = torch.tensor([0.01, 3, 0.02, 0.03, 0.04], dtype=R)
    pi = inclusion(scores, 3)
    _check(pi, torch.tensor([0.2, 1, 0.4, 0.6, 0.8], dtype=R))
    with pytest.raises(ValueError):
        inclusion(scores * 0, 3)
    rng = torch.Generator().manual_seed(13)
    order = torch.randperm(5, generator=rng)
    monkeypatch.setattr(torch, "randperm", lambda *a, **k: order)
    counts = torch.zeros_like(pi)
    # Integrate over offset exactly for the fifths grid.
    for i in range(5):
        u = (i + 0.5) / 5
        monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(u, dtype=R))
        ix = systematic(pi, 3, rng)
        assert len(ix.unique()) == 3
        counts[ix] += 1
    _check(counts / 5, pi)
    _check(counts * scores / (5 * pi), scores)


def test_core_reverse_edges_and_nonunitary_scoring():
    for dtype in (R, C):
        h, s = _system(dtype)
        x = torch.arange(6)[:, None]
        with torch.no_grad():
            v = s.model.amplitude(x)
        y = core_proxy(h, 0.27, x, v, 2)
        a = h._mat.clone()
        a[:, 2:] = 0
        a.diagonal().copy_(h._mat.diagonal())
        _check(y, 0.27 * v - a @ v)
        mix = torch.tensor([[1.0, 2.0], [-0.3, 0.7]], dtype=dtype)
        left, scheme = scores_for(v, y, 2)
        assert scheme == "proxy"
        _check(left, scores_for(v @ mix, y @ mix, 2)[0])
        assert scores_for(v, torch.zeros_like(y), 2)[1] == "physical"
        assert scores_for(v * 0, y, 2)[1] == "uniform"


def test_two_stage_iid_counts_and_complement():
    h, s = _system(C)
    components = [s.model.state_view(i) for i in range(2)]
    rng = torch.Generator().manual_seed(858)
    for scheme in ("uniform", "physical", "proxy"):
        policy = CandidatePool(
            h, torch.tensor([[1], [3]]), scheme=scheme, omega=0.27, iid=True, multiple=16
        )
        batch, _ = policy.sample_measure(
            h.space, components, n_samples=5, generator=rng, parallel=s.parallel, chunk_size=2
        )
        p = policy.last
        assert p is not None and p.draws == 48 and p.counts.sum() == 48
        _check(p.masses[2:], p.counts.double() / 12)
        assert batch.counts is None and batch.log_measure.count_nonzero() == 0
        assert batch.weights is not None
        _check(batch.weights, p.masses[p.selected] / p.pi[p.selected])
        assert len(batch.configurations.unique(dim=0)) == 5
        _check(batch.weights[:2], torch.ones(2, dtype=R))
        s.set_fixed_batch(batch)
        ev = _target().evaluate(h, s, need_tangent=True)
        s.set_fixed_batch(MeasureBatch(batch.configurations, -batch.weights.log()))
        ref = _target().evaluate(h, s, need_tangent=True)
        _check(ev.force, ref.force)
        _check(ev.loss, ref.loss)


def test_forward_only_never_linearizes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("value-only measurement constructed derivatives")

    for dtype in (R, C):
        h, s = _system(dtype)
        b = MeasureBatch(
            torch.tensor([[0], [1], [2], [4], [1]]),
            torch.zeros(5, dtype=R),
            counts=torch.tensor([1, 3, 2, 4, 3]),
        )
        s.set_fixed_batch(b)
        ev = _target().evaluate(h, s, need_tangent=True)
        with monkeypatch.context() as patch:
            for name in ("tangent", "pull", "push"):
                patch.setattr(BlockRows, name, forbidden)
            loss, _, info = measure_block_values(h, s, b, 0.27)
        _check(loss, ev.loss)
        for k in ("ritz", "leverage_ess", "column_ess", "variance"):
            _check(info[k], ev.diagnostics[k])
        assert (info["leverage_ess"] >= 2 - 1e-10).all() and (
            info["leverage_ess"] <= 13 + 1e-10
        ).all()
        assert info["work"]["jvp_rows"] == info["work"]["vjp_rows"] == 0
        with pytest.raises(ValueError, match="support_saturated"):
            measure_block_values(h, s, MeasureBatch(b.configurations[:2], b.log_measure[:2]), 0.27)


def test_trial_reuses_common_rows_and_distinct_replications():
    from tools.validation._st_step import paired_trial, pole_limited_rate

    seen = []
    calls = []

    def draw(role, index):
        seen.append((role, index))
        return object()

    def evaluate(fraction, batch):
        calls.append((fraction, batch))
        a = torch.tensor([[1.0], [1.0 - fraction]], dtype=R)
        return a, torch.tensor([[-1.0], [-2.0 * (1.0 - fraction)]], dtype=R)

    # The unscaled full step descends but loses alignment (1/sqrt(5)).
    assert paired_trial(evaluate, draw)[0] == 0
    seen.clear()
    calls.clear()
    step, selected, checks = paired_trial(lambda f, b: evaluate(0.7 * f, b), draw)
    assert step == 1 and len(selected) == 2 and len(checks) == 4
    assert seen == [("select", 0)] + [("confirm", i) for i in range(4)]
    assert len({b for _, b in calls}) == 5 and len(calls) == 11
    assert paired_trial(lambda _, b: evaluate(0.0, b), draw)[0] == 0
    assert pole_limited_rate(0.1, torch.tensor([0.09, 0.21], dtype=R)) == 0.045
    with pytest.raises(ValueError):
        pole_limited_rate(0.1, torch.tensor([0.0]))


def test_observed_singlet_pairs_and_empty_core(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    from tools.validation._st_direct import family, problem

    h = problem({"molecules": {}}, "hubbard")
    x = h.space.index.unrank(torch.arange(h.space.index.dimension))
    model = family(h, 7, 4, 2)
    state = MultiState(h.space, model=model, sampling=CandidatePool(h, x[:0]), n_samples=len(x))
    full = MeasureBatch(x, torch.zeros(len(x), dtype=R))
    loss, _, baseline = measure_block_values(h, state, full, 0.27)
    for core in (x[:0], x[:5], x):
        policy = CandidatePool(h, core, singlet=True)
        batch, _ = policy.sample_measure(
            h.space,
            [],
            n_samples=len(x),
            generator=torch.Generator().manual_seed(556),
            parallel=state.parallel,
            chunk_size=128,
        )
        assert batch.weights is not None and batch.weights.sum() == len(x)
        assert (batch.weights[: len(core)] == 1).all()
        if len(core) < len(x):
            assert len(batch.weights) < len(x)
        value, _, info = measure_block_values(h, state, batch, 0.27)
        _check(value, loss)
        _check(info["ritz"], baseline["ritz"])
        state.set_fixed_batch(batch)
        a = _target().evaluate(h, state, need_tangent=True)
        state.set_fixed_batch(full)
        b = _target().evaluate(h, state, need_tangent=True)
        _check(a.force, b.force)
        assert a.tangent is not None and b.tangent is not None
        u, v = a.tangent.design_matrix(), b.tangent.design_matrix()
        _check(u.mT @ u, v.mT @ v)


def test_shared_proposal_calls_once_per_chunk():
    from nqs_torch.models import SharedBackboneStates
    from tools.validation._st_pool import _score_columns

    class Heads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return torch.stack((x[:, 0], -x[:, 0]), dim=1).double()

    module = Heads()
    model = SharedBackboneStates(module, n_states=2)
    rows = torch.arange(4)[:, None]
    columns = [model.state_view(i) for i in (1, 0)]
    actual = _score_columns(columns, rows)
    assert module.calls == 1
    _check(actual, torch.stack([view(rows) for view in columns], 1))
    columns[1] = SharedBackboneStates(Heads(), n_states=2).state_view(0)
    _check(_score_columns(columns, rows), actual)
