"""Paired drawing, conditional action budgets, scale fitting and checkpoint replay."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective import NES, _paired
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import QuaternionicMetropolis, TupleSamplerState
from nqs_torch.vqs import MultiState

from .test_kramers import _qc


def _loop(sampler, *, seed=812):
    h = np.kron(
        np.array([[0.0, 0.2, 0.04], [0.2, 0.2, 0.07], [0.04, 0.07, 0.4]]), np.eye(2)
    ).astype(complex)
    H = _qc(h, np.zeros((6,) * 4, complex))
    torch.manual_seed(seed)
    model = KramersAdaptedNNBF(H.space, n_pairs=2, hidden_sizes=(3,))
    state = MultiState(
        H.space,
        model=model,
        sampling=sampler,
        n_samples=48,
        chunk_size=17,
        action_method="systematic",
        action_threshold=0.08,
        action_draws=4,
        seed=seed,
    )
    return ExcitedVMC(
        H,
        state=state,
        objective=NES(
            born_estimator="marginal",
            energy_reduction="mean",
            coalesce_rows=True,
            marginal_diagnostics=True,
        ),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
        preconditioner=MinSR(diag_shift=0.01),
    )


def _sampler(x=1, cache=True):
    return QuaternionicMetropolis(
        beta=0.85,
        n_chains=8,
        n_discard=4,
        n_rethermalize=2,
        shape_solver="self_dual",
        fit_multiplier=x,
        cache_rows=cache,
    )


def test_auxiliary_rows_never_receive_actions_or_change_primary_streams():
    ref = _loop(_sampler(cache=False))
    batch = ref.state.draw_tuple_batch()
    end, rows = torch.empty(0), 0
    for x in (1, 2, 4):
        loop = _loop(_sampler(x))
        state = loop.state
        assert loop.H is not None
        b = state.draw_tuple_batch()
        assert torch.equal(b.configurations, batch.configurations)
        torch.testing.assert_close(b.log_measure, batch.log_measure)
        assert torch.equal(state.sampler_rng.get_state(), ref.state.sampler_rng.get_state())
        assert (b.fit_batch is None) == (x == 1)
        if b.fit_batch is not None:
            assert b.fit_batch.n_tuples == (x - 1) * b.n_tuples
        state.set_fixed_batch(b)
        with patch.object(_paired, "_apply_operator", wraps=_paired._apply_operator) as op:
            ev = loop.objective.evaluate(loop.H, state, need_tangent=True)
            assert op.call_count == 1
            assert torch.equal(op.call_args.args[2], b.configurations[:, ::2].reshape(-1, 6))
        assert ev.tangent is not None and ev.diagnostics["n_fit_tuples_local"] == x * 48
        if x == 1:
            end = state.estimator_rng.get_state()
            rows = ev.tangent.design_rows_local
        else:
            assert torch.equal(end, state.estimator_rng.get_state())
            assert rows == ev.tangent.design_rows_local
        if x == 2:
            # Identical weighted pools must give the same fit as one such pool.
            w = torch.arange(48, dtype=torch.float64)
            counts = (w.to(torch.int64) % 3) + 1
            part = replace(
                b, chain_ids=None, time_ids=None, weights=w, counts=counts, fit_batch=None
            )
            state.action_method = "exact"
            state.set_fixed_batch(replace(part, fit_batch=part))
            a = loop.objective.evaluate(loop.H, state)
            state.sampling = _sampler()
            state.set_fixed_batch(part)
            single = loop.objective.evaluate(loop.H, state)
            torch.testing.assert_close(a.force, single.force, atol=1e-11, rtol=1e-10)
            state.set_fixed_batch(b)
            with pytest.raises(ValueError, match="fit_multiplier"):
                state.draw_tuple_batch()


def _check_warmup_streams(loop, tag):
    state = loop.state
    initial = torch.Generator(device=state.device).manual_seed(
        state.sampler_rng.initial_seed() ^ tag
    )
    expected = initial.get_state()
    for seed in (991, 947):
        primary = state.sampler_rng.get_state()
        state.warmup_chains(2, seed=seed)
        assert torch.equal(primary, state.sampler_rng.get_state())
        assert torch.equal(expected, state.sampler_state.extra_rng)
        state.warmup_chains(1)
        assert not torch.equal(primary, state.sampler_rng.get_state())
        assert not torch.equal(expected, state.sampler_state.extra_rng)
        expected = state.sampler_state.extra_rng.clone()
    if state.device.type == "cpu":
        # CPU generators differing only in high seed bits produce the same sequence.
        for value in (state.seed, state.seed ^ tag, state.seed ^ (1 << 28)):
            with pytest.raises(ValueError, match="disjoint"):
                loop.audit_kramers(seed=value + (1 << 32))


def test_fit_chains_survive_checkpoint_replay_and_audit_overrides(tmp_path):
    _check_warmup_streams(_loop(_sampler(2)), 1 << 30)
    loop = _loop(_sampler(2))
    loop.step()
    path = tmp_path / "paired.h5"
    save_checkpoint(loop, path, fingerprint="fit")
    copy = _loop(_sampler(2))
    current = loop.state.sampler_state
    assert isinstance(current, TupleSamplerState) and current.auxiliary is not None
    before = copy.state.sampler_rng.get_state()
    for corrupt in (
        replace(current, extra_rng=None),
        replace(current, auxiliary=None),
        replace(current, auxiliary=replace(current.auxiliary, sweeps=current.sweeps + 1)),
    ):
        with patch("nqs_torch.checkpoint._deserialize_sampler_state", return_value=corrupt):
            with pytest.raises(ValueError, match="checkpoint"):
                load_checkpoint(copy, path, fingerprint="fit")
        assert copy.iteration == 0 and copy.state.sampler_state is None
        assert torch.equal(before, copy.state.sampler_rng.get_state())
    load_checkpoint(copy, path, fingerprint="fit")
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(_loop(_sampler()), path, fingerprint="fit")
    for driver in (copy, loop):
        driver.step()
    for a, b in zip(copy.state.model.parameters(), loop.state.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    a0, b0 = copy.state.sampler_state, loop.state.sampler_state
    assert isinstance(a0, TupleSamplerState) and isinstance(b0, TupleSamplerState)
    assert a0.auxiliary is not None and b0.auxiliary is not None
    assert torch.equal(a0.auxiliary.configurations, b0.auxiliary.configurations)
    assert (
        a0.extra_rng is not None
        and b0.extra_rng is not None
        and torch.equal(a0.extra_rng, b0.extra_rng)
    )
    audits = [
        loop.audit_kramers(
            seed=41239,
            groups=3,
            n_chains=12,
            n_discard=2,
            sweeps=3,
            fit_multiplier=x,
            batch_groups=True,
            retain_observations=True,
        )
        for x in (1, 4)
    ]
    old, new = audits
    assert old.observations and new.observations and old.complete and new.complete
    for a, b in zip(old.observations, new.observations, strict=True):
        assert a.fit_phi is None and b.fit_phi is not None and len(b.fit_phi) == 3 * len(b.phi)
        assert torch.equal(a.action, b.action) and torch.equal(
            a.batch.configurations, b.batch.configurations
        )
    assert new.diagnostics["n_action_centers"] == old.diagnostics["n_action_centers"] == 216
    for trial in (old, new):
        assert trial.observations
        all_rows = [g.batch.configurations for g in trial.observations]
        all_rows.extend(
            g.batch.fit_batch.configurations
            for g in trial.observations
            if g.batch.fit_batch is not None
        )
        pool = torch.cat(all_rows)
        _, counts = torch.unique(pool.flatten(0, 1), dim=0, return_counts=True)
        assert trial.diagnostics["marginal_fit_max_inclusion"] == pytest.approx(
            int(counts.max()) / len(pool)
        )
    assert b0 is loop.state.sampler_state
    assert old.observations is not None
    # Increasing the number of groups must leave all prior logical draws intact.
    more = loop.audit_kramers(
        seed=41239,
        groups=4,
        n_chains=12,
        n_discard=2,
        sweeps=3,
        batch_groups=True,
        fit_multiplier=1,
        retain_observations=True,
    )
    assert more.observations
    for first, second in zip(old.observations, more.observations[:3], strict=True):
        assert torch.equal(first.batch.configurations, second.batch.configurations)
        torch.testing.assert_close(first.action, second.action)
