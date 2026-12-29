"""Tuple initialization, replica proposals and physical measures."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF, FrozenState, SharedBackboneStates, StateCollection, Transformer
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR, solve_natural_gradient
from nqs_torch.sampler import (
    ExactSum,
    GuidedMixture,
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _DenseOp, _TableState
from tests._fixtures.excited import _make_hubbard_3orb


def test_born_tuple_initialization_preserves_grouping_and_cold_discard(tmp_path):
    space = Space([[Q(groups=())] * 4])
    family = StateCollection(
        [_TableState(space, [1.0, 1.0, 1.0, 1.0]), _TableState(space, [1.0, 2.0, 1.0, 2.0])]
    )
    sampler = NESMetropolis(mode="born", n_chains=16, n_discard=3, n_rethermalize=1)
    state = MultiState(space, model=family, sampling=sampler, seed=124)
    bank = torch.tensor([[[0], [1]], [[2], [3]]])
    state.initialize_chains(bank, weights=[0, 1])
    initial = state.sampler_state
    assert isinstance(initial, TupleSamplerState)
    assert (initial.configurations == bank[1]).all() and initial.needs_burn_in
    with pytest.raises(ValueError, match="tuples"):
        state.initialize_chains(bank.flatten(0, 1))
    assert state.sampler_state is initial
    engine = ExcitedVMC(
        _DenseOp(space, np.eye(4)),
        state=state,
        objective=NES(),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.01),
    )
    path = tmp_path / "cold.chk"
    save_checkpoint(engine, path, fingerprint="cold")
    state.reset(chains=True)
    load_checkpoint(engine, path, fingerprint="cold")
    restored = state.sampler_state
    assert isinstance(restored, TupleSamplerState) and restored.needs_burn_in
    assert torch.equal(initial.configurations, restored.configurations)
    initial = restored
    for discarded in (3, 1):
        _, initial = sampler.sample_tuples(
            space, family, n_tuples=16, generator=state.sampler_rng, state=initial
        )
        assert sampler.diagnostics["sweeps_discarded"] == discarded
    h = _make_hubbard_3orb()
    x = torch.tensor([[3, 0, 0]] * 128)
    assert callable(sampler.rule)
    y, _ = sampler.rule(h.space, x, generator=state.sampler_rng)
    assert h.space.contains(y).all() and (y != x).any()


def test_born_random_replica_updates_walkers_independently():
    space = Space([[Q(groups=())] * 4])
    family = StateCollection(
        [_TableState(space, [1.0, 1.0, 1.0, 1.0]), _TableState(space, [1.0, 2.0, 1.0, 2.0])]
    )
    walkers = torch.tensor([0, 1]).reshape(1, 2, 1).expand(32, -1, -1).clone()
    sampler = NESMetropolis(
        mode="born",
        rule=lambda space, x, generator: (x ^ 2, None),
        guide_jump_prob=0,
        n_chains=len(walkers),
        n_discard=0,
        replica_order="random",
    )

    def draw():
        return sampler.sample_tuples(
            space,
            family,
            n_tuples=len(walkers),
            generator=torch.Generator().manual_seed(517),
            state=TupleSamplerState(configurations=walkers.clone()),
        )[0]

    batch = draw()
    assert sampler.diagnostics["row_proposals_local"] == 2 * len(walkers)
    assert sampler.diagnostics["row_changes_local"] == 2 * len(walkers)
    assert sampler.diagnostics["chains_moved_local"] == len(walkers)
    assert sampler.diagnostics["acceptance_rate"] == 1.0
    assert torch.equal(batch.configurations, draw().configurations)
    # Positive but below every jump draw in this stream. The tracked guide
    # and disabled guide must consume identical random numbers.
    sampler.guide_jump_prob = 1e-25
    tracked = draw()
    sampler.guide_jump_prob = 0
    assert torch.equal(tracked.configurations, batch.configurations)
    assert torch.equal(tracked.log_measure, batch.log_measure)
    changed = (batch.configurations != walkers).sum(dim=(1, 2))
    assert (changed == 0).any() and (changed == 2).any()
    assert sampler.diagnostics["chains_changed_local"] == int(changed.count_nonzero())
    assert sampler.diagnostics["replica_slots_changed_local"] == int(changed.sum())
    phi = family.amplitude(batch.configurations.flatten(0, 1)).reshape(-1, 2, 2)
    torch.testing.assert_close(batch.log_measure, 2 * torch.linalg.slogdet(phi).logabsdet)

    state = MultiState(space, model=family, sampling=sampler, seed=818)
    state.sampler_state = TupleSamplerState(configurations=walkers.clone())
    sample_rng = state.sampler_rng.get_state()
    action_rng = state.estimator_rng.get_state()
    info = state.warmup_chains(1, seed=517)
    assert info["sweeps_discarded"] == 1
    assert state.sampler_state is not None
    assert torch.equal(state.sampler_state.configurations, batch.configurations)
    assert torch.equal(state.sampler_rng.get_state(), sample_rng)
    assert torch.equal(state.estimator_rng.get_state(), action_rng)
    state.warmup_chains(1)
    assert not torch.equal(state.sampler_rng.get_state(), sample_rng)

    def identity(space, x, *, generator):
        return x, None

    sampler.rule = identity
    sampler.n_rethermalize = 2
    assert torch.equal(draw().configurations, walkers)
    assert sampler.diagnostics["row_proposals_local"] == 6 * len(walkers)
    assert sampler.diagnostics["acceptance_rate"] == 1.0
    assert (
        sampler.diagnostics["row_changes_local"] == sampler.diagnostics["chains_moved_local"] == 0
    )
    assert sampler.diagnostics["chains_changed_local"] == 0
    assert sampler.diagnostics["replica_slots_changed_local"] == 0
    draw_empty, _ = sampler.sample_tuples(
        space, family, n_tuples=0, generator=torch.Generator().manual_seed(517)
    )
    assert draw_empty.n_tuples == 0
    assert sampler.diagnostics["chains_changed_local"] == 0
    assert sampler.diagnostics["replica_slots_changed_local"] == 0


def test_born_coalesces_action_without_changing_exact_update(tmp_path):
    H = _make_hubbard_3orb()
    points = H.space.index.unrank(torch.arange(4))
    family = StateCollection(
        [
            _TableState(H.space, torch.arange(1.0, 10.0), torch.arange(9.0) / 20),
            _TableState(H.space, torch.arange(1.0, 10.0).flip(0)),
        ]
    )
    rows = points[torch.tensor([[0, 1], [2, 3], [0, 1], [0, 2], [2, 3]])]
    batch = TupleBatch(rows, torch.zeros(5, dtype=torch.float64))
    permuted = rows.clone()
    permuted[2] = rows[2].flip(0)
    masked = TupleBatch(
        permuted,
        batch.log_measure,
        weights=torch.tensor([1, 0, 1, 1, 1]),
        counts=torch.tensor([3, 1, 2, 1, 0]),
    )
    assert masked.local_support_counts() == {
        "n_distinct_physical_rows_local": 3,
        "n_distinct_unordered_tuples_local": 2,
    }
    assert not any(TupleBatch(rows[:0], batch.log_measure[:0]).local_support_counts().values())
    state = MultiState(H.space, model=family, sampling=NESMetropolis(mode="born"), n_samples=5)
    state.set_fixed_batch(batch)

    def evaluate(coalesce):
        ev = NES(coalesce_tuples=coalesce).evaluate(H, state, need_tangent=True)
        direction = solve_natural_gradient(
            MinSR(diag_shift=0.01), force=ev.force, tangent=ev.tangent, target=ev.target
        ).direction
        return ev, direction

    raw, direction = evaluate(False)
    compact, compact_direction = evaluate(True)
    assert compact.measure is batch
    assert compact.diagnostics["n_evaluated_tuples_local"] == 3
    quiet = NES(coalesce_tuples=True).evaluate(H, state, need_tangent=True, diagnostics=False)
    assert "nes_direct_eigenvalues_real" in compact.diagnostics
    assert "nes_direct_eigenvalues_real" not in quiet.diagnostics
    torch.testing.assert_close(quiet.force, compact.force, atol=0, rtol=0)
    torch.testing.assert_close(quiet.loss, compact.loss, atol=0, rtol=0)
    torch.testing.assert_close(compact.loss, raw.loss, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(compact.force, raw.force, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(compact_direction, direction, atol=1e-11, rtol=1e-10)

    state.sampling = NESMetropolis(mode="born", replica_order="random")
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(coalesce_tuples=True),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.005),
    )

    # An optimizer pre-hook can rescale the input after the solver returns.
    def rescale(optimizer, args, kwargs):
        for param in family.parameters():
            if param.grad is not None:
                param.grad.mul_(0.5)

    hook = engine.optimizer.register_step_pre_hook(rescale)
    record = engine.step(monitor_update=True)
    hook.remove()
    info = record.diagnostics
    assert info["direction_norm"] == pytest.approx(record.gradient_norm)
    assert info["displacement_norm"] == pytest.approx(0.0025 * record.gradient_norm)
    assert info["n_distinct_physical_rows_local"] == 4
    assert info["n_distinct_unordered_tuples_local"] == 3
    quiet = engine.step(diagnostics=False).diagnostics
    assert "n_distinct_physical_rows_local" not in quiet
    assert "direction_norm" not in quiet and "displacement_norm" not in quiet
    checkpoint = tmp_path / "born.chk"
    save_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    engine.objective.coalesce_tuples = False
    with pytest.raises(ValueError, match="fingerprint or world size does not match"):
        load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    engine.objective.coalesce_tuples = True
    state.sampling = NESMetropolis(mode="born")
    with pytest.raises(ValueError, match="fingerprint or world size does not match"):
        load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")


def test_fixed_physical_mixture_ritz_counts():
    H = _make_hubbard_3orb()
    space = H.space
    x = space.index.unrank(torch.arange(space.index.dimension))
    family = StateCollection(
        [
            _TableState(space, torch.arange(1.0, 10.0)),
            _TableState(space, torch.arange(1.0, 10.0).roll(2)),
        ]
    )
    scales, coefficients, epsilon = (1.4, 2.1), (0.2, 0.8), 0.07

    def log_measure(rows):
        return (
            (family(rows).real * 2 - 2 * torch.tensor(scales, dtype=torch.float64)).exp()
            @ torch.tensor(coefficients, dtype=torch.float64)
            + epsilon * space.constrained_proposal.log_probability(rows).exp()
        ).log()

    sampler = GuidedMixture(
        mode="metropolis",
        fixed_component_log_scales=scales,
        component_weights=coefficients,
        guide_strength=epsilon,
        n_discard=3,
        n_chains=4,
    )
    generator = torch.Generator().manual_seed(721)
    state, _ = sampler.warmup_measure(space, family, n_sweeps=3, generator=generator)
    draws, _ = sampler.sample_measure(space, family, n_samples=24, generator=generator, state=state)
    torch.testing.assert_close(draws.log_measure, log_measure(draws.configurations))

    counts = torch.arange(1, len(x) + 1)
    coalesced = MeasureBatch(
        x, log_measure(x), weights=log_measure(x).exp() / counts, counts=counts
    )
    assert coalesced.weights is not None
    ordered = torch.repeat_interleave(x, counts, dim=0)
    expanded = MeasureBatch(
        ordered,
        log_measure(ordered),
        weights=torch.repeat_interleave(coalesced.weights, counts),
    )
    raw = estimate_subspace(H, states=family, sampling=expanded)
    packed = estimate_subspace(H, states=family, sampling=coalesced)
    exact = estimate_subspace(H, states=family, sampling=ExactSum())
    torch.testing.assert_close(packed.energies, exact.energies)
    torch.testing.assert_close(packed.overlap, raw.overlap)
    torch.testing.assert_close(packed.hamiltonian, raw.hamiltonian)
    for key in ("ritz_importance_ess", "ritz_max_importance_weight", "state_importance_ess"):
        np.testing.assert_allclose(packed.sampling_diagnostics[key], raw.sampling_diagnostics[key])
    assert packed.sampling_diagnostics["n_distinct_physical_rows_local"] == len(x)
    assert raw.sampling_diagnostics["n_distinct_physical_rows_local"] == len(x)
    # A chain observed once cannot establish a lack of movement. Ignore zero mass.
    rows = x[[0, 0, 1, 2, 3, 4]]
    sparse = MeasureBatch(
        rows,
        log_measure(rows),
        weights=torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        chain_ids=torch.tensor([5, 5, 6, 6, 7, 5]),
    )
    info = estimate_subspace(H, states=family, sampling=sparse).sampling_diagnostics
    assert info["n_distinct_physical_rows_local"] == 4
    assert info["n_chains_with_multiple_draws_local"] == 2
    assert info["n_static_chains_local"] == 1

    timed = replace(expanded, time_ids=torch.zeros(len(ordered), dtype=torch.int64))
    assert expanded.weights is not None and timed.time_ids is not None
    ordered_twice = MeasureBatch(
        torch.cat((ordered, ordered)),
        torch.cat((timed.log_measure, timed.log_measure)),
        weights=torch.cat((expanded.weights, expanded.weights)),
        time_ids=torch.cat((timed.time_ids, timed.time_ids + 1)),
    )
    drift = estimate_subspace(H, states=family, sampling=ordered_twice).sampling_diagnostics
    np.testing.assert_allclose(drift["ritz_time_halves"]["root_drift"], 0.0, atol=1e-12)

    with torch.no_grad():
        next(family.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="fixed mixture is stale"):
        sampler.sample_measure(space, family, n_samples=4, generator=generator, state=state)


def test_sampling_measures():
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))

    # Subcase U3.1: Constrained proposal is full-support and generally non-uniform (sum exp(log_q) == 1)
    guide = space.constrained_proposal
    log_q = guide.log_probability(x_all)
    assert torch.isfinite(log_q).all(), "[U3.1] guide must have full support"
    assert abs(float(log_q.exp().sum().item()) - 1.0) < 1e-12, "[U3.1] guide probs must sum to 1"
    assert float((log_q.max() - log_q.min()).item()) > 1e-3, (
        "[U3.1] expected non-uniform constrained proposal"
    )

    # Subcase U3.2: AR product support counterexample Phi = [[0, 1], [1, 0]] + AR-MH & AR-mixture
    p1 = np.array([0.0, 1.0])
    p2 = np.array([1.0, 0.0])
    assert abs(np.linalg.det(np.array([[0.0, 1.0], [1.0, 0.0]]))) == 1.0
    assert p1[0] * p2[1] == 0.0, "[U3.2] product of per-head Born misses off-diagonal support"
    r_mix = 0.45 * p1 + 0.45 * p2 + 0.1 * np.array([0.5, 0.5])
    assert r_mix[0] * r_mix[1] > 0.0

    torch.manual_seed(31)
    t0 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    t1 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    ar_fam = StateCollection([t0, t1])
    gm = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    gen = torch.Generator().manual_seed(17)
    mb, _ = gm.sample_measure(space, ar_fam, n_samples=256, generator=gen)
    assert gm.diagnostics["mode"] == "ar_mixture" and torch.isfinite(mb.log_measure).all()

    nes_ar = NESMetropolis(guide=guide, guide_strength=0.05, mode="ar_mh", n_chains=16, n_discard=4)
    tb_ar, _ = nes_ar.sample_tuples(space, ar_fam, n_tuples=64, generator=gen)
    assert tb_ar.configurations.shape == (64, 2, 3) and nes_ar.diagnostics["mode"] == "ar_mh"

    # Importance mode exposes explicit ESS and weight tails
    nes_imp = NESMetropolis(guide=guide, guide_strength=0.05, mode="importance")
    tb_imp, _ = nes_imp.sample_tuples(space, ar_fam, n_tuples=128, generator=gen)
    assert nes_imp.diagnostics["mode"] == "importance" and nes_imp.diagnostics["importance_ess"] > 0

    # Subcase U3.2b (P0-5): FrozenState(log_scale_offset!=0) preserves exact AR density sum==1,
    # and NESMetropolis(mode='ar_mh', guide_strength=0.0) is rejected
    fr_t0 = FrozenState(t0, log_scale_offset=2.5)
    gm_off = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    # Evaluate exact AR mixture density over ALL basis states and check sum_x q(x) == 1
    raw_comps_off = [fr_t0.model, t1]
    from nqs_torch.sampler._mixture import _eval_log_abs_components
    from nqs_torch.wavefunction import log_born_normalizer

    mb_off, _ = gm_off.sample_measure(space, [fr_t0, t1], n_samples=16, generator=gen)
    la_all = _eval_log_abs_components(raw_comps_off, mb_off.configurations, 64)
    lns = [
        0.0
        if (ln := log_born_normalizer(rc, space=space, device=la_all.device)) is None
        else float(ln.item())
        for rc in raw_comps_off
    ]
    probs_off = torch.tensor([1.0, 1.0, 0.05], dtype=torch.float64)
    probs_off = probs_off / probs_off.sum()
    expected_lm = torch.logsumexp(
        torch.stack(
            [
                probs_off[0].log() + 2.0 * la_all[:, 0] - lns[0],
                probs_off[1].log() + 2.0 * la_all[:, 1] - lns[1],
                probs_off[2].log() + guide.log_probability(mb_off.configurations).to(torch.float64),
            ],
            dim=1,
        ),
        dim=1,
    )
    torch.testing.assert_close(mb_off.log_measure, expected_lm, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="guide_strength > 0"):
        NESMetropolis(guide=guide, guide_strength=0.0, mode="ar_mh")

    # Subcase U3.3: Detailed balance / stationary check for GuidedMixture(metropolis) & TupleBatch.coalesce
    m0 = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    est_ex = estimate_subspace(H, states=[m0], sampling=ExactSum())
    est_mc = estimate_subspace(
        H,
        states=[m0],
        sampling=GuidedMixture(
            guide=guide, guide_strength=1e-2, mode="metropolis", n_chains=32, n_discard=16
        ),
        n_samples=2048,
        seed=55,
    )
    assert abs(est_mc.energies[0].item() - est_ex.energies[0].item()) < 0.08, (
        f"[U3.3] GuidedMixture stationary energy mismatch: {est_mc.energies[0].item()} vs {est_ex.energies[0].item()}"
    )

    # TupleBatch coalesce preserves weighted global sums identically
    dup_x = torch.cat([tb_imp.configurations[:4], tb_imp.configurations[:4]], dim=0)
    dup_lm = torch.cat([tb_imp.log_measure[:4], tb_imp.log_measure[:4]], dim=0)
    tb_dup = TupleBatch(dup_x, dup_lm)
    tb_coal = tb_dup.coalesce()
    assert tb_coal.counts is not None and int(tb_coal.counts.sum().item()) == 8
    assert abs(float(tb_coal.normalized_weights().sum().item()) - 1.0) < 1e-14
    # A negative or imaginary weight must not vanish when duplicate rows are merged.
    for invalid in (torch.tensor([-1.0, 2.0]), torch.tensor([1.0j, -1.0j])):
        with pytest.raises(ValueError, match="finite nonnegative"):
            TupleBatch(dup_x[[0, 4]], dup_lm[[0, 4]], weights=invalid).coalesce()

    # Subcase U3.4 (C4/C6): Dimension-free normalized guide mass bound on carried/peaked chains
    # Ensures b*Z_r / (Z_Omega + b*Z_r) <= eps / (K! + eps) regardless of Hilbert dimension D^K.
    fam_g = StateCollection(
        [
            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
        ]
    )
    eps_g = 0.05
    smp_g = NESMetropolis(
        guide=guide, guide_strength=eps_g, mode="guided", n_chains=16, n_discard=8
    )
    gen_g = torch.Generator().manual_seed(304)
    _, st_g1 = smp_g.sample_tuples(space, fam_g, n_tuples=64, generator=gen_g)
    tb_g2, _ = smp_g.sample_tuples(space, fam_g, n_tuples=64, generator=gen_g, state=st_g1)
    assert smp_g.diagnostics["guide_anchor_mode"] == "normalized_guide"
    assert torch.isfinite(tb_g2.log_measure).all()
    x_all_g = space.index.unrank(torch.arange(space.index.dimension))
    with torch.no_grad():
        col_sc = torch.tensor(smp_g.diagnostics["col_scales"], dtype=torch.float64)
        psi_sc = fam_g.amplitude(x_all_g, log_scale=col_sc)
        S_sc = psi_sc.mH @ psi_sc
        _, logdet_s = torch.linalg.slogdet(0.5 * (S_sc + S_sc.mH))
        log_z_omega = float(np.log(2.0) + 2.0 * col_sc.sum().item() + logdet_s.real.item())
        det_anc = float(smp_g.diagnostics["det_anchor"])
        log_sum_r = float(torch.logsumexp(guide.log_probability(x_all_g).to(torch.float64), 0))
        log_bz_r = float(np.log(eps_g) + 2.0 * (det_anc + col_sc.sum().item()) + 2.0 * log_sum_r)
        pi_g = float(np.exp(log_bz_r - np.logaddexp(log_z_omega, log_bz_r)))
    assert pi_g <= eps_g / (2.0 + eps_g) + 1e-12, (
        f"[U3.4] NESMetropolis normalized guide mass violated bound: pi_g={pi_g}"
    )
    assert est_mc.sampling_diagnostics.get("guide_anchor_mode") == "normalized_guide"

    # Subcase U3.5 (F1): Bounded anchor witness recovery on all-nodal/all-singular initial probes
    # Mandatory counterexample: Psi = [[1, 1], [0, 0.01]], D=K=2, initial tuple X0=(0,0), eps=1e-3.
    space2 = Space([[Q(groups=())] * 2])
    fam_ce = StateCollection(
        [
            _TableState(space2, np.array([1.0, 0.0])),
            _TableState(space2, np.array([1.0, 0.01])),
        ]
    )
    eps_ce = 1e-3
    smp_ce = NESMetropolis(
        guide=space2.constrained_proposal,
        guide_strength=eps_ce,
        mode="guided",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=4,
        anchor_probe_size=32,
    )
    nodal_st = TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
    tb_ce, _ = smp_ce.sample_tuples(
        space2, fam_ce, n_tuples=16, generator=torch.Generator().manual_seed(351), state=nodal_st
    )
    assert smp_ce.diagnostics["anchor_status"] == "found"
    assert smp_ce.diagnostics["anchor_witness_from_probe"] is True
    assert smp_ce.diagnostics["anchor_probe_attempts"] >= 1
    assert torch.isfinite(tb_ce.log_measure).all()
    col_sc_ce = torch.tensor(smp_ce.diagnostics["col_scales"], dtype=torch.float64)
    det_anc_ce = float(smp_ce.diagnostics["det_anchor"])
    A_ce = math.exp(2.0 * (det_anc_ce + float(col_sc_ce.sum().item())))
    Z_omega_ce = 2.0 * (0.01**2)
    pi_g_ce = (eps_ce * A_ce) / (Z_omega_ce + eps_ce * A_ce)
    assert abs(A_ce - 1e-4) < 1e-15, f"[U3.5] expected witness A=1e-4, got {A_ce}"
    assert pi_g_ce <= eps_ce / (2.0 + eps_ce) + 1e-12, f"[U3.5] pi_g={pi_g_ce} violated bound"

    # Single-state GuidedMixture counterexample: psi = (0, 0.01), all initial chains on node x=0
    psi_1ce = _TableState(space2, np.array([0.0, 0.01]))
    gm_ce = GuidedMixture(
        guide=space2.constrained_proposal,
        guide_strength=eps_ce,
        mode="metropolis",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=4,
        anchor_probe_size=32,
    )
    gm_nodal = MeasureSamplerState(configurations=torch.zeros((4, 1), dtype=torch.int64))
    mb_ce, _ = gm_ce.sample_measure(
        space2, psi_1ce, n_samples=16, generator=torch.Generator().manual_seed(352), state=gm_nodal
    )
    assert gm_ce.diagnostics["anchor_status"] == "found"
    assert gm_ce.diagnostics["anchor_witness_from_probe"] is True
    assert abs(gm_ce.diagnostics["component_log_scales"][0] - math.log(0.01)) < 1e-12
    assert torch.isfinite(mb_ce.log_measure).all()

    # Extreme complex log amplitudes (+500 / -500) starting from all-nodal initial chains
    class _ExtremeLogState(nn.Module):
        def __init__(self, logs_re, logs_im):
            super().__init__()
            self.re = nn.Parameter(torch.tensor(logs_re, dtype=torch.float64))
            self.im = nn.Parameter(torch.tensor(logs_im, dtype=torch.float64))

        def forward(self, x):
            idx = x[:, 0]
            return torch.complex(self.re[idx], self.im[idx])

    for mag_shift in (500.0, -500.0):
        fam_ext = StateCollection(
            [
                _ExtremeLogState([-float("inf"), mag_shift], [0.0, 0.7]),
                _ExtremeLogState([mag_shift, mag_shift - 2.0], [0.3, -1.1]),
            ]
        )
        smp_ext = NESMetropolis(
            guide=space2.constrained_proposal,
            guide_strength=1e-2,
            mode="guided",
            n_chains=4,
            n_discard=1,
            anchor_probe_batches=4,
            anchor_probe_size=32,
        )
        tb_ext, _ = smp_ext.sample_tuples(
            space2,
            fam_ext,
            n_tuples=16,
            generator=torch.Generator().manual_seed(353),
            state=TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64)),
        )
        assert smp_ext.diagnostics["anchor_status"] == "found"
        assert torch.isfinite(tb_ext.log_measure).all()
        assert all(math.isfinite(v) for v in smp_ext.diagnostics["col_scales"])
        assert math.isfinite(smp_ext.diagnostics["det_anchor"])

    # Born retries must refresh scales for both wholly nodal and finite-but-singular probes.
    born_space = Space([[Q(), Q(), Q()]])
    born = NESMetropolis(mode="born", n_chains=4, n_discard=0)
    for initial in (-math.inf, 0.0):
        family = StateCollection(
            [
                _ExtremeLogState([initial, 800.0, -math.inf], [0.0] * 3),
                _ExtremeLogState([initial, -math.inf, 800.0], [0.0] * 3),
            ]
        )
        batch, _ = born.sample_tuples(
            born_space,
            family,
            n_tuples=16,
            generator=torch.Generator().manual_seed(356),
            state=nodal_st,
        )
        rows = batch.configurations[..., 0]
        assert bool((rows[:, 0] != rows[:, 1]).all())
        uses_weak_row = rows.eq(0).any(dim=1)
        if not math.isfinite(initial):
            assert not bool(uses_weak_row.any())
        expected = torch.full_like(batch.log_measure, 3200.0)
        expected[uses_weak_row] = 1600.0
        torch.testing.assert_close(batch.log_measure, expected)
        assert born.diagnostics["col_scales"] == [800.0, 800.0]
        assert born.diagnostics["guide_anchor_mode"] == "born_unweighted"
        assert born.diagnostics["det_anchor"] is None

    def swap_high_row(_space, rows, generator):
        del generator
        return rows.new_tensor([2, 1, 0])[rows], None

    class _ScalarOnlyHeadFamily(nn.Module):
        def __init__(self, family):
            super().__init__()
            self.family = family

        def forward(self, x):
            return self.family(x)

        def amplitude(self, x, *, log_scale=0.0):
            assert torch.as_tensor(log_scale).ndim == 0
            return self.family.amplitude(x, log_scale=log_scale)

    carry = TupleSamplerState(configurations=torch.tensor([[[0], [1]]], dtype=torch.int64))
    extreme_family = StateCollection(
        [
            _ExtremeLogState([0.0, -math.inf, 800.0], [0.0, 0.0, 0.7]),
            _ExtremeLogState([-math.inf, 0.0, -math.inf], [0.0, 0.0, 0.0]),
        ]
    )
    shared_extreme = SharedBackboneStates(
        _ScalarOnlyHeadFamily(extreme_family), n_states=2, space=born_space
    )
    for family in (extreme_family, shared_extreme):
        for mode in ("born", "guided"):
            sampler = NESMetropolis(
                mode=mode, rule=swap_high_row, guide_jump_prob=0.0, n_chains=1, n_discard=0
            )
            batch, _ = sampler.sample_tuples(
                born_space,
                family,
                n_tuples=2,
                generator=torch.Generator().manual_seed(358),
                state=carry,
            )
            # The first symmetric swap has log acceptance ratio 1600. The
            # reverse swap on the second sweep has log acceptance ratio -1600.
            torch.testing.assert_close(batch.configurations[:, 0, 0], torch.full((2,), 2))
            torch.testing.assert_close(batch.log_measure, torch.full_like(batch.log_measure, 1600))
            assert sampler.diagnostics["rebalanced_proposals"] == 1

    # Bounded probe failure raises explicit anchor_not_found NumericalValueError
    fam_zero = StateCollection(
        [
            _TableState(space2, np.array([0.0, 0.0])),
            _TableState(space2, np.array([1.0, 1.0])),
        ]
    )
    smp_nf = NESMetropolis(
        guide=space2.constrained_proposal,
        guide_strength=1e-2,
        mode="guided",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=2,
        anchor_probe_size=8,
    )
    with pytest.raises(NumericalValueError, match="anchor_not_found"):
        smp_nf.sample_tuples(
            space2, fam_zero, n_tuples=8, generator=torch.Generator().manual_seed(354)
        )
    assert smp_nf.diagnostics["anchor_status"] == "anchor_not_found"
    assert smp_nf.diagnostics["anchor_probe_attempts"] == 2
    assert smp_nf.diagnostics["failed_columns"] == [0]

    gm_nf = GuidedMixture(
        guide=space2.constrained_proposal,
        guide_strength=1e-2,
        mode="metropolis",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=2,
        anchor_probe_size=8,
    )
    with pytest.raises(NumericalValueError, match="anchor_not_found"):
        gm_nf.sample_measure(
            space2, fam_zero, n_samples=8, generator=torch.Generator().manual_seed(355)
        )
    assert gm_nf.diagnostics["anchor_status"] == "anchor_not_found"
    assert gm_nf.diagnostics["failed_components"] == [0]

    # Normal finite-witness path consumes ZERO extra RNG draws vs anchor_probe_batches=0
    g_a = torch.Generator().manual_seed(356)
    g_b = torch.Generator().manual_seed(356)
    smp_norm_a = NESMetropolis(
        guide=guide,
        guide_strength=1e-2,
        mode="guided",
        n_chains=8,
        n_discard=2,
        anchor_probe_batches=8,
    )
    smp_norm_b = NESMetropolis(
        guide=guide,
        guide_strength=1e-2,
        mode="guided",
        n_chains=8,
        n_discard=2,
        anchor_probe_batches=0,
    )
    tb_na, _ = smp_norm_a.sample_tuples(space, fam_g, n_tuples=16, generator=g_a)
    tb_nb, _ = smp_norm_b.sample_tuples(space, fam_g, n_tuples=16, generator=g_b)
    assert smp_norm_a.diagnostics["anchor_probe_attempts"] == 0
    assert torch.equal(tb_na.configurations, tb_nb.configurations)
    assert torch.equal(g_a.get_state(), g_b.get_state())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_ordered_born_sweep(device):
    from nqs_torch.sampler.rules import IndependentRule, LocalRule

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    space = Space([[Q()] * 4])
    rows = torch.arange(4, device=device)[:, None]
    family = StateCollection(
        [_TableState(space, [1, 2, 3, 4]), _TableState(space, [4, 1, 2, -1])]
    ).to(device)
    jump = IndependentRule.from_model(space, rows, family, retry_occupied=True)
    start = TupleSamplerState(configurations=rows.reshape(2, 2, 1).repeat(16, 1, 1))
    n = len(start.configurations)
    rng = torch.Generator(device=device).manual_seed(37)
    ref_rng = rng.clone_state()

    def draw(rule, generator, state):
        sampler = NESMetropolis(mode="born", rule=rule, guide_jump_prob=0, n_chains=n)
        return sampler.sample_tuples(space, family, n_tuples=n, generator=generator, state=state)

    local = LocalRule()
    _, mid = draw(local, ref_rng, start)
    ref, end = draw(jump, ref_rng, mid)
    batch, combined = draw((local, jump), rng, start)
    assert mid is not None and end is not None and combined is not None
    assert torch.equal(batch.configurations, ref.configurations)
    torch.testing.assert_close(batch.log_measure, ref.log_measure)
    assert torch.equal(rng.get_state(), ref_rng.get_state())
    assert combined.attempts == 4 * n and combined.sweeps == 1
    assert combined.accepted == mid.accepted + end.accepted


def test_partial_sweeps_keep_time_order_and_the_proposal_stream():
    space = Space([[Q(groups=())] * 4])
    first = _TableState(space, [1.0, 2.0, 3.0, 4.0])
    second = _TableState(space, [4.0, 3.0, 2.0, 1.0])
    initial = torch.arange(3)[:, None]

    def identity(space, x, *, generator):
        return x, None

    generator = torch.Generator().manual_seed(6157)
    reference = torch.Generator().manual_seed(6157)
    visits = []
    sampler = GuidedMixture(
        mode="metropolis", rule=identity, n_chains=3, n_discard=0, guide_jump_prob=0
    )
    with first.register_forward_hook(lambda _, inputs, output: visits.append(len(inputs[0]))):
        physical, state = sampler.sample_measure(
            space,
            [first, second],
            n_samples=7,
            generator=generator,
            state=MeasureSamplerState(initial),
        )
    assert visits == [3] * 4  # One peak probe reused for initialization, then three proposals.
    assert state is not None and state.accepted == state.attempts == 9
    torch.testing.assert_close(physical.configurations, initial.repeat(3, 1)[:7])
    family = StateCollection([first, second])
    walkers = torch.stack([initial, initial + 1], dim=1)
    tuples = NESMetropolis(
        mode="born", rule=identity, n_chains=3, n_rethermalize=0, guide_jump_prob=0
    )
    ordered, chains = tuples.sample_tuples(
        space, family, n_tuples=7, generator=generator, state=TupleSamplerState(walkers)
    )
    assert chains is not None and chains.accepted == chains.attempts == 18
    torch.testing.assert_close(ordered.configurations, walkers.repeat(3, 1, 1)[:7])
    for batch in (physical, ordered):
        torch.testing.assert_close(batch.chain_ids, torch.tensor([0, 1, 2, 0, 1, 2, 0]))
        torch.testing.assert_close(batch.time_ids, torch.tensor([0, 0, 0, 1, 1, 1, 2]))
    # Every proposal consumes one guide coin and three MH uniforms, including at probability zero.
    for _ in range(9):
        torch.rand(1, generator=reference, dtype=torch.float64)
        torch.rand(3, generator=reference, dtype=torch.float64)
    assert torch.equal(generator.get_state(), reference.get_state())
