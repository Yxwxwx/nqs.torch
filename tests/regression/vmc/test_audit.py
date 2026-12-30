"""Independent spectra, ordered measurements and spin observables."""

from math import log

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC
from nqs_torch.estimator import (
    ConfigurationDistribution,
    SpinCorrelationOperator,
    SpinSquaredOperator,
    audit_subspace,
    estimate_nes_matrix,
    estimate_subspace,
)
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch, TupleBatch
from nqs_torch.sampler.rules import IndependentRule
from nqs_torch.vqs import FullSumState, MultiState
from tests._fixtures.dense import _DenseOp, _system, _TableState


def test_drivers_keep_training_parameters_gradients_and_rng_streams():
    h = _system([1, 2, 4])
    model = _TableState(h.space, [1, 0.5, -1])
    plain = VMC(
        h, state=FullSumState(h.space, model), optimizer=torch.optim.Adam(model.parameters())
    )
    assert plain.audit(sampling=ExactSum()).values.item() == pytest.approx(5.5 / 2.25)
    family = StateCollection([model, _TableState(h.space, [0.2, -0.9, 1.1])])
    sampler = GuidedMixture(mode="importance")
    state = MultiState(h.space, model=family, sampling=sampler, seed=923)
    driver = ExcitedVMC(
        h, state=state, optimizer=torch.optim.Adam(family.parameters()), objective=NES()
    )
    model.re.grad = torch.ones_like(model.re)
    before = model.re.detach().clone()
    rng = [torch.default_generator, state.sampler_rng, state.estimator_rng]
    snapshots = [g.get_state() for g in rng]
    first = driver.audit(sampling=sampler, n_samples=256, retain_observations=True)
    again = driver.audit(sampling=sampler, n_samples=256, seed=first.seed, retain_observations=True)
    assert first.source == "fresh" and sampler.diagnostics == {}
    assert first.estimate.observations is not None and again.estimate.observations is not None
    assert torch.equal(
        first.estimate.observations.batch.configurations,
        again.estimate.observations.batch.configurations,
    )
    assert all(torch.equal(g.get_state(), saved) for g, saved in zip(rng, snapshots, strict=True))
    assert torch.equal(model.re, before) and torch.equal(model.re.grad, torch.ones_like(before))
    assert (
        model.training
        and model.re.requires_grad
        and driver.iteration == 0
        and not driver.optimizer.state
    )


def test_audit_copies_sampler_state_but_keeps_table_bound_to_its_space():
    h = _system([1, 2, 4])
    model = _TableState(h.space, [1, 1, 1])
    rule = IndependentRule(h.space, torch.tensor([[0], [2]]), [1, 3])
    policy = GuidedMixture(rule=rule, n_chains=4, n_discard=2, guide_jump_prob=0)
    report = audit_subspace(
        h, states=model, sampling=policy, n_samples=64, seed=324, retain_observations=True
    )
    assert not policy.diagnostics
    assert report.estimate.observations is not None
    rows = report.estimate.observations.batch.configurations[:, 0]
    assert report.values.item() == pytest.approx((2.0 ** rows.double()).mean().item())
    with pytest.raises(ValueError, match="same space"):
        audit_subspace(_system([1, 2, 4]), states=model, sampling=policy, n_samples=64, seed=324)


@pytest.mark.distributed
def test_distributed_audit_with_empty_rank_and_chain_partition(distributed_device):
    p = SampleParallel(torch.distributed.group.WORLD)
    from tests._fixtures.dense import single_site

    h = single_site(torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)))
    state = _TableState(h.space, [1, 1, 1]).to(distributed_device)
    ids = torch.arange(8).repeat(4)
    t = torch.arange(len(ids)) // 8
    mask = ids % (p.size - 1) == p.rank
    batch = MeasureBatch(
        ((t[mask] + ids[mask]) % 3)[:, None],
        torch.zeros(int(mask.sum())),
        chain_ids=ids[mask],
        time_ids=t[mask],
    )
    # Reordering two mappings must not sum unrelated operators into a single matrix.
    identity = _DenseOp(h.space, np.eye(3))
    ops = {"H": h, "I": identity} if p.rank % 2 else {"I": identity, "H": h}
    result = audit_subspace(
        h,
        states=state,
        sampling=batch,
        parallel=p,
        reference_states=state,
        seed=333,
        observables=ops,
    )
    assert result.estimate.observables["I"].real.item() == pytest.approx(1)
    assert result.estimate.observables["H"].real.item() == pytest.approx(result.values.item())
    with pytest.raises(ValueError, match="observables"):
        estimate_subspace(
            h, states=state, sampling=batch, parallel=p, observables=ops if p.rank else None
        )
    with pytest.raises(ValueError, match="reference_states"):
        audit_subspace(
            h, states=state, sampling=batch, parallel=p, reference_states=state if p.rank else None
        )

    means = np.array([np.mean((j + np.arange(4)) % 3) + 1 for j in range(8)])
    assert result.values.item() == pytest.approx(means.mean())
    assert result.root_covariance is not None and result.root_covariance.item() == pytest.approx(
        means.var(ddof=1) / 8
    )
    assert result.mixing[0].chains == 8 and result.tracking is not None
    assert not result.gap_mixing
    assert result.max_chain_shift is not None and result.influential_chain_ids is not None
    delta = np.abs(means - means.mean()) / 7
    assert result.max_chain_shift.item() == pytest.approx(delta.max())
    assert delta[int(result.influential_chain_ids.item())] == pytest.approx(delta.max())
    assert result.tracking.principal_cosines.item() == pytest.approx(1)

    # Duplicate time 1 replaces time 2 on a different rank in the same four-row block.
    times = torch.arange(16)
    take = (times + 1) % p.size == p.rank
    for corrupt in (False, True):
        ids = times[take]
        batch = MeasureBatch(
            (ids % 3)[:, None],
            torch.zeros(len(ids)),
            chain_ids=torch.zeros_like(ids),
            time_ids=ids.masked_fill(ids == 2, 1) if corrupt else ids,
        )
        result = audit_subspace(
            h, states=state, sampling=batch, parallel=p, n_jackknife_blocks=4, seed=333
        )
        if corrupt:
            assert "invalid_blocks" in result.issues and result.half_widths is None
        else:
            assert "split_chain_history" in result.issues and result.half_widths is not None


def test_exact_rows_with_stochastic_edges_use_cross_residuals(monkeypatch):
    from nqs_torch.estimator import _cross_state

    space = Space([[Q(groups=())] * 2])
    h = _DenseOp(space, np.diag([1.0, 3.0]))
    state = _TableState(space, [1, 1])

    def pair(*args, **kwargs):
        return torch.tensor([[[3.0], [1.0]], [[5.0], [1.0]]], dtype=torch.float64).unbind(0)

    monkeypatch.setattr(_cross_state, "apply_operator_pair", pair)
    res = estimate_subspace(
        h, states=state, sampling=ExactSum(), action_method="semistochastic", action_threshold=10.0
    )
    # With E = 2 and norm² = 2, the two residuals give (1*3 + (-1)*(-1))/2.
    assert res.variances is not None
    torch.testing.assert_close(res.variances, torch.tensor([2.0], dtype=torch.float64))
    assert res.sampling_diagnostics["statistical_status"] == "stochastic_action"
    assert res.energy_errors is None


@pytest.mark.distributed
def test_cpu_measure_on_model_device_preserves_per_draw_weights(distributed_device):
    from nqs_torch.distributed import SampleParallel
    from tests._fixtures.dense import single_site

    h = single_site(torch.diag(torch.tensor([1.0, 3.0], dtype=torch.float64)))
    state = _TableState(h.space, [1, 1]).to(distributed_device)
    p = SampleParallel(torch.distributed.group.WORLD)
    n = 2 if p.rank == 0 else 0
    x = torch.arange(n)[:, None]
    batch = MeasureBatch(x, torch.zeros(n), counts=torch.tensor([3, 1])[:n])
    result = estimate_subspace(h, states=state, sampling=batch, parallel=p)
    torch.testing.assert_close(result.energies, result.energies.new_tensor([1.5]))
    info = result.sampling_diagnostics
    assert info["quadrature_weight_ess"] == 4 and info["max_quadrature_weight"] == 0.25
    assert info["statistical_status"] == "unavailable_metadata"
    assert batch.configurations.device.type == "cpu"

    tuples = TupleBatch(x[:, None], batch.log_measure, counts=batch.counts)
    nes = estimate_nes_matrix(h, states=state, sampling=tuples, parallel=p)
    torch.testing.assert_close(nes.eigenvalues.real, result.energies)
    assert nes.n_tuples == 4 and tuples.configurations.device.type == "cpu"


def test_retained_ritz_rows_reconstruct_complex_pencil_and_independent_edges(monkeypatch):
    from nqs_torch.estimator import _cross_state

    space = Space([[Q(groups=())] * 3])
    family = [_TableState(space, [1, 2, 0], [0, 1, 1]), _TableState(space, [0, 1, 1])]
    h = _DenseOp(space, [[0, 1j, 0], [-1j, 0, 1], [0, 1, 2]])
    x = torch.tensor([[2], [0], [2], [1], [0]])
    batch = MeasureBatch(
        x, torch.tensor([2.0, 1, 2, 3, -torch.inf]), weights=torch.tensor([1, 2, 1, 2, 0])
    )
    assert estimate_subspace(h, states=family, sampling=batch).observations is None

    def pair(*args, **kwargs):
        first = torch.arange(8, dtype=torch.float64).reshape(4, 2)
        return first, first + 2

    monkeypatch.setattr(_cross_state, "apply_operator_pair", pair)
    estimate = estimate_subspace(
        h,
        states=family,
        sampling=batch,
        retain_observations=True,
        action_method="direct",
        action_threshold=0.5,
    )
    rows = estimate.observations
    assert rows is not None and rows.independent_actions is not None
    assert torch.equal(rows.batch.configurations, x)
    assert (rows.amplitudes[-1] == 0).all() and (rows.actions[-1] == 0).all()
    assert torch.equal(rows.independent_actions[:4], rows.actions[:4] + 2)
    f, w = rows.amplitudes.numpy(), rows.weights.numpy()
    np.testing.assert_allclose(estimate.overlap, (w * f.conj().T) @ f, atol=1e-15)
    np.testing.assert_allclose(
        estimate.hamiltonian, (w * f.conj().T) @ rows.actions.numpy(), atol=1e-15
    )


def test_exact_rows_share_cache_only_for_the_same_space():
    sampler = ExactSum()
    a = Space([[Q(groups=())] * 4])
    b = Space([[Q(groups=())] * 2] * 2)
    first = sampler.configurations(a, device=torch.device("cpu"))
    assert sampler.configurations(a, device=torch.device("cpu")) is first
    rows = sampler.configurations(b, device=torch.device("cpu"))
    assert first.tolist() == [[0], [1], [2], [3]]
    assert rows.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]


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
