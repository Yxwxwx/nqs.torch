"""Independent physical spectra, blocked confidence intervals and frozen audits."""

import numpy as np
import pytest
import torch
from scipy.linalg import eigh
from scipy.stats import t

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC
from nqs_torch.estimator import audit_subspace
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch
from nqs_torch.vqs import FullSumState, MultiState

from ._dense import _DenseOp, _TableState


def _system(diagonal):
    space = Space([[Q(groups=())] * len(diagonal)])
    return _DenseOp(space, np.diag(diagonal))


def _columns(h, columns):
    return StateCollection([_TableState(h.space, c.real, c.imag.copy()) for c in columns])


def test_physical_tracking_uses_ritz_vectors_and_degenerate_subspaces():
    h = _system([1, 1.001, 3, 5])
    a, b, c, d = np.eye(4)
    result = audit_subspace(
        h,
        states=_columns(h, [a + c, b + 2j * d, a - c]),
        sampling=ExactSum(),
        reference_states=_columns(h, [c, a + 1j * b, b]),
        reference_energies=(1, 3, 4.2002),
        tolerance=1e-10,
        degeneracy_gap_tol=0.01,
    )
    assert result.source == "exact" and result.within_tolerance and not result.issues
    assert result.estimate.observations is None
    np.testing.assert_allclose(result.values, [1, 3, 4.2002, 2, 3.2002, 1.2002], atol=1e-12, rtol=0)
    track = result.tracking
    assert track is not None and track.assignment == (0, 2, 1)
    np.testing.assert_allclose(track.principal_cosines, [1, 1, 5**-0.5], atol=1e-12)
    np.testing.assert_allclose(track.cluster_cosines[0, 1], [1, 5**-0.5], atol=1e-12)


def test_paired_gap_intervals_from_independent_generalized_eigenproblems():
    generator = np.random.default_rng(1555)
    f = generator.normal(size=(7, 3)) + 1j * generator.normal(size=(7, 3))
    h = generator.normal(size=(7, 7)) + 1j * generator.normal(size=(7, 7))
    h = h + h.conj().T
    H = _DenseOp(_system(np.arange(7)).space, h)
    idx = generator.permutation(np.arange(84) % 7)
    weights = generator.uniform(0.1, 1.0, len(idx))
    measure = MeasureBatch(
        torch.from_numpy(idx[:, None]), torch.zeros(len(idx)), weights=torch.from_numpy(weights)
    )
    result = audit_subspace(
        H,
        states=_columns(H, f.T),
        sampling=measure,
        confidence=0.9,
        n_jackknife_blocks=7,
        reference_energies=[100, 101, 102],
        tolerance=0.01,
        retain_observations=True,
    )
    assert result.source == "provided" and result.within_tolerance is False
    assert result.estimate.observations is not None
    assert len(result.mixing) == 3 and all(m.status == "independent" for m in result.mixing)
    for metric in result.mixing:
        assert metric.weight_ess == pytest.approx(weights.sum() ** 2 / (weights @ weights))

    def spectrum(keep):
        bra = f[idx[keep]].conj().T * weights[keep]
        s = bra @ f[idx[keep]]
        m = bra @ (h @ f)[idx[keep]]
        a, b, c = eigh((m + m.conj().T) / 2, s, eigvals_only=True)
        return [a, b, c, b - a, c - a, c - b]

    replicas = np.array([spectrum(np.arange(84) // 12 != i) for i in range(7)])
    cov = np.cov(replicas.T, ddof=0) * 6
    np.testing.assert_allclose(result.values, spectrum(slice(None)), atol=1e-12)
    assert result.root_covariance is not None and result.half_widths is not None
    np.testing.assert_allclose(result.root_covariance, cov[:3, :3], atol=1e-12)
    np.testing.assert_allclose(
        result.half_widths, np.sqrt(np.diag(cov)) * t.ppf(1 - 0.1 / 12, 6), rtol=1e-10
    )


def test_no_qualification_on_frozen_chains_missing_replicas_or_rank_loss():
    h = _system([0, 0, 20, 20])
    f = _TableState(h.space, [1, 1, 1, 1])
    ids = torch.arange(4).repeat(8)
    x = (ids % 2)[:, None]
    result = audit_subspace(
        h,
        states=f,
        sampling=MeasureBatch(
            x, torch.zeros(len(x)), chain_ids=ids, time_ids=torch.arange(len(x)) // 4
        ),
        reference_energies=[0],
        tolerance=1e-10,
    )
    assert "static_chains" in result.issues and result.within_tolerance is None
    assert result.mixing[0].static_chains == 4 and result.mixing[0].status == "frozen"
    rank = audit_subspace(
        h, states=[f, f], sampling=ExactSum(), reference_energies=[10, 10], tolerance=1e-10
    )
    assert "rank_deficient" in rank.issues and rank.within_tolerance is None
    small = audit_subspace(h, states=f, sampling=MeasureBatch(x[:3], torch.zeros(3)))
    assert small.half_widths is None and "insufficient_samples" in small.issues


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


def test_audit_rejects_inapplicable_configuration():
    h = _system([0, 1])
    f = _TableState(h.space, [1, 2])
    with pytest.raises(ValueError, match="confidence"):
        audit_subspace(h, states=f, confidence=1)
    with pytest.raises(ValueError, match="max_r_hat"):
        audit_subspace(h, states=f, max_r_hat=0.9)
    with pytest.raises(ValueError, match="tolerance"):
        audit_subspace(h, states=f, tolerance=1)
    with pytest.raises(ValueError, match="n_samples"):
        audit_subspace(h, states=f, sampling=ExactSum(), n_samples=200)
    with pytest.raises(ValueError, match="n_samples"):
        audit_subspace(h, states=f, n_samples=True)
    with pytest.raises(TypeError, match="time_ids"):
        MeasureBatch(torch.zeros(4, 1, dtype=torch.int64), torch.zeros(4), time_ids=torch.zeros(4))
    only_times = MeasureBatch(
        (torch.arange(8) % 2)[:, None], torch.zeros(8), time_ids=torch.arange(8)
    )
    assert "unavailable_metadata" in audit_subspace(h, states=f, sampling=only_times).issues
    for values in (torch.tensor([float("nan")]), torch.tensor([1j]), torch.arange(2)):
        with pytest.raises(ValueError, match="reference"):
            audit_subspace(h, states=f, reference_energies=values)


@pytest.mark.distributed
def test_distributed_audit_with_empty_rank_and_chain_partition(distributed_device):
    p = SampleParallel(torch.distributed.group.WORLD)
    from .test_core import single_site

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
    result = audit_subspace(
        h, states=state, sampling=batch, parallel=p, reference_states=state, seed=333
    )
    means = np.array([np.mean((j + np.arange(4)) % 3) + 1 for j in range(8)])
    assert result.values.item() == pytest.approx(means.mean())
    assert result.root_covariance is not None and result.root_covariance.item() == pytest.approx(
        means.var(ddof=1) / 8
    )
    assert result.mixing[0].chains == 8 and result.tracking is not None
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
