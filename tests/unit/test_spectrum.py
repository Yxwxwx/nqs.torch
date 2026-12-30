"""Generalized eigenproblems, physical root tracking and independent uncertainty."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.linalg import eigh
from scipy.stats import t

from nqs_torch.estimator import (
    audit_subspace,
    estimate_subspace,
    solve_generalized_ritz,
)
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.sampler import ExactSum, MeasureBatch
from tests._fixtures.dense import _DenseOp, _system, _TableState


def test_shuffled_chain_ritz_matches_independent_complex_pencils():
    from nqs_torch.estimator._jackknife import _jackknife_ritz
    from nqs_torch.estimator._subspace_statistics import _estimate_mcmc_tau_int

    rng = np.random.default_rng(22735)
    chains = np.repeat([-17, 5, 2**41, 2**44], 6)
    times = np.tile(np.arange(6), 4)
    perm = rng.permutation(len(times))
    weights = rng.dirichlet(np.ones(len(times)))
    f = rng.normal(size=(len(times), 3)) + 1j * rng.normal(size=(len(times), 3))
    hf = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    expected = []
    for omitted in np.unique(chains):
        w = weights * (chains != omitted)
        left = f.conj().T * w
        gram, projected = left @ f, left @ hf
        inv = np.linalg.inv(np.linalg.cholesky(gram))
        white = inv @ ((projected + projected.conj().T) / 2) @ inv.conj().T
        expected.append(np.linalg.eigvalsh(white))

    def shuffled(x):
        return torch.from_numpy(x[perm])

    jk = _jackknife_ritz(
        shuffled(weights),
        shuffled(f),
        shuffled(hf),
        shuffled(chains),
        1e-10,
        2,
        time_ids=shuffled(times),
    )
    assert jk.status == "valid" and jk.energies is not None
    np.testing.assert_allclose(jk.energies.numpy(), expected, atol=1e-12, rtol=1e-12)

    # A short chain is excluded. The two others are truncated to their common length.
    labels = np.repeat([100, -2, 44], [3, 5, 6])
    ticks = np.concatenate([np.arange(n) for n in (3, 5, 6)])
    perm = rng.permutation(len(ticks))
    values = ticks.astype(float)
    values[-1] = 1000
    tau = _estimate_mcmc_tau_int(shuffled(values), shuffled(labels), shuffled(ticks))
    assert tau == pytest.approx(2.0)


def test_stationary_chains_can_give_exactly_wrong_ritz_roots():
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.diag([0.0, 0.0, 20.0, 20.0]))
    family = StateCollection([_TableState(space, [1, 0, 1, 0]), _TableState(space, [0, 1, 0, 1])])
    exact = estimate_subspace(h, states=family, sampling=ExactSum())
    torch.testing.assert_close(exact.energies, torch.full_like(exact.energies, 10.0))
    assert exact.sampling_diagnostics["statistical_status"] == "exact_sum"
    ids = torch.arange(8).repeat(32)
    batch = MeasureBatch(
        (ids % 2)[:, None],
        torch.zeros(len(ids), dtype=torch.float64),
        chain_ids=ids,
        time_ids=torch.arange(32).repeat_interleave(8),
    )
    result = estimate_subspace(h, states=family, sampling=batch, n_jackknife_blocks=8)
    assert (
        result.energies.eq(0).all()
        and result.energy_errors is not None
        and result.energy_errors.eq(0).all()
    )
    info = result.sampling_diagnostics
    assert info["n_static_chains"] == info["n_chains_with_multiple_draws"] == 8


def test_direct_spectrum_keeps_each_imaginary_part_with_its_root():
    roots = torch.tensor([4 + 5j, -1 + 6j, 2 - 8j], dtype=torch.complex128)
    result = solve_generalized_ritz(torch.eye(3, dtype=roots.dtype), torch.diag(roots))
    torch.testing.assert_close(result.nes_direct_eigenvalues, roots[[1, 2, 0]])


def test_real_subspace_keeps_complex_spin_action_and_exact_row_mass():
    space = Space([[Q(groups=())] * 2])
    h = _DenseOp(space, np.diag([1.0, 3.0]))
    # Phase-rotated singlet/triplet block, S² = I + sigma_y.
    spin = _DenseOp(space, [[1, -1j], [1j, 1]])
    state = _TableState(space, [1, 1])
    state.real_amplitudes = True
    for sampling in (ExactSum(), MeasureBatch(torch.arange(2)[:, None], torch.zeros(2))):
        res = estimate_subspace(h, states=state, sampling=sampling, spin_operator=spin)
        assert res.spin_squared is not None and res.spin_variances is not None
        torch.testing.assert_close(res.spin_squared, torch.ones_like(res.spin_squared))
        torch.testing.assert_close(res.spin_variances, torch.ones_like(res.spin_variances))
        assert res.sampling_diagnostics["quadrature_weight_ess"] == 2
        assert res.sampling_diagnostics["max_quadrature_weight"] == 0.5


def test_zero_mass_rows_do_not_set_the_physical_scale():
    space = Space([[Q(groups=())] * 3])
    h = _DenseOp(space, np.diag([1.0, 3.0, 5.0]))
    state = _TableState(space, [1.0, 1.0, 1e280])
    x = torch.arange(3)[:, None]
    batch = MeasureBatch(x, torch.tensor([0.0, 0.0, -torch.inf]), weights=torch.tensor([1, 1, 0]))
    result = estimate_subspace(h, states=state, sampling=batch, observables={"H": h})
    torch.testing.assert_close(result.energies, torch.tensor([2.0], dtype=torch.float64))
    torch.testing.assert_close(result.observables["H"].real.diag(), result.energies)
    assert result.sampling_diagnostics["n_distinct_physical_rows_local"] == 2


def test_unknown_measure_normalization_cancels_across_tiles():
    space = Space([[Q(groups=())] * 2])
    h = _DenseOp(space, np.diag([1.0, 3.0]))
    state = _TableState(space, [1.0, 2.0])
    x = torch.arange(2)[:, None]
    for shift in (-2000, 0, 2000):
        # After dividing by sqrt(u), the two physical rows have equal mass.
        log_u = shift + torch.tensor([1.0, 4.0], dtype=torch.float64).log()
        result = estimate_subspace(h, states=state, sampling=MeasureBatch(x, log_u), chunk_size=1)
        torch.testing.assert_close(
            result.energies, torch.tensor([2.0], dtype=torch.float64), atol=1e-12, rtol=0
        )
        assert result.variances is not None
        torch.testing.assert_close(
            result.variances, torch.ones_like(result.variances), atol=1e-12, rtol=0
        )


def test_jackknife_errors_survive_rescaling_and_ritz_rejects_bad_tolerances():
    from nqs_torch.estimator._jackknife import _find_degenerate_clusters, _jackknife_error

    samples = torch.tensor([1.0, 2, 3, 4], dtype=torch.float64)
    for scale in (1e-230, 1e240):
        error = _jackknife_error(samples * scale)
        assert float(error / scale) == pytest.approx(np.sqrt(15.0 / 4))
    with pytest.raises(ValueError, match="gap_tol"):
        _find_degenerate_clusters(samples, float("inf"))
    for value in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rank_tol"):
            solve_generalized_ritz(torch.eye(2), torch.eye(2), rank_tol=value)
        with pytest.raises(ValueError, match="hermitian_tol"):
            solve_generalized_ritz(torch.eye(2), torch.eye(2), hermitian_tol=value)
    with pytest.raises(ValueError, match="square"):
        solve_generalized_ritz(torch.empty(0, 0), torch.empty(0, 0))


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

    assert len(result.gap_mixing) == 3 and result.max_chain_shift is None
    labels = np.asarray([111, 7, -16, 9, 51, 2**40, 2**45], dtype=np.int64)
    grouped = MeasureBatch(
        measure.configurations,
        measure.log_measure,
        weights=measure.weights,
        chain_ids=torch.from_numpy(np.repeat(labels, 12)),
        time_ids=torch.arange(12).repeat(7),
    )
    audit = audit_subspace(H, states=_columns(H, f.T), sampling=grouped)
    shifts = abs(replicas - np.asarray(spectrum(slice(None))))
    assert audit.max_chain_shift is not None and audit.influential_chain_ids is not None
    np.testing.assert_allclose(audit.max_chain_shift, shifts.max(axis=0), atol=1e-12)
    np.testing.assert_array_equal(audit.influential_chain_ids, labels[shifts.argmax(axis=0)])
    # Build the paired influence on independent complex Ritz vectors.
    bra = f[idx].conj().T * weights
    hproj = bra @ (h @ f)[idx]
    e, c = eigh((hproj + hproj.conj().T) / 2, bra @ f[idx])
    psi = f[idx] @ c
    u = (psi.conj() * ((h @ f)[idx] @ c - psi * e)).real
    assert len(audit.gap_mixing) == 3
    for stats, (i, j) in zip(audit.gap_mixing, ((1, 0), (2, 0), (2, 1)), strict=True):
        vals = (u[:, i] - u[:, j]).reshape(14, 6)
        r2 = 5 / 6 + vals.mean(axis=1).var(ddof=1) / vals.var(axis=1, ddof=1).mean()
        assert stats.split_r_hat == pytest.approx(np.sqrt(r2))
        assert stats.effective_samples is not None and stats.effective_samples > 0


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
