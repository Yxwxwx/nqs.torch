"""Physical subspace diagnostics and direct spectrum ordering."""

import numpy as np
import pytest
import torch

from nqs_torch.estimator import estimate_nes_matrix, estimate_subspace, solve_generalized_ritz
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.sampler import ExactSum, MeasureBatch, TupleBatch

from ._dense import _DenseOp, _TableState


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


@pytest.mark.distributed
def test_cpu_measure_on_model_device_preserves_per_draw_weights(distributed_device):
    from nqs_torch.distributed import SampleParallel

    from .test_core import single_site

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


def test_exact_rows_share_cache_only_for_the_same_space():
    sampler = ExactSum()
    a = Space([[Q(groups=())] * 4])
    b = Space([[Q(groups=())] * 2] * 2)
    first = sampler.configurations(a, device=torch.device("cpu"))
    assert sampler.configurations(a, device=torch.device("cpu")) is first
    rows = sampler.configurations(b, device=torch.device("cpu"))
    assert first.tolist() == [[0], [1], [2], [3]]
    assert rows.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
