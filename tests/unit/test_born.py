"""Exact physical measures, volume bounds and Born sampling."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES, DirectAR
from nqs_torch.optimizer import MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import (
    AutoregressiveBorn,
    ExactSum,
    GuidedMixture,
    MeasureBatch,
    TupleBatch,
    born_log_marginal_bound,
)
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _TableState
from tests._fixtures.excited import ar_system
from tests._fixtures.samplers import direct


def test_exact_measures_force_and_metric():
    H, f, x = ar_system()
    a = f.amplitude(x).detach()
    q = a.abs().square().mean(1)
    counts = torch.arange(1, len(x) + 1)
    physical = MultiState(H.space, model=f, sampling=direct())
    physical.set_fixed_batch(MeasureBatch(x, q.log(), counts=counts, weights=q / counts))
    plain = MultiState(H.space, model=f, sampling=ExactSum())
    ref = NES().evaluate(H, plain, need_tangent=True)
    rows = torch.combinations(torch.arange(len(x)), r=2)
    w = torch.linalg.det(a[rows]).abs().square()
    active = w > 1e-24
    born = MultiState(H.space, model=f, sampling=AutoregressiveBorn())
    born.set_fixed_batch(TupleBatch(x[rows[active]], w[active].log(), weights=w[active]))
    detailed = NES(born_estimator="marginal", marginal_diagnostics=True)
    report = detailed.evaluate(H, born)
    quiet = detailed.evaluate(H, born, diagnostics=False)
    torch.testing.assert_close(report.force, quiet.force, rtol=0, atol=0)
    assert "marginal_max_inclusion" not in quiet.diagnostics
    assert report.diagnostics["marginal_tyler_method"] == "eigh"
    assert report.diagnostics["marginal_tyler_condition"] >= 1
    mass = torch.zeros_like(q).scatter_add_(0, rows.flatten(), (w / w.sum()).repeat_interleave(2))
    assert report.diagnostics["marginal_unique_rows"] == int((mass > 0).sum())
    assert report.diagnostics["marginal_max_inclusion"] == pytest.approx(float(mass.max()))
    assert report.diagnostics["marginal_effective_rows"] == pytest.approx(
        float(4 / mass.square().sum())
    )
    vector = torch.randn_like(ref.force)
    assert ref.tangent is not None
    for obj, state in [(NES(born_estimator="marginal"), born), (DirectAR(), physical)]:
        ev = obj.evaluate(H, state, need_tangent=True)
        assert ev.tangent is not None and ev.target is not None
        torch.testing.assert_close(ev.force, ref.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(ev.loss, ref.loss, atol=1e-10, rtol=0)
        design = ev.tangent.design_matrix()
        torch.testing.assert_close(design.T @ ev.target, ref.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(
            design.T @ (design @ vector), ref.tangent.matvec(vector), atol=1e-8, rtol=1e-9
        )
        build_gram = ev.tangent.replicated_gram_fn
        assert build_gram is not None
        counts = (len(design),)
        assert build_gram(counts, 1) is None
        gram = build_gram(counts, 64 << 20)
        assert gram is not None
        torch.testing.assert_close(gram, design @ design.T, atol=1e-9, rtol=1e-9)
        shift = 0.2
        result = solve_natural_gradient(
            MatrixFreeSR(diag_shift=shift, tolerance=1e-10, max_steps=80),
            force=ev.force,
            tangent=ev.tangent,
            target=ev.target,
        )
        normal = design.T @ design
        normal.diagonal().add_(shift)
        torch.testing.assert_close(
            result.direction, torch.linalg.solve(normal, ref.force), atol=1e-8, rtol=1e-8
        )
        assert result.residual < 1e-7
        dual = solve_natural_gradient(
            MinSR(diag_shift=shift, verify_blocked_residual=True),
            force=ev.force,
            tangent=ev.tangent,
            target=ev.target,
        )
        torch.testing.assert_close(dual.direction, result.direction, atol=1e-8, rtol=1e-8)
    with pytest.raises(ValueError, match="ar_mixture"):
        DirectAR().evaluate(H, plain)


def test_spare_column_partitions_cover_each_parameter_once():
    from nqs_torch.gradient._amplitude import RealParameterLayout
    from nqs_torch.objective._column_gram import _balanced_columns

    heads = [torch.nn.Sequential(*(torch.nn.Linear(8, 8) for _ in range(6))) for _ in range(3)]
    columns = [(i, head, RealParameterLayout(head)) for i, head in enumerate(heads)]
    for size in (1, 2, 3):
        parts = list(_balanced_columns(columns, size))
        assert [id(p) for _, _, part in parts for p in part.parameters] == [
            id(p) for head in heads for p in head.parameters()
        ]
        if size == 2:
            assert [part.n_parameters for _, _, part in parts] == [432, 432, 216, 216]
        else:
            assert parts == columns


def test_fixed_measure_checks_density_and_stale_state():
    space = Space([[Q(groups=())] * 4])
    values = torch.tensor([[2, 0], [1j, 0], [0, -3], [0, 4j]], dtype=torch.complex128)
    family = StateCollection([_TableState(space, col.real, col.imag) for col in values.T])
    rows = torch.arange(4)[:, None]
    sampler = GuidedMixture(
        guide=space.constrained_proposal,
        guide_strength=0.2,
        fixed_component_log_scales=[0.0, np.log(2.0)],
        component_weights=[0.25, 0.75],
    )
    mass = values.abs().square() @ torch.tensor([0.25, 0.75 / 4], dtype=torch.float64) + 0.2 / 4
    torch.testing.assert_close(sampler.fixed_log_measure(space, family, rows), mass.log())
    with pytest.raises(ValueError, match="fixed_component_log_scales"):
        GuidedMixture().fixed_log_measure(space, family, rows)
    guide = sampler.guide
    sampler.guide = Space([[Q(groups=())] * 4]).constrained_proposal
    with pytest.raises(ValueError, match="stale"):
        sampler.sample_measure(
            space, family, n_samples=0, generator=torch.Generator().manual_seed(82)
        )
    sampler.guide = guide
    with torch.no_grad():
        next(family.parameters()).add_(0.1)
    with pytest.raises(ValueError, match="stale"):
        sampler.fixed_log_measure(space, family, rows)


def test_born_row_bounds_match_ordered_minors_and_keep_small_marginals():
    rows = torch.arange(5)[:, None]
    values = torch.tensor([[1, 1j], [2, 3], [-1, 1], [0, 2], [0, 0]], dtype=torch.complex128)

    def model(x):
        return values[x[:, 0]].log() + x.new_tensor([1000, -1000])

    i, j = torch.meshgrid(rows[:, 0], rows[:, 0], indexing="ij")
    mass = torch.linalg.det(values[torch.stack((i, j), -1)]).abs().square().sum(1)
    probability = mass / mass.sum()
    full = born_log_marginal_bound(model, rows, chunk_size=2)
    torch.testing.assert_close(full.exp(), probability)
    assert torch.isneginf(full[-1])
    # Repetitions affect the count of visits, not the Gram sum.
    ids = torch.tensor([[1, 0], [2, 1], [1, 0]])
    partial = born_log_marginal_bound(model, rows[ids], chunk_size=1)
    assert (partial.exp() >= probability[ids] - 1e-12).all()
    distinct = born_log_marginal_bound(model, rows[:3])
    torch.testing.assert_close(partial, distinct[ids])

    logs = torch.tensor([[0, -torch.inf], [-torch.inf, 0], [-1000, -1000]], dtype=torch.float64)
    tiny = born_log_marginal_bound(lambda x: logs[x[:, 0]], rows[:3])
    assert float(tiny[2]) == pytest.approx(-2000.0)
    single = born_log_marginal_bound(lambda x: logs[x[:, 0], 0], rows[[2, 0, 2]])
    torch.testing.assert_close(single, logs[[2, 0, 2], 0] * 2)
    with pytest.raises(ValueError, match="rank"):
        born_log_marginal_bound(lambda x: torch.ones(len(x), 2), rows)
    with pytest.raises(ValueError, match="tuple size"):
        born_log_marginal_bound(model, rows[:3].reshape(1, 3, 1))


def test_replica_motion_ignores_single_observations_and_zero_weights():
    rows = torch.tensor([[[0], [1]], [[2], [3]], [[0], [1]], [[0], [2]]])
    batch = TupleBatch(rows, torch.zeros(4, dtype=torch.float64))
    # Chain 7 moves only at the second position, 9 swaps two rows,
    # 13 has no repeat and the final observation has zero weight.
    ordered = TupleBatch(
        rows[torch.tensor([0, 1, 3, 1, 2, 1])].clone(),
        batch.log_measure.new_zeros(6),
        chain_ids=torch.tensor([7, 9, 7, 9, 13, 7]),
        weights=torch.tensor([1, 1, 1, 1, 1, 0]),
    )
    ordered.configurations[3] = rows[1].flip(0)
    motion = ordered.local_support_counts()
    assert motion["n_replica_slots_with_multiple_draws_local"] == 4
    assert motion["n_static_replica_slots_local"] == 1

    empty = replace(ordered, weights=torch.zeros(6)).local_support_counts()
    assert not any(empty.values())


def test_sr_update_error_accounts_for_correlated_force_and_metric_changes():
    from nqs_torch.stats import compare_sr_updates

    rng = np.random.default_rng(45)
    a, b = rng.normal(size=(2, 8, 12))
    h, ref = a.T @ a, b.T @ b
    g, f = rng.normal(size=(2, 12))
    args = dict(reference_force=torch.from_numpy(f), reference_metric=torch.from_numpy(ref))
    for shift in (0.001, 0.03, 0.5):
        step = compare_sr_updates(
            torch.from_numpy(g), torch.from_numpy(h), diag_shift=shift, **args
        )
        exact = -np.linalg.solve(ref + shift * np.eye(len(f)), f)
        measured = -np.linalg.solve(h + shift * np.eye(len(g)), g)
        # These shifted rank-deficient problems can have very small individual
        # components. Check both vector error and the unscaled normal equations.
        for d, expected, matrix, rhs in (
            (step.update, measured, h, g),
            (step.reference, exact, ref, f),
        ):
            assert np.linalg.norm(d.numpy() - expected) < 1e-11 * np.linalg.norm(expected)
            assert np.linalg.norm(
                (matrix + shift * np.eye(12)) @ d.numpy() + rhs
            ) < 1e-11 * np.linalg.norm(rhs)
        np.testing.assert_allclose(
            step.metric_change + step.force_change, measured - exact, rtol=1e-9, atol=1e-9
        )
        assert step.cosine == pytest.approx(
            np.dot(exact, measured) / np.linalg.norm(exact) / np.linalg.norm(measured)
        )
    zero = compare_sr_updates(
        torch.zeros(3),
        torch.eye(3),
        reference_force=torch.zeros(3),
        reference_metric=torch.zeros(3, 3),
        diag_shift=0.5,
    )
    assert zero.relative_error is None and zero.cosine is None
    with pytest.raises(ValueError, match="symmetric"):
        compare_sr_updates(
            torch.from_numpy(g), torch.from_numpy(np.tril(h)), diag_shift=0.1, **args
        )
