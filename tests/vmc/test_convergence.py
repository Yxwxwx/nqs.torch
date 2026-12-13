"""Small counterexamples for checkpoint starts, statistical validity and update safety."""

import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.nes_sa_nnbf import (
    evaluate_balanced,
    evaluation_quality,
    initialize_from,
    missing_mass_lower_bound,
    neighbor_support,
    physical_proposal,
    ritz_report,
    run,
)
from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.checkpoint import load_model_state, load_tuple_configurations, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC
from nqs_torch.driver._loop import run_steps
from nqs_torch.estimator import estimate_subspace, solve_generalized_ritz
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import QGT, MinSR
from nqs_torch.optimizer._excited_solver import _bounded_minsr
from nqs_torch.optimizer._gram import implicit_dual_solve
from nqs_torch.optimizer.solver import SolveResult, conjugate_gradient, pipelined_conjugate_gradient
from nqs_torch.sampler import (
    ExactSampler,
    ExactSum,
    GuidedMixture,
    MeasureBatch,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
    born_log_marginal_bound,
)
from nqs_torch.sampler.rules import CompositeRule, ConstrainedRule, IndependentRule
from nqs_torch.vqs import MCState, MultiState

from .test_excited_states import _DenseOp, _TableState


def test_stationary_chains_can_give_exactly_wrong_ritz_roots():
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.diag([0.0, 0.0, 20.0, 20.0]))
    family = StateCollection([_TableState(space, [1, 0, 1, 0]), _TableState(space, [0, 1, 0, 1])])
    settings = dict(min_ritz_ess=64, max_ritz_weight=0.05, max_ritz_drift_eh=0.001)
    exact = estimate_subspace(h, states=family, sampling=ExactSum())
    torch.testing.assert_close(exact.energies, torch.full_like(exact.energies, 10.0))
    assert evaluation_quality(exact, settings) == ("exact_sum", [])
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
    assert evaluation_quality(result, settings) == (
        "underresolved_mixing",
        ["underresolved_mixing"],
    )
    info = result.sampling_diagnostics
    assert info["n_static_chains"] == info["n_chains_with_multiple_draws"] == 8
    partial = replace(result, sampling_diagnostics=dict(info, n_static_chains=1))
    assert evaluation_quality(partial, settings) == ("resolved", [])
    assert (
        evaluation_quality(replace(partial, energy_errors=None), settings)[0]
        == "underresolved_statistics"
    )
    bad = replace(
        result,
        energy_errors=torch.full_like(result.energies, torch.nan),
        sampling_diagnostics=dict(
            info,
            statistical_status="invalid_blocks",
            invalid_reasons=["replica_rank_drop"],
            ritz_importance_ess=[1, 1],
            ritz_time_halves=None,
        ),
    )
    assert ritz_report(bad)["ritz_se_eh"] is None
    assert ritz_report(bad)["ritz_statistics_issues"] == [
        "replica_rank_drop",
        "invalid_root_errors",
    ]
    assert set(evaluation_quality(bad, settings)[1]) == {
        "underresolved_mixing",
        "underresolved_statistics",
        "underresolved_coverage",
        "underresolved_drift",
    }


def test_balanced_proposal_preserves_physical_density_and_counts_each_row_once():
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.diag([1.0, 1.0, 2.0, 2.0]))
    values = torch.tensor([[2, 0], [1j, 0], [0, -3], [0, 4j]], dtype=torch.complex128)
    family = StateCollection([_TableState(space, col.real, col.imag) for col in values.T])
    rows = torch.arange(4)[:, None]
    table = dict(max_rows=4, table_probability=0.75)
    sampler = GuidedMixture(
        guide=space.constrained_proposal,
        guide_strength=0.2,
        fixed_component_log_scales=[0.0, np.log(2.0)],
        component_weights=[0.25, 0.75],
    )
    info, log_total = physical_proposal(h, family, sampler, rows, table, 1)
    mass = values.abs().square() @ torch.tensor([0.25, 0.75 / 4], dtype=torch.float64) + 0.2 / 4
    torch.testing.assert_close(sampler.fixed_log_measure(space, family, rows), mass.log())
    with pytest.raises(ValueError, match="fixed_component_log_scales"):
        GuidedMixture().fixed_log_measure(space, family, rows)
    torch.testing.assert_close(log_total.exp(), mass.sum())
    assert info["table_rows"] == 4
    manual = IndependentRule(space, rows, mass, table_probability=0.75)
    x = rows.repeat(32, 1)
    torch.testing.assert_close(
        sampler.rule(space, x, generator=torch.Generator().manual_seed(82)),
        manual(space, x, generator=torch.Generator().manual_seed(82)),
    )
    seen = torch.tensor([2, 0, 2, 2])
    batch = MeasureBatch(rows[seen], mass[seen].log())
    assert missing_mass_lower_bound(batch, log_total) == pytest.approx(
        float(mass[[1, 3]].sum() / mass.sum())
    )
    state = SimpleNamespace(
        model=family,
        device=rows.device,
        parallel=SampleParallel(),
        sampler_state=TupleSamplerState(rows.reshape(2, 2, 1)),
        chunk_size=2,
    )
    settings = dict(
        sampler=dict(n_chains=8, n_discard=4),
        seed=219,
        n_blocks=8,
        pilot_rows=128,
        n_physical_rows=512,
        min_pilot_ess=2,
        min_ritz_ess=8,
        max_ritz_weight=0.1,
        max_ritz_drift_eh=1e-10,
        independent_proposal=dict(table, rule_probability=0.5),
        action=dict(spin_operator=_DenseOp(space, np.zeros((4, 4)))),
    )
    engine = SimpleNamespace(H=h, state=state)
    result = evaluate_balanced(engine, ConstrainedRule(), settings)
    assert result["ritz_roots_eh"] == pytest.approx([1.0, 2.0], abs=1e-12)
    assert result["missing_mass_lower_bound_local"] == pytest.approx(0, abs=1e-12)
    assert result["independent_proposal_local"]["rule_probability"] == 0.5
    limited = dict(settings, independent_proposal=dict(table, max_rows=3))
    with pytest.raises(MemoryError, match="max_rows"):
        evaluate_balanced(engine, ConstrainedRule(), limited)
    chain = _DenseOp(space, np.eye(4, k=1) + np.eye(4, k=-1))
    seeds = rows[[0, 3, 3]]
    assert neighbor_support(chain, seeds, 2, max_centers=0).equal(rows[[0, 3]])
    assert neighbor_support(chain, seeds, 3, max_centers=1).equal(rows[[0, 2, 3]])
    with pytest.raises(MemoryError, match="max_rows"):
        neighbor_support(chain, seeds, 2, max_centers=1)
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


def test_direct_spectrum_keeps_each_imaginary_part_with_its_root():
    roots = torch.tensor([4 + 5j, -1 + 6j, 2 - 8j], dtype=torch.complex128)
    result = solve_generalized_ritz(torch.eye(3, dtype=roots.dtype), torch.diag(roots))
    torch.testing.assert_close(result.nes_direct_eigenvalues, roots[[1, 2, 0]])


def test_minsr_checks_lifted_direction_on_badly_scaled_rows():
    x = torch.tensor(
        [
            [-3761.451764142931, -803.6736752022855],
            [-3677.7158320914596, -5658.108282140271],
            [5202.845910422507, 1363.715350029826],
            [2236.321685811884, 5098.066607312728],
        ],
        dtype=torch.float64,
    )
    y = x.new_tensor(
        [1.7616098745136384, -0.7179265803716424, -0.7876182344278679, -0.25606505971412785]
    )
    solver = MinSR(diag_shift=0.001, tolerance=1e-10)
    with pytest.raises(NumericalSolverError, match="primal residual"):
        solver.solve_target(QGT.from_design(x, complex_rows=False), y, euclidean=True)

    calls = []

    def blocked(mat, method):
        def mv(v):
            calls.append(True)
            return mat.T @ (mat @ v)

        tangent = SimpleNamespace(
            design_blocks_fn=lambda n: mat.split(n, dim=1),
            matvec=mv,
            adjoint_euclidean=lambda v: mat.T @ v,
        )
        return _bounded_minsr(
            method, tangent, y, mat.T @ y, SampleParallel(), (4,), block_columns=1
        )

    with pytest.raises(NumericalSolverError, match="ridge_resolution"):
        blocked(x, solver)
    assert len(calls) == 1
    clean = blocked(x / 1e4, solver)
    assert (
        clean.estimated_primal_residual is not None
        and clean.independently_recomputed_residual is None
    )
    verified = blocked(x / 1e4, replace(solver, verify_blocked_residual=True))
    assert len(calls) == 2 and verified.residual_check_reason == "requested"
    assert verified.independently_recomputed_residual == verified.residual
    torch.testing.assert_close(clean.direction, verified.direction)


def test_tiny_nonzero_force_survives_cg_and_implicit_minsr():
    tangent = SimpleNamespace(adjoint_euclidean=lambda v: v, matvec=lambda v: v, jvp=lambda v: v)
    for scale in (1e-200, 1e-315, 1e200):
        rhs = torch.tensor([scale, -scale], dtype=torch.float64)
        original = rhs.clone()
        for cg in (conjugate_gradient, pipelined_conjugate_gradient):
            result = cg(lambda v: v, rhs)
            assert torch.equal(result.direction, original) and result.iterations == 1
        dual, steps, _ = implicit_dual_solve(
            rhs.new_zeros((2, 2)), rhs, 1.0, SampleParallel(), tolerance=1e-8, max_steps=2
        )
        assert steps == 1 and torch.equal(dual, original)
        if scale != 1e-315:
            implicit = _bounded_minsr(
                MinSR(diag_shift=1, solver="cg"), tangent, rhs, rhs, SampleParallel(), (2,)
            )
            torch.testing.assert_close(implicit.direction, original / 2, atol=0, rtol=1e-12)
        assert torch.equal(rhs, original)


def test_fp64_vmc_rejects_invalid_direction_before_step():
    space = Space([[Q(), Q()]])

    class LogValues(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.slope = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))

        def forward(self, x):
            return self.slope * x[:, 0]

    model = LogValues()
    state = MCState(model, ExactSampler(space), n_samples=16, seed=58)
    bad = SimpleNamespace(
        direction=lambda *args, **kwargs: SolveResult(
            torch.tensor([torch.nan], dtype=torch.float64), 0.0, 1
        )
    )
    engine = VMC(
        None,
        state=state,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        estimator=lambda h, m, x, *, generator: x[:, 0].double(),
        preconditioner=bad,
    )
    with pytest.raises(FloatingPointError, match="direction"):
        engine.step(diagnostics=False)
    assert engine.iteration == 0 and model.slope.item() == 0.1 and model.slope.grad is None
    engine.preconditioner = None

    def inject_nonfinite(*_):
        model.slope.detach().fill_(torch.inf)

    engine.optimizer.register_step_post_hook(inject_nonfinite)
    with pytest.raises(FloatingPointError, match="nonfinite parameters"):
        engine.step(diagnostics=False)
    assert engine.iteration == 0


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


def test_immutable_model_proposal_and_fresh_checkpoint_starts(tmp_path):
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.ones((4, 4)))
    values = torch.tensor([[1, 1j], [2, 3], [-1, 1], [0, 2]], dtype=torch.complex128)
    family = StateCollection([_TableState(space, col.real, col.imag) for col in values.T])
    rows = torch.arange(4)[:, None]
    # Enumerate all ordered two-row minors. Column scales cancel in the normalized law.
    i, j = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
    mass = torch.linalg.det(values[torch.stack([i, j], dim=-1)]).abs().square().sum(1)
    manual = IndependentRule(space, rows, mass)
    learned = IndependentRule.from_model(
        space, rows, lambda x: family(x) + x.new_tensor([1000, -1000]), chunk_size=1
    )

    def draw(rule):
        return rule(space, rows.repeat(16, 1), generator=torch.Generator().manual_seed(93))

    torch.testing.assert_close(draw(learned), draw(manual))
    # Sum the ordered minor probabilities of all pairs containing each row.
    inclusion = 2 * mass / mass.sum()
    assert learned.expected_distinct_rows(3) == pytest.approx(
        float((1 - (1 - inclusion) ** 3).sum())
    )
    with pytest.raises(ValueError, match="from_model"):
        manual.expected_distinct_rows(3)
    single = IndependentRule.from_model(space, rows, lambda x: -1000.0 * x[:, 0].double())
    assert single.expected_distinct_rows(100) == 1.0
    with pytest.raises(ValueError, match="rank"):
        IndependentRule.from_model(space, rows, lambda x: torch.zeros(len(x), 2))
    sampler = NESMetropolis(mode="born", n_chains=3, n_discard=0, guide_jump_prob=0.0)
    state = MultiState(space, model=family, sampling=sampler, n_samples=6)
    engine = ExcitedVMC(
        h, state=state, objective=NES(), optimizer=torch.optim.SGD(family.parameters(), lr=0.01)
    )
    starts = rows[torch.tensor([[0, 1], [2, 3], [2, 0]])]
    state.sampler_state = TupleSamplerState(
        starts, sweeps=12, accepted=2, attempts=4, guide_identity="old"
    )
    src = tmp_path / "seed.chk"
    save_checkpoint(engine, src, fingerprint="previous")
    assert torch.equal(load_tuple_configurations(src), starts)
    origin = dict(
        sha256=sha256(src.read_bytes()).hexdigest(),
        use_checkpoint_walkers=True,
        independent_proposal=dict(max_rows=4),
    )
    rng = state.sampler_rng.get_state()
    base_rule = sampler.rule
    report = initialize_from(engine, src, origin)
    assert isinstance(sampler.rule, IndependentRule)
    assert report is not None and report["table_sha256"] == sampler.rule.fingerprint()
    assert state.sampler_state.sweeps == 0 and state.sampler_state.guide_identity is None
    assert torch.equal(state.sampler_rng.get_state(), rng)
    batch = state.draw_tuple_batch()
    oracle = torch.linalg.det(values[batch.configurations[:, :, 0]]).abs().log() * 2
    torch.testing.assert_close(batch.log_measure, oracle)
    resumed = initialize_from(engine, src, origin, resume=True)
    assert resumed is not None and resumed["table_sha256"] == report["table_sha256"]
    assert state.sampler_state.sweeps == 2
    sampler.rule = base_rule
    mixed = initialize_from(
        engine, src, dict(origin, independent_proposal=dict(max_rows=4, rule_probability=0.5))
    )
    assert mixed is not None and mixed["table_sha256"] == report["table_sha256"]
    assert isinstance(sampler.rule, CompositeRule)
    assert mixed["rule_probability"] == 0.5 and sampler.rule.rules[1] is base_rule
    assert any(tensor.shape == rows.shape for tensor in sampler.rule.storage_tensors())
    with pytest.raises(ValueError, match="SHA256"):
        initialize_from(engine, src, dict(origin, sha256="wrong"))

    # A pilot bank can be used with a weight-only checkpoint. No archived
    # sampler state or cached probability is needed to reconstruct the rule.
    state.sampler_state = None
    sampler.rule = base_rule
    seed = tmp_path / "initial.chk"
    save_checkpoint(engine, seed, fingerprint="weights")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    support = pilot / "rows.npy"
    np.save(support, rows.numpy(), allow_pickle=False)
    bank = dict(path=support.name, sha256=sha256(support.read_bytes()).hexdigest())
    proposal = dict(max_rows=len(rows), support=bank)
    cold = dict(sha256=sha256(seed.read_bytes()).hexdigest(), independent_proposal=proposal)
    info = initialize_from(engine, seed, cold, directory=pilot)
    assert info is not None and info["table_sha256"] == report["table_sha256"]
    assert info["support_sha256"] == bank["sha256"] and info["start"] == "sector"
    assert state.sampler_state is None
    restored = initialize_from(engine, seed, cold, resume=True, directory=pilot)
    assert restored is not None and restored["table_sha256"] == info["table_sha256"]
    proposal["max_rows"] = len(rows) - 1
    with pytest.raises(MemoryError, match="max_rows"):
        initialize_from(engine, seed, cold, directory=pilot)
    np.save(support, rows.numpy().astype(np.int32), allow_pickle=False)
    with pytest.raises(ValueError, match="support SHA256"):
        initialize_from(engine, seed, cold, directory=pilot)
    bank["sha256"] = sha256(support.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="int64"):
        initialize_from(engine, seed, cold, directory=pilot)


def test_born_retries_balance_all_table_and_sector_paths(monkeypatch):
    # Hold row 0 fixed. Row 3 is reachable only through the uniform sector branch.
    space = Space([[Q(groups=())] * 4])
    rows = torch.arange(4)[:, None]
    weights = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    rule = IndependentRule(space, rows[:3], weights, retry_occupied=True)
    assert rule.fingerprint() != IndependentRule(space, rows[:3], weights).fingerprint()
    # Integrate over both mixture branches, every sector draw and every retry sequence.
    paths = torch.cartesian_prod(torch.arange(2), torch.arange(4), *[torch.arange(3)] * 4)
    gate, sector, picks = paths[:, :1], paths[:, 1:2], paths[:, 2:]
    prob = weights[picks].prod(1) / 8
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: next(uniforms))
    monkeypatch.setattr(rule, "_draw_table", lambda count, generator: picks.flatten())
    # Three nonzero two-row determinant weights from the same two-column family.
    psi = torch.tensor([[1, 0], [1, 2], [2, 1], [0, 3]], dtype=torch.float64)
    pi = torch.linalg.det(
        psi[torch.stack((torch.zeros(4, dtype=torch.long), torch.arange(4)), 1)]
    ).square()
    flow = torch.zeros((4, 4), dtype=torch.float64)
    for i in range(1, 4):
        uniforms = iter([(sector.T + 0.5) / 4, (gate + 0.5) / 2])
        x = rows[i].expand(len(paths), 1)
        tuples = torch.stack((torch.zeros_like(x), x), 1)
        y, ratio = rule.propose_born(space, x, tuples, generator=torch.Generator())
        j = y[:, 0]
        assert (j != 0).all()
        flow[i].scatter_add_(0, j, prob * torch.minimum(pi[i], pi[j] * ratio.exp()))
        assert (flow[i, 1:] > 0).all()
        assert (ratio[j == i] == 0).all()
    torch.testing.assert_close(flow, flow.T, rtol=1e-13, atol=1e-14)


def test_stage_proposal_restarts_from_its_boundary_without_resetting_adam(tmp_path):
    integrals = tmp_path / "input.npz"
    np.savez(integrals, ecore=0.0, h1e=np.diag([-1.0, 0, 1]), g2e=np.zeros((3,) * 4))
    manifest = dict(
        case="test",
        n_sites=3,
        n_electrons=2,
        n_states=2,
        two_s=0,
        two_sz=0,
        ecore=0.0,
        integrals=integrals.name,
        npz_sha256=sha256(integrals.read_bytes()).hexdigest(),
        ansatz=dict(
            spin_tree=[1, 1, 0],
            representation="electron",
            hidden_sizes=[4],
            n_orbital_sets=1,
            backbone="spatial_mlp",
        ),
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    base = dict(n_tuples=16, diag_shift=0.01, learning_rate=0.001)
    table = dict(max_rows=9, max_centers=2, rule_probability=0.5, retry_occupied=True)
    cfg = dict(
        input_manifest="manifest.json",
        checkpoint_interval=1,
        seed=19,
        sampler_seed=23,
        decomposition="real_interpolation",
        chunk_size=16,
        budget_bytes=128 << 20,
        proposal_rules=["uniform"],
        sampler=dict(mode="born", n_chains=8, n_discard=2),
        action=dict(action_method="exact"),
        adamw={},
        solver={},
        stages=[
            dict(base, until=1),
            dict(
                base,
                until=3,
                n_chains=16,
                n_tuples=32,
                n_rethermalize=1,
                independent_proposal=table,
            ),
            dict(base, until=4),
        ],
    )
    path = tmp_path / "run.json"
    path.write_text(json.dumps(cfg))

    def train(name, *, resume=False, stop=None):
        output = tmp_path / name
        args = SimpleNamespace(
            config=path,
            output=output,
            resume=resume,
            stop_at=stop,
            profile_step=None,
            evaluate=False,
        )
        run(args, torch.device("cpu"), SampleParallel(), monitor_updates=name == "split")
        return output / "state.chk"

    full = train("full")
    boundary = train("split", stop=1)
    initial_bank = load_tuple_configurations(boundary)
    expanded = train("split", resume=True, stop=2)
    assert len(load_tuple_configurations(expanded)) == 16
    assert load_tuple_configurations(expanded.parent / "proposal-1.chk").equal(initial_bank)
    split = train("split", resume=True)
    original = load_model_state(full)
    restored_model = load_model_state(split)
    assert original.keys() == restored_model.keys()
    for key, value in original.items():
        if isinstance(value, torch.Tensor):
            assert value.equal(restored_model[key])
        else:
            assert value == restored_model[key]
    assert load_tuple_configurations(full).equal(load_tuple_configurations(split))
    records = [json.loads(s) for s in (split.parent / "rank-0.jsonl").read_text().splitlines()]
    samples = [s["sampling"] for s in records if s["event"] == "step"]
    for s in records:
        if s["event"] == "step":
            assert s["diagnostics"]["direction_norm"] > 0
            assert s["diagnostics"]["displacement_norm"] > 0
    assert [s["n_chains"] for s in samples] == [8, 16, 16, 8]
    assert [s["sweeps_discarded"] for s in samples] == [2, 1, 1, 0]
    assert [s["sweeps_retained"] for s in samples] == [2, 2, 2, 2]
    first, restored = [s for s in records if s["event"] == "stage_proposal"]
    assert first["table_sha256"] == restored["table_sha256"]
    assert first["source_tuples"] == 8
    assert 2 <= first["source_distinct_rows"] <= 9
    assert 2 <= first["table_iid_expected_rows"] <= 9
    assert first["table_iid_expected_rows"] == restored["table_iid_expected_rows"]
    assert not first["resume"] and restored["resume"]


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_born_graph_replays_live_parameters_scales_and_preserves_rng():
    from nqs_torch.memory import MemoryPolicy

    class Head(torch.nn.Module):
        def __init__(self, sign):
            super().__init__()
            self.register_buffer("offset", torch.tensor(0.03, device="cuda", dtype=torch.float64))
            self.slope = torch.nn.Parameter(torch.tensor(sign, device="cuda", dtype=torch.float64))

        def forward(self, x):
            return self.slope * (x[:, 0].double() + self.offset)

    space = Space([[Q(groups=())] * 5])
    h = _DenseOp(space, np.ones((5, 5)))
    model = StateCollection([Head(-0.3), Head(0.6)])
    sampler = NESMetropolis(mode="born", n_chains=8, n_discard=1, guide_jump_prob=0.0)
    state = MultiState(
        space,
        model=model,
        sampling=sampler,
        n_samples=32,
        seed=45,
        device="cuda",
        memory=MemoryPolicy(budget_bytes=1 << 30),
    )
    model.cuda_graph_safe = True
    plan = state.plan_memory(h)
    assert plan is not None and plan["sampler_graph_bytes"] > 0
    graph = state._row_graph
    assert graph is not None

    def compare():
        rng = state.sampler_rng.get_state()
        old = state.sampler_state
        assert old is None or isinstance(old, TupleSamplerState)
        batch = state.draw_tuple_batch()
        if old is not None:
            changed = (batch.configurations[-8:] != old.configurations).any(-1)
            assert sampler.diagnostics["replica_slots_changed_local"] == int(changed.sum())
            assert sampler.diagnostics["chains_changed_local"] == int(changed.any(-1).sum())
        after = state.sampler_rng.get_state()
        reference_rng = torch.Generator(device="cuda").set_state(rng)
        ref, _ = sampler.sample_tuples(
            space, model, n_tuples=32, generator=reference_rng, state=old
        )
        assert torch.equal(batch.configurations, ref.configurations)
        torch.testing.assert_close(batch.log_measure, ref.log_measure, rtol=1e-13, atol=1e-13)
        assert torch.equal(after, reference_rng.get_state())
        return batch

    first = compare()
    values = first.log_measure.clone()
    with torch.no_grad():
        next(model.parameters()).mul_(2)
        next(model.buffers()).add_(0.4)
    compare()
    assert graph.captures == 1 and graph.replays > 1
    assert torch.equal(first.log_measure, values)
    model.states[0] = Head(-0.8)
    compare()
    assert graph.captures == 2
    model.cuda_graph_safe = False
    state.plan_memory(h)
    assert state._row_graph is None


def test_excited_update_checks_cast_and_optimizer_before_commit():
    from nqs_torch.gradient import RealParameterLayout
    from nqs_torch.objective import ObjectiveEvaluation

    space = Space([[Q(), Q()]])
    model = StateCollection([_TableState(space, [1, 2])]).float()
    state = MultiState(space, model=model, sampling=ExactSum())
    layout = RealParameterLayout(model)
    (param,) = layout.parameters
    saved = param.detach().clone()
    gradient = torch.full_like(param, 1e80, dtype=torch.float64)

    def evaluate(h, state, *, need_tangent):
        zero = gradient.new_zeros(())
        return ObjectiveEvaluation(zero, zero, zero, gradient, layout)

    opt = torch.optim.Adam(model.parameters())
    engine = ExcitedVMC(
        None, state=state, objective=SimpleNamespace(evaluate=evaluate), optimizer=opt
    )
    calls = []

    def poison(optimizer, args, kwargs):
        calls.append(1)
        optimizer.state[param]["exp_avg"].fill_(torch.nan)

    hook = opt.register_step_post_hook(poison)
    with pytest.raises(FloatingPointError, match="update direction"):
        engine.step()
    assert not calls
    gradient.fill_(1.0)
    with pytest.raises(FloatingPointError, match="optimizer state 'exp_avg'"):
        engine.step()
    assert calls == [1] and engine.iteration == 0 and not opt.state
    assert param.grad is None and torch.equal(param, saved)
    hook.remove()
    result = engine.run(2)
    assert result is not None and result.iteration == 2 and result.stage_seconds


def test_vmc_reports_only_observed_steps():
    calls = []
    records = []

    def step(*, diagnostics):
        driver.iteration += 1
        calls.append(diagnostics)
        return driver.iteration

    driver = SimpleNamespace(iteration=0, state=SimpleNamespace(), step=step)
    assert run_steps(driver, 3, None, 1) == 3
    assert calls == [False, False, True]
    calls.clear()
    run_steps(driver, 4, callback=records.append, log_every=2)
    assert calls == [False, True, False, True] and records == [5, 7]
    # Other ranks may still need diagnostics when only rank zero logs.
    driver.state.parallel = SimpleNamespace(group=object())
    calls.clear()
    run_steps(driver, 2, None, 1)
    assert calls == [True, True]
