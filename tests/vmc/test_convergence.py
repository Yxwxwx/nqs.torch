"""Small counterexamples for checkpoint starts, statistical validity and update safety."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.nes_sa_nnbf import evaluation_quality, initialize_from, ritz_report
from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.checkpoint import load_tuple_configurations, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC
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
    MeasureBatch,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)
from nqs_torch.sampler.rules import CompositeRule, IndependentRule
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
