"""Bounded workspaces and optional multistate execution paths."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.hilbert import Q, Space
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import (
    NNBF,
    MLPPhase,
    ProductWavefunction,
    SpinAdaptedNNBF,
    StateCollection,
    Transformer,
    multistate_capabilities,
    phase_spread_diagnostics,
)
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState

from . import required
from ._dense import _DenseOp, _TableState
from ._excited import _make_hubbard_3orb, _PlainCorrelator


def test_external_sampler_and_fixed_batch_workspace():
    from nqs_torch.objective import JointPenalty

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, [1.0] * 4), _TableState(space, [1.0, 2, 3, 4])])
    op = _DenseOp(space, np.diag([0.0, -1.0, 2.0, 3.0]))
    pairs = torch.combinations(torch.arange(4))
    bank = pairs[:, :, None].repeat(64, 1, 1)
    weights = (pairs[:, 1] - pairs[:, 0]).double().square()
    batch = TupleBatch(bank[:6], weights.log(), weights=weights)

    class External:
        mode = "born"

        def sample_tuples(self, space, family, *, n_tuples, **kwargs):
            assert n_tuples == 6
            return batch, None

        def sample_measure(self, space, family, **kwargs):
            return MeasureBatch(bank[:6, 0], weights.log()), None

    state = MultiState(
        space, model=model, sampling=External(), n_samples=6, memory=MemoryPolicy(1 << 24)
    )
    objective = NES(born_estimator="marginal")
    for real, rows in [(False, 48), (True, 24)]:
        for column in model.states:
            assert isinstance(column, _TableState)
            column.real_amplitudes = real
        plan = state.plan_memory(op, objective=objective, preconditioner=MinSR(), need_tangent=True)
        assert plan is not None
        assert plan["physical_eval_rows_local"] == 12 and plan["design_rows_local"] == rows
        assert plan["solver_extra_bytes"] == 24 * rows**2
        ev = objective.evaluate(op, state, need_tangent=True)
        assert ev.tangent is not None
        assert ev.tangent.design_matrix().shape[0] == rows
    physical = state.plan_memory(op, objective=JointPenalty())
    assert physical is not None
    assert physical["physical_eval_rows_local"] == 6
    state.set_fixed_batch(batch)
    frozen = state.prepare_memory_plan(op, n_samples=1, objective=objective)
    assert frozen is not None
    assert frozen["physical_eval_rows_local"] == 12
    assert frozen["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + 2 * weights.nbytes
    state.set_fixed_batch(MeasureBatch(bank[:5, 0], weights[:5], weights=weights[:5]))
    fixed = state.plan_memory(op, objective=JointPenalty())
    assert fixed is not None
    assert fixed["physical_eval_rows_local"] == 5
    assert fixed["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + weights.nbytes


def test_inherited_solver_workspace_and_dense_limit():
    class Direct(SR):
        pass

    class Dual(MinSR):
        pass

    class Iterative(MatrixFreeSR):
        pass

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, range(4)), _TableState(space, range(1, 5))])
    for column in model.states:
        assert isinstance(column, _TableState)
        column.real_amplitudes = True
    op = _DenseOp(space, np.eye(4))
    state = MultiState(
        space, model=model, sampling=ExactSum(), chunk_size=4, memory=MemoryPolicy(1 << 20)
    )

    def plan(solver):
        return required(
            state.plan_memory(op, objective=NES(), preconditioner=solver, need_tangent=True)
        )

    dense = plan(Direct())
    assert dense["solver_extra_bytes"] == 24 * 8**2
    assert plan(Direct(solver="lsmr"))["solver_extra_bytes"] == 8 * (18 * 8 + 6 * 8)
    grouped = plan(Direct(layer_groups=((0,), (1,))))
    assert grouped["solver_extra_bytes"] == 64 * 16 + 8 * 8 * 4 + 24 * 4**2
    assert plan(Dual())["solver_extra_bytes"] == 24 * 8**2
    assert plan(Iterative())["estimated_design_bytes"] == 0
    state.memory = MemoryPolicy(budget_bytes=dense["planned_peak_bytes"] - 1)
    with pytest.raises(MemoryError, match="Direct design construction"):
        plan(Direct())
    assert plan(Dual())["minsr_bounded_planning"]


def test_memory_and_execution_paths(monkeypatch):
    H = _make_hubbard_3orb()
    space = H.space

    # Subcase U9.1: Oversized ExactSum fails BEFORE allocation (e.g. O2 16e/18o scale)
    drv_big = HamiltonianDriver()
    drv_big.set_symmetry_groups("U1Fermi", "U1")
    drv_big.initialize_system(18, target=drv_big.Q(16, 2))
    big_space = Space(
        [(drv_big.Q(0, 0), drv_big.Q(1, 1), drv_big.Q(1, -1), drv_big.Q(2, 0))] * 18,
        target=drv_big.Q(16, 2),
    )
    with pytest.raises(MemoryError, match="exceeds the enumeration budget"):
        ExactSum(max_states=100_000, memory_budget_bytes=1 << 24).configurations(
            big_space, device=torch.device("cpu")
        )

    # Subcase U9.2: Tiny MemoryPolicy budget fails early in plan_memory; moderate budget succeeds & deduplicates storage
    shared_m = NNBF(
        space, hidden_sizes=(8,), n_determinants=2, complex_phase=True, dtype=torch.float64
    )
    fam_dup = StateCollection([shared_m, shared_m])
    st_tiny = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64),
    )
    with pytest.raises(MemoryError, match="budget"):
        st_tiny.plan_memory(H)

    st_ok = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_dup = st_ok.plan_memory(H)
    st_single = MultiState(
        space,
        model=StateCollection([shared_m]),
        sampling=ExactSum(),
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_single = st_single.plan_memory(H)
    assert plan_dup is not None and plan_single is not None
    assert plan_dup["resident_bytes"] == plan_single["resident_bytes"], (
        "[U9.2] resident backing storage must be deduplicated for shared parameters"
    )

    # Subcase U9.3: ProductWavefunction(Transformer, Correlator) does NOT inherit AR normalization
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    prod = ProductWavefunction(tr, _PlainCorrelator(seed=91))
    assert multistate_capabilities(tr).all_ar_normalized is True
    assert multistate_capabilities(prod).all_ar_normalized is False, (
        "[U9.3] ProductWavefunction with correlator must NOT claim AR normalization"
    )
    with pytest.raises(TypeError, match="AR"):
        GuidedMixture(mode="ar_mixture").sample_measure(
            space, prod, n_samples=8, generator=torch.Generator().manual_seed(1)
        )

    # Subcase U9.4: Cache/version signature invalidates stale AmplitudeTangentOperator on external mutation (P1-1),
    # and tight MinSR design budget fails BEFORE allocating X (P1-3)
    fam_v = StateCollection([NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)])
    sig0 = fam_v.version_signature()
    st_v = MultiState(space, model=fam_v, sampling=ExactSum())
    ev_v = OverlapPenalty().evaluate(H, st_v, need_tangent=True)
    assert ev_v.tangent is not None
    # P1-3: tiny explicit MinSR budget fails before materializing design matrix
    with pytest.raises(MemoryError, match="design matrix"):
        solve_natural_gradient(
            MinSR(diag_shift=1e-2, memory_budget_bytes=16),
            force=ev_v.force,
            tangent=ev_v.tangent,
            target=ev_v.target,
        )
    # Build cache, then mutate parameter externally -> both design_matrix() and matvec() must raise RuntimeError
    _ = ev_v.tangent.design_matrix()
    with torch.no_grad():
        next(fam_v.parameters()).add_(1e-3)
    sig1 = fam_v.version_signature()
    assert sig0 != sig1, "[U9.4] version_signature must detect external parameter edits"
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.design_matrix()
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.matvec(torch.ones_like(ev_v.force))

    # P1-5: AmplitudeTangentOperator adjoint(jvp(v)) == matvec(v) when metric_scale != 1.0 (NES energy_reduction='mean')
    fam_m = StateCollection(
        [
            NNBF(
                space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    ev_mean = NES(energy_reduction="mean").evaluate(
        H, MultiState(space, model=fam_m, sampling=ExactSum()), need_tangent=True
    )
    assert ev_mean.tangent is not None
    v_probe = torch.ones_like(ev_mean.force)
    torch.testing.assert_close(
        ev_mean.tangent.adjoint(ev_mean.tangent.jvp(v_probe)),
        ev_mean.tangent.matvec(v_probe),
        atol=1e-12,
        rtol=1e-12,
    )

    # Subcase U9.5 (R4): Lifecycle stage-peak planning (snapshot, exact MC residual row count B/2B vs BK),
    # MatrixFreeSR never calls design_matrix(), and JVP re-raises OOM & user RuntimeError without swallowing
    plan_atomic = st_ok.prepare_memory_plan(
        H,
        optimizer=torch.optim.Adam(fam_dup.parameters(), lr=1e-2),
        need_tangent=True,
        atomic_step=True,
    )
    plan_nonatom = st_ok.prepare_memory_plan(
        H,
        optimizer=torch.optim.Adam(fam_dup.parameters(), lr=1e-2),
        need_tangent=True,
        atomic_step=False,
    )
    assert plan_atomic is not None and plan_nonatom is not None
    assert plan_atomic["snapshot_bytes"] > 0 and plan_nonatom["snapshot_bytes"] == 0
    assert plan_atomic["physical_eval_rows_local"] == 32  # 16 tuples * K=2
    assert (
        plan_atomic["design_rows_local"] == 32
    )  # complex scalar det -> 2 * B (not 2 * B * K = 64!)
    assert plan_atomic["design_construction_peak_bytes"] > plan_atomic["estimated_design_bytes"]

    # P1-1 regression: real signed SpinAdaptedNNBF stays float64 in apply_operator AND matches plan design_rows_local == B
    torch.manual_seed(951)
    sa_real_0 = SpinAdaptedNNBF(
        space, two_s=0, two_sz=0, hidden_sizes=(6,), n_orbital_sets=2, dtype=torch.float64
    )
    torch.manual_seed(952)
    sa_real_1 = SpinAdaptedNNBF(
        space, two_s=0, two_sz=0, hidden_sizes=(6,), n_orbital_sets=2, dtype=torch.float64
    )
    fam_sa_real = StateCollection([sa_real_0, sa_real_1])
    st_sa_real = MultiState(
        space,
        model=fam_sa_real,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=8,
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_sa = st_sa_real.prepare_memory_plan(H, need_tangent=True)
    ev_sa = NES().evaluate(H, st_sa_real, need_tangent=True)
    assert plan_sa is not None and ev_sa.tangent is not None
    assert plan_sa["is_complex_design"] is False and plan_sa["design_rows_local"] == 8
    assert ev_sa.tangent.design_rows_local == 8 and ev_sa.tangent.design_matrix().shape[0] == 8

    # CPU keeps its bounded forward tile and explicit caps are preserved.
    born = NESMetropolis(mode="born", n_chains=4, n_discard=0)
    base: dict[str, Any] = dict(model=fam_sa_real, sampling=born, n_samples=8)
    roomy = MemoryPolicy(budget_bytes=256 << 20)
    wide_state = MultiState(space, **base, memory=roomy)
    wide = wide_state.plan_memory(H)
    explicit = MultiState(space, **base, memory=roomy, chunk_size=32).plan_memory(H)
    assert wide is not None and explicit is not None
    assert wide["neighbor_chunk_size"] == wide["chunk_size"] == 1024
    assert wide["neighbor_workspace_bytes"] is None
    assert explicit["neighbor_chunk_size"] == explicit["chunk_size"] == 32
    assert wide["physical_eval_rows_local"] == explicit["physical_eval_rows_local"] == 16
    assert wide["design_rows_local"] == explicit["design_rows_local"] == 8
    wide_state.chunk_size = 512
    assert wide_state._neighbor_chunk_size is None

    # Budget that fits final X (R*P*8) but NOT construction peak must reject BEFORE allocating X
    ev_v2 = OverlapPenalty().evaluate(H, st_v, need_tangent=True)
    assert ev_v2.tangent is not None and ev_v2.target is not None
    final_x_bytes = int(len(ev_v2.target)) * ev_v2.tangent.n_parameters * 8
    peak_x_bytes = int(ev_v2.tangent.design_construction_peak_bytes or final_x_bytes)
    assert peak_x_bytes > final_x_bytes
    with pytest.raises(MemoryError, match="design matrix construction"):
        solve_natural_gradient(
            MinSR(diag_shift=1e-2, memory_budget_bytes=final_x_bytes + 8),
            force=ev_v2.force,
            tangent=ev_v2.tangent,
            target=ev_v2.target,
        )

    # MatrixFreeSR instrumentation: design_matrix() MUST NEVER be called
    design_calls = {"n": 0}
    orig_dm = ev_v2.tangent.design_matrix

    def _counting_dm():
        design_calls["n"] += 1
        return orig_dm()

    ev_v2.tangent.design_matrix = _counting_dm  # type: ignore[method-assign]
    _ = solve_natural_gradient(
        MatrixFreeSR(diag_shift=1e-2, tolerance=1e-10, max_steps=100),
        force=ev_v2.force,
        tangent=ev_v2.tangent,
        target=ev_v2.target,
    )
    assert design_calls["n"] == 0, "[U9.5] MatrixFreeSR must never call design_matrix()"

    # JVP fallback error classification: OOM & ordinary user RuntimeError re-raise; missing forward-AD falls back
    from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jvp_functional

    lay_j = RealParameterLayout(fam_v)
    vec_j = torch.ones(lay_j.n_parameters, dtype=torch.float64)
    x_j = space.index.unrank(torch.arange(2))

    def _raise_oom(_m):
        raise torch.OutOfMemoryError("injected OOM")

    def _raise_user_err(_m):
        raise RuntimeError("ordinary user error in model forward")

    with pytest.raises(torch.OutOfMemoryError):
        parameter_jvp_functional(_raise_oom, lay_j, vec_j)
    with pytest.raises(RuntimeError, match="ordinary user error"):
        parameter_jvp_functional(_raise_user_err, lay_j, vec_j)

    ad_calls = {"n": 0}

    def _missing_fwd_ad(mod):
        ad_calls["n"] += 1
        if ad_calls["n"] == 1:
            raise RuntimeError("forward-mode AD is not implemented for custom op")
        return mod(x_j)

    jv_fallback = parameter_jvp_functional(_missing_fwd_ad, lay_j, vec_j)
    jv_direct = parameter_jvp_functional(lambda m: m(x_j), lay_j, vec_j)
    assert ad_calls["n"] == 2
    torch.testing.assert_close(jv_fallback, jv_direct, atol=1e-12, rtol=1e-12)

    # Subcase U9.6 (F3): Public MLPPhase contract (heterogeneous local_dims, empty batch, vmap/JVP/VJP FD,
    # Transformer integration + KV cache + prepare_neighbors + workspace + checkpoint identity + D_phi)
    het_dims = (2, 4, 3)
    torch.manual_seed(960)
    pm_het = MLPPhase(
        local_dims=het_dims,
        hidden_sizes=(12, 8),
        activation="tanh",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    x_het = torch.tensor([[0, 3, 2], [1, 0, 1], [1, 2, 0]], dtype=torch.int64)
    out_het = pm_het(x_het)
    assert (
        out_het.shape == (3,) and out_het.dtype == torch.float64 and torch.isfinite(out_het).all()
    )
    out_empty = pm_het(torch.empty((0, 3), dtype=torch.int64))
    assert out_empty.shape == (0,) and out_empty.dtype == torch.float64
    with pytest.raises(ValueError, match="outside local_dims"):
        pm_het(torch.tensor([[2, 0, 0]], dtype=torch.int64))
    lay_ph = RealParameterLayout(pm_het)
    v_ph = torch.randn(lay_ph.n_parameters, dtype=torch.float64)
    jvp_ph = parameter_jvp_functional(lambda m: m(x_het), lay_ph, v_ph)
    base_ph = lay_ph.pack_parameters()
    eps_ph = 1e-6
    with torch.no_grad():
        for p, val in zip(
            lay_ph.parameters, lay_ph.unflatten(base_ph + eps_ph * v_ph), strict=True
        ):
            p.copy_(val)
        fp_ph = pm_het(x_het)
        for p, val in zip(
            lay_ph.parameters, lay_ph.unflatten(base_ph - eps_ph * v_ph), strict=True
        ):
            p.copy_(val)
        fm_ph = pm_het(x_het)
        for p, val in zip(lay_ph.parameters, lay_ph.unflatten(base_ph), strict=True):
            p.copy_(val)
    torch.testing.assert_close(jvp_ph, (fp_ph - fm_ph) / (2 * eps_ph), atol=1e-7, rtol=1e-7)

    torch.manual_seed(961)
    pm_tr = MLPPhase(
        local_dims=space.dims,
        hidden_sizes=(16,),
        activation="tanh",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    tr_mlp = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        phase_model=pm_tr,
        neighbor_cache_bytes=1 << 20,
        dtype=torch.float64,
    )
    assert tr_mlp.sample_log_reuse is False
    assert tr_mlp._memory_forward_workspace(len(space.dims)) > tr._memory_forward_workspace(
        len(space.dims)
    )
    x_all_p = space.index.unrank(torch.arange(space.index.dimension))
    prep = tr_mlp.prepare_neighbors(x_all_p[:4], n_neighbors=len(x_all_p))
    assert prep is not None
    torch.testing.assert_close(prep.logpsi, tr_mlp(x_all_p[:4]), atol=1e-12, rtol=1e-12)
    parents = torch.zeros(len(x_all_p), dtype=torch.int64)
    torch.testing.assert_close(
        prep.evaluate(parents, x_all_p), tr_mlp(x_all_p), atol=1e-12, rtol=1e-12
    )
    pdiag = phase_spread_diagnostics(pm_tr, x_all_p)
    assert 0.0 <= pdiag["circular_dispersion_D_phi"] <= 1.0 and pdiag["phase_std"] > 0.1

    from nqs_torch.checkpoint import _excited_identity

    pm_gelu = MLPPhase(
        local_dims=space.dims,
        hidden_sizes=(16,),
        activation="gelu",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    tr_gelu = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        phase_model=pm_gelu,
        dtype=torch.float64,
    )
    drv_id_tanh = ExcitedVMC(
        H,
        state=MultiState(space, model=tr_mlp, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(tr_mlp.parameters(), lr=1e-2),
    )
    drv_id_gelu = ExcitedVMC(
        H,
        state=MultiState(space, model=tr_gelu, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(tr_gelu.parameters(), lr=1e-2),
    )
    assert _excited_identity(drv_id_tanh, "same-fp") != _excited_identity(drv_id_gelu, "same-fp")
    est_tr_mlp = estimate_subspace(H, states=[tr_mlp], sampling=ExactSum(), measure_spin=True)
    assert est_tr_mlp.spin_squared is not None
    assert est_tr_mlp.spin_squared[0].item() > 1e-3
