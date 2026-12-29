"""Collective agreement on uneven batches and injected rank-local faults."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.multiprocessing.spawn import spawn

from nqs_torch._precision.failure import NumericalFailure, NumericalValueError
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import OneBodyOperator, estimate_nes_matrix, estimate_subspace
from nqs_torch.hilbert import Q, Space
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import NNBF, StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import QGT, MatrixFreeSR, MinSR, solve_natural_gradient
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
from tests._fixtures.excited import _FaultOptimizer, _make_hubbard_3orb


def _dist_worker(rank, world_size, store_path, out_queue):
    from datetime import timedelta

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=Path(store_path).resolve().as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        H = _make_hubbard_3orb()
        space = H.space
        torch.manual_seed(601)
        m0 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        torch.manual_seed(602)
        m1 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        fam = StateCollection([m0, m1])

        # Fixed global tuples with UNEVEN / EMPTY rank (rank 2 gets 0 tuples!)
        x_all = space.index.unrank(torch.arange(space.index.dimension))
        global_tuples = torch.stack(
            [torch.stack([x_all[i], x_all[(i + 1) % len(x_all)]], dim=0) for i in range(6)],
            dim=0,
        )
        global_lm = torch.linspace(-1.0, 0.5, 6, dtype=torch.float64)
        slices = [(0, 4), (4, 6), (6, 6)]  # rank 2 is EMPTY!
        lo, hi = slices[rank]
        local_tb = TupleBatch(global_tuples[lo:hi], global_lm[lo:hi])
        complex_weights = global_lm[lo:hi].to(torch.complex128) if rank == 2 else None
        for malformed in (
            replace(local_tb, weights=complex_weights),
            MeasureBatch(
                local_tb.configurations[:, 0], local_tb.log_measure, counts=complex_weights
            ),
        ):
            with pytest.raises(ValueError, match="finite nonnegative weights"):
                malformed.normalized_weights(parallel)

        born_batch = TupleBatch(
            local_tb.configurations.repeat_interleave(2, dim=0),
            local_tb.log_measure.repeat_interleave(2),
            weights=torch.ones(2 * local_tb.n_tuples, dtype=torch.float64) if rank == 1 else None,
        )
        born_state = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(mode="born"),
            parallel=parallel,
            n_samples=12,
        )
        born_state.set_fixed_batch(born_batch)
        raw_born = NES().evaluate(H, born_state)
        compact_born = NES(coalesce_tuples=True).evaluate(H, born_state)
        assert compact_born.diagnostics["n_evaluated_tuples_local"] == (
            born_batch.n_tuples if rank == 1 else local_tb.n_tuples
        )
        torch.testing.assert_close(compact_born.loss, raw_born.loss, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(compact_born.force, raw_born.force, atol=1e-11, rtol=1e-11)

        st_dist = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
            n_samples=6,
            parallel=parallel,
        )
        st_dist.set_fixed_batch(local_tb)
        ev_d = NES().evaluate(H, st_dist, need_tangent=True)
        assert ev_d.target is not None
        for local_tangent, local_target, error in (
            (ev_d.tangent, None if rank == 2 else ev_d.target, "MinSR requires"),
            (None if rank == 2 else ev_d.tangent, ev_d.target, "requires tangent"),
            (ev_d.tangent, ev_d.force.new_ones(1) if rank == 2 else ev_d.target, "size mismatch"),
            (ev_d.tangent, ev_d.target[:, None] if rank == 2 else ev_d.target, "vector"),
        ):
            with pytest.raises((RuntimeError, ValueError), match=f"{error}|failed on another rank"):
                solve_natural_gradient(
                    MinSR(diag_shift=1e-2),
                    force=ev_d.force,
                    tangent=local_tangent,
                    target=local_target,
                    parallel=parallel,
                )
        with pytest.raises(MemoryError, match="MinSR design matrix|exceeded memory"):
            solve_natural_gradient(
                MinSR(diag_shift=1e-2, memory_budget_bytes="auto"),
                force=ev_d.force,
                tangent=ev_d.tangent,
                target=ev_d.target,
                parallel=parallel,
                memory_budget_bytes=1 if rank == 1 else 1 << 26,
            )
        tiny_design = torch.ones((int(rank < 2), 1), dtype=torch.float64)
        with pytest.raises(MemoryError, match="limit 64"):
            MinSR(memory_budget_bytes=64 if rank == 1 else 1 << 20).solve_target(
                QGT.from_design(tiny_design, parallel=parallel, complex_rows=False),
                tiny_design[:, 0],
                euclidean=True,
            )
        sol_d = solve_natural_gradient(
            MinSR(
                diag_shift=1e-2, gram_storage="sharded", solver="cg", tolerance=1e-11, max_steps=200
            ),
            force=ev_d.force,
            tangent=ev_d.tangent,
            target=ev_d.target,
            parallel=parallel,
        )
        if rank == 2:
            with torch.no_grad():
                next(fam.parameters()).add_(0)
        for solver in (MinSR(diag_shift=1e-2), MatrixFreeSR(diag_shift=1e-2)):
            with pytest.raises(RuntimeError, match="stale tangent|failed on another rank"):
                solve_natural_gradient(
                    solver,
                    force=ev_d.force,
                    tangent=ev_d.tangent,
                    target=ev_d.target,
                    parallel=parallel,
                )

        # Distributed FullSum subspace estimation across ranks (including uneven partition)
        est_d = estimate_subspace(H, states=fam, sampling=ExactSum(), parallel=parallel)

        # P0-3a/b regression: live sampler + ExcitedVMC.step with EMPTY rank (3 ranks, n_samples=2 -> rank 2 gets 0)
        torch.manual_seed(603)
        fam_empty = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st_live_empty = MultiState(
            space,
            model=fam_empty,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=2, n_discard=1),
            n_samples=2,
            seed=615,
            parallel=parallel,
        )
        step_empty = ExcitedVMC(
            H,
            state=st_live_empty,
            objective=NES(),
            optimizer=torch.optim.SGD(fam_empty.parameters(), lr=1e-4),
        ).step(diagnostics=True)

        # P0-3d regression: real-valued distributed estimate_subspace with custom real observable + empty rank
        m_real = NNBF(
            space, hidden_sizes=(4,), n_determinants=1, complex_phase=False, dtype=torch.float64
        )
        obs_real = OneBodyOperator(space, np.diag([1.0, -0.5, 0.25]))
        est_real_empty = estimate_subspace(
            H,
            states=[m_real],
            sampling=GuidedMixture(guide_strength=1e-2, mode="metropolis", n_chains=2, n_discard=1),
            n_samples=2,
            seed=616,
            observables={"diag": obs_real},
            parallel=parallel,
        )

        # P0-3c regression: single-rank singular Phi in pure Born raises coordinated NumericalValueError across ALL ranks
        sing_tup = torch.stack([x_all[0], x_all[0]], dim=0)[
            None, :, :
        ]  # identical rows -> det == 0
        reg_tup = torch.stack([x_all[0], x_all[1]], dim=0)[None, :, :]
        tb_sing = TupleBatch(
            sing_tup if rank == 0 else reg_tup, torch.zeros(1, dtype=torch.float64)
        )
        st_born_err = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(mode="born", n_chains=2, n_discard=0),
            n_samples=3,
            parallel=parallel,
        )
        st_born_err.set_fixed_batch(tb_sing)
        born_caught = False
        try:
            ExcitedVMC(
                H,
                state=st_born_err,
                objective=NES(),
                optimizer=torch.optim.SGD(fam.parameters(), lr=1e-4),
            ).step(diagnostics=False)
        except NumericalFailure:
            born_caught = True

        # R1 regression 1: single-rank plan_memory budget failure via real ExcitedVMC.step (no hang!)
        torch.manual_seed(620)
        m_bud = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        bud_rank = 64 if rank == 0 else (64 << 20)
        st_bud = MultiState(
            space,
            model=m_bud,
            sampling=ExactSum(),
            parallel=parallel,
            memory=MemoryPolicy(budget_bytes=bud_rank),
        )
        drv_bud = ExcitedVMC(
            H,
            state=st_bud,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_bud.parameters(), lr=1e-2),
        )
        bud_exc = None
        try:
            drv_bud.step(diagnostics=False)
        except MemoryError as exc:
            bud_exc = type(exc).__name__

        # R1 regression 2: single-rank snapshot creation failure coordinates cleanly across all ranks
        torch.manual_seed(621)
        m_snap = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        st_snap = MultiState(space, model=m_snap, sampling=ExactSum(), parallel=parallel)
        drv_snap = ExcitedVMC(
            H,
            state=st_snap,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_snap.parameters(), lr=1e-2),
        )
        if rank == 0:

            def _fail_snap():
                raise MemoryError("injected snapshot OOM on rank 0")

            drv_snap._snapshot_transaction = _fail_snap  # type: ignore[method-assign]
        snap_exc = None
        try:
            drv_snap.step(diagnostics=False)
        except MemoryError as exc:
            snap_exc = type(exc).__name__

        # R1 regression 3: single-rank ordinary exception during local design construction coordinates cleanly
        torch.manual_seed(622)
        m_des = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        orig_amp = m_des.amplitude
        call_cnt = {"n": 0}
        if rank == 0:

            def _fail_in_design(x_in, *, log_scale=0.0):
                call_cnt["n"] += 1
                if call_cnt["n"] >= 3:
                    raise RuntimeError("injected local design failure on rank 0")
                return orig_amp(x_in, log_scale=log_scale)

            m_des.amplitude = _fail_in_design  # type: ignore[method-assign]
        st_des = MultiState(space, model=m_des, sampling=ExactSum(), parallel=parallel)
        drv_des = ExcitedVMC(
            H,
            state=st_des,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_des.parameters(), lr=1e-2),
            preconditioner=MinSR(diag_shift=1e-2, gram_storage="sharded", solver="cg"),
        )
        des_exc = None
        try:
            drv_des.step(diagnostics=False)
        except RuntimeError as exc:
            des_exc = type(exc).__name__

        # R2 regression: single-rank partial update raise & nonfinite roll back ALL ranks atomically
        r2_rollbacks = {}
        for mode_name, exp_exc in (
            ("raise", RuntimeError),
            ("nonfinite", NumericalFailure),
            ("history", NumericalFailure),
        ):
            torch.manual_seed(623)
            m_f = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
            p_orig = next(m_f.parameters()).detach().clone()
            opt_f = _FaultOptimizer(m_f.parameters(), fail=(rank == 0), mode=mode_name)
            st_f = MultiState(space, model=m_f, sampling=ExactSum(), parallel=parallel)
            drv_f = ExcitedVMC(
                H, state=st_f, objective=OverlapPenalty(), optimizer=opt_f, max_retries=0
            )
            caught_ok = False
            try:
                drv_f.step(diagnostics=False)
            except exp_exc:
                caught_ok = True
            drift = float((next(m_f.parameters()).detach() - p_orig).abs().max().item())
            r2_rollbacks[mode_name] = {
                "caught": caught_ok,
                "drift": drift,
                "iter": drv_f.iteration,
                "opt_state_empty": len(opt_f.state) == 0,
            }

        # P1-2 regression: single-rank NaN inside apply_operator coordinates cleanly across all ranks
        torch.manual_seed(624)
        m_nan_r = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        if rank == 0:
            orig_fwd_nan = m_nan_r.forward
            nan_cnt = {"n": 0}

            def _nan_on_action(x_in):
                nan_cnt["n"] += 1
                if nan_cnt["n"] >= 2:
                    return torch.full((len(x_in),), float("nan"), dtype=torch.float64)
                return orig_fwd_nan(x_in)

            m_nan_r.forward = _nan_on_action  # type: ignore[method-assign]
        st_nan_r = MultiState(space, model=m_nan_r, sampling=ExactSum(), parallel=parallel)
        drv_nan_r = ExcitedVMC(
            H,
            state=st_nan_r,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_nan_r.parameters(), lr=1e-2),
        )
        nan_action_caught = False
        try:
            drv_nan_r.step(diagnostics=False)
        except NumericalFailure:
            nan_action_caught = True

        # C1.1 regression: single-rank one-shot exception during peak forward (Route A _global_peak_log_abs
        # and Route B _global_col_peaks), full rollback, subsequent step succeeds, and NaN/+inf peak raises
        # NumericalFailure instead of silently mapping to zero.
        c1_peak_results: dict[str, Any] = {}
        for route_tag in ("overlap_peak", "nes_peak"):
            torch.manual_seed(625 if route_tag == "overlap_peak" else 626)
            if route_tag == "overlap_peak":
                mod_pk = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
                obj_pk: Any = OverlapPenalty()
            else:
                mod_pk = StateCollection(
                    [
                        NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                        NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                    ]
                )
                obj_pk = NES()
            params_before = [p.detach().clone() for p in mod_pk.parameters()]
            grads_before = [torch.full_like(p, 0.25) for p in mod_pk.parameters()]
            for p, g0 in zip(mod_pk.parameters(), grads_before, strict=True):
                p.grad = g0.clone()
            opt_pk = torch.optim.Adam(mod_pk.parameters(), lr=1e-2)
            st_pk = MultiState(space, model=mod_pk, sampling=ExactSum(), parallel=parallel)
            smp_rng_before = st_pk.sampler_rng.get_state().clone()
            est_rng_before = st_pk.estimator_rng.get_state().clone()
            drv_pk = ExcitedVMC(H, state=st_pk, objective=obj_pk, optimizer=opt_pk, max_retries=0)
            fault_arm = {"armed": rank == 0}
            orig_fwd_pk = mod_pk.forward

            def _one_shot_peak_fault(x_in, _orig=orig_fwd_pk, _arm=fault_arm):
                if _arm["armed"]:
                    _arm["armed"] = False
                    raise RuntimeError("injected rank-0 peak forward failure")
                return _orig(x_in)

            mod_pk.forward = _one_shot_peak_fault  # type: ignore[method-assign]
            exc_name = None
            try:
                drv_pk.step(diagnostics=False)
            except Exception as err:
                exc_name = type(err).__name__

            param_drift = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(mod_pk.parameters(), params_before, strict=True)
            )
            grad_drift = max(
                float((p.grad.detach() - g0).abs().max().item()) if p.grad is not None else 999.0
                for p, g0 in zip(mod_pk.parameters(), grads_before, strict=True)
            )
            rng_restored = bool(
                torch.equal(st_pk.sampler_rng.get_state(), smp_rng_before)
                and torch.equal(st_pk.estimator_rng.get_state(), est_rng_before)
            )
            iter_after_fail = drv_pk.iteration
            opt_empty_after_fail = len(opt_pk.state) == 0

            # One-shot fault is now disarmed: driver must continue cleanly and match fault-free reference
            mod_pk.forward = orig_fwd_pk  # type: ignore[method-assign]
            rec_ok = drv_pk.step(diagnostics=False)
            c1_peak_results[route_tag] = {
                "exc": exc_name,
                "param_drift": param_drift,
                "grad_drift": grad_drift,
                "rng_restored": rng_restored,
                "iter_after_fail": iter_after_fail,
                "opt_empty_after_fail": opt_empty_after_fail,
                "continued_ok": bool(np.isfinite(rec_ok.loss) and drv_pk.iteration == 1),
                "continued_loss": float(rec_ok.loss),
            }

        # Single-rank +inf in peak forward must raise NumericalFailure (not silently map to 0 scale)
        torch.manual_seed(627)
        mod_inf = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        if rank == 0:
            orig_inf_fwd = mod_inf.forward

            def _posinf_peak(x_in, _orig=orig_inf_fwd):
                out = _orig(x_in).clone()
                if len(out) > 0:
                    out[0] = float("inf")
                return out

            mod_inf.forward = _posinf_peak  # type: ignore[method-assign]
        st_inf = MultiState(space, model=mod_inf, sampling=ExactSum(), parallel=parallel)
        drv_inf = ExcitedVMC(
            H,
            state=st_inf,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(mod_inf.parameters(), lr=1e-2),
        )
        posinf_peak_caught = False
        try:
            drv_inf.step(diagnostics=False)
        except NumericalFailure:
            posinf_peak_caught = True

        # Fault-free single-rank reference for continued_loss consistency check (rank 0)
        c1_ref_losses: dict[str, float] = {}
        if rank == 0:
            for route_tag in ("overlap_peak", "nes_peak"):
                torch.manual_seed(625 if route_tag == "overlap_peak" else 626)
                if route_tag == "overlap_peak":
                    m_ref = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
                    o_ref: Any = OverlapPenalty()
                else:
                    m_ref = StateCollection(
                        [
                            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                        ]
                    )
                    o_ref = NES()
                s_ref = MultiState(space, model=m_ref, sampling=ExactSum())
                d_ref = ExcitedVMC(
                    H,
                    state=s_ref,
                    objective=o_ref,
                    optimizer=torch.optim.Adam(m_ref.parameters(), lr=1e-2),
                )
                c1_ref_losses[route_tag] = float(d_ref.step(diagnostics=False).loss)

        # R3 regression: distributed block jackknife matches 1-rank identically across uneven/empty ranks
        # Use 12 global samples across 4 chains (3 each) split (7, 5, 0) -> rank 2 empty, chain 2 sharded across rank 0 & 1!
        g_x = x_all[torch.arange(12) % len(x_all)]
        g_lm = torch.linspace(-0.4, 0.4, 12, dtype=torch.float64)
        g_cid = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int64)
        g_tid = torch.tensor([0, 1, 2] * 4, dtype=torch.int64)
        jk_slices = [(0, 7), (7, 12), (12, 12)]
        jlo, jhi = jk_slices[rank]
        mb_dist_jk = MeasureBatch(
            g_x[jlo:jhi], g_lm[jlo:jhi], chain_ids=g_cid[jlo:jhi], time_ids=g_tid[jlo:jhi]
        )
        est_jk_dist = estimate_subspace(H, states=fam, sampling=mb_dist_jk, parallel=parallel)

        # Subcase U6.7 (F1): Distributed anchor witness recovery across empty/nodal ranks,
        # coordinated anchor_not_found, and single-rank witness probe fault.
        from nqs_torch._precision.failure import coordination_scope as _coord_scope

        space2_d = Space([[Q(groups=())] * 2])
        weak_x = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
        weak_measure = torch.tensor([0, 0, 0, -2 * math.log(1e-9)], dtype=torch.float64)
        weak_chains = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        weak_times = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        weak_slice = (slice(0, 1), slice(1, 4), slice(4, 4))[rank]
        weak_estimate = estimate_subspace(
            _DenseOp(space2_d, np.diag([1.0, 3.0])),
            states=StateCollection(
                [_TableState(space2_d, col) for col in np.eye(2, dtype=np.float64)]
            ),
            sampling=MeasureBatch(
                weak_x[weak_slice],
                weak_measure[weak_slice],
                chain_ids=weak_chains[weak_slice],
                time_ids=weak_times[weak_slice],
            ),
            n_jackknife_blocks=2,
            require_full_rank=True,
            parallel=parallel,
        )
        assert weak_estimate.sampling_diagnostics["min_replica_rank"] == 2
        assert weak_estimate.sampling_diagnostics["statistical_status"] == "valid"
        torch.testing.assert_close(weak_estimate.energies, weak_measure.new_tensor([1.0, 3.0]))
        torch.testing.assert_close(
            weak_estimate.energy_errors, weak_measure.new_zeros(2), atol=1e-13, rtol=0
        )
        fam_ce_d = StateCollection(
            [
                _TableState(space2_d, np.array([1.0, 0.0])),
                _TableState(space2_d, np.array([1.0, 0.01])),
            ]
        )
        smp_w_d = NESMetropolis(
            guide=space2_d.constrained_proposal,
            guide_strength=1e-3,
            mode="guided",
            n_chains=4,
            n_discard=0,
            anchor_probe_batches=4,
            anchor_probe_size=32,
        )
        loc_n_w = 0 if rank == 2 else 8
        st_nodal_d = (
            None
            if rank == 2
            else TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
        )
        with _coord_scope(parallel, torch.device("cpu")):
            tb_w_d, _ = smp_w_d.sample_tuples(
                space2_d,
                fam_ce_d,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(670 + rank),
                state=st_nodal_d,
                parallel=parallel,
            )
        f1_witness_ok = bool(torch.isfinite(tb_w_d.log_measure).all()) and (
            rank == 2 or smp_w_d.diagnostics.get("anchor_witness_from_probe") is True
        )

        st_mixed_d = None
        if rank == 0:
            st_mixed_d = TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
        elif rank == 1:
            cfg_ok = torch.tensor([[[0], [1]]] * 4, dtype=torch.int64)
            st_mixed_d = TupleSamplerState(configurations=cfg_ok)
        with _coord_scope(parallel, torch.device("cpu")):
            tb_m_d, _ = smp_w_d.sample_tuples(
                space2_d,
                fam_ce_d,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(680 + rank),
                state=st_mixed_d,
                parallel=parallel,
            )
        f1_mixed_ok = bool(torch.isfinite(tb_m_d.log_measure).all()) and (
            rank == 2 or smp_w_d.diagnostics.get("anchor_probe_attempts") == 0
        )

        fam_zero_d = StateCollection(
            [
                _TableState(space2_d, np.array([0.0, 0.0])),
                _TableState(space2_d, np.array([1.0, 1.0])),
            ]
        )
        f1_not_found_caught = False
        try:
            with _coord_scope(parallel, torch.device("cpu")):
                smp_w_d.sample_tuples(
                    space2_d,
                    fam_zero_d,
                    n_tuples=loc_n_w,
                    generator=torch.Generator().manual_seed(690 + rank),
                    parallel=parallel,
                )
        except NumericalValueError as exc:
            f1_not_found_caught = "anchor_not_found" in str(exc)

        class _ProbeFaultState(nn.Module):
            def __init__(self, fail_on_second_call: bool):
                super().__init__()
                self.fail = fail_on_second_call
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                if self.fail and self.calls >= 2:
                    raise RuntimeError("injected witness probe fault on rank 1")
                return torch.full((len(x),), -float("inf"), dtype=torch.float64)

        fam_pf_d = StateCollection(
            [_ProbeFaultState(rank == 1), _TableState(space2_d, np.array([1.0, 1.0]))]
        )
        f1_probe_fault_caught = False
        try:
            with _coord_scope(parallel, torch.device("cpu")):
                smp_w_d.sample_tuples(
                    space2_d,
                    fam_pf_d,
                    n_tuples=loc_n_w,
                    generator=torch.Generator().manual_seed(695 + rank),
                    parallel=parallel,
                )
        except RuntimeError:
            f1_probe_fault_caught = True

        # U6.8: Direct sampler calls coordinate faults, even when rank 2 owns no samples.
        def caught(call, error_type):
            try:
                call()
            except error_type:
                return (
                    float(parallel.sum_(torch.ones((), dtype=torch.float64)).item()) == world_size
                )
            parallel.sum_(torch.zeros((), dtype=torch.float64))
            return False

        def nes_call(sampler, *, model=fam_ce_d):
            sampler.sample_tuples(
                space2_d,
                model,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(700 + rank),
                parallel=parallel,
            )

        def fail_sweep(space, x, *, generator):
            if rank == 1:
                raise RuntimeError("injected rank-local sweep fault")
            return x, None

        class RetryGuide:
            log_probability = space2_d.constrained_proposal.log_probability

            def sample(self, n, *, generator):
                raise RuntimeError("injected rank-local init retry fault")

        class ImportanceFaultState(_TableState):
            def amplitude(self, x, *, log_scale=0.0):
                if rank == 1:
                    raise RuntimeError("injected rank-local importance amplitude fault")
                return super().amplitude(x, log_scale=log_scale)

        fam_importance = StateCollection(
            [ImportanceFaultState(space2_d, [1.0, 0.0]), _TableState(space2_d, [0.0, 1.0])]
        )

        def gm_call(sampler, *, state=None, model: nn.Module = fam_ce_d):
            sampler.sample_measure(
                space2_d,
                model,
                n_samples=loc_n_w,
                generator=torch.Generator().manual_seed(710 + rank),
                parallel=parallel,
                state=state,
            )

        gm_nodal_model = _TableState(space2_d, np.array([0.0, 0.1]))
        gm_state = MeasureSamplerState(torch.full((4, 1), int(rank != 1), dtype=torch.int64))

        class LocalActionFault:
            def __init__(self, operator):
                self.space = operator.space
                self.operator = operator

            def connections(self, x, *, execution="auto"):
                if rank == 1:
                    raise RuntimeError("injected frozen evaluator row fault")
                return self.operator.connections(x, execution=execution)

        # Rank 1 has only padding nodes and rank 2 has no tuples.
        weights_d = torch.tensor([float(rank == 0)], dtype=torch.float64)[: int(rank != 2)]
        cfg_d = torch.tensor([[[0], [int(rank == 0)]]], dtype=torch.int64)[: len(weights_d)]
        born_d = TupleBatch(cfg_d, weights_d.log(), weights=weights_d)
        measured_d = estimate_nes_matrix(
            _DenseOp(space2_d, np.diag([-2.0, 3.0])),
            states=fam_ce_d,
            sampling=born_d,
            parallel=parallel,
        )
        review_u68 = {
            "direct_nes_action": caught(
                lambda: NES().evaluate(LocalActionFault(H), st_dist, need_tangent=True),
                RuntimeError,
            ),
            "zero_born_mass": torch.allclose(
                measured_d.eigenvalues, torch.tensor([-2.0, 3.0], dtype=torch.complex128)
            ),
            "frozen_action": caught(
                lambda: estimate_subspace(
                    LocalActionFault(H), states=fam, sampling=ExactSum(), parallel=parallel
                ),
                RuntimeError,
            ),
            "arm": caught(lambda: nes_call(NESMetropolis(mode="ar_mh", n_chains=4)), TypeError),
            "nes_importance": caught(
                lambda: nes_call(NESMetropolis(mode="importance"), model=fam_importance),
                RuntimeError,
            ),
            "nes_sweep": caught(
                lambda: nes_call(
                    NESMetropolis(
                        mode="guided",
                        rule=fail_sweep,
                        guide_jump_prob=0.0,
                        n_chains=4,
                        n_discard=0,
                    )
                ),
                RuntimeError,
            ),
            "gm_sweep": caught(
                lambda: gm_call(
                    GuidedMixture(
                        guide_strength=0.0,
                        mode="metropolis",
                        rule=fail_sweep,
                        guide_jump_prob=0.0,
                        n_chains=4,
                        n_discard=0,
                    )
                ),
                RuntimeError,
            ),
            "gm_init_retry": caught(
                lambda: gm_call(
                    GuidedMixture(
                        guide=RetryGuide(),
                        guide_strength=0.0,
                        mode="metropolis",
                        n_chains=4,
                        n_discard=0,
                    ),
                    state=gm_state,
                    model=gm_nodal_model,
                ),
                RuntimeError,
            ),
        }

        if rank == 0:
            # Single-rank reference on the exact same global batch
            st_ref = MultiState(
                space,
                model=fam,
                sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
                n_samples=6,
            )
            st_ref.set_fixed_batch(TupleBatch(global_tuples, global_lm))
            ev_r = NES().evaluate(H, st_ref, need_tangent=True)
            sol_r = solve_natural_gradient(
                MinSR(diag_shift=1e-2, solver="cholesky"),
                force=ev_r.force,
                tangent=ev_r.tangent,
                target=ev_r.target,
            )
            est_r = estimate_subspace(H, states=fam, sampling=ExactSum())
            mb_ref_jk = MeasureBatch(g_x, g_lm, chain_ids=g_cid, time_ids=g_tid)
            est_jk_ref = estimate_subspace(H, states=fam, sampling=mb_ref_jk)
            out_queue.put(
                {
                    "rank": rank,
                    "f1_witness_ok": f1_witness_ok,
                    "f1_mixed_ok": f1_mixed_ok,
                    "f1_not_found_caught": f1_not_found_caught,
                    "f1_probe_fault_caught": f1_probe_fault_caught,
                    "review_u68": review_u68,
                    "loss_diff": abs(ev_d.loss.item() - ev_r.loss.item()),
                    "force_diff": float((ev_d.force - ev_r.force).abs().max().item()),
                    "dir_diff": float((sol_d.direction - sol_r.direction).abs().max().item()),
                    "ritz_diff": float((est_d.energies - est_r.energies).abs().max().item()),
                    "empty_step_finite": bool(np.isfinite(step_empty.loss)),
                    "real_obs_finite": bool(
                        torch.isfinite(est_real_empty.observables["diag"]).all()
                    ),
                    "born_caught": born_caught,
                    "bud_exc": bud_exc,
                    "snap_exc": snap_exc,
                    "des_exc": des_exc,
                    "nan_action_caught": nan_action_caught,
                    "r2_rollbacks": r2_rollbacks,
                    "c1_peak_results": c1_peak_results,
                    "c1_ref_losses": c1_ref_losses,
                    "posinf_peak_caught": posinf_peak_caught,
                    "jk_status_dist": est_jk_dist.sampling_diagnostics["statistical_status"],
                    "jk_status_ref": est_jk_ref.sampling_diagnostics["statistical_status"],
                    "jk_chain_ess_dist": est_jk_dist.sampling_diagnostics[
                        "state_chain_importance_ess"
                    ],
                    "jk_chain_ess_ref": est_jk_ref.sampling_diagnostics[
                        "state_chain_importance_ess"
                    ],
                    "jk_e_diff": float(
                        (est_jk_dist.energies - est_jk_ref.energies).abs().max().item()
                    ),
                    "jk_se_diff": (
                        float(
                            (est_jk_dist.energy_errors - est_jk_ref.energy_errors)
                            .abs()
                            .max()
                            .item()
                        )
                        if (
                            est_jk_dist.energy_errors is not None
                            and est_jk_ref.energy_errors is not None
                        )
                        else 999.0
                    ),
                    "jk_gap_diff": (
                        float((est_jk_dist.gap_errors - est_jk_ref.gap_errors).abs().max().item())
                        if (
                            est_jk_dist.gap_errors is not None and est_jk_ref.gap_errors is not None
                        )
                        else 999.0
                    ),
                }
            )
        else:
            out_queue.put(
                {
                    "rank": rank,
                    "f1_witness_ok": f1_witness_ok,
                    "f1_mixed_ok": f1_mixed_ok,
                    "f1_not_found_caught": f1_not_found_caught,
                    "f1_probe_fault_caught": f1_probe_fault_caught,
                    "review_u68": review_u68,
                    "bud_exc": bud_exc,
                    "snap_exc": snap_exc,
                    "des_exc": des_exc,
                    "nan_action_caught": nan_action_caught,
                    "r2_rollbacks": r2_rollbacks,
                    "c1_peak_results": c1_peak_results,
                    "posinf_peak_caught": posinf_peak_caught,
                    "born_caught": born_caught,
                }
            )
    finally:
        dist.destroy_process_group()


def test_distributed_multistate(tmp_path: Path):
    store_path = str(tmp_path / "gloo_store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc_ctx = spawn(_dist_worker, args=(3, store_path, q), nprocs=3, join=False)
    assert proc_ctx is not None
    try:
        deadline = perf_counter() + 60.0
        while not proc_ctx.join(timeout=max(0.1, deadline - perf_counter())):
            if perf_counter() >= deadline:
                raise AssertionError(
                    "[U6] distributed worker processes timed out (potential collective deadlock)"
                )
    except Exception:
        for proc in proc_ctx.processes:
            if proc is not None and proc.is_alive():
                proc.kill()
        raise
    records = {rec["rank"]: rec for rec in (q.get(timeout=15) for _ in range(3))}
    res = records[0]
    assert res["loss_diff"] < 1e-12, f"[U6] distributed loss diff={res['loss_diff']}"
    assert res["force_diff"] < 1e-11, f"[U6] distributed force diff={res['force_diff']}"
    assert res["dir_diff"] < 1e-8, f"[U6] distributed sharded MinSR diff={res['dir_diff']}"
    assert res["ritz_diff"] < 1e-12, f"[U6] distributed Ritz diff={res['ritz_diff']}"
    assert res["empty_step_finite"], "[U6] empty-rank live ExcitedVMC.step failed"
    assert res["real_obs_finite"], "[U6] real observable with empty rank failed"
    for r in range(3):
        assert all(records[r]["review_u68"].values()), records[r]["review_u68"]
        assert records[r]["born_caught"], f"[U6] rank {r} missed singular Born coordination"
        assert records[r]["bud_exc"] == "MemoryError", (
            f"[U6/R1] rank {r} budget exc={records[r]['bud_exc']}"
        )
        assert records[r]["snap_exc"] == "MemoryError", (
            f"[U6/R1] rank {r} snap exc={records[r]['snap_exc']}"
        )
        assert records[r]["des_exc"] == "RuntimeError", (
            f"[U6/R1] rank {r} design exc={records[r]['des_exc']}"
        )
        assert records[r]["nan_action_caught"], (
            f"[U6/P1-2] rank {r} missed single-rank apply_operator NaN coordination"
        )
        for mode_name in ("raise", "nonfinite", "history"):
            rb = records[r]["r2_rollbacks"][mode_name]
            assert (
                rb["caught"] and rb["drift"] == 0.0 and rb["iter"] == 0 and rb["opt_state_empty"]
            ), f"[U6/R2] rank {r} {mode_name} rollback incomplete: {rb}"
        assert records[r]["posinf_peak_caught"], (
            f"[U6/C1] rank {r} missed single-rank +inf peak NumericalFailure coordination"
        )
        assert records[r]["f1_witness_ok"], f"[U6/F1] rank {r} distributed witness probe failed"
        assert records[r]["f1_mixed_ok"], f"[U6/F1] rank {r} mixed nodal/witness path failed"
        assert records[r]["f1_not_found_caught"], f"[U6/F1] rank {r} missed anchor_not_found"
        assert records[r]["f1_probe_fault_caught"], (
            f"[U6/F1] rank {r} missed probe fault coordination"
        )
        for route_tag in ("overlap_peak", "nes_peak"):
            pk = records[r]["c1_peak_results"][route_tag]
            assert (
                pk["exc"] == "RuntimeError"
                and pk["param_drift"] == 0.0
                and pk["grad_drift"] == 0.0
                and pk["rng_restored"]
                and pk["iter_after_fail"] == 0
                and pk["opt_empty_after_fail"]
                and pk["continued_ok"]
            ), f"[U6/C1] rank {r} {route_tag} peak fault/rollback failed: {pk}"
            assert abs(pk["continued_loss"] - res["c1_ref_losses"][route_tag]) < 1e-12, (
                f"[U6/C1] rank {r} {route_tag} post-recovery loss mismatch"
            )
    assert res["jk_status_dist"] == "valid" and res["jk_status_ref"] == "valid"
    np.testing.assert_allclose(res["jk_chain_ess_dist"], res["jk_chain_ess_ref"], atol=1e-12)
    assert res["jk_e_diff"] < 1e-12 and res["jk_se_diff"] < 1e-12 and res["jk_gap_diff"] < 1e-12, (
        f"[U6/R3] distributed jackknife mismatch: {res['jk_se_diff']}, {res['jk_gap_diff']}"
    )
