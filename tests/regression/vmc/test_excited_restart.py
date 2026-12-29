"""Frozen states, live optimizer buffers and transactional restart."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from nqs_torch._precision.failure import NumericalFailure, NumericalValueError
from nqs_torch.checkpoint import (
    load_checkpoint,
    load_checkpoint_metadata,
    load_model_state,
    save_checkpoint,
)
from nqs_torch.driver import ExcitedVMC
from nqs_torch.hilbert import Q, Space
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import NNBF, FrozenState, SharedBackboneStates, StateCollection
from nqs_torch.objective import NES, AdaptiveBetaSchedule, ExcitedObjective, OverlapPenalty
from nqs_torch.optimizer import BoundedSGD, MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState
from tests._fixtures import required
from tests._fixtures.dense import _DenseOp, _TableState
from tests._fixtures.excited import _FaultOptimizer, _make_hubbard_3orb, _SharedMultiHead


def test_frozen_states_and_restart(tmp_path: Path):
    H = _make_hubbard_3orb()
    space = H.space
    x_probe = space.index.unrank(torch.arange(space.index.dimension))

    def capped_driver():
        torch.manual_seed(8071)
        family = StateCollection([NNBF(space, hidden_sizes=(6,), dtype=torch.float64)])
        opt = BoundedSGD(family.parameters(), lr=0.1, max_displacement=1e-3)
        return (
            ExcitedVMC(
                H,
                state=MultiState(space, model=family, sampling=ExactSum()),
                objective=NES(),
                preconditioner=MinSR(diag_shift=0.01),
                optimizer=opt,
            ),
            opt,
        )

    capped, bounded = capped_driver()
    capa = [p.detach().clone() for p in capped.state.model.parameters()]
    capped.step(diagnostics=False)
    delta = torch.cat(
        [
            (p.detach() - before).flatten()
            for p, before in zip(capped.state.model.parameters(), capa, strict=True)
        ]
    )
    torch.testing.assert_close(delta.norm(), delta.new_tensor(1e-3), atol=1e-14, rtol=0)
    assert bounded.last_displacement is not None
    assert bounded.last_displacement["clipped_steps"] == 1
    path = tmp_path / "capped_sgd.chk"
    save_checkpoint(capped, path, fingerprint="bounded_sgd")
    resumed, resumed_optimizer = capped_driver()
    load_checkpoint(resumed, path, fingerprint="bounded_sgd")
    assert resumed_optimizer.last_displacement == bounded.last_displacement
    capped.step(diagnostics=False)
    resumed.step(diagnostics=False)
    for actual, expected in zip(
        resumed.state.model.parameters(), capped.state.model.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)
    assert resumed_optimizer.last_displacement == bounded.last_displacement

    failed_displacements = []

    def fail_after_bounded_step(*_args):
        failed_displacements.append(resumed_optimizer.last_displacement)
        raise RuntimeError("injected failure after the bounded SGD update")

    handle = resumed_optimizer.register_step_post_hook(fail_after_bounded_step)
    with pytest.raises(RuntimeError, match="after the bounded SGD update"):
        resumed.step(diagnostics=False)
    handle.remove()
    assert resumed.iteration == capped.iteration
    assert len(failed_displacements) == 1
    assert failed_displacements[0] != bounded.last_displacement
    assert resumed_optimizer.last_displacement == bounded.last_displacement
    for actual, expected in zip(
        resumed.state.model.parameters(), capped.state.model.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)

    # Subcase U7.1: Shared-trunk freezing produces disjoint storage & invariant probe values
    shared_net = _SharedMultiHead(space, n_states=2, seed=71)
    sh_family = SharedBackboneStates(shared_net, n_states=2)
    st_sh = MultiState(space, model=sh_family, sampling=ExactSum())
    frozen_0 = st_sh.freeze(0)
    assert not frozen_0.shares_storage_with(sh_family), (
        "[U7.1] frozen snapshot must not share storage"
    )
    vals_before = frozen_0(x_probe).clone()
    # Mutate live shared trunk via training
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(sh_family.parameters(), lr=0.05)
    ).run(n_steps=10)
    vals_after = frozen_0(x_probe)
    assert torch.equal(vals_before, vals_after), (
        "[U7.1] training live trunk changed frozen lower state!"
    )
    # Tampering with a frozen parameter triggers immutability error
    with torch.no_grad():
        next(frozen_0.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="mutated"):
        frozen_0(x_probe)

    # P0-4 regression: plain mutable nn.Module reference (not FrozenState) must be rejected
    with pytest.raises(ValueError, match="frozen|shares mutable storage"):
        OverlapPenalty(references=[sh_family.state_view(0)], beta=1.0).evaluate(
            H,
            MultiState(
                space, model=StateCollection([sh_family.state_view(1)]), sampling=ExactSum()
            ),
        )

    # Subcase U7.2: Transactional rollback restores parameters, RNG, and beta schedule on NumericalFailure
    # and advances RNG distinctly across >=2 retries (P1-2)
    torch.manual_seed(72)
    m_rb = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    fam_rb = StateCollection([m_rb])
    st_rb = MultiState(space, model=fam_rb, sampling=ExactSum(), seed=13)
    sched = AdaptiveBetaSchedule(initial_beta=1.0, window=1, overlap_threshold=0.01)
    base_obj = OverlapPenalty(references=[], beta=1.0, beta_schedule=sched)

    class _FailTwice:
        def __init__(self, inner):
            self.inner = inner
            self.beta_schedule = inner.beta_schedule
            self.references = inner.references
            self.calls = 0
            self.seen_rng_draws: list[float] = []

        def evaluate(self, H_, st_, *, need_tangent=False):
            self.calls += 1
            self.seen_rng_draws.append(float(torch.rand(1, generator=st_.sampler_rng).item()))
            if self.calls <= 2:
                # Corrupt parameters & schedule before raising NumericalValueError
                with torch.no_grad():
                    next(st_.model.parameters()).add_(99.0)
                self.beta_schedule.observe(0.9)
                raise NumericalValueError("simulated transient failure")
            return self.inner.evaluate(H_, st_, need_tangent=need_tangent)

    p0_orig = next(fam_rb.parameters()).detach().clone()
    fail_obj = _FailTwice(base_obj)
    drv_rb = ExcitedVMC(
        H,
        state=st_rb,
        objective=fail_obj,
        optimizer=torch.optim.SGD(fam_rb.parameters(), lr=0.01),
        max_retries=2,
    )
    step_rb = drv_rb.step()
    assert np.isfinite(step_rb.loss) and abs(sched.current_beta - 1.0) < 1e-12
    assert len(set(fail_obj.seen_rng_draws)) == 3, (
        "[U7.2] retries must use strictly distinct RNG states"
    )
    assert float((next(fam_rb.parameters()).detach() - p0_orig).abs().max().item()) < 1.0, (
        "[U7.2] rollback failed"
    )

    # Subcase U7.3: Checkpoint save/load exact continuation for Route B (NES + TupleSamplerState)
    def build_nes_run(seed=73, n_rethermalize=2):
        torch.manual_seed(seed)
        fam = StateCollection(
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
        st = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(
                guide=space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
                n_rethermalize=n_rethermalize,
            ),
            n_samples=32,
            seed=99,
        )
        opt = torch.optim.Adam(fam.parameters(), lr=0.01)
        return ExcitedVMC(H, state=st, objective=NES(), optimizer=opt)

    drv_full = build_nes_run()
    torch.manual_seed(555)
    drv_full.run(n_steps=6)

    drv_split = build_nes_run()
    torch.manual_seed(555)
    cold, carried, _ = (drv_split.step() for _ in range(3))
    assert cold.sampling is not None and carried.sampling is not None
    assert cold.sampling["sweeps_discarded"] == 4
    assert carried.sampling["sweeps_discarded"] == 2
    assert carried.sampling["sweeps_retained"] == 4
    assert carried.sampling["row_proposals_local"] == 96
    chk_path = tmp_path / "excited_nes.chk"
    save_checkpoint(drv_split, chk_path, fingerprint="hubbard3-nes-v1")
    assert isinstance(load_model_state(chk_path), dict)
    metadata = load_checkpoint_metadata(chk_path)
    assert metadata["version"] == 2
    assert metadata["excited"]["sampling"]["n_rethermalize"] == 2
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(build_nes_run(n_rethermalize=0), chk_path, fingerprint="hubbard3-nes-v1")
    legacy = tmp_path / "excited_legacy.chk"
    shutil.copyfile(chk_path, legacy)
    with h5py.File(legacy, "r+") as file:
        file.attrs["version"] = 1
    migrated = build_nes_run(seed=999)
    with pytest.raises(ValueError, match="warm up new chains"):
        load_checkpoint(migrated, legacy, fingerprint="hubbard3-nes-v1")
    assert migrated.iteration == 0 and migrated.state.sampler_state is None
    migrated.state.model.load_state_dict(load_model_state(legacy))
    torch.testing.assert_close(migrated.state.model(x_probe), drv_split.state.model(x_probe))

    drv_resumed = build_nes_run(seed=999)  # intentionally different initial weights!
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(drv_resumed, chk_path, fingerprint="wrong-fp")
    load_checkpoint(drv_resumed, chk_path, fingerprint="hubbard3-nes-v1")
    assert drv_resumed.state.sampler_state is not None
    state_before_failure = drv_resumed.state.sampler_state.clone()
    rng_before_failure = drv_resumed.state.sampler_rng.get_state()

    def fail_after_rethermalization(*_args):
        assert isinstance(drv_resumed.state.sampling, NESMetropolis)
        assert drv_resumed.state.sampling.diagnostics["sweeps_discarded"] == 2
        raise RuntimeError("injected failure after NES rethermalization")

    handle = drv_resumed.optimizer.register_step_post_hook(fail_after_rethermalization)
    with pytest.raises(RuntimeError, match="after NES rethermalization"):
        drv_resumed.step()
    handle.remove()
    assert drv_resumed.iteration == 3
    assert torch.equal(drv_resumed.state.sampler_rng.get_state(), rng_before_failure)
    assert drv_resumed.state.sampler_state.sweeps == state_before_failure.sweeps
    assert torch.equal(
        drv_resumed.state.sampler_state.configurations, state_before_failure.configurations
    )
    drv_resumed.run(n_steps=3)

    for p_full, p_res in zip(
        drv_full.state.model.parameters(), drv_resumed.state.model.parameters(), strict=True
    ):
        torch.testing.assert_close(p_res, p_full, atol=1e-12, rtol=1e-12)

    # P1-4 regression: Route A checkpoint round-trip + mismatch rejection on beta / guide_strength
    ref_a = FrozenState(
        NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    )

    def build_route_a(beta=2.0, gs=1e-2, seed=74):
        torch.manual_seed(seed)
        m = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        st = MultiState(
            space,
            model=m,
            sampling=GuidedMixture(
                guide=space.constrained_proposal,
                guide_strength=gs,
                mode="metropolis",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=101,
        )
        return ExcitedVMC(
            H,
            state=st,
            objective=OverlapPenalty(references=[ref_a], beta=beta),
            optimizer=torch.optim.Adam(m.parameters(), lr=0.01),
        )

    drv_a1 = build_route_a()
    drv_a1.run(n_steps=2)
    chk_a = tmp_path / "excited_route_a.chk"
    save_checkpoint(drv_a1, chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(beta=5.0), chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(gs=5e-2), chk_a, fingerprint="hubbard3-route-a")
    drv_a_ok = build_route_a(seed=888)
    load_checkpoint(drv_a_ok, chk_a, fingerprint="hubbard3-route-a")
    for split_groups in (False, True):
        mismatch = build_route_a(seed=889)
        params = list(mismatch.state.model.parameters())
        groups = [{"params": params[:1]}, {"params": params[1:]}] if split_groups else params[:-1]
        mismatch.optimizer = torch.optim.Adam(groups, lr=0.004)
        mismatch.state.n_samples = 19
        before = [p.detach().clone() for p in params]
        with pytest.raises(ValueError, match="optimizer parameter groups"):
            load_checkpoint(mismatch, chk_a, fingerprint="hubbard3-route-a")
        assert mismatch.state.n_samples == 19 and mismatch.iteration == 0
        assert all(torch.equal(p, old) for p, old in zip(params, before, strict=True))
    # R2 checkpoint atomic_step compatibility check + P1-3: failed load must NOT mutate live model/optimizer!
    p_before_fail_load = [p.detach().clone() for p in drv_a_ok.state.model.parameters()]
    with torch.no_grad():
        next(drv_a_ok.state.model.parameters()).add_(1.0)
    p_mutated_ref = [p.detach().clone() for p in drv_a_ok.state.model.parameters()]
    drv_a_nonatom = ExcitedVMC(
        H,
        state=drv_a_ok.state,
        objective=drv_a_ok.objective,
        optimizer=drv_a_ok.optimizer,
        atomic_step=False,
    )
    with pytest.raises(ValueError, match="atomic_step"):
        load_checkpoint(drv_a_nonatom, chk_a, fingerprint="hubbard3-route-a")
    for p_now, p_ref in zip(drv_a_ok.state.model.parameters(), p_mutated_ref, strict=True):
        assert torch.equal(p_now.detach(), p_ref), (
            "[U7.3/P1-3] failed load_checkpoint mutated model!"
        )
    with torch.no_grad():
        for p_now, p_orig in zip(
            drv_a_ok.state.model.parameters(), p_before_fail_load, strict=True
        ):
            p_now.copy_(p_orig)

    # Subcase U7.4 (R2): Default atomic_step=True with max_retries=0 rolls back partial update & post-update inf,
    # non-numerical errors do NOT retry, exhausted retries restore RNGs, post-commit callback does not rollback,
    # and rollback failure marks driver uncontinuable
    for mode_name, exp_exc, max_r, exp_calls in (
        ("raise", RuntimeError, 0, 1),
        (
            "raise",
            RuntimeError,
            2,
            1,
        ),  # ordinary RuntimeError must NOT retry even with max_retries=2!
        ("nonfinite", NumericalFailure, 0, 1),
    ):
        torch.manual_seed(75)
        m_ft = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        p_ids_before = [id(p) for p in m_ft.parameters()]
        p_snap = [p.detach().clone() for p in m_ft.parameters()]
        opt_ft = _FaultOptimizer(m_ft.parameters(), mode=mode_name)
        st_ft = MultiState(space, model=m_ft, sampling=ExactSum(), seed=19)
        srng_before = st_ft.sampler_rng.get_state().clone()
        erng_before = st_ft.estimator_rng.get_state().clone()
        drv_ft = ExcitedVMC(
            H, state=st_ft, objective=OverlapPenalty(), optimizer=opt_ft, max_retries=max_r
        )
        with pytest.raises(exp_exc):
            drv_ft.step(diagnostics=False)
        assert opt_ft.calls == exp_calls, (
            f"[U7.4] mode={mode_name} max_r={max_r} calls={opt_ft.calls}"
        )
        assert drv_ft.iteration == 0 and len(opt_ft.state) == 0
        assert [id(p) for p in m_ft.parameters()] == p_ids_before
        for p_now, p_old in zip(m_ft.parameters(), p_snap, strict=True):
            assert torch.equal(p_now.detach(), p_old) and p_now.grad is None
        assert torch.equal(st_ft.sampler_rng.get_state(), srng_before)
        assert torch.equal(st_ft.estimator_rng.get_state(), erng_before)

    # OOM does NOT retry even when max_retries=2
    torch.manual_seed(76)
    m_oom = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    oom_calls = {"n": 0}

    class _OomObj:
        references = ()
        beta_schedule = None

        def evaluate(self, H_, st_, *, need_tangent=False):
            oom_calls["n"] += 1
            raise MemoryError("simulated OOM")

    drv_oom = ExcitedVMC(
        H,
        state=MultiState(space, model=m_oom, sampling=ExactSum()),
        objective=_OomObj(),
        optimizer=torch.optim.SGD(m_oom.parameters(), lr=1e-2),
        max_retries=2,
    )
    with pytest.raises(MemoryError):
        drv_oom.step(diagnostics=False)
    assert oom_calls["n"] == 1, "[U7.4] MemoryError must not enter numerical retry loop"

    # Exhausted NumericalFailure retries restore BOTH sampler_rng and estimator_rng to exact entry state
    torch.manual_seed(77)
    m_exh = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    st_exh = MultiState(space, model=m_exh, sampling=ExactSum(), seed=33)
    s_rng0 = st_exh.sampler_rng.get_state().clone()
    e_rng0 = st_exh.estimator_rng.get_state().clone()
    seen_e_draws: list[float] = []

    class _AlwaysNumFail:
        references = ()
        beta_schedule = None

        def evaluate(self, H_, st_, *, need_tangent=False):
            seen_e_draws.append(float(torch.rand(1, generator=st_.estimator_rng).item()))
            raise NumericalValueError("always fails")

    drv_exh = ExcitedVMC(
        H,
        state=st_exh,
        objective=_AlwaysNumFail(),
        optimizer=torch.optim.SGD(m_exh.parameters(), lr=1e-2),
        max_retries=2,
    )
    with pytest.raises(NumericalValueError):
        drv_exh.step(diagnostics=False)
    assert len(set(seen_e_draws)) == 3, "[U7.4] estimator_rng must advance distinctly per retry"
    assert torch.equal(st_exh.sampler_rng.get_state(), s_rng0)
    assert torch.equal(st_exh.estimator_rng.get_state(), e_rng0)
    assert drv_exh.iteration == 0

    # Post-commit callback raising RuntimeError does NOT roll back committed step
    torch.manual_seed(78)
    m_cb = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    p_cb0 = next(m_cb.parameters()).detach().clone()
    drv_cb = ExcitedVMC(
        H,
        state=MultiState(space, model=m_cb, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(m_cb.parameters(), lr=0.1),
    )

    def _boom_cb(_step):
        raise RuntimeError("callback failure after commit")

    with pytest.raises(RuntimeError, match="callback failure"):
        drv_cb.run(n_steps=1, callback=_boom_cb)
    assert drv_cb.iteration == 1 and not torch.equal(next(m_cb.parameters()).detach(), p_cb0)

    # Non-transactional optimizer (no state_dict/load_state_dict) rejected BEFORE update
    class _NonTxOpt:
        def zero_grad(self, set_to_none=True):
            pass

        def step(self):
            pass

    drv_ntx = ExcitedVMC(
        H,
        state=MultiState(space, model=m_cb, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=_NonTxOpt(),  # type: ignore[arg-type]
        atomic_step=True,
    )
    with pytest.raises(TypeError, match="state_dict"):
        drv_ntx.step(diagnostics=False)

    # Rollback failure marks driver uncontinuable and blocks subsequent step & save_checkpoint
    torch.manual_seed(79)
    m_unc = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)

    class _BadRestoreOpt(_FaultOptimizer):
        def load_state_dict(self, state_dict):
            raise RuntimeError("corrupted restore")

    drv_unc = ExcitedVMC(
        H,
        state=MultiState(space, model=m_unc, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=_BadRestoreOpt(m_unc.parameters(), mode="raise"),
    )
    with pytest.raises(RuntimeError, match="uncontinuable"):
        drv_unc.step(diagnostics=False)
    assert drv_unc.uncontinuable
    with pytest.raises(RuntimeError, match="uncontinuable"):
        drv_unc.step(diagnostics=False)
    with pytest.raises(RuntimeError, match="uncontinuable"):
        save_checkpoint(drv_unc, tmp_path / "blocked.chk", fingerprint="blocked")

    # Subcase U7.5 (F2): Staged N/lr/diag_shift training with AdamW + MinSR + explicit warmup_chains,
    # exact mid-stage & stage-boundary save/resume, atomic n_samples restore & OOM rollback,
    # and boundary failure rollback without stage drift.
    stages_f2 = (
        {"until": 3, "n_tuples": 16, "lr": 1e-2, "diag_shift": 1e-2, "warmup": 0},
        {"until": 6, "n_tuples": 32, "lr": 3e-3, "diag_shift": 2e-3, "warmup": 2},
    )

    def _stage_for(it: int) -> dict[str, Any]:
        for stg in stages_f2:
            if it < stg["until"]:
                return stg
        raise StopIteration

    def _build_staged_driver(
        *,
        init_seed: int = 750,
        n_samples: int = 16,
        diag_shift: float = 1e-2,
        budget_bytes: int = 2 << 30,
    ) -> ExcitedVMC[ExcitedObjective]:
        torch.manual_seed(init_seed)
        fam = StateCollection(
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
        st = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(
                guide=space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=2,
            ),
            n_samples=n_samples,
            seed=751,
            memory=MemoryPolicy(budget_bytes=budget_bytes),
        )
        opt = torch.optim.AdamW(
            fam.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
        )
        return ExcitedVMC(
            H,
            state=st,
            objective=NES(energy_reduction="sum"),
            optimizer=opt,
            preconditioner=MinSR(diag_shift=diag_shift, solver="cholesky"),
        )

    def _apply_stage(drv: ExcitedVMC, stg: dict[str, Any], *, prev_until: int | None) -> None:
        drv.state.n_samples = int(stg["n_tuples"])
        assert isinstance(drv.preconditioner, MinSR)
        drv.preconditioner = replace(drv.preconditioner, diag_shift=float(stg["diag_shift"]))
        for g in drv.optimizer.param_groups:
            g["lr"] = float(stg["lr"])
        if prev_until is not None and drv.iteration == prev_until and stg["warmup"] > 0:
            w_info = drv.state.warmup_chains(int(stg["warmup"]))
            assert w_info["sweeps_discarded"] == int(stg["warmup"]) and w_info["rng_advanced"]

    def _run_staged(drv: ExcitedVMC, target_iter: int) -> None:
        while drv.iteration < target_iter:
            stg = _stage_for(drv.iteration)
            prev_until = None if drv.iteration < stages_f2[0]["until"] else stages_f2[0]["until"]
            if drv.iteration == 0 or drv.iteration == stages_f2[0]["until"]:
                _apply_stage(drv, stg, prev_until=prev_until)
            drv.step(diagnostics=False)

    sched_fp = f"f2-staged-schedule-{stages_f2}"
    drv_cont = _build_staged_driver()
    torch.manual_seed(755)
    _run_staged(drv_cont, 6)
    next_batch_cont = drv_cont.state.draw_tuple_batch()

    for split_iter in (2, 3):
        drv_part = _build_staged_driver()
        torch.manual_seed(755)
        _run_staged(drv_part, split_iter)
        chk_p = tmp_path / f"staged_split_{split_iter}.chk"
        save_checkpoint(drv_part, chk_p, fingerprint=sched_fp)

        meta = load_checkpoint_metadata(chk_p)
        assert meta["iteration"] == split_iter
        assert meta["excited"]["next_iteration"] == split_iter
        saved_ds = float(meta["excited"]["preconditioner"]["diag_shift"])
        saved_n = int(meta["excited"]["sampling"]["n_samples"])

        drv_res = _build_staged_driver(init_seed=999, n_samples=8, diag_shift=saved_ds)
        load_checkpoint(drv_res, chk_p, fingerprint=sched_fp)
        assert drv_res.iteration == split_iter and drv_res.state.n_samples == saved_n

        _run_staged(drv_res, 6)
        next_batch_res = drv_res.state.draw_tuple_batch()

        assert drv_res.iteration == drv_cont.iteration == 6
        assert drv_res.state.n_samples == drv_cont.state.n_samples == 32
        assert isinstance(drv_res.preconditioner, MinSR)
        assert isinstance(drv_cont.preconditioner, MinSR)
        assert drv_res.preconditioner.diag_shift == drv_cont.preconditioner.diag_shift == 2e-3
        assert drv_res.optimizer.param_groups[0]["lr"] == 3e-3
        for p_c, p_r in zip(
            drv_cont.state.model.parameters(), drv_res.state.model.parameters(), strict=True
        ):
            assert torch.equal(p_c.detach(), p_r.detach()), (
                f"[U7.5:split={split_iter}] param mismatch"
            )
        assert torch.equal(
            drv_cont.state.sampler_rng.get_state(), drv_res.state.sampler_rng.get_state()
        )
        assert torch.equal(
            drv_cont.state.estimator_rng.get_state(), drv_res.state.estimator_rng.get_state()
        )
        assert drv_cont.state.sampler_state is not None and drv_res.state.sampler_state is not None
        assert torch.equal(
            drv_cont.state.sampler_state.configurations, drv_res.state.sampler_state.configurations
        )
        assert torch.equal(next_batch_cont.configurations, next_batch_res.configurations)
        sd_c = drv_cont.optimizer.state_dict()["state"]
        sd_r = drv_res.optimizer.state_dict()["state"]
        assert set(sd_c.keys()) == set(sd_r.keys())
        for k_s in sd_c:
            for field_k, val_c in sd_c[k_s].items():
                val_r = sd_r[k_s][field_k]
                if isinstance(val_c, torch.Tensor):
                    assert torch.equal(val_c, val_r), f"[U7.5] AdamW {field_k} mismatch"

    chk_s1 = tmp_path / "staged_s1_n32.chk"
    save_checkpoint(drv_cont, chk_s1, fingerprint=sched_fp)
    drv_tight = _build_staged_driver(init_seed=888, n_samples=8, diag_shift=2e-3, budget_bytes=64)
    p_tight_before = [p.detach().clone() for p in drv_tight.state.model.parameters()]
    rng_tight_before = drv_tight.state.sampler_rng.get_state().clone()
    with pytest.raises(MemoryError):
        load_checkpoint(drv_tight, chk_s1, fingerprint=sched_fp)
    assert drv_tight.state.n_samples == 8 and drv_tight.iteration == 0
    assert torch.equal(drv_tight.state.sampler_rng.get_state(), rng_tight_before)
    for p_now, p_old in zip(drv_tight.state.model.parameters(), p_tight_before, strict=True):
        assert torch.equal(p_now.detach(), p_old), "[U7.5] OOM load_checkpoint mutated parameters"

    drv_bf = _build_staged_driver()
    torch.manual_seed(755)
    _run_staged(drv_bf, 3)
    _apply_stage(drv_bf, stages_f2[1], prev_until=3)
    p_bf0 = [p.detach().clone() for p in drv_bf.state.model.parameters()]
    orig_obj = drv_bf.objective

    class _FailOnceAtBoundary:
        def __init__(self, inner):
            self.inner = inner
            self.references = ()
            self.beta_schedule = None
            self.calls = 0

        def evaluate(self, H_, st_, *, need_tangent=False):
            self.calls += 1
            if self.calls == 1:
                raise NumericalValueError("boundary failure")
            return self.inner.evaluate(H_, st_, need_tangent=need_tangent)

    drv_bf.objective = _FailOnceAtBoundary(orig_obj)
    with pytest.raises(NumericalValueError):
        drv_bf.step(diagnostics=False)
    assert drv_bf.iteration == 3 and drv_bf.state.n_samples == 32
    for p_now, p_old in zip(drv_bf.state.model.parameters(), p_bf0, strict=True):
        assert torch.equal(p_now.detach(), p_old)
    drv_bf.max_retries = 1
    drv_bf.objective = _FailOnceAtBoundary(orig_obj)
    rec_bf = drv_bf.step(diagnostics=False)
    assert rec_bf.iteration == 4 and rec_bf.attempts_used == 2


def test_adaptive_moment_initialization_survives_rollback_and_resume(monkeypatch):
    from nqs_torch import _dispatch

    arch = _dispatch.nvidia_arch
    ada, volta = object(), object()
    monkeypatch.setattr(
        _dispatch,
        "nvidia_arch",
        lambda d: (8, 9) if d is ada else (7, 0) if d is volta else arch(d),
    )
    seen = []

    class Observe(NES):
        def evaluate(self, H, state, *, need_tangent=False, diagnostics=True):
            seen.append(_dispatch.spatial_tile_rows(ada))
            assert _dispatch.spatial_tile_rows(volta) == 24576
            with _dispatch.graph_kernels():
                assert _dispatch.spatial_tile_rows(ada) == 32768
            if len(seen) == 1:
                raise ValueError("interrupted")
            return super().evaluate(H, state, need_tangent=need_tangent, diagnostics=diagnostics)

    space = Space([[Q(groups=())] * 4])
    op = _DenseOp(space, np.diag([0.0, 1.0, 2.0, 3.0]))
    model = StateCollection([_TableState(space, v) for v in ([1, 2, 3, 4], [3, 1, 4, 2])])
    state = MultiState(space, model=model, sampling=ExactSum())
    opt = torch.optim.AdamW(model.parameters())
    driver = ExcitedVMC(op, state=state, objective=Observe(), optimizer=opt)
    with pytest.raises(ValueError, match="interrupted"):
        driver.step()
    assert _dispatch.spatial_tile_rows(ada) == 32768
    driver.step()
    restored = torch.optim.AdamW(model.parameters())
    restored.load_state_dict(opt.state_dict())
    ExcitedVMC(op, state=state, objective=Observe(), optimizer=restored).step()
    assert seen == [None, None, 32768]


@pytest.mark.distributed
def test_snapshot_tracks_gradient_views_and_live_optimizer_buffers(distributed_device):
    from nqs_torch.vqs import MCState

    space = Space([[Q(groups=())] * 4])
    model = _TableState(space, range(4)).to(distributed_device)
    model.register_buffer("view", model.re.detach()[:2])
    state = MultiState(
        space,
        model=model,
        sampling=ExactSum(),
        device=distributed_device.type,
        memory=MemoryPolicy(1 << 20),
    )
    assert state.device == distributed_device
    single = MCState(model, sampler=None, device=distributed_device.type)
    assert single.sampler_rng.device == single.estimator_rng.device == distributed_device
    opt = torch.optim.AdamW(model.parameters(), amsgrad=True)
    op = _DenseOp(space, np.eye(4))
    size = model.re.nbytes
    assert isinstance(model.view, torch.Tensor)
    copies = size + model.view.nbytes
    cold = state.plan_memory(op, optimizer=opt)
    assert cold is not None
    assert cold["resident_bytes"] == size
    assert cold["optimizer_initial_state_bytes"] == cold["optimizer_bytes"] >= 3 * size
    assert cold["snapshot_bytes"] == copies
    backing = model.re.new_ones(512)
    model.re.grad = backing[7:11]
    opt.step()
    live = sum(t.nbytes for t in opt.state[model.re].values() if t.device == state.device)
    warm = state.plan_memory(op, optimizer=opt)
    assert warm is not None
    report = required(state.memory_report())
    report["plan"]["stage_peaks_bytes"].clear()
    assert warm["optimizer_initial_state_bytes"] == 0
    assert warm["optimizer_bytes"] == live
    assert warm["snapshot_bytes"] == copies + size + live
    assert (
        warm["stage_peaks_bytes"]["update"] == size + warm["snapshot_bytes"] + backing.nbytes + live
    )
    assert required(state.plan_memory(op, optimizer=opt, atomic_step=False))["snapshot_bytes"] == 0
