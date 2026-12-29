"""Rejected stages, endpoint diagnostics and TDVP checkpoint recovery."""

from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest
import torch

from nqs_torch.checkpoint import _tdvp_identity, load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.driver import TDVP, VMC
from nqs_torch.dynamics import TDVPContractError, integrators, solvers
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState
from tests._fixtures.tdvp import FrozenBackboneAnsatz, HolomorphicComplexRBM, _build_ising


def _chain_rows(state: object) -> torch.Tensor:
    assert isinstance(state, SamplerState)
    return state.configurations


def _check_sampler_retries(driver):
    from nqs_torch.driver._tdvp_state import _sampler_restore

    class Chain:
        def __init__(self):
            self.rows = torch.tensor([3])

        def get_state(self):
            return self.rows

        def set_state(self, rows):
            self.rows = rows

    chain = Chain()
    saved = _sampler_restore(chain)
    nested = {"rows": chain.rows}
    saved_nested = _sampler_restore(nested)
    built_in = SamplerState(chain.rows, sweeps=7)
    saved_builtin = _sampler_restore(built_in)
    for _ in range(2):
        chain.rows.zero_()
        assert saved() is chain and chain.rows.item() == 3
        restored = saved_nested()
        assert restored["rows"].item() == 3
        restored["rows"].zero_()
        standard = saved_builtin()
        assert standard.sweeps == 7 and standard.configurations.item() == 3
        standard.configurations.zero_()

    class Incomplete:
        def get_state(self):
            return 1

    driver.measurement_sampler_state = Incomplete()
    driver.state.model.train()
    with pytest.raises(TDVPContractError, match="set_state"):
        driver.measure({"invalid": None})
    assert driver.state.model.training
    driver.measurement_sampler_state = None


def test_u7_transactional_rollback_checkpoint_independent_rng_and_vmc_compat(tmp_path: Path):
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    Mx = _build_ising(2, [], j_zz=0.0, h_x=0.5)

    # Part 1: Inject failure at RK4 stage 3 -> verify full rollback of params, time, RNG, chains
    model_rb = HolomorphicComplexRBM(2, 2, seed=701)
    st_rb = MCState(
        model_rb,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=701,
    )
    drv_rb = TDVP(
        state=st_rb,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.RK4(dt=0.01),
    )
    _check_sampler_retries(drv_rb)
    drv_rb.step()  # establish non-trivial chains and time > 0
    params_before = [p.detach().clone() for p in model_rb.parameters()]
    chains_before = _chain_rows(st_rb.sampler_state).clone()
    srng_before = st_rb.sampler_rng.get_state().clone()
    erng_before = st_rb.estimator_rng.get_state().clone()
    t_before, step_before = drv_rb.time, drv_rb.step_index

    orig_eval = drv_rb.rhs.evaluate

    def failing_stage3(time, parameters, context):
        if context["stage_index"] == 2:
            raise RuntimeError("injected stage 3 failure")
        return orig_eval(time, parameters, context)

    drv_rb.rhs.evaluate = failing_stage3
    with pytest.raises(RuntimeError, match="injected stage 3 failure"):
        drv_rb.step()
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert torch.equal(_chain_rows(st_rb.sampler_state), chains_before)
    assert torch.equal(st_rb.sampler_rng.get_state(), srng_before)
    assert torch.equal(st_rb.estimator_rng.get_state(), erng_before)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before

    # Part 1b: Closed transaction boundary on endpoint measurement AND shadow validation failures!
    drv_rb.rhs.evaluate = orig_eval
    mrng_before = drv_rb.measurement_rng.get_state().clone()
    vrng_before = drv_rb.validation_rng.get_state().clone()
    rhs_cnt_before = drv_rb.total_rhs_evals

    def failing_obs(state_obj, batch):
        raise RuntimeError("injected measurement failure")

    with pytest.raises(RuntimeError, match="injected measurement failure"):
        drv_rb.step(observe={"bad": failing_obs})
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before
    assert drv_rb.total_rhs_evals == rhs_cnt_before
    assert torch.equal(drv_rb.measurement_rng.get_state(), mrng_before)
    assert torch.equal(st_rb.sampler_rng.get_state(), srng_before)

    drv_rb.shadow_validation = True
    orig_shadow = drv_rb._compute_shadow_residual

    def failing_shadow(H, velocity):
        raise RuntimeError("injected shadow failure")

    drv_rb._compute_shadow_residual = failing_shadow
    with pytest.raises(RuntimeError, match="injected shadow failure"):
        drv_rb.step()
    drv_rb._compute_shadow_residual = orig_shadow
    drv_rb.shadow_validation = False
    for p, b in zip(model_rb.parameters(), params_before, strict=True):
        assert torch.equal(p, b)
    assert drv_rb.time == t_before and drv_rb.step_index == step_before
    assert torch.equal(drv_rb.validation_rng.get_state(), vrng_before)

    # Part 1b2: Standalone measure() transactional rollback & retry parity!
    # Case 1: Sampling succeeds, observable callback fails -> accepted dynamics state untouched,
    # measurement RNG/chains rolled back; retry after clearing fault matches clean twin bit-for-bit.
    m_meas_a = HolomorphicComplexRBM(2, 2, seed=715)
    m_meas_b = deepcopy(m_meas_a)
    st_ma = MCState(
        m_meas_a,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=715,
    )
    st_mb = MCState(
        m_meas_b,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=715,
    )
    drv_ma = TDVP(
        state=st_ma,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    drv_mb = TDVP(
        state=st_mb,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    drv_ma.step()
    drv_mb.step()
    # Warm up measurement chains once identically on both twins
    obs0_a = drv_ma.measure({"Mx": Mx})
    obs0_b = drv_mb.measure({"Mx": Mx})
    assert obs0_a is not None and obs0_b is not None
    np.testing.assert_allclose(obs0_a["Mx"], obs0_b["Mx"], atol=1e-14)
    prod_p_before = [p.detach().clone() for p in m_meas_a.parameters()]
    prod_rng_before = st_ma.sampler_rng.get_state().clone()
    prod_erng_before = st_ma.estimator_rng.get_state().clone()
    prod_chains_before = _chain_rows(st_ma.sampler_state).clone()
    meas_rng_before = drv_ma.measurement_rng.get_state().clone()
    meas_erng_before = drv_ma.measurement_estimator_rng.get_state().clone()
    meas_chains_before = drv_ma.measurement_sampler_state.configurations.clone()
    t_acc_before, step_acc_before = drv_ma.time, drv_ma.step_index

    with pytest.raises(RuntimeError, match="standalone obs boom"):
        drv_ma.measure(
            {
                "bad": lambda st_obj, batch: (_ for _ in ()).throw(
                    RuntimeError("standalone obs boom")
                )
            }
        )
    # Accepted step & production state untouched; measurement stream rolled back!
    assert drv_ma.time == t_acc_before and drv_ma.step_index == step_acc_before
    for p, b in zip(m_meas_a.parameters(), prod_p_before, strict=True):
        assert torch.equal(p, b)
    assert torch.equal(st_ma.sampler_rng.get_state(), prod_rng_before)
    assert torch.equal(st_ma.estimator_rng.get_state(), prod_erng_before)
    assert torch.equal(_chain_rows(st_ma.sampler_state), prod_chains_before)
    assert torch.equal(drv_ma.measurement_rng.get_state(), meas_rng_before)
    assert torch.equal(drv_ma.measurement_estimator_rng.get_state(), meas_erng_before)
    assert torch.equal(drv_ma.measurement_sampler_state.configurations, meas_chains_before)

    # Case 2: Estimator consumes measurement_estimator_rng then raises -> estimator_rng reference
    # restored to production RNG and measurement_estimator_rng rolled back!
    orig_prod_est_rng_obj = st_ma.estimator_rng

    class _ConsumingFailingEstimator:
        def __call__(self, H_op, model_obj, configs, *, generator):
            _ = torch.rand(4, generator=generator, device=configs.device)
            raise RuntimeError("estimator consumed rng then failed")

    orig_drv_est = drv_ma.estimator
    drv_ma.estimator = _ConsumingFailingEstimator()
    with pytest.raises(RuntimeError, match="estimator consumed rng then failed"):
        drv_ma.measure({"Mx": Mx})
    drv_ma.estimator = orig_drv_est
    assert st_ma.estimator_rng is orig_prod_est_rng_obj
    assert torch.equal(drv_ma.measurement_rng.get_state(), meas_rng_before)
    assert torch.equal(drv_ma.measurement_estimator_rng.get_state(), meas_erng_before)
    assert torch.equal(drv_ma.measurement_sampler_state.configurations, meas_chains_before)
    assert torch.equal(st_ma.estimator_rng.get_state(), prod_erng_before)

    # Retry after clearing faults matches clean twin bit-for-bit!
    obs1_a = drv_ma.measure({"Mx": Mx})
    obs1_b = drv_mb.measure({"Mx": Mx})
    assert obs1_a is not None and obs1_b is not None
    np.testing.assert_allclose(obs1_a["Mx"], obs1_b["Mx"], atol=1e-14, rtol=0.0)
    assert torch.equal(
        drv_ma.measurement_sampler_state.configurations,
        drv_mb.measurement_sampler_state.configurations,
    )

    # Part 1c: Custom EvolutionRHS returning empty diagnostics={} succeeds cleanly
    from nqs_torch.dynamics import RHSResult

    class _MinimalCustomRHS:
        def evaluate(self, time, parameters, context):
            return RHSResult(velocity=torch.full_like(parameters, 0.5), diagnostics={})

    m_cust = HolomorphicComplexRBM(2, 1, seed=709)
    theta_c0 = torch.cat([p.detach().reshape(-1) for p in m_cust.parameters()])
    drv_cust = TDVP(
        state=FullSumState(H2.space, m_cust),
        operator=H2,
        rhs=_MinimalCustomRHS(),
        integrator=integrators.Heun(dt=0.02),
    )
    rec_cust = drv_cust.step()
    assert rec_cust.energy is None and rec_cust.variance is None
    assert rec_cust.projection_residual is None and rec_cust.linear_residual is None
    torch.testing.assert_close(drv_cust.layout.flatten(), theta_c0 + 0.01, atol=1e-13, rtol=1e-13)

    # Part 2: Independent measurement & shadow validation do NOT perturb production trajectory/RNG
    m_plain = HolomorphicComplexRBM(2, 2, seed=702)
    m_obs = deepcopy(m_plain)
    s_plain = MCState(
        m_plain,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=702,
    )
    s_obs = MCState(
        m_obs,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=8, n_discard=4),
        n_samples=32,
        seed=702,
    )
    d_plain = TDVP(
        state=s_plain,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_obs = TDVP(
        state=s_obs,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
        shadow_validation=True,
    )
    d_plain.run(n_steps=3)
    h_obs = d_obs.run(n_steps=3, observe={"Mx": Mx})
    assert h_obs[-1].observables is not None and "Mx" in h_obs[-1].observables
    assert h_obs[-1].shadow_residual is not None and h_obs[-1].shadow_residual >= 0.0
    for p1, p2 in zip(m_plain.parameters(), m_obs.parameters(), strict=True):
        assert torch.equal(p1, p2)
    assert torch.equal(s_plain.sampler_rng.get_state(), s_obs.sampler_rng.get_state())
    assert torch.equal(_chain_rows(s_plain.sampler_state), _chain_rows(s_obs.sampler_state))

    # Part 3: Dynamics checkpoint round-trip (continuous 4 steps == 2 steps + save/load + 2 steps)
    # Also tests frozen parameters and mismatch rejection!
    class IdentifiedBackbone(FrozenBackboneAnsatz):
        activation = "tanh"

        def checkpoint_identity(self):
            return {"activation": self.activation}

    m_cont = IdentifiedBackbone(2, hidden=4, seed=703)
    for p in m_cont.trunk.parameters():
        p.requires_grad_(False)
    m_split = deepcopy(m_cont)
    m_resume = deepcopy(m_cont)
    s_cont = MCState(
        m_cont,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=703,
    )
    s_split = MCState(
        m_split,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=703,
    )
    s_res = MCState(
        m_resume,
        MetropolisSampler(H2.space, rule=LocalRule(), n_chains=6, n_discard=2),
        n_samples=24,
        seed=999,
    )

    d_cont = TDVP(
        state=s_cont,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_split = TDVP(
        state=s_split,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )
    d_res = TDVP(
        state=s_res,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-2),
        integrator=integrators.Heun(dt=0.01),
    )

    d_cont.run(n_steps=4, observe={"Mx": Mx})
    d_split.run(n_steps=2, observe={"Mx": Mx})
    chk = tmp_path / "tdvp.chk"
    save_checkpoint(d_split, chk, fingerprint="u7-tdvp-test")
    # load_model_state works on dynamics checkpoint
    loaded_sd = load_model_state(chk)
    assert set(loaded_sd.keys()) == set(m_split.state_dict().keys())
    # Mismatched fingerprint is rejected
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(d_res, chk, fingerprint="wrong-fp")
    m_resume.activation = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(d_res, chk, fingerprint="u7-tdvp-test")
    m_resume.activation = "tanh"

    legacy = tmp_path / "tdvp-v1.chk"
    copyfile(chk, legacy)
    with h5py.File(legacy, "r+") as file:
        file.attrs["version"] = 1
        file.attrs["identity"] = _tdvp_identity(d_split, "u7-tdvp-test", version=1)
    load_checkpoint(d_res, legacy, fingerprint="u7-tdvp-test")
    assert d_res.step_index == d_split.step_index and d_res.time == d_split.time
    load_checkpoint(d_res, chk, fingerprint="u7-tdvp-test")
    d_res.run(n_steps=2, observe={"Mx": Mx})
    for p1, p2 in zip(m_cont.parameters(), m_resume.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-13, rtol=1e-13)
    assert abs(d_cont.time - d_res.time) < 1e-14 and d_cont.step_index == d_res.step_index

    # Part 4: Legacy VMC v2 checkpoint remains 100% functional
    m_vmc = HolomorphicComplexRBM(2, 2, seed=704)
    st_vmc = FullSumState(H2.space, m_vmc)
    opt_vmc = torch.optim.SGD(m_vmc.parameters(), lr=0.01)
    vmc = VMC(H2, state=st_vmc, optimizer=opt_vmc)
    vmc.step()
    vmc_chk = tmp_path / "vmc.chk"
    save_checkpoint(vmc, vmc_chk, fingerprint="u7-vmc-v2")
    m_vmc2 = HolomorphicComplexRBM(2, 2, seed=705)
    vmc2 = VMC(
        H2,
        state=FullSumState(H2.space, m_vmc2),
        optimizer=torch.optim.SGD(m_vmc2.parameters(), lr=0.01),
    )
    load_checkpoint(vmc2, vmc_chk, fingerprint="u7-vmc-v2")
    assert vmc2.iteration == 1
    for p1, p2 in zip(m_vmc.parameters(), m_vmc2.parameters(), strict=True):
        assert torch.equal(p1, p2)
