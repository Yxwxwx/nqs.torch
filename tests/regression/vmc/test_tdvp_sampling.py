"""Noise filtering, trial sampling and distributed TDVP statistics."""

from copy import deepcopy
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import start_processes

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import LowESSError, TDVPContractError, integrators, sampling, solvers
from nqs_torch.dynamics._tangent import MCTangentMap, compute_mc_raw_variance
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient._log_derivatives import LogDerivatives
from nqs_torch.sampler import ExactSampler, MetropolisSampler, SampleBatch
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures.tdvp import HolomorphicComplexRBM, _build_ising


def test_u5_regularization_snr_and_unsupported_combinations():
    from nqs_torch.optimizer.solver import spectral_solve

    tiny = torch.tensor([1e-310], dtype=torch.float64)
    result = spectral_solve(tiny[:, None], 2 * tiny)
    torch.testing.assert_close(result.direction, torch.full_like(tiny, 2.0))
    with pytest.raises(ValueError, match="psd_tolerance"):
        spectral_solve(tiny[:, None], tiny, psd_tolerance=float("nan"))

    # Independent NumPy spectral filter oracle (hard + 6th-order smooth, zero spectrum, non-PSD)
    rng = np.random.default_rng(501)
    Q_orth, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    eigs = np.array([1e-14, 1e-6, 1e-3, 0.2, 1.0])
    G_np = (Q_orth * eigs) @ Q_orth.T
    b_np = rng.normal(size=5)
    eh, es = 1e-8, 1e-2
    proj = Q_orth.T @ b_np
    active = eigs > eh * eigs.max()
    f = np.zeros_like(eigs)
    f[active] = 1.0 / (1.0 + (es * eigs.max() / eigs[active]) ** 6)
    v_ref = Q_orth @ (np.where(active, f / eigs, 0.0) * proj)

    res_sp = spectral_solve(
        torch.from_numpy(G_np), torch.from_numpy(b_np), hard_cutoff=eh, smooth_cutoff=es
    )
    np.testing.assert_allclose(res_sp.direction.numpy(), v_ref, atol=1e-12)
    assert res_sp.effective_rank == 4

    # Zero spectrum gives zero direction, rank 0, finite
    res_zero = spectral_solve(
        torch.zeros((3, 3), dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    )
    assert res_zero.effective_rank == 0 and torch.all(res_zero.direction == 0)

    # Significantly non-PSD matrix raises NumericalSolverError
    bad_G = torch.diag(torch.tensor([-0.5, 1.0], dtype=torch.float64))
    with pytest.raises(RuntimeError, match="non-PSD"):
        spectral_solve(bad_G, torch.ones(2, dtype=torch.float64))

    # Real-force SNR oracle on IID counts (N = sum(counts), NOT unique U) and MCMC blocks
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    rbm = HolomorphicComplexRBM(2, 2, seed=502)
    x_u = H2.space.index.unrank(torch.arange(4))
    counts = torch.tensor([10, 25, 15, 30], dtype=torch.int64)  # N = 80, U = 4
    batch_counts = SampleBatch(x_u, counts=counts)

    class _FixedSampler:
        iid_samples = True

        def __init__(self, b):
            self._b = b

        def sample(self, model, *, n_samples, generator, state=None):
            return self._b, None

    mc_counts = MCState(rbm, _FixedSampler(batch_counts), n_samples=80, seed=0)
    raw_est = mc_counts.estimate(H2, samples=batch_counts)
    deriv_est = raw_est.for_derivatives
    tangent = MCTangentMap(mc_counts, raw_est, deriv_est, chunk_size=16)

    for prop in ("real", "imag"):
        sample_target = (
            -1j * deriv_est.centered_values if prop == "real" else -deriv_est.centered_values
        )
        target = deriv_est.weights.sqrt() * sample_target
        from nqs_torch.dynamics._protocols import TangentProblem

        prob = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=prop,
            energy=raw_est.mean,
            variance=compute_mc_raw_variance(raw_est, SampleParallel()),
            metadata={
                "backend": "mc",
                "sample_meta": {"reweighted": False},
                "sampler": mc_counts.sampler,
            },
        )
        s0 = 2.0
        # Distinct small diagonal shift breaks exact nullspace degeneracy so NumPy and PyTorch eigh share the unique eigenbasis up to sign.
        reg_break = torch.linspace(1e-3, 2e-3, tangent.n_parameters, dtype=torch.float64)
        sol, _ = solvers.Spectral(
            diag_shift=0.0, diag_regularization=reg_break, hard_cutoff=1e-12, snr_tol=s0
        ).solve(prob)

        # Independent NumPy SNR oracle with exact N = sum(counts) = 80
        O_np = LogDerivatives(rbm, x_u, chunk_size=16).jacobian().numpy()
        c_np = counts.numpy().astype(np.float64)
        N = c_np.sum()
        w_np = c_np / N
        D_np = O_np - (w_np @ O_np)[None, :]
        de_np = raw_est.centered_values.numpy()
        G_reg = ((D_np.conj().T * w_np) @ D_np).real + np.diag(reg_break.numpy())
        mu, V = np.linalg.eigh(G_reg)
        prod = D_np.conj() * de_np[:, None]
        g = prod.imag if prop == "real" else -prod.real
        b_rhs = w_np @ g
        c_proj = g @ V
        mean_c = (c_np[:, None] * c_proj).sum(0) / N
        se_c = np.sqrt((c_np[:, None] * (c_proj - mean_c) ** 2).sum(0) / (N * (N - 1.0)))
        snr_w = np.where(
            np.abs(mean_c) == 0,
            0.0,
            np.where(
                se_c == 0, 1.0, 1.0 / (1.0 + (s0 * se_c / np.maximum(np.abs(mean_c), 1e-300)) ** 6)
            ),
        )
        v_oracle = V @ (snr_w * (V.T @ b_rhs) / mu)
        np.testing.assert_allclose(sol.direction.numpy(), v_oracle, atol=1e-11, rtol=1e-10)

    # MCMC block-means SNR matches independent NumPy block-means oracle
    n_chains, n_steps_c = 6, 8
    idx_mcmc = torch.from_numpy(rng.integers(0, 4, size=n_chains * n_steps_c))
    x_mcmc = x_u[idx_mcmc]
    cids = torch.arange(n_chains * n_steps_c) % n_chains
    tids = 1 + torch.arange(n_chains * n_steps_c) // n_chains
    batch_mcmc = SampleBatch(x_mcmc, chain_ids=cids, time_ids=tids)
    mc_m = MCState(
        rbm, MetropolisSampler(H2.space, n_chains=n_chains), n_samples=len(x_mcmc), seed=1
    )
    est_m = mc_m.estimate(H2, samples=batch_mcmc)
    t_m = MCTangentMap(mc_m, est_m, est_m.for_derivatives, chunk_size=64)
    from nqs_torch.dynamics._protocols import TangentProblem

    prob_m = TangentProblem(
        tangent=t_m,
        target=est_m.for_derivatives.weights.sqrt() * (-1j * est_m.for_derivatives.centered_values),
        propagation="real",
        energy=est_m.mean,
        variance=compute_mc_raw_variance(est_m, SampleParallel()),
        metadata={"backend": "mc", "sample_meta": {"reweighted": False}, "sampler": mc_m.sampler},
    )
    reg_break_m = torch.linspace(1e-3, 2e-3, t_m.n_parameters, dtype=torch.float64)
    sol_m, _ = solvers.Spectral(
        diag_shift=0.0,
        diag_regularization=reg_break_m,
        hard_cutoff=1e-12,
        snr_tol=1.5,
        min_snr_blocks=4,
    ).solve(prob_m)
    # Oracle
    O_m = LogDerivatives(rbm, x_mcmc, chunk_size=64).jacobian().numpy()
    w_m = np.full(len(x_mcmc), 1.0 / len(x_mcmc))
    D_m = O_m - O_m.mean(0, keepdims=True)
    de_m = est_m.centered_values.numpy()
    G_m = ((D_m.conj().T * w_m) @ D_m).real + np.diag(reg_break_m.numpy())
    mu_m, V_m = np.linalg.eigh(G_m)
    g_m = (D_m.conj() * de_m[:, None]).imag
    c_m = g_m @ V_m
    blocks = np.stack([c_m[cids.numpy() == cid].mean(0) for cid in range(n_chains)], axis=0)
    mc_mean = blocks.mean(0)
    mc_se = np.sqrt(((blocks - mc_mean) ** 2).sum(0) / (n_chains * (n_chains - 1.0)))
    w_snr = 1.0 / (1.0 + (1.5 * mc_se / np.abs(mc_mean)) ** 6)
    v_m_oracle = V_m @ (w_snr * (V_m.T @ g_m.mean(0)) / mu_m)
    np.testing.assert_allclose(sol_m.direction.numpy(), v_m_oracle, atol=1e-11, rtol=1e-10)

    # Unsupported Phase-1 combinations MUST be rejected upfront or at solve time
    mc_plain = MCState(rbm, ExactSampler(H2.space), n_samples=64, seed=2)
    fs_plain = FullSumState(H2.space, rbm)
    with pytest.raises(TDVPContractError):
        TDVP(state=mc_plain, operator=H2, integrator=integrators.RK23(adaptive=True))
    with pytest.raises(TDVPContractError):
        TDVP(state=fs_plain, operator=H2, solver=solvers.Spectral(snr_tol=2.0))
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            solver=solvers.Spectral(snr_tol=2.0),
            sampling=sampling.ReweightWithinStep(),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, MetropolisSampler(H2.space, sampling_power=1.5), n_samples=64),
            operator=H2,
            solver=solvers.Spectral(snr_tol=2.0),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            estimator=LocalEnergyEstimator(method="direct", threshold=1e-2),
        )
    with pytest.raises(TDVPContractError):
        TDVP(
            state=mc_plain,
            operator=H2,
            estimator=LocalEnergyEstimator(method="semistochastic", threshold=1e-2),
        )

    # Custom sampler missing chain_ids/time_ids and not IID -> rejected by SNR
    class _OpaqueSampler:
        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_u), None

    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, _OpaqueSampler(), n_samples=4),
            operator=H2,
            solver=solvers.Spectral(diag_shift=1e-2, snr_tol=2.0),
            integrator=integrators.Euler(dt=1e-3),
        ).step()

    # Non-equal importance weights rejected by SNR
    class _WeightedSampler:
        iid_samples = True

        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(
                x_u, weights=torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
            ), None

    with pytest.raises(TDVPContractError):
        TDVP(
            state=MCState(rbm, _WeightedSampler(), n_samples=4),
            operator=H2,
            solver=solvers.Spectral(diag_shift=1e-2, snr_tol=2.0),
            integrator=integrators.Euler(dt=1e-3),
        ).step()


def test_u6_stage_sampling_reweight_ess_and_raw_statistics():
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    x_u = H2.space.index.unrank(torch.arange(4))
    counts = torch.tensor([4, 2, 3, 1], dtype=torch.int64)  # N = 10, U = 4
    base_w = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

    # Uncompressed equivalent: repeat each row by its count and keep its per-occurrence base_w
    x_raw = torch.repeat_interleave(x_u, counts, dim=0)
    w_raw = torch.repeat_interleave(base_w, counts, dim=0)

    class _DeclaredSampler:
        declares_raw_weight_semantics = True

        def __init__(self, batch):
            self._batch = batch

        def sample(self, model, *, n_samples, generator, state=None):
            return self._batch, None

    # Verify equal base weights at r=1 give ESS == N (sum(counts)), NOT unique U
    rbm_eq = HolomorphicComplexRBM(2, 2, seed=601)
    b_eq = SampleBatch(x_u, counts=counts)
    st_eq = MCState(rbm_eq, _DeclaredSampler(b_eq), n_samples=10, seed=0)
    pol_eq = sampling.ReweightWithinStep(min_ess_fraction=0.5)
    ctx_eq = {"stage_index": 0, "attempt_state": {}}
    _, meta0 = pol_eq.stage_samples(st_eq, context=ctx_eq)
    np.testing.assert_allclose(meta0["ess"], 10.0, atol=1e-12)
    np.testing.assert_allclose(meta0["ess_fraction"], 1.0, atol=1e-12)

    # Verify non-equal base weights preserve a0 at r=1 and compressed == uncompressed at stage 1
    rbm_c = HolomorphicComplexRBM(2, 2, seed=602)
    rbm_r = deepcopy(rbm_c)
    st_c = MCState(
        rbm_c,
        _DeclaredSampler(SampleBatch(x_u, weights=base_w, counts=counts)),
        n_samples=10,
        seed=0,
    )
    st_r = MCState(rbm_r, _DeclaredSampler(SampleBatch(x_raw, weights=w_raw)), n_samples=10, seed=0)
    pol = sampling.ReweightWithinStep(min_ess_fraction=0.1)
    ctx_c, ctx_r = {"stage_index": 0, "attempt_state": {}}, {"stage_index": 0, "attempt_state": {}}
    _, m_c0 = pol.stage_samples(st_c, context=ctx_c)
    _, m_r0 = pol.stage_samples(st_r, context=ctx_r)
    ess0_oracle = (counts.double() * base_w).sum().pow(2) / (counts.double() * base_w.pow(2)).sum()
    np.testing.assert_allclose(m_c0["ess"], ess0_oracle.item(), atol=1e-12)
    np.testing.assert_allclose(m_r0["ess"], ess0_oracle.item(), atol=1e-12)

    # Perturb parameters for stage 1 and check compressed vs uncompressed reweighting
    delta = 0.05
    with torch.no_grad():
        for p_c, p_r in zip(rbm_c.parameters(), rbm_r.parameters(), strict=True):
            p_c.add_(delta)
            p_r.add_(delta)
    ctx_c["stage_index"] = 1
    ctx_r["stage_index"] = 1
    sb_c, m_c1 = pol.stage_samples(st_c, context=ctx_c)
    sb_r, m_r1 = pol.stage_samples(st_r, context=ctx_r)
    np.testing.assert_allclose(m_c1["ess"], m_r1["ess"], atol=1e-12)
    est_c = st_c.estimate(H2, samples=sb_c)
    est_r = st_r.estimate(H2, samples=sb_r)
    np.testing.assert_allclose(est_c.mean.item(), est_r.mean.item(), atol=1e-12)

    # Low ESS fails and rolls back (on_low_ess="error"), and retries whole step (on_low_ess="resample_step")
    rbm_lo = HolomorphicComplexRBM(2, 2, seed=603)
    st_lo = MCState(rbm_lo, ExactSampler(H2.space), n_samples=128, seed=603)
    snap_p = [p.detach().clone() for p in rbm_lo.parameters()]
    tdvp_err = TDVP(
        state=st_lo,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-3),
        integrator=integrators.Heun(dt=0.5),
        sampling=sampling.ReweightWithinStep(min_ess_fraction=0.999999, on_low_ess="error"),
    )
    with pytest.raises(LowESSError):
        tdvp_err.step()
    for p, before in zip(rbm_lo.parameters(), snap_p, strict=True):
        assert torch.equal(p, before)
    assert tdvp_err.time == 0.0 and tdvp_err.step_index == 0

    tdvp_retry = TDVP(
        state=st_lo,
        operator=H2,
        solver=solvers.Dense(diag_shift=1e-3),
        integrator=integrators.Heun(dt=0.5),
        sampling=sampling.ReweightWithinStep(
            min_ess_fraction=0.999999, on_low_ess="resample_step", max_resample_retries=1
        ),
    )
    rec_retry = tdvp_retry.step()
    assert rec_retry.resample_retries == 1 and tdvp_retry.step_index == 1

    # Raw variance preserves within-center spread (for_derivatives collapses repeated centers!)
    x_dup = torch.tensor([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=torch.int64)
    vals_noisy = torch.tensor([1.0, 3.0, 2.0, 2.0], dtype=torch.complex128)
    w_dup = torch.full((4,), 0.25, dtype=torch.float64)
    raw_dup = MonteCarloEstimate(SampleBatch(x_dup), vals_noisy, w_dup, vals_noisy.mean())
    merged_dup = raw_dup.for_derivatives
    var_raw = compute_mc_raw_variance(raw_dup, SampleParallel()).item()
    var_merged = compute_mc_raw_variance(merged_dup, SampleParallel()).item()
    np.testing.assert_allclose(var_raw, 0.5, atol=1e-12)
    np.testing.assert_allclose(var_merged, 0.0, atol=1e-12)

    # MC statistical convergence across 3 sample sizes x 8 seeds on small regularized problem
    rbm_stat = HolomorphicComplexRBM(2, 2, seed=604)
    fs_stat = FullSumState(H2.space, rbm_stat)
    v_exact = (
        TDVP(state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05))
        .rhs.evaluate(
            0.0,
            TDVP(
                state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05)
            ).layout.flatten(),
            {
                "layout": TDVP(
                    state=fs_stat, operator=H2, solver=solvers.Dense(diag_shift=0.05)
                ).layout,
                "segment_index": 0,
            },
        )
        .velocity
    )
    rms_by_n = []
    for n_samp in (256, 1024, 4096):
        errs = []
        for sd in range(8):
            st_s = MCState(rbm_stat, ExactSampler(H2.space), n_samples=n_samp, seed=700 + sd)
            drv_s = TDVP(state=st_s, operator=H2, solver=solvers.Dense(diag_shift=0.05))
            v_mc = drv_s.rhs.evaluate(
                0.0, drv_s.layout.flatten(), {"layout": drv_s.layout, "segment_index": 0}
            ).velocity
            errs.append((v_mc - v_exact).norm().item() ** 2)
        rms_by_n.append(float(np.sqrt(np.mean(errs))))
    assert rms_by_n[2] < rms_by_n[1] < rms_by_n[0]


def _u8_worker(rank: int, world_size: int, store_path: str, chk_path: str, ref_params: dict):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
        x_all = H2.space.index.unrank(torch.arange(4))

        # Partition 4 states unevenly across 3 ranks: rank 0 gets 3, rank 1 gets 1, rank 2 is EMPTY (0)!
        slices = [(0, 3), (3, 4), (4, 4)]
        lo, hi = slices[rank]
        weights_global = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

        class _PartitionedSampler:
            declares_raw_weight_semantics = True

            def sample(self, model, *, n_samples, generator, state=None):
                return SampleBatch(x_all[lo:hi], weights=weights_global[lo:hi]), None

        # Compare Spectral, replicated MinSR, sharded CG MinSR, MatrixFree on identical global draws
        for solver_name, solver in (
            ("spectral", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
            (
                "minsr_rep",
                solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cholesky"),
            ),
            (
                "minsr_shard",
                solvers.MinSR(
                    diag_shift=0.05, gram_storage="sharded", solver="cg", tolerance=1e-10
                ),
            ),
            ("matrix_free", solvers.MatrixFree(diag_shift=0.05, tolerance=1e-10)),
        ):
            model = HolomorphicComplexRBM(2, 2, seed=801)
            st = MCState(model, _PartitionedSampler(), n_samples=4, seed=10, parallel=parallel)
            drv = TDVP(state=st, operator=H2, solver=solver, integrator=integrators.Heun(dt=0.02))
            drv.run(n_steps=2)
            actual = drv.layout.flatten().numpy()
            np.testing.assert_allclose(actual, ref_params[solver_name], atol=1e-8, rtol=1e-8)

        # Distributed FullSum TDVP matches single-rank FullSum TDVP (Spectral, sharded CG MinSR, SVD)
        for fs_key, fs_solver in (
            ("full_sum", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
            (
                "full_sum_minsr",
                solvers.MinSR(
                    diag_shift=0.05, gram_storage="sharded", solver="cg", tolerance=1e-10
                ),
            ),
            ("full_sum_svd", solvers.SVD(diag_shift=0.05, hard_cutoff=1e-12)),
        ):
            model_fs = HolomorphicComplexRBM(2, 2, seed=801)
            st_fs = FullSumState(H2.space, model_fs, parallel=parallel)
            drv_fs = TDVP(
                state=st_fs,
                operator=H2,
                solver=fs_solver,
                integrator=integrators.RK4(dt=0.02),
            )
            drv_fs.run(n_steps=2)
            np.testing.assert_allclose(
                drv_fs.layout.flatten().numpy(), ref_params[fs_key], atol=1e-9, rtol=1e-9
            )

        # Empty-rank MCMC SNR: rank-local disjoint chains (rank 0: chains 0..3, rank 1: chains 4..5, rank 2: EMPTY!)
        rng_m = np.random.default_rng(808)
        n_c, n_t = 6, 4
        idx_m = torch.from_numpy(rng_m.integers(0, 4, size=n_c * n_t))
        x_m = x_all[idx_m]
        c_m = torch.arange(n_c * n_t) % n_c
        t_m = 1 + torch.arange(n_c * n_t) // n_c
        if rank == 0:
            mask_r = c_m < 4
        elif rank == 1:
            mask_r = c_m >= 4
        else:
            mask_r = torch.zeros_like(c_m, dtype=torch.bool)

        class _EmptyRankMCMCSampler:
            def sample(self, model, *, n_samples, generator, state=None):
                if not bool(mask_r.any()):
                    return SampleBatch(x_m[mask_r]), None
                return SampleBatch(x_m[mask_r], chain_ids=c_m[mask_r], time_ids=t_m[mask_r]), None

        m_snr = HolomorphicComplexRBM(2, 2, seed=801)
        reg_snr = torch.linspace(
            0.02, 0.04, sum(p.numel() for p in m_snr.parameters()), dtype=torch.float64
        )
        drv_snr = TDVP(
            state=MCState(
                m_snr, _EmptyRankMCMCSampler(), n_samples=len(x_m), seed=5, parallel=parallel
            ),
            operator=H2,
            solver=solvers.Spectral(
                diag_shift=0.0,
                diag_regularization=reg_snr,
                hard_cutoff=1e-12,
                snr_tol=1.5,
                min_snr_blocks=4,
            ),
            integrator=integrators.Euler(dt=0.02),
        )
        drv_snr.step()
        np.testing.assert_allclose(
            drv_snr.layout.flatten().numpy(), ref_params["mcmc_snr"], atol=1e-9, rtol=1e-9
        )

        # Empty-rank stage_discard > 0 with tempered Metropolis (collective _born_weights) — NO hang!
        m_temp = HolomorphicComplexRBM(2, 2, seed=801)
        temp_sampler = MetropolisSampler(
            H2.space,
            rule=LocalRule(),
            n_chains=2,
            sweep_size=1,
            n_discard=1,
            sampling_power=1.5,
            parallel=parallel,
        )
        # n_samples=2 across 3 ranks -> rank 0 gets 1, rank 1 gets 1, rank 2 gets 0 (empty!)
        drv_temp = TDVP(
            state=MCState(m_temp, temp_sampler, n_samples=2, seed=12, parallel=parallel),
            operator=H2,
            solver=solvers.Dense(diag_shift=0.1),
            integrator=integrators.Heun(dt=0.01),
            sampling=sampling.ResampleEachStage(stage_discard=2),
        )
        drv_temp.run(n_steps=2)

        # Distributed checkpoint save + load matches continuous run across all ranks
        model_fs = HolomorphicComplexRBM(2, 2, seed=801)
        drv_fs = TDVP(
            state=FullSumState(H2.space, model_fs, parallel=parallel),
            operator=H2,
            solver=solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12),
            integrator=integrators.RK4(dt=0.02),
        )
        drv_fs.run(n_steps=2)
        save_checkpoint(drv_fs, chk_path, fingerprint="u8-dist-chk")
        model_fs2 = HolomorphicComplexRBM(2, 2, seed=999)
        drv_fs2 = TDVP(
            state=FullSumState(H2.space, model_fs2, parallel=parallel),
            operator=H2,
            solver=solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12),
            integrator=integrators.RK4(dt=0.02),
        )
        load_checkpoint(drv_fs2, chk_path, fingerprint="u8-dist-chk")
        np.testing.assert_allclose(
            drv_fs2.layout.flatten().numpy(), ref_params["full_sum"], atol=1e-12
        )

        # Rank-local failure on rank 1 inside commit/measurement phase -> coordinated rollback on ALL ranks
        before_obs_fail = drv_fs.layout.flatten().clone()
        t_obs_fail = drv_fs.time

        def rank1_obs_fail(state_obj):
            if rank == 1:
                raise RuntimeError("rank-1 endpoint observe boom")
            return 0.0

        obs_raised = False
        try:
            drv_fs.step(observe={"boom": rank1_obs_fail})
        except RuntimeError:
            obs_raised = True
        assert obs_raised
        torch.testing.assert_close(drv_fs.layout.flatten(), before_obs_fail)
        assert drv_fs.time == t_obs_fail

        # Rank-local failure on rank 1 only during stage 2 -> cleanly coordinated & rolled back on ALL ranks without hang
        before_fail = drv_fs.layout.flatten().clone()
        orig_op_at = drv_fs.operator_schedule.operator_at
        call_count = {"n": 0}

        def rank1_fail_op(t, *, segment_index=None):
            call_count["n"] += 1
            if rank == 1 and call_count["n"] == 2:
                raise RuntimeError("rank-1 local boom")
            return orig_op_at(t, segment_index=segment_index)

        drv_fs.operator_schedule.operator_at = rank1_fail_op
        raised = False
        try:
            drv_fs.step()
        except RuntimeError:
            raised = True
        assert raised
        torch.testing.assert_close(drv_fs.layout.flatten(), before_fail)

        # Rank-local failure on rank 1 inside diagnostic sampling (measurement & shadow) with
        # rank_local ExactSampler -> ALL ranks coordinate exit before estimate() collectives & roll back!
        m_diag = HolomorphicComplexRBM(2, 2, seed=801)
        exact_s = ExactSampler(H2.space)
        orig_exact_sample = exact_s.sample
        fail_mode = {"which": None, "calls": 0}

        def guarded_exact_sample(model, *, n_samples, generator, state=None):
            fail_mode["calls"] += 1
            # During Euler step: call 1 = production stage 0, call 2 = shadow or measurement
            if rank == 1 and fail_mode["which"] == "step_diag" and fail_mode["calls"] == 2:
                raise RuntimeError("rank-1 diagnostic sampling boom")
            if rank == 1 and fail_mode["which"] == "standalone_measure":
                raise RuntimeError("rank-1 standalone measure sampling boom")
            return orig_exact_sample(model, n_samples=n_samples, generator=generator, state=state)

        exact_s.sample = guarded_exact_sample
        st_diag = MCState(m_diag, exact_s, n_samples=6, seed=88, parallel=parallel)
        drv_diag = TDVP(
            state=st_diag,
            operator=H2,
            solver=solvers.Dense(diag_shift=0.1),
            integrator=integrators.Euler(dt=0.01),
            shadow_validation=False,
        )
        # 1) Measurement sampling failure inside step(observe=...)
        p_diag0 = drv_diag.layout.flatten().clone()
        t_diag0 = drv_diag.time
        mrng_diag0 = drv_diag.measurement_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "step_diag", 0
        diag_meas_raised = False
        try:
            drv_diag.step(observe={"H": H2})
        except RuntimeError:
            diag_meas_raised = True
        assert diag_meas_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_diag0)
        assert drv_diag.time == t_diag0
        assert torch.equal(drv_diag.measurement_rng.get_state(), mrng_diag0)

        # 2) Shadow validation sampling failure inside step() with shadow_validation=True
        drv_diag.shadow_validation = True
        vrng_diag0 = drv_diag.validation_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "step_diag", 0
        diag_sh_raised = False
        try:
            drv_diag.step()
        except RuntimeError:
            diag_sh_raised = True
        drv_diag.shadow_validation = False
        assert diag_sh_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_diag0)
        assert drv_diag.time == t_diag0
        assert torch.equal(drv_diag.validation_rng.get_state(), vrng_diag0)

        # 3) Standalone measure() sampling failure on rank 1 -> coordinated rollback without touching accepted step
        fail_mode["which"], fail_mode["calls"] = None, 0
        drv_diag.step()
        p_after_step = drv_diag.layout.flatten().clone()
        t_after_step = drv_diag.time
        mrng_after = drv_diag.measurement_rng.get_state().clone()
        fail_mode["which"], fail_mode["calls"] = "standalone_measure", 0
        standalone_raised = False
        try:
            drv_diag.measure({"H": H2})
        except RuntimeError:
            standalone_raised = True
        assert standalone_raised
        torch.testing.assert_close(drv_diag.layout.flatten(), p_after_step)
        assert drv_diag.time == t_after_step
        assert torch.equal(drv_diag.measurement_rng.get_state(), mrng_after)
    finally:
        dist.destroy_process_group()


def test_u8_distributed_global_weights_uneven_and_empty_ranks(tmp_path: Path):
    H2 = _build_ising(2, [(0, 1)], j_zz=-1.0, h_x=-0.7)
    x_all = H2.space.index.unrank(torch.arange(4))
    weights_global = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float64)

    class _AllSampler:
        declares_raw_weight_semantics = True

        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_all, weights=weights_global), None

    ref = {}
    for name, solver in (
        ("spectral", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
        ("minsr_rep", solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cholesky")),
        (
            "minsr_shard",
            solvers.MinSR(diag_shift=0.05, gram_storage="replicated", solver="cg", tolerance=1e-10),
        ),
        ("matrix_free", solvers.MatrixFree(diag_shift=0.05, tolerance=1e-10)),
    ):
        m = HolomorphicComplexRBM(2, 2, seed=801)
        d = TDVP(
            state=MCState(m, _AllSampler(), n_samples=4, seed=10),
            operator=H2,
            solver=solver,
            integrator=integrators.Heun(dt=0.02),
        )
        d.run(n_steps=2)
        ref[name] = d.layout.flatten().numpy()

    for fs_key, fs_solver in (
        ("full_sum", solvers.Spectral(diag_shift=0.05, hard_cutoff=1e-12)),
        ("full_sum_minsr", solvers.MinSR(diag_shift=0.05, solver="cg", tolerance=1e-10)),
        ("full_sum_svd", solvers.SVD(diag_shift=0.05, hard_cutoff=1e-12)),
    ):
        m_fs = HolomorphicComplexRBM(2, 2, seed=801)
        d_fs = TDVP(
            state=FullSumState(H2.space, m_fs),
            operator=H2,
            solver=fs_solver,
            integrator=integrators.RK4(dt=0.02),
        )
        d_fs.run(n_steps=2)
        ref[fs_key] = d_fs.layout.flatten().numpy()

    # Single-rank MCMC SNR reference for empty-rank comparison
    rng_m = np.random.default_rng(808)
    n_c, n_t = 6, 4
    idx_m = torch.from_numpy(rng_m.integers(0, 4, size=n_c * n_t))
    x_m = x_all[idx_m]
    c_m = torch.arange(n_c * n_t) % n_c
    t_m = 1 + torch.arange(n_c * n_t) // n_c

    class _AllMCMCSampler:
        def sample(self, model, *, n_samples, generator, state=None):
            return SampleBatch(x_m, chain_ids=c_m, time_ids=t_m), None

    m_snr_ref = HolomorphicComplexRBM(2, 2, seed=801)
    reg_snr = torch.linspace(
        0.02, 0.04, sum(p.numel() for p in m_snr_ref.parameters()), dtype=torch.float64
    )
    d_snr_ref = TDVP(
        state=MCState(m_snr_ref, _AllMCMCSampler(), n_samples=len(x_m), seed=5),
        operator=H2,
        solver=solvers.Spectral(
            diag_shift=0.0,
            diag_regularization=reg_snr,
            hard_cutoff=1e-12,
            snr_tol=1.5,
            min_snr_blocks=4,
        ),
        integrator=integrators.Euler(dt=0.02),
    )
    d_snr_ref.step()
    ref["mcmc_snr"] = d_snr_ref.layout.flatten().numpy()

    from time import perf_counter

    store = str(tmp_path / "gloo_store")
    chk = str(tmp_path / "dist_tdvp.chk")
    ctx = start_processes(_u8_worker, args=(3, store, chk, ref), nprocs=3, join=False)
    assert ctx is not None
    try:
        deadline = perf_counter() + 120.0
        while not ctx.join(timeout=max(0.1, deadline - perf_counter())):
            if perf_counter() >= deadline:
                raise TimeoutError("U8 distributed worker timed out (possible collective hang)")
    except BaseException:
        for proc in cast(list[BaseProcess], ctx.processes):
            if proc.is_alive():
                proc.terminate()
        raise
