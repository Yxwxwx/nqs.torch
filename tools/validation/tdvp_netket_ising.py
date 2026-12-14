"""NetKet 10-spin 1D PBC Ising quench TDVP / tVMC benchmark (B-NK).

Reference source:
- Repository: netket/netket
- Fixed SHA:  d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e
- Files:      Examples/Dynamics/ising1d.py, test/dynamics/test_driver.py

Protocol:
- 10-spin 1D PBC chain, Pauli H(h) = +sum_i Z_i Z_{i+1} - h sum_i X_i.
- Initial state: holomorphic complex RBM (alpha=1, visible bias, paired Re/Im
  FP64 parameters) prepared by 3 SGD steps (lr=0.01, no SR) on H(h=1.0), matching
  the actual executed NetKet script rather than its 300-step comment.
- Quench to H(h=0.5), T=1.0, 101 output times, observable sum_i X_i.
- FullSum TDVP runs adaptive Bogacki-Shampine RK23 (dt=0.01, atol=rtol=1e-3,
  QGT norm, shift=1e-4).
- MC tVMC runs fixed-step RK4 (adapted_protocol: Phase 1 rejects noisy adaptive MC)
  with 16 Metropolis chains, 1024 samples, n_discard=16.
- Independent 1024-dim ED from the exact same initial NQS state, plus the NetKet
  2-spin precession regression (H = -2 sum Z, RK4 dt=0.001, T=0.2).
"""

import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse.linalg import eigsh, expm_multiply
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import TDVP, VMC
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.dynamics.integrators import phase_aligned_ray_distance
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState


def build_ising_1d_pbc(n_sites: int, *, j_zz: float, h_x: float, h_z: float = 0.0):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n_sites)
    q0 = driver.Q(0)
    eye = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(q0, 2)]] * n_sites,
        [{"": eye, "X": sx, "Y": sy, "Z": sz}] * n_sites,
    )
    b = driver.expr_builder()
    edges = [(i, (i + 1) % n_sites) for i in range(n_sites)] if n_sites > 1 and j_zz != 0 else []
    for i, j in edges:
        b.add_term("ZZ", [i, j], j_zz)
    if h_x != 0.0:
        for i in range(n_sites):
            b.add_term("X", [i], h_x)
    if h_z != 0.0:
        for i in range(n_sites):
            b.add_term("Z", [i], h_z)
    return driver.get_hamiltonian(b.finalize()), edges


def build_total_pauli(n_sites: int, axis: str):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n_sites)
    q0 = driver.Q(0)
    ops = {
        "": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    driver.ghamil = driver.get_custom_hamiltonian([[(q0, 2)]] * n_sites, [ops] * n_sites)
    b = driver.expr_builder()
    for i in range(n_sites):
        b.add_term(axis, [i], 1.0)
    return driver.get_hamiltonian(b.finalize())


class ComplexRBM(nn.Module):
    """Holomorphic complex RBM expressed in paired real/imag FP64 coordinates."""

    def __init__(
        self,
        n_sites: int,
        alpha: int = 1,
        *,
        seed: int = 1234,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        n_hidden = alpha * n_sites
        g = torch.Generator(device="cpu").manual_seed(seed)
        scale = 0.01
        self.w_re = nn.Parameter(
            (scale * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)).to(device)
        )
        self.w_im = nn.Parameter(
            (scale * torch.randn(n_hidden, n_sites, generator=g, dtype=torch.float64)).to(device)
        )
        self.b_re = nn.Parameter(
            (scale * torch.randn(n_hidden, generator=g, dtype=torch.float64)).to(device)
        )
        self.b_im = nn.Parameter(
            (scale * torch.randn(n_hidden, generator=g, dtype=torch.float64)).to(device)
        )
        self.a_re = nn.Parameter(
            (scale * torch.randn(n_sites, generator=g, dtype=torch.float64)).to(device)
        )
        self.a_im = nn.Parameter(
            (scale * torch.randn(n_sites, generator=g, dtype=torch.float64)).to(device)
        )

    def forward(self, x):
        spins = (1.0 - 2.0 * x.to(torch.float64)).to(torch.complex128)
        W = torch.complex(self.w_re, self.w_im)
        b = torch.complex(self.b_re, self.b_im)
        a = torch.complex(self.a_re, self.a_im)
        theta = spins @ W.T + b[None, :]
        signed = torch.where(theta.real >= 0, theta, -theta)
        log_2cosh = signed + torch.log1p(torch.exp(-2.0 * signed))
        return spins @ a + log_2cosh.sum(dim=-1)


class LogStateVector(nn.Module):
    def __init__(self, space, psi0: torch.Tensor):
        super().__init__()
        self.space = space
        psi = psi0.to(torch.complex128)
        psi = psi / psi.norm()
        self.log_amp = nn.Parameter(psi.abs().clamp_min(1e-15).log().to(torch.float64))
        self.phase = nn.Parameter(psi.angle().to(torch.float64))

    def forward(self, x):
        idx = self.space.index.rank(x)
        return torch.complex(self.log_amp[idx], self.phase[idx])


def run_two_spin_precession():
    """Independent NetKet 2-spin precession check: H = -2 sum Z, RK4 dt=0.001, T=0.2."""
    H, _ = build_ising_1d_pbc(2, j_zz=0.0, h_x=0.0, h_z=-2.0)
    X_tot = build_total_pauli(2, "X")
    Y_tot = build_total_pauli(2, "Y")
    psi0 = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.complex128)
    model = LogStateVector(H.space, psi0)
    state = FullSumState(H.space, model)
    drv = TDVP(
        state=state,
        operator=H,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-12),
        integrator=integrators.RK4(dt=0.001),
    )
    drv.run(t_end=0.2)
    _, z_final, _, _ = state.normalized_state()
    H_csr = H.to_scipy_csr()
    z_ed = torch.from_numpy(expm_multiply(-1j * 0.2 * H_csr, psi0.numpy()))
    err_state = phase_aligned_ray_distance(z_final, z_ed, SampleParallel())
    # Exact analytical precession for |+>^2 under H=-2 sum Z: <X_tot>(t) = 2 cos(4t), <Y_tot>(t) = -2 sin(4t)
    x_obs = state.expect(X_tot).real.item()
    y_obs = state.expect(Y_tot).real.item()
    x_exact = 2.0 * np.cos(4.0 * 0.2)
    y_exact = -2.0 * np.sin(4.0 * 0.2)
    return {
        "state_error": err_state,
        "X_total": x_obs,
        "X_exact": float(x_exact),
        "X_abs_error": abs(x_obs - x_exact),
        "Y_total": y_obs,
        "Y_exact": float(y_exact),
        "Y_abs_error": abs(y_obs - y_exact),
    }


def tensor_sha256(arr: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="NetKet 10-spin Ising quench TDVP/tVMC benchmark")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=1.0)
    parser.add_argument("--n-times", type=int, default=101)
    parser.add_argument("--mc-samples", type=int, default=1024)
    parser.add_argument("--mc-dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tdvp/netket_ising10"))
    args = parser.parse_args()

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if args.device == "cuda"
        else torch.device(args.device)
    )
    n_sites = 10
    H_prep, edges = build_ising_1d_pbc(n_sites, j_zz=1.0, h_x=-1.0)
    H_evol, _ = build_ising_1d_pbc(n_sites, j_zz=1.0, h_x=-0.5)
    X_tot = build_total_pauli(n_sites, "X")
    times = np.linspace(0.0, args.t_end, args.n_times)

    # 1) Prepare initial state: 3 SGD steps (lr=0.01, no SR) on H(h=1.0)
    model_init = ComplexRBM(n_sites, alpha=1, seed=args.seed, device=device)
    prep_sampler = MetropolisSampler(H_prep.space, rule=LocalRule(), n_chains=16, n_discard=16)
    prep_state = MCState(
        model_init, prep_sampler, n_samples=args.mc_samples, seed=args.seed, device=device
    )
    opt = torch.optim.SGD(model_init.parameters(), lr=0.01)
    vmc = VMC(H_prep, state=prep_state, optimizer=opt)
    prep_energies = [vmc.step().energy.real for _ in range(3)]

    fs_init = FullSumState(H_prep.space, model_init)
    _, z0_t, _, _ = fs_init.normalized_state()
    z0_np = z0_t.detach().cpu().numpy()
    e_prep_exact = fs_init.expect(H_prep).real.item()
    H_prep_csr = H_prep.to_scipy_csr()
    gs_vals, gs_vecs = eigsh(H_prep_csr, k=1, which="SA")
    e_gs = float(gs_vals[0])
    prep_fidelity = float(abs(np.vdot(gs_vecs[:, 0], z0_np)) ** 2)

    # 2) Independent 1024-dim sparse ED from the exact same initial NQS state
    H_evol_csr = H_evol.to_scipy_csr()
    X_csr = X_tot.to_scipy_csr()
    t0_ed = perf_counter()
    ed_states = expm_multiply(-1j * H_evol_csr, z0_np, start=0.0, stop=args.t_end, num=args.n_times)
    ed_seconds = perf_counter() - t0_ed
    ed_X = np.array([np.vdot(psi, X_csr @ psi).real for psi in ed_states])
    ed_E = float(np.vdot(z0_np, H_evol_csr @ z0_np).real)

    # Snapshot canonical initial parameters BEFORE any evolution
    init_param_names = [name for name, _ in model_init.named_parameters()]
    init_params_np = torch.cat(
        [p.detach().cpu().reshape(-1) for p in model_init.parameters()]
    ).numpy()

    # 3) FullSum TDVP with adaptive RK23 (dt=0.01, atol=rtol=1e-3, QGT norm, shift=1e-4)
    model_fs = deepcopy(model_init)
    fs_state = FullSumState(H_evol.space, model_fs)
    fs_drv = TDVP(
        state=fs_state,
        operator=H_evol,
        propagation="real",
        solver=solvers.Dense(diag_shift=1e-4),
        integrator=integrators.RK23(dt=0.01, adaptive=True, atol=1e-3, rtol=1e-3, norm="qgt"),
    )
    fs_X = [fs_state.expect(X_tot).real.item()]
    fs_E = [fs_state.expect(H_evol).real.item()]
    fs_proj = [0.0]
    t0_fs = perf_counter()
    fs_hist = fs_drv.run(t_end=args.t_end, times=times[1:], observe={"X_total": X_tot, "E": H_evol})
    fs_seconds = perf_counter() - t0_fs
    for rec in fs_hist:
        if rec.observables is not None:
            fs_X.append(float(np.real(rec.observables["X_total"])))
            fs_E.append(float(np.real(rec.observables["E"])))
            fs_proj.append(float(rec.projection_residual or 0.0))
    _, z_fs_end, _, _ = fs_state.normalized_state()
    fs_end_fidelity = float(abs(np.vdot(ed_states[-1], z_fs_end.detach().cpu().numpy())) ** 2)
    fs_X_arr = np.asarray(fs_X)

    # 4) MC tVMC (adapted_protocol: fixed RK4 dt=mc_dt, 16 chains, 1024 samples, discard=16)
    model_mc = deepcopy(model_init)
    mc_sampler = MetropolisSampler(H_evol.space, rule=LocalRule(), n_chains=16, n_discard=16)
    mc_state = MCState(
        model_mc, mc_sampler, n_samples=args.mc_samples, seed=args.seed + 17, device=device
    )
    mc_drv = TDVP(
        state=mc_state,
        operator=H_evol,
        propagation="real",
        solver=solvers.Dense(diag_shift=1e-4),
        integrator=integrators.RK4(dt=args.mc_dt),
        sampling=sampling.ResampleEachStage(),
    )
    mc_init_obs = mc_drv.measure({"X_total": X_tot, "E": H_evol})
    assert mc_init_obs is not None
    mc_X = [float(np.real(mc_init_obs["X_total"]))]
    mc_E = [float(np.real(mc_init_obs["E"]))]
    mc_proj = [0.0]
    t0_mc = perf_counter()
    mc_hist = mc_drv.run(t_end=args.t_end, times=times[1:], observe={"X_total": X_tot, "E": H_evol})
    mc_seconds = perf_counter() - t0_mc
    for rec in mc_hist:
        if rec.observables is not None:
            mc_X.append(float(np.real(rec.observables["X_total"])))
            mc_E.append(float(np.real(rec.observables["E"])))
            mc_proj.append(float(rec.projection_residual or 0.0))
    mc_X_arr = np.asarray(mc_X)
    fs_eval_mc = FullSumState(H_evol.space, model_mc)
    _, z_mc_end, _, _ = fs_eval_mc.normalized_state()
    mc_end_fidelity = float(abs(np.vdot(ed_states[-1], z_mc_end.detach().cpu().numpy())) ** 2)

    precession = run_two_spin_precession()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    is_short = args.t_end < 1.0 - 1e-9
    tags = ["short_prefix", "adapted_protocol"] if is_short else ["adapted_protocol"]
    primary_level = "short_prefix" if is_short else "adapted_protocol"
    manifest = {
        "benchmark": "B-NK",
        "source_repo": "netket/netket",
        "source_sha": "d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e",
        "source_files": ["Examples/Dynamics/ising1d.py", "test/dynamics/test_driver.py"],
        "retrieved_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "evidence_levels": {
            "full_sum": primary_level,
            "mc": primary_level,
            "two_spin_precession": "adapted_protocol",
        },
        "evidence_tags": {
            "full_sum": tags,
            "mc": tags,
            "two_spin_precession": ["adapted_protocol"],
        },
        "adaptations": [
            "Holomorphic complex RBM represented with paired real/imag FP64 parameters (mathematically equivalent to complex holomorphic TDVP).",
            "FullSum RK23 is a deterministic backend adaptation of NetKet's MC ising1d.py script.",
            "MC tVMC uses fixed-step RK4 (dt=0.01) instead of noisy adaptive MC RK23 (rejected by Phase 1 contract).",
            "Initial state follows the actual 3-step SGD (lr=0.01, no SR) executed in ising1d.py, not the 300-step comment.",
        ],
        "hamiltonian": {
            "convention": "Pauli sigma, H(h) = +sum ZZ - h sum X, hbar=1",
            "n_sites": n_sites,
            "boundary": "1D PBC",
            "edges_sha256": sha256(json.dumps(edges).encode()).hexdigest(),
            "prep_h": 1.0,
            "evol_h": 0.5,
            "observable": "total sum_i sigma_x_i and energy H (endpoint at times)",
            "observable_time_definition": "endpoint",
            "diagnostic_time_definitions": {
                "endpoint_observables": "evaluated at committed endpoints times[k]",
                "projection_residual": "evaluated at stage 0 (step start) of the committed step ending at times[k]",
            },
        },
        "initial_state": {
            "prep": "3 steps SGD lr=0.01, no SR, 1024 samples, 16 chains, discard=16",
            "prep_vmc_energies": prep_energies,
            "exact_prep_energy": e_prep_exact,
            "exact_h1_ground_energy": e_gs,
            "prep_fidelity_to_h1_gs": prep_fidelity,
            "canonical_param_names": init_param_names,
            "canonical_params_sha256": tensor_sha256(init_params_np),
            "normalized_amplitudes_sha256": tensor_sha256(z0_np),
            "basis_order": "Space.index lexicographic (0=up, 1=down)",
        },
        "full_sum_manifest": fs_drv.manifest(),
        "mc_manifest": mc_drv.manifest(),
        "summary": {
            "ed_energy": ed_E,
            "ed_seconds": ed_seconds,
            "full_sum_seconds": fs_seconds,
            "full_sum_steps": fs_drv.step_index,
            "full_sum_rhs_evals": fs_drv.total_rhs_evals,
            "full_sum_rejected_steps": fs_drv.total_rejected_steps,
            "full_sum_max_X_err_vs_ed": float(np.max(np.abs(fs_X_arr - ed_X))),
            "full_sum_end_fidelity_vs_ed": fs_end_fidelity,
            "full_sum_max_projection_residual": float(np.max(fs_proj)),
            "mc_seconds": mc_seconds,
            "mc_steps": mc_drv.step_index,
            "mc_rhs_evals": mc_drv.total_rhs_evals,
            "mc_max_X_err_vs_ed": float(np.max(np.abs(mc_X_arr - ed_X))),
            "mc_end_fidelity_vs_ed": mc_end_fidelity,
            "two_spin_precession": precession,
        },
        "unverified_items": [
            "Cross-framework step-by-step parity with live NetKet JAX environment not executed in core repo.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez(
        args.output_dir / "trajectory.npz",
        times=times,
        ed_X=ed_X,
        full_sum_X=fs_X_arr,
        full_sum_E=np.asarray(fs_E),
        full_sum_step_proj=np.asarray(fs_proj),
        mc_X=mc_X_arr,
        mc_E=np.asarray(mc_E),
        mc_step_proj=np.asarray(mc_proj),
        init_params=init_params_np,
        z0=z0_np,
    )
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
