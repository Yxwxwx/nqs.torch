"""jVMC 2.0 6-spin 1D PBC Ising unitary evolution benchmark (B-JVMC).

Reference source:
- Repository: CoQuS/jvmc (branch master)
- Fixed SHA:  3237aeee3c85cf57a68a9f84e5607e85045647f0
- File:       examples/unitary_time_evolution.ipynb

Protocol:
- 6-spin 1D PBC chain, Pauli H = -sum_i Z_i Z_{i+1} - 0.7 sum_i X_i + 0.1 sum_i Z_i.
- Ansatz: holomorphic complex RBM (hidden=10, visible & hidden bias, paired Re/Im FP64).
- Initial state: random network initialization (no pretraining, no quench).
- FullSum TDVP (64 states): adaptive Dormand-Prince RK45 (dt=1e-3, atol=1e-6, rtol=0.0,
  QGT norm), Spectral(hard_cutoff=1e-8, snr_tol=0.0), T=2.0.
- Independent 64-dim exact matrix exponential from the exact same initial NQS state.
- Optional MC tVMC extension (fixed RK4, ExactSampler IID draws).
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
from scipy.linalg import expm
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.sampler import ExactSampler
from nqs_torch.vqs import FullSumState, MCState


def build_jvmc_ising(n_sites: int = 6):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    driver.initialize_system(n_sites)
    q0 = driver.Q(0)
    ops = {
        "": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    driver.ghamil = driver.get_custom_hamiltonian([[(q0, 2)]] * n_sites, [ops] * n_sites)
    edges = [(i, (i + 1) % n_sites) for i in range(n_sites)]
    b = driver.expr_builder()
    for i, j in edges:
        b.add_term("ZZ", [i, j], -1.0)
    for i in range(n_sites):
        b.add_term("X", [i], -0.7)
        b.add_term("Z", [i], +0.1)
    H = driver.get_hamiltonian(b.finalize())

    bm = driver.expr_builder()
    for i in range(n_sites):
        bm.add_term("X", [i], 1.0 / n_sites)
    Mx_avg = driver.get_hamiltonian(bm.finalize())
    return H, Mx_avg, edges


class CpxRBM(nn.Module):
    """Complex RBM (hidden=10, visible & hidden bias) in paired Re/Im FP64 coordinates."""

    def __init__(
        self,
        n_sites: int = 6,
        n_hidden: int = 10,
        *,
        seed: int = 123,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        scale = 0.2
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


def tensor_sha256(arr: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="jVMC 2.0 6-spin Ising TDVP/tVMC benchmark")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=2.0)
    parser.add_argument("--n-times", type=int, default=41)
    parser.add_argument("--mc-samples", type=int, default=2048)
    parser.add_argument("--mc-dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tdvp/jvmc_ising6"))
    args = parser.parse_args()

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if args.device == "cuda"
        else torch.device(args.device)
    )
    H, Mx, edges = build_jvmc_ising(6)
    times = np.linspace(0.0, args.t_end, args.n_times)

    # Random initialization (no pretraining, no quench) — snapshot canonical params BEFORE evolution
    model_init = CpxRBM(6, 10, seed=args.seed, device=device)
    init_param_names = [name for name, _ in model_init.named_parameters()]
    init_params_np = torch.cat(
        [p.detach().cpu().reshape(-1) for p in model_init.parameters()]
    ).numpy()
    fs_init = FullSumState(H.space, model_init)
    _, z0_t, _, _ = fs_init.normalized_state()
    z0_np = z0_t.detach().cpu().numpy()

    # Independent 64-dim exact matrix exponential from the exact same initial NQS state
    H_mat = H.to_scipy_csr().toarray()
    Mx_mat = Mx.to_scipy_csr().toarray()
    t0_ed = perf_counter()
    ed_states = np.stack([expm(-1j * H_mat * t) @ z0_np for t in times], axis=0)
    ed_seconds = perf_counter() - t0_ed
    ed_Mx = np.array([np.vdot(p, Mx_mat @ p).real for p in ed_states])
    ed_E = np.array([np.vdot(p, H_mat @ p).real for p in ed_states])
    ed_Var = np.array(
        [np.linalg.norm(H_mat @ p - e * p) ** 2 for p, e in zip(ed_states, ed_E, strict=True)]
    )

    # FullSum RK45 (dt=1e-3, atol=1e-6, rtol=0, QGT norm, Spectral pinv_tol=1e-8, snr_tol=0)
    model_fs = deepcopy(model_init)
    fs_state = FullSumState(H.space, model_fs)
    fs_drv = TDVP(
        state=fs_state,
        operator=H,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0, snr_tol=0.0),
        integrator=integrators.RK45(dt=1e-3, adaptive=True, atol=1e-6, rtol=0.0, norm="qgt"),
    )
    fs_Mx = [fs_state.expect(Mx).real.item()]
    fs_E = [fs_state.expect(H).real.item()]
    fs_Var = [fs_state.rayleigh_data(H).variance.item()]
    fs_proj = [0.0]
    fs_fid = [1.0]

    t0_fs = perf_counter()
    for idx in range(1, len(times)):
        hist = fs_drv.run(t_end=float(times[idx]), observe={"Mx": Mx})
        rec = hist[-1]
        fs_Mx.append(float(np.real(fs_state.expect(Mx).item())))
        ev = fs_state.rayleigh_data(H)
        fs_E.append(float(ev.energy.real.item()))
        fs_Var.append(float(ev.variance.item()))
        assert rec.projection_residual is not None
        fs_proj.append(rec.projection_residual)
        fs_fid.append(float(abs(np.vdot(ed_states[idx], ev.state.detach().cpu().numpy())) ** 2))
    fs_seconds = perf_counter() - t0_fs

    # MC tVMC extension (adapted_protocol: fixed RK4, ExactSampler IID draws)
    model_mc = deepcopy(model_init)
    mc_state = MCState(
        model_mc,
        ExactSampler(H.space),
        n_samples=args.mc_samples,
        seed=args.seed + 7,
        device=device,
    )
    mc_drv = TDVP(
        state=mc_state,
        operator=H,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-4, diag_shift=1e-4, snr_tol=0.0),
        integrator=integrators.RK4(dt=args.mc_dt),
        sampling=sampling.ResampleEachStage(),
    )
    mc_init_obs = mc_drv.measure({"Mx": Mx, "E": H})
    assert mc_init_obs is not None
    mc_Mx = [float(np.real(mc_init_obs["Mx"]))]
    mc_E = [float(np.real(mc_init_obs["E"]))]
    mc_proj = [0.0]
    t0_mc = perf_counter()
    mc_hist = mc_drv.run(t_end=args.t_end, times=times[1:], observe={"Mx": Mx, "E": H})
    mc_seconds = perf_counter() - t0_mc
    for rec in mc_hist:
        if rec.observables is not None:
            mc_Mx.append(float(np.real(rec.observables["Mx"])))
            mc_E.append(float(np.real(rec.observables["E"])))
            mc_proj.append(float(rec.projection_residual or 0.0))
    _, z_mc_end, _, _ = FullSumState(H.space, model_mc).normalized_state()
    mc_end_fid = float(abs(np.vdot(ed_states[-1], z_mc_end.detach().cpu().numpy())) ** 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fs_Mx_arr, mc_Mx_arr = np.asarray(fs_Mx), np.asarray(mc_Mx)
    is_short = args.t_end < 2.0 - 1e-9
    primary_level = "short_prefix" if is_short else "adapted_protocol"
    tags = ["short_prefix", "adapted_protocol"] if is_short else ["adapted_protocol"]
    manifest = {
        "benchmark": "B-JVMC",
        "source_repo": "CoQuS/jvmc",
        "source_sha": "3237aeee3c85cf57a68a9f84e5607e85045647f0",
        "source_files": ["examples/unitary_time_evolution.ipynb"],
        "retrieved_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "evidence_levels": {
            "full_sum": primary_level,
            "mc": primary_level,
        },
        "evidence_tags": {
            "full_sum": tags,
            "mc": tags,
        },
        "adaptations": [
            "Ansatz and initialization adaptation: CpxRBM here includes an extra complex visible bias (a_re, a_im) and Gaussian hidden-bias initialization (scale=0.2) in paired Re/Im FP64 coordinates, differing from upstream jVMC CpxRBM(numHidden=10, bias=True); initial parameters and normalized state z0 are saved and SHA-256 hashed for reproducibility.",
            "FullSum solver/filter adaptation: upstream jVMC PinvSNR(pinv_tol=1e-8) uses an adaptive smooth truncation targeting a relative residual tolerance, which is not equivalent to solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0) used here.",
            "MC tVMC extension uses fixed RK4 (dt=0.01) with ExactSampler and diag_shift=1e-4, hard_cutoff=1e-4.",
        ],
        "hamiltonian": {
            "convention": "Pauli sigma, H = -sum ZZ - 0.7 sum X + 0.1 sum Z, hbar=1",
            "n_sites": 6,
            "boundary": "1D PBC",
            "edges_sha256": sha256(json.dumps(edges).encode()).hexdigest(),
            "observable": "average Mx = (1/L) sum_i sigma_x_i and energy H (endpoint at times)",
            "observable_time_definition": "endpoint",
            "diagnostic_time_definitions": {
                "endpoint_observables": "evaluated at committed endpoints times[k]",
                "projection_residual": "evaluated at stage 0 (step start) of the committed step ending at times[k]",
            },
        },
        "initial_state": {
            "prep": "random initialization (no pretraining, no quench)",
            "seed": args.seed,
            "canonical_param_names": init_param_names,
            "canonical_params_sha256": tensor_sha256(init_params_np),
            "normalized_amplitudes_sha256": tensor_sha256(z0_np),
            "basis_order": "Space.index lexicographic (0=up, 1=down)",
        },
        "full_sum_manifest": fs_drv.manifest(),
        "mc_manifest": mc_drv.manifest(),
        "summary": {
            "ed_seconds": ed_seconds,
            "full_sum_seconds": fs_seconds,
            "full_sum_steps": fs_drv.step_index,
            "full_sum_rhs_evals": fs_drv.total_rhs_evals,
            "full_sum_rejected_steps": fs_drv.total_rejected_steps,
            "full_sum_max_Mx_err_vs_ed": float(np.max(np.abs(fs_Mx_arr - ed_Mx))),
            "full_sum_max_E_drift": float(np.max(np.abs(np.asarray(fs_E) - ed_E[0]))),
            "full_sum_min_fidelity_vs_ed": float(np.min(fs_fid)),
            "full_sum_end_fidelity_vs_ed": float(fs_fid[-1]),
            "full_sum_max_projection_residual": float(np.max(fs_proj)),
            "mc_seconds": mc_seconds,
            "mc_steps": mc_drv.step_index,
            "mc_rhs_evals": mc_drv.total_rhs_evals,
            "mc_max_Mx_err_vs_ed": float(np.max(np.abs(mc_Mx_arr - ed_Mx))),
            "mc_end_fidelity_vs_ed": mc_end_fid,
        },
        "unverified_items": [
            "Cross-framework step-by-step parity with live jVMC JAX parameter export not executed in core repo.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez(
        args.output_dir / "trajectory.npz",
        times=times,
        ed_Mx=ed_Mx,
        ed_E=ed_E,
        ed_Var=ed_Var,
        full_sum_Mx=fs_Mx_arr,
        full_sum_E=np.asarray(fs_E),
        full_sum_Var=np.asarray(fs_Var),
        full_sum_step_proj=np.asarray(fs_proj),
        full_sum_fidelity=np.asarray(fs_fid),
        mc_Mx=mc_Mx_arr,
        mc_E=np.asarray(mc_E),
        mc_step_proj=np.asarray(mc_proj),
        init_params=init_params_np,
        z0=z0_np,
    )
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
