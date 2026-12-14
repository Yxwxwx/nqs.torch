"""Quantax 4x4 2D PBC Ising quench TDVP / tVMC benchmark (B-QTX).

Reference source:
- Repository: ChenAo-Phys/quantax
- Fixed SHA:  23918a9fb4c189660ff3ade1052543c6d66e3217
- File:       tutorials/dynamics.ipynb

Protocol:
- 4x4 square lattice, double PBC (32 unique undirected nearest-neighbor edges).
- Pauli H = -sum_<ij> Z_i Z_j - 6 sum_i X_i, observable average Mx = (1/16) sum_i X_i.
- Ideal initial state: |+>^16 (uniform amplitude).
- NQS initial state: 100 SR steps optimizing -Mx (1024 samples/step, lr=0.1).
- Precision & ansatz adaptation: FP64 complex RBM/Conv model (recorded as
  adapted_protocol vs Quantax's float32-internal symmetric ResConv(2, 8, 3)).
- Heun integrator, dt=0.001, default T=0.1 short prefix (pass --t-end 1.0 for full T=1).
- Sparse Krylov ED (scipy.sparse.linalg.expm_multiply on 65536-dim CSR; never dense H)
  from BOTH ideal |+>^16 and actual NQS initial state, plus FullSum TDVP and MC tVMC
  (Metropolis with chain resets every 50 steps).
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
from scipy.sparse.linalg import expm_multiply
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import TDVP, VMC
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.optimizer import MinSR as BaseMinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import LocalRule
from nqs_torch.vqs import FullSumState, MCState


def build_square_pbc_ising(lx: int = 4, ly: int = 4, *, h_x: float = -6.0):
    n_sites = lx * ly
    edges = []
    for x in range(lx):
        for y in range(ly):
            i = ly * x + y
            jx = ly * ((x + 1) % lx) + y
            jy = ly * x + ((y + 1) % ly)
            for edge in ((min(i, jx), max(i, jx)), (min(i, jy), max(i, jy))):
                if edge not in edges:
                    edges.append(edge)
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
    b = driver.expr_builder()
    for i, j in edges:
        b.add_term("ZZ", [i, j], -1.0)
    for i in range(n_sites):
        b.add_term("X", [i], h_x)
    H = driver.get_hamiltonian(b.finalize())

    bm = driver.expr_builder()
    for i in range(n_sites):
        bm.add_term("X", [i], 1.0 / n_sites)
    Mx = driver.get_hamiltonian(bm.finalize())

    bm_neg = driver.expr_builder()
    for i in range(n_sites):
        bm_neg.add_term("X", [i], -1.0 / n_sites)
    neg_Mx = driver.get_hamiltonian(bm_neg.finalize())
    return H, Mx, neg_Mx, edges


class ComplexConv2DWavefunction(nn.Module):
    """Translation-equivariant FP64 complex circular-padding 2D CNN for 4x4 PBC."""

    def __init__(
        self,
        lx: int = 4,
        ly: int = 4,
        channels: int = 4,
        *,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.lx, self.ly = lx, ly
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.conv_re = nn.Conv2d(
            1, channels, kernel_size=3, padding=1, padding_mode="circular", dtype=torch.float64
        )
        self.conv_im = nn.Conv2d(
            1, channels, kernel_size=3, padding=1, padding_mode="circular", dtype=torch.float64
        )
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.05 * torch.randn(p.shape, generator=g, dtype=torch.float64))
        self.to(device)

    def forward(self, x):
        spins = (1.0 - 2.0 * x.to(torch.float64)).view(-1, 1, self.lx, self.ly)
        z_re = self.conv_re(spins)
        z_im = self.conv_im(spins)
        theta = torch.complex(z_re, z_im)
        signed = torch.where(theta.real >= 0, theta, -theta)
        log_2cosh = signed + torch.log1p(torch.exp(-2.0 * signed))
        return log_2cosh.flatten(1).sum(dim=-1)


def tensor_sha256(arr: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Quantax 4x4 2D Ising TDVP/tVMC benchmark")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=0.1)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--mc-samples", type=int, default=2048)
    parser.add_argument("--prep-steps", type=int, default=100)
    parser.add_argument("--prep-samples", type=int, default=1024)
    parser.add_argument("--n-chains", type=int, default=64)
    parser.add_argument("--sweep-size", type=int, default=16)
    parser.add_argument("--n-discard", type=int, default=64)
    parser.add_argument("--with-full-sum", action="store_true", default=True)
    parser.add_argument("--no-full-sum", dest="with_full_sum", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tdvp/quantax_ising4x4"))
    args = parser.parse_args()

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if args.device == "cuda"
        else torch.device(args.device)
    )
    H, Mx, neg_Mx, edges = build_square_pbc_ising(4, 4, h_x=-6.0)
    assert len(edges) == 32
    dim = H.index.dimension
    assert dim == 65536
    n_out = max(2, int(round(args.t_end / 0.01)) + 1)
    times = np.linspace(0.0, args.t_end, n_out)

    # 1) Prepare NQS initial state: SR optimizing -Mx (100 steps, 1024 samples, lr=0.1)
    model_init = ComplexConv2DWavefunction(4, 4, channels=4, seed=args.seed, device=device)
    prep_sampler = MetropolisSampler(
        H.space, rule=LocalRule(), n_chains=32, sweep_size=4, n_discard=16
    )
    prep_state = MCState(
        model_init, prep_sampler, n_samples=args.prep_samples, seed=args.seed, device=device
    )
    opt = torch.optim.SGD(model_init.parameters(), lr=0.1)
    vmc = VMC(neg_Mx, state=prep_state, optimizer=opt, preconditioner=BaseMinSR(diag_shift=1e-2))
    prep_last = None
    for _ in range(args.prep_steps):
        prep_last = vmc.step(diagnostics=False)

    # Measure exact NQS preparation quality in 65536-dim Hilbert space & snapshot initial params BEFORE evolution
    init_param_names = [name for name, _ in model_init.named_parameters()]
    init_params_np = torch.cat(
        [p.detach().cpu().reshape(-1) for p in model_init.parameters()]
    ).numpy()
    fs_eval = FullSumState(H.space, model_init, max_states=dim, chunk_size=4096)
    _, z_nqs0_t, _, _ = fs_eval.normalized_state()
    z_nqs0 = z_nqs0_t.detach().cpu().numpy()
    z_ideal0 = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)
    prep_fidelity = float(abs(np.vdot(z_ideal0, z_nqs0)) ** 2)
    mx_nqs0 = float(fs_eval.expect(Mx).real.item())

    # 2) Sparse Krylov ED (never dense 65536^2!) for BOTH ideal |+>^16 and actual NQS initial state
    H_csr = H.to_scipy_csr()
    Mx_csr = Mx.to_scipy_csr()
    t0_ed = perf_counter()
    ed_ideal_states = expm_multiply(-1j * H_csr, z_ideal0, start=0.0, stop=args.t_end, num=n_out)
    ed_nqs_states = expm_multiply(-1j * H_csr, z_nqs0, start=0.0, stop=args.t_end, num=n_out)
    ed_seconds = perf_counter() - t0_ed
    ed_ideal_Mx = np.array([np.vdot(p, Mx_csr @ p).real for p in ed_ideal_states])
    ed_nqs_Mx = np.array([np.vdot(p, Mx_csr @ p).real for p in ed_nqs_states])

    # 3) FullSum TDVP (optional, enabled by default for T=0.1 prefix)
    fs_Mx = None
    fs_end_fid_nqs = None
    fs_end_fid_ideal = None
    fs_seconds = None
    fs_manifest = None
    fs_steps = 0
    fs_rhs = 0
    fs_max_proj = None
    if args.with_full_sum:
        model_fs = deepcopy(model_init)
        fs_state = FullSumState(H.space, model_fs, max_states=dim, chunk_size=4096)
        fs_drv = TDVP(
            state=fs_state,
            operator=H,
            propagation="real",
            solver=solvers.Spectral(hard_cutoff=1e-8, diag_shift=1e-6),
            integrator=integrators.Heun(dt=args.dt),
        )
        fs_Mx_list = [fs_state.expect(Mx).real.item()]
        fs_proj = [0.0]
        t0_fs = perf_counter()
        hist_fs = fs_drv.run(t_end=args.t_end, times=times[1:], observe={"Mx": Mx})
        fs_seconds = perf_counter() - t0_fs
        for rec in hist_fs:
            if rec.observables is not None:
                fs_Mx_list.append(float(np.real(rec.observables["Mx"])))
                assert rec.projection_residual is not None
                fs_proj.append(rec.projection_residual)
        fs_Mx = np.asarray(fs_Mx_list)
        _, z_fs_end, _, _ = fs_state.normalized_state()
        z_fs_np = z_fs_end.detach().cpu().numpy()
        fs_end_fid_nqs = float(abs(np.vdot(ed_nqs_states[-1], z_fs_np)) ** 2)
        fs_end_fid_ideal = float(abs(np.vdot(ed_ideal_states[-1], z_fs_np)) ** 2)
        fs_manifest = fs_drv.manifest()
        fs_steps = fs_drv.step_index
        fs_rhs = fs_drv.total_rhs_evals
        fs_max_proj = float(np.max(fs_proj))

    # 4) MC tVMC (Heun dt=0.001, reset chains every 50 steps)
    model_mc = deepcopy(model_init)
    mc_sampler = MetropolisSampler(
        H.space,
        rule=LocalRule(),
        n_chains=args.n_chains,
        sweep_size=args.sweep_size,
        n_discard=args.n_discard,
    )
    mc_state = MCState(
        model_mc, mc_sampler, n_samples=args.mc_samples, seed=args.seed + 19, device=device
    )
    mc_drv = TDVP(
        state=mc_state,
        operator=H,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-6, diag_shift=1e-4),
        integrator=integrators.Heun(dt=args.dt),
        sampling=sampling.ResampleEachStage(reset_chains_every=50),
    )
    initial = mc_drv.measure({"Mx": Mx})
    assert initial is not None
    mc_Mx_list = [float(np.real(initial["Mx"]))]
    mc_proj = [0.0]
    t0_mc = perf_counter()
    hist_mc = mc_drv.run(t_end=args.t_end, times=times[1:], observe={"Mx": Mx})
    mc_seconds = perf_counter() - t0_mc
    for rec in hist_mc:
        if rec.observables is not None:
            mc_Mx_list.append(float(np.real(rec.observables["Mx"])))
            assert rec.projection_residual is not None
            mc_proj.append(rec.projection_residual)
    mc_Mx = np.asarray(mc_Mx_list)
    _, z_mc_end, _, _ = FullSumState(
        H.space, model_mc, max_states=dim, chunk_size=4096
    ).normalized_state()
    mc_end_fid_nqs = float(abs(np.vdot(ed_nqs_states[-1], z_mc_end.detach().cpu().numpy())) ** 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    is_short = args.t_end < 1.0 - 1e-9
    evidence_level = "short_prefix" if is_short else "adapted_protocol"
    evidence_tags = ["short_prefix", "adapted_protocol"] if is_short else ["adapted_protocol"]
    manifest = {
        "benchmark": "B-QTX",
        "source_repo": "ChenAo-Phys/quantax",
        "source_sha": "23918a9fb4c189660ff3ade1052543c6d66e3217",
        "source_files": ["tutorials/dynamics.ipynb"],
        "retrieved_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "evidence_levels": {
            "full_sum": evidence_level,
            "mc": evidence_level,
        },
        "evidence_tags": {
            "full_sum": evidence_tags,
            "mc": evidence_tags,
        },
        "adaptations": [
            "Precision adaptation: FP64/complex128 throughout vs Quantax's float32-internal ResConv.",
            "Ansatz adaptation: FP64 circular-padding 2D complex CNN (channels=4) vs Quantax's symmetric ResConv(2 blocks, 8 channels, kernel 3).",
            f"Time horizon: T={args.t_end} ({'short prefix of original T=1.0' if is_short else 'full T=1.0'}).",
            f"MC sampling: n_samples={args.mc_samples}, n_chains={args.n_chains}, sweep_size={args.sweep_size}, n_discard={args.n_discard}, reset_chains_every=50.",
        ],
        "hamiltonian": {
            "convention": "Pauli sigma, H = -sum_<ij> ZZ - 6 sum_i X_i, hbar=1",
            "lattice": "4x4 square double PBC (32 undirected edges)",
            "edges_sha256": sha256(json.dumps(edges).encode()).hexdigest(),
            "hilbert_dim": dim,
            "observable": "average Mx = (1/16) sum_i sigma_x_i (endpoint at times)",
            "observable_time_definition": "endpoint",
            "diagnostic_time_definitions": {
                "endpoint_observables": "evaluated at committed endpoints times[k]",
                "projection_residual": "evaluated at stage 0 (step start) of the committed step ending at times[k]",
            },
        },
        "initial_state": {
            "ideal_state": "|+>^16 uniform amplitude",
            "prep": f"{args.prep_steps} SR steps optimizing -Mx (lr=0.1, samples={args.prep_samples})",
            "prep_final_vmc_neg_Mx": None
            if prep_last is None
            else float(np.real(prep_last.energy)),
            "exact_nqs0_Mx": mx_nqs0,
            "prep_fidelity_to_plus16": prep_fidelity,
            "canonical_param_names": init_param_names,
            "canonical_params_sha256": tensor_sha256(init_params_np),
            "normalized_amplitudes_sha256": tensor_sha256(z_nqs0),
            "basis_order": "Space.index lexicographic (0=up, 1=down)",
        },
        "full_sum_manifest": fs_manifest,
        "mc_manifest": mc_drv.manifest(),
        "summary": {
            "ed_seconds": ed_seconds,
            "prep_fidelity_to_plus16": prep_fidelity,
            "full_sum_seconds": fs_seconds,
            "full_sum_steps": fs_steps,
            "full_sum_rhs_evals": fs_rhs,
            "full_sum_max_Mx_err_vs_nqs_ed": None
            if fs_Mx is None
            else float(np.max(np.abs(fs_Mx - ed_nqs_Mx))),
            "full_sum_max_Mx_err_vs_ideal_ed": None
            if fs_Mx is None
            else float(np.max(np.abs(fs_Mx - ed_ideal_Mx))),
            "full_sum_end_fidelity_vs_nqs_ed": fs_end_fid_nqs,
            "full_sum_end_fidelity_vs_ideal_ed": fs_end_fid_ideal,
            "full_sum_max_projection_residual": fs_max_proj,
            "mc_seconds": mc_seconds,
            "mc_steps": mc_drv.step_index,
            "mc_rhs_evals": mc_drv.total_rhs_evals,
            "mc_max_Mx_err_vs_nqs_ed": float(np.max(np.abs(mc_Mx - ed_nqs_Mx))),
            "mc_end_fidelity_vs_nqs_ed": mc_end_fid_nqs,
            "mc_peak_gpu_bytes": max((r.peak_gpu_bytes or 0 for r in hist_mc), default=0)
            if device.type == "cuda"
            else None,
        },
        "unverified_items": [
            "Quantax original float32-internal symmetric ResConv(2,8,3) cross-framework parity not executed.",
            "Full T=1.0 MC 8192-sample run with thermal_steps=50N / sweep_steps=5N is long-horizon; pass --t-end 1.0 --mc-samples 8192 --sweep-size 80 --n-discard 800 to reproduce.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    payload = {
        "times": times,
        "ed_ideal_Mx": ed_ideal_Mx,
        "ed_nqs_Mx": ed_nqs_Mx,
        "mc_Mx": mc_Mx,
        "mc_step_proj": np.asarray(mc_proj),
        "init_params": init_params_np,
        "z_nqs0": z_nqs0,
    }
    if fs_Mx is not None:
        payload["full_sum_Mx"] = fs_Mx
    np.savez(args.output_dir / "trajectory.npz", **payload)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
