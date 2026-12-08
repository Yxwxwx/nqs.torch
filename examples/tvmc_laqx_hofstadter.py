"""LaQX 8x6 OBC Hofstadter 4-fermion quench tVMC benchmark (B-LAQX).

Reference source:
- Repository: bytedance/laqx
- Fixed SHA:  43759ac2af4460933e294f24f433a4fb53189273
- Files:      docs/examples/tvmc.md, docs/examples/tvmc/hof_8x6_obc.sh

Protocol:
- 8x6 OBC lattice (48 sites, site = 6*x + y), 4 spin-polarized fermions
  (Hilbert dimension C(48, 4) = 194,580; never construct dense H).
- H(hv) = -t sum_<ij> (e^{i phi_ij} c^dag_j c_i + h.c.) + V sum_<ij> n_i n_j + hv n_0,
  with t=1, alpha=1/4 (y-hop phase exp(2 pi i alpha x)), V=2.
- Preparation pinning hv=-4 on site 0; quench release to hv=0 for propagation.
- Adapted protocol (FP64): NNBF / ordinary PyTorch nn.Module backbone frozen after
  preparation, propagating only the complex output parameters (frozen-subspace tVMC).
- RK4 dt=0.002, smooth 6th-order spectral pseudoinverse (smooth_cutoff=1e-8,
  hard_cutoff=1e-14), reporting BOTH endpoint densities and RK4 (1,2,2,1)/6
  stage_average densities (matching LaQX's recorded observable convention).
- Default T=0.1 prefix (50 RK4 steps); optional sparse Krylov ED from the exact
  same initial NQS state (--with-sparse-ed).
"""

import argparse
import json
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
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR as BaseMinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import ExchangeRule
from nqs_torch.vqs import FullSumState, MCState


def build_hofstadter_8x6(
    nx: int = 8,
    ny: int = 6,
    n_fermions: int = 4,
    *,
    t: float = 1.0,
    alpha: float = 0.25,
    V: float = 2.0,
    hv: float = 0.0,
):
    n_sites = nx * ny
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(n_sites, target=driver.Q(n_fermions))
    q0, q1 = driver.Q(0), driver.Q(1)
    eye = np.eye(2, dtype=np.complex128)
    c_dag = (q1, np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128))
    c_ann = (-q1, np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
    n_op = (q0, np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128))
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(q0, 1), (q1, 1)]] * n_sites,
        [{"": eye, "C": c_dag, "D": c_ann, "N": n_op}] * n_sites,
    )
    edges = []
    b = driver.expr_builder()
    for x in range(nx):
        for y in range(ny):
            i = ny * x + y
            if x + 1 < nx:
                j = ny * (x + 1) + y
                edges.append((i, j, "x"))
                b.add_term("CD", [j, i], -t)
                b.add_term("CD", [i, j], -t)
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
            if y + 1 < ny:
                j = ny * x + (y + 1)
                edges.append((i, j, "y"))
                phase = np.exp(2j * np.pi * alpha * x)
                b.add_term("CD", [j, i], -t * phase)
                b.add_term("CD", [i, j], -t * np.conj(phase))
                if V != 0.0:
                    b.add_term("NN", [i, j], V)
    if hv != 0.0:
        b.add_term("N", [0], hv)
    return driver.get_hamiltonian(b.finalize()), edges


class FrozenBackboneFermionAnsatz(nn.Module):
    """NNBF Slater-backflow backbone with an explicit trainable complex output head.

    After pinning preparation, the NNBF backbone can be frozen (requires_grad=False)
    while evolving only the complex head parameters, demonstrating neural-basis /
    PEFT-style restricted-subspace tVMC on the 8x6 Hofstadter fermion protocol.
    """

    def __init__(
        self,
        space,
        *,
        hidden_sizes=(32,),
        head_dim=16,
        seed=100,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.n_sites = len(space.dims)
        self.backbone = NNBF(space, hidden_sizes=hidden_sizes, n_determinants=1, complex_phase=True)
        # Lightweight complex modulation head conditioned on occupations
        self.feature = nn.Linear(self.n_sites, head_dim, dtype=torch.float64)
        self.head_re = nn.Linear(head_dim, 1, dtype=torch.float64)
        self.head_im = nn.Linear(head_dim, 1, dtype=torch.float64)
        with torch.no_grad():
            self.head_re.weight.mul_(0.05)
            self.head_re.bias.zero_()
            self.head_im.weight.mul_(0.05)
            self.head_im.bias.zero_()
        self.to(device)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.feature.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        base = self.backbone(x)
        occ = x.to(torch.float64)
        h = torch.tanh(self.feature(occ))
        delta = torch.complex(self.head_re(h).squeeze(-1), self.head_im(h).squeeze(-1))
        return base + delta


def measure_densities_mc(state: MCState, samples) -> np.ndarray:
    w = samples.normalized_weights(state.parallel)
    occ = samples.configurations.to(torch.float64)
    local = (w[:, None] * occ).sum(dim=0)
    return state.parallel.sum_(local).detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="LaQX 8x6 Hofstadter 4-fermion tVMC benchmark")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=0.1)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--n-samples", type=int, default=2048)
    parser.add_argument("--n-chains", type=int, default=64)
    parser.add_argument("--sweep-size", type=int, default=30)
    parser.add_argument("--n-discard", type=int, default=200)
    parser.add_argument("--prep-steps", type=int, default=20)
    parser.add_argument("--prep-samples", type=int, default=1024)
    parser.add_argument("--with-sparse-ed", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tdvp/laqx_hofstadter8x6"))
    args = parser.parse_args()

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if args.device == "cuda"
        else torch.device(args.device)
    )
    H_prep, edges = build_hofstadter_8x6(8, 6, 4, t=1.0, alpha=0.25, V=2.0, hv=-4.0)
    H_evol, _ = build_hofstadter_8x6(8, 6, 4, t=1.0, alpha=0.25, V=2.0, hv=0.0)
    dim = H_evol.index.dimension
    assert dim == 194580

    # 1) Short pinning preparation with hv=-4 on site 0
    model = FrozenBackboneFermionAnsatz(
        H_prep.space, hidden_sizes=(32,), head_dim=16, seed=args.seed, device=device
    )
    prep_sampler = MetropolisSampler(
        H_prep.space, rule=ExchangeRule(), n_chains=32, sweep_size=12, n_discard=32
    )
    prep_state = MCState(
        model, prep_sampler, n_samples=args.prep_samples, seed=args.seed, device=device
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    vmc = VMC(
        H_prep,
        state=prep_state,
        optimizer=opt,
        preconditioner=BaseMinSR(diag_shift=1e-2, memory_budget_bytes=2 << 30),
    )
    prep_energies = [
        float(np.real(vmc.step(diagnostics=False).energy)) for _ in range(args.prep_steps)
    ]

    # 2) Freeze backbone; snapshot & hash TRUE initial state BEFORE evolution!
    model.freeze_backbone()
    frozen_before = {
        name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad
    }
    init_all_param_names = [name for name, _ in model.named_parameters()]
    init_active_param_names = [name for name, p in model.named_parameters() if p.requires_grad]
    init_all_params_np = torch.cat(
        [p.detach().cpu().reshape(-1) for p in model.parameters()]
    ).numpy()
    init_active_params_np = torch.cat(
        [p.detach().cpu().reshape(-1) for p in model.parameters() if p.requires_grad]
    ).numpy()
    init_all_params_sha256 = sha256(np.ascontiguousarray(init_all_params_np).tobytes()).hexdigest()
    init_active_params_sha256 = sha256(
        np.ascontiguousarray(init_active_params_np).tobytes()
    ).hexdigest()

    # Build step-aligned endpoint grid so interior steps keep exact args.dt and only
    # the final step clips when t_end / dt is non-integer.
    n_full_steps = int(np.floor(args.t_end / args.dt + 1e-12))
    step_times = [k * args.dt for k in range(1, n_full_steps + 1)]
    if not step_times or abs(step_times[-1] - args.t_end) > 1e-12:
        step_times.append(args.t_end)
    stride = max(1, len(step_times) // 10)
    sampled_stops = step_times[stride - 1 :: stride]
    if abs(sampled_stops[-1] - args.t_end) > 1e-12:
        sampled_stops.append(args.t_end)
    endpoint_target_times = np.asarray([0.0, *sampled_stops], dtype=np.float64)

    # Optional independent 194,580-dim sparse Krylov ED from the exact same initial NQS state
    # Note: FullSumState default max_states=100,000 is explicitly raised to dim=194,580 with budget check.
    ed_densities = None
    ed_seconds = None
    z0_hash = None
    z0_np = None
    if args.with_sparse_ed:
        t0_ed = perf_counter()
        fs_init = FullSumState(
            H_evol.space,
            model,
            max_states=dim,
            memory_budget_bytes=2 << 30,
            chunk_size=4096,
        )
        x_all, z0_t, _, _ = fs_init.normalized_state()
        z0_np = z0_t.detach().cpu().numpy()
        z0_hash = sha256(np.ascontiguousarray(z0_np).tobytes()).hexdigest()
        H_csr = H_evol.to_scipy_csr()
        ed_states = [z0_np]
        psi_cur = z0_np
        for t_prev, t_next in zip(
            endpoint_target_times[:-1], endpoint_target_times[1:], strict=True
        ):
            psi_cur = expm_multiply(-1j * (t_next - t_prev) * H_csr, psi_cur)
            ed_states.append(psi_cur)
        occ_all = x_all.detach().cpu().numpy().astype(np.float64)
        ed_densities = np.stack([(np.abs(psi) ** 2) @ occ_all for psi in ed_states], axis=0)
        ed_seconds = perf_counter() - t0_ed

    # 3) MC tVMC propagation with RK4 dt=0.002 and 6th-order smooth spectral pseudoinverse
    mc_sampler = MetropolisSampler(
        H_evol.space,
        rule=ExchangeRule(),
        n_chains=args.n_chains,
        sweep_size=args.sweep_size,
        n_discard=args.n_discard,
    )
    mc_state = MCState(
        model, mc_sampler, n_samples=args.n_samples, seed=args.seed + 23, device=device
    )

    tdvp = TDVP(
        state=mc_state,
        operator=H_evol,
        propagation="real",
        solver=solvers.Spectral(hard_cutoff=1e-14, smooth_cutoff=1e-8, memory_budget_bytes=2 << 30),
        integrator=integrators.RK4(dt=args.dt),
        sampling=sampling.ResampleEachStage(),
        stage_observables={"density": measure_densities_mc},
    )
    init_obs = tdvp.measure({"density": measure_densities_mc, "E": H_evol})
    assert init_obs is not None
    endpoint_times = [0.0]
    endpoint_densities = [init_obs["density"]]
    endpoint_energies = [float(np.real(init_obs["E"]))]
    stage_avg_intervals = []
    stage_avg_densities = []
    proj_res = [0.0]
    step_seconds = []
    t0_mc = perf_counter()
    # tdvp.run clips the final step to hit args.t_end exactly even for non-integer t_end / dt.
    history = tdvp.run(
        t_end=args.t_end,
        times=endpoint_target_times[1:],
        observe={"density": measure_densities_mc, "E": H_evol},
    )
    mc_seconds = perf_counter() - t0_mc
    for rec in history:
        step_seconds.append(rec.seconds)
        if rec.stage_average_observables is not None:
            stage_avg_intervals.append([rec.time - rec.dt, rec.time])
            stage_avg_densities.append(rec.stage_average_observables["density"])
        if rec.observables is not None:
            endpoint_times.append(rec.time)
            endpoint_densities.append(rec.observables["density"])
            endpoint_energies.append(float(np.real(rec.observables["E"])))
            proj_res.append(float(rec.projection_residual or 0.0))
    n_steps = len(history)

    # Verify frozen parameters remained bit-for-bit identical
    frozen_intact = all(
        torch.equal(p, frozen_before[name])
        for name, p in model.named_parameters()
        if name in frozen_before
    )
    assert frozen_intact, "frozen backbone parameters were modified during propagation!"

    endpoint_arr = np.stack(endpoint_densities, axis=0)
    endpoint_times_arr = np.asarray(endpoint_times, dtype=np.float64)
    stage_avg_intervals_arr = np.asarray(stage_avg_intervals, dtype=np.float64)
    stage_avg_midpoints_arr = (
        0.5 * (stage_avg_intervals_arr[:, 0] + stage_avg_intervals_arr[:, 1])
        if len(stage_avg_intervals_arr)
        else np.empty(0, dtype=np.float64)
    )
    stage_avg_arr = (
        np.stack(stage_avg_densities, axis=0)
        if stage_avg_densities
        else np.empty((0, endpoint_arr.shape[1]), dtype=np.float64)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    is_short = args.t_end < 10.0 - 1e-9
    manifest = {
        "benchmark": "B-LAQX",
        "source_repo": "bytedance/laqx",
        "source_sha": "43759ac2af4460933e294f24f433a4fb53189273",
        "source_files": ["docs/examples/tvmc.md", "docs/examples/tvmc/hof_8x6_obc.sh"],
        "retrieved_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "evidence_levels": {
            "mc": "short_prefix" if is_short else "adapted_protocol",
        },
        "evidence_tags": {
            "mc": ["short_prefix", "adapted_protocol"] if is_short else ["adapted_protocol"],
        },
        "adaptations": [
            "Ansatz adaptation: FP64 NNBF backbone (frozen) + trainable complex output head (34 active params) vs LaQX's ACE/ace_peft.",
            "Precision adaptation: strict FP64/complex128 vs LaQX's use_x64 + tf32.",
            f"Time horizon and batch adaptation: T={args.t_end} ({n_steps} RK4 steps, exact endpoint alignment), n_samples={args.n_samples} vs LaQX's T=10 (5000 steps), batch=40960.",
            "Observable time definitions separated: endpoint_densities at endpoint_times [0..t_end]; stage_average_densities are RK4 (1,2,2,1)/6 stage averages over each committed interval stage_average_intervals [t_k, t_{k+1}].",
        ],
        "hamiltonian": {
            "convention": "spinless fermions, site = 6*x + y, t=1, alpha=1/4 y-hop Peierls exp(2 pi i alpha x), V=2, OBC",
            "lattice": "8x6 OBC (48 sites), N=4 polarized fermions",
            "hilbert_dim": dim,
            "edges_sha256": sha256(json.dumps(edges).encode()).hexdigest(),
            "prep_hv": -4.0,
            "evol_hv": 0.0,
            "observable": "per-site density <n_i>",
            "observable_time_definitions": {
                "endpoint_densities": "evaluated at committed RK4 endpoints (endpoint_times)",
                "stage_average_densities": "RK4 (1,2,2,1)/6 weighted stage average over each step interval (stage_average_intervals / stage_average_midpoints)",
                "step_proj_res": "evaluated at stage 0 (step start) of each committed step ending at endpoint_times[k]",
                "final_max_site_density_err_vs_ed": "max_i |<n_i>(t_end) - <n_i>_ED(t_end)| at the final aligned endpoint",
                "trajectory_max_site_density_err_vs_ed": "max_{t in endpoint_times, i} |<n_i>(t) - <n_i>_ED(t)| across all aligned endpoints",
            },
        },
        "initial_state": {
            "prep": f"{args.prep_steps} MinSR VMC steps on hv=-4 pinning (samples={args.prep_samples})",
            "prep_energies_first_last": [prep_energies[0], prep_energies[-1]]
            if prep_energies
            else [],
            "all_param_names": init_all_param_names,
            "active_param_names": init_active_param_names,
            "all_params_sha256": init_all_params_sha256,
            "active_params_sha256": init_active_params_sha256,
            "normalized_amplitudes_sha256": z0_hash,
            "frozen_backbone_verified_bit_exact": frozen_intact,
        },
        "tdvp_manifest": tdvp.manifest(),
        "summary": {
            "n_steps": n_steps,
            "t_end": tdvp.time,
            "requested_t_end": args.t_end,
            "endpoint_aligned": abs(tdvp.time - args.t_end) <= 1e-12,
            "mc_seconds": mc_seconds,
            "mean_step_seconds": float(np.mean(step_seconds)) if step_seconds else 0.0,
            "rhs_evals": tdvp.total_rhs_evals,
            "active_parameters": tdvp.layout.n_parameters,
            "frozen_parameters": sum(p.numel() for p in frozen_before.values()),
            "n0_initial": float(endpoint_arr[0, 0]),
            "n0_final": float(endpoint_arr[-1, 0]),
            "total_particle_number_final": float(endpoint_arr[-1].sum()),
            "max_projection_residual": float(np.max(proj_res)),
            "ed_seconds": ed_seconds,
            "final_max_site_density_err_vs_ed": None
            if ed_densities is None
            else float(np.max(np.abs(endpoint_arr[-1] - ed_densities[-1]))),
            "trajectory_max_site_density_err_vs_ed": None
            if ed_densities is None
            else float(np.max(np.abs(endpoint_arr - ed_densities))),
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None,
        },
        "unverified_items": [
            "Original LaQX ACE/ace_peft checkpoint and cross-framework parity not executed.",
            "Original full T=10.0 (5000 RK4 steps) at batch=40960 not executed in Phase 1; pass --t-end 10.0 --n-samples 40960 on multi-GPU allocation to run.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    payload = {
        "endpoint_times": endpoint_times_arr,
        "endpoint_densities": endpoint_arr,
        "endpoint_energies": np.asarray(endpoint_energies, dtype=np.float64),
        "stage_average_intervals": stage_avg_intervals_arr,
        "stage_average_midpoints": stage_avg_midpoints_arr,
        "stage_average_densities": stage_avg_arr,
        "step_proj_res": np.asarray(proj_res, dtype=np.float64),
        "init_all_params": init_all_params_np,
        "init_active_params": init_active_params_np,
    }
    if z0_np is not None:
        payload["z0"] = z0_np
    if ed_densities is not None:
        payload["ed_densities"] = ed_densities
    np.savez(args.output_dir / "trajectory.npz", **payload)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
