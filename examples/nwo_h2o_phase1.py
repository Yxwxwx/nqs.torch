"""Standalone Phase 1 NWO example: H2O four lowest singlets with frozen Z^0 + SA-NNBF,
excitation-rank MC, semistochastic edges, amplitude MinSR, and unbiased A1/A2/B/C audit.

Usage (requires optional PySCF for integral extraction only):
    uv run --no-sync python examples/nwo_h2o_phase1.py --case W9 --steps 20
    uv run --no-sync python examples/nwo_h2o_phase1.py --case W12 --steps 20
    uv run --no-sync python examples/nwo_h2o_phase1.py --case W23 --steps 10
"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver._loop import apply_direction
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    audit_nwo_abc,
    estimate_nwo_reference_memory_bytes,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_design_matrix,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_design_memory_bytes,
    realify_residual,
)
from nqs_torch.local_energy import anchor_action_on_rows, apply_operator
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExcitationRankMeasure

CASES = {
    "W9": ("6-31g", 9, 41, 21),
    "W12": ("6-31g", 12, 65, 33),
    "W23": ("cc-pvdz", 23, 153, 77),
}


def build_h2o_hamiltonian(case_id: str):
    """Extract canonical RHF integrals for H2O (frozen O 1s, CAS(8e, n)) via PySCF."""
    from pyscf import ao2mo, gto, mcscf, scf

    basis, n, _, _ = CASES[case_id]
    half = np.deg2rad(104.5 / 2.0)
    x_h, z_h = 0.958 * np.sin(half), 0.958 * np.cos(half)
    mol = gto.M(
        atom=[("O", (0.0, 0.0, 0.0)), ("H", (x_h, 0.0, z_h)), ("H", (-x_h, 0.0, z_h))],
        basis=basis,
        spin=0,
        unit="Angstrom",
        symmetry=False,
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    cas = mcscf.CASCI(mf, ncas=n, nelecas=(4, 4))
    cas.ncore = 1
    h1e, ecore = cas.get_h1eff(mf.mo_coeff)
    g2e = ao2mo.restore(1, cas.get_h2eff(mf.mo_coeff), n)
    h1e = 0.5 * (h1e + h1e.T)
    g2e = 0.5 * (g2e + g2e.transpose(2, 3, 0, 1))

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(8, 0))
    return driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=float(ecore)), n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=list(CASES), default="W9")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--train-outer", type=int, default=256)
    parser.add_argument("--audit-outer", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter()
    H, n = build_h2o_hamiltonian(args.case)
    _, _, n_core, p = CASES[args.case]

    # 1. Pre-check memory, build spin-complete T (RHF + singles), v=0 block, and frozen anchor Z^0.
    mem = estimate_nwo_reference_memory_bytes(H.space, n_core, p, dtype=torch.float64)
    print(
        f"[{args.case}] dim={H.space.index.dimension:,} core={n_core} p={p} "
        f"ref_peak_ub={mem['peak_bytes_ub'] / (1024**2):.1f} MiB"
    )
    rhf_pat = [2] * 4 + [0] * (n - 4)
    patterns = [tuple(rhf_pat)] + [
        tuple(1 if k in (i, a) else rhf_pat[k] for k in range(n))
        for i in range(4)
        for a in range(4, n)
    ]
    ref = NWOReference.from_patterns(H, patterns, two_s=0, tile_size=32, device=dev)
    block = ref.initial(n_roots=4, downshift=0.0, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, block, min_denom_tol=1e-4)

    # 2. Four disjoint SpinAdaptedNNBF(1, 32, 3) heads, scaled so initial ||F_i|| ~ 0.1 ||Z^0_i||.
    heads = []
    for k in range(4):
        torch.manual_seed(args.seed + 1000 * k)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                hidden_sizes=(32,),
                n_orbital_sets=3,
                dtype=torch.float64,
                device=dev,
            )
        )
    family = StateCollection(heads)
    q_family = QProjectedFamily(family, ref)
    rhf_row = tuple([3] * 4 + [0] * (n - 4))
    anc_tables = anchor.build_rank_anchor_tables(H.space, rhf_row, ranks=(2, 3))
    train_policy = ExcitationRankMeasure(
        rhf_row=rhf_row, n_outer=args.train_outer, include_core=False, anchor_tables=anc_tables
    )
    audit_policy = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=args.audit_outer,
        core_rows=ref.core_rows.cpu(),
        include_core=True,
        anchor_tables=anc_tables,
    )

    bat_p = train_policy.draw(H.space, args.seed + 1, device=dev)
    w_p = (-bat_p.log_measure).exp()
    with torch.no_grad():
        raw_n = (
            (w_p[:, None] * eval_scaled_amplitudes(q_family, bat_p.configurations, 0.0) ** 2)
            .sum(0)
            .sqrt()
        )
        z0_n = torch.linalg.vector_norm(anchor.values, dim=0)
        ell = (raw_n.clamp(min=1e-14) / (0.1 * z0_n.clamp(min=1e-14))).log().detach()

    # 3. Shared-panel per-head uncentered amplitude MinSR with semistochastic edges.
    layout = RealParameterLayout(family)
    head_models = [StateCollection([family.state_view(i)]) for i in range(4)]
    head_layouts = [RealParameterLayout(hm) for hm in head_models]
    opt = torch.optim.SGD(family.parameters(), lr=1.0)
    edge_rng = torch.Generator(device=dev).manual_seed(args.seed + 77)

    for step in range(1, args.steps + 1):
        bat = train_policy.draw(H.space, args.seed + 100 + step, device=dev)
        x = bat.configurations
        w = (-bat.log_measure).exp()
        sqrt_w = w.sqrt()
        outside = ~ref.is_core_mask(x)
        with torch.no_grad():
            f_x = eval_scaled_amplitudes(q_family, x, ell)
            hf = apply_operator(
                H,
                q_family,
                x,
                log_scale=ell.reshape(1, -1),
                method="semistochastic",
                threshold=args.threshold,
                n_draws=args.draws,
                generator=edge_rng,
            )
            z_x = anchor.lookup(H.space, x) + f_x
            hz_x = anchor_action_on_rows(H, anchor.keys, anchor.values, x)[0] + hf
            zw, hzw = z_x * sqrt_w[:, None], hz_x * sqrt_w[:, None]
            rw = block.source(x) * sqrt_w[:, None]
            y_all = (hzw - zw * block.sigma[None, :] + rw).masked_fill(~outside[:, None], 0.0)
            loss = float((zw * (0.5 * (hzw - zw * block.sigma[None, :]) + rw)).sum().item())

        dirs = []
        for i in range(4):
            y_i = realify_residual(y_all[:, i : i + 1])
            X_i = build_nwo_design_matrix(
                head_models[i], x, sqrt_w, outside, ell[i : i + 1], head_layouts[i], n_columns=1
            )
            g_i = X_i.T @ y_i
            lam = max(1e-12, 0.002 * float((X_i * X_i).sum().item()) / 256.0)
            tang = build_nwo_tangent_operator(
                X_i,
                layout=head_layouts[i],
                parallel=SampleParallel(),
                residual_shape=(len(x), 1),
                complex_residual=False,
                design_peak_bytes=nwo_design_memory_bytes(
                    len(x), 1, head_layouts[i].n_parameters, is_complex=False
                ),
            )
            sol = solve_natural_gradient(MinSR(diag_shift=lam), force=g_i, tangent=tang, target=y_i)
            dirs.append(sol.direction)
            tang.release_cache()

        g_dir = torch.cat(dirs, dim=0)
        eta = min(args.lr, 1.2 / max(float(torch.linalg.vector_norm(g_dir).item()), 1e-12))
        opt.zero_grad(set_to_none=True)
        apply_direction(opt, layout.parameters, layout.unflatten(eta * g_dir))
        if step in (1, args.steps):
            print(f"  step={step:3d} loss={loss:+.5f} eta={eta:.3f}")

    # 4. Unbiased A1/A2/B/C audit (independent panels and dual weak-edge replicas on C).
    pa1 = [audit_policy.draw(H.space, args.seed + 1000 + g, device=dev) for g in range(4)]
    pa2 = [audit_policy.draw(H.space, args.seed + 2000 + g, device=dev) for g in range(4)]
    pb = [audit_policy.draw(H.space, args.seed + 3000 + g, device=dev) for g in range(8)]
    pc = [audit_policy.draw(H.space, args.seed + 4000 + g, device=dev) for g in range(8)]
    aud = audit_nwo_abc(
        H,
        reference=ref,
        states=family,
        log_scales=ell,
        n_roots=4,
        panels_a1=pa1,
        panels_a2=pa2,
        panels_b=pb,
        panels_c=pc,
        anchor=anchor,
        action_method="semistochastic",
        threshold=args.threshold,
        n_draws=args.draws,
        generators={
            k: torch.Generator(device=dev).manual_seed(args.seed + 5000 + idx)
            for idx, k in enumerate(("A1", "A2", "B", "C_edges"))
        },
        n_guard=2,
    )
    print(
        f"[{args.case} ABC audit] status={aud['status']} "
        f"B_E={aud.get('B_energies_Eh')} C_res_mEh={aud.get('C_residual_mEh')} "
        f"elapsed={perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
