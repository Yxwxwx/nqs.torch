"""Standalone Phase 2 NWO example: preconditioned block-Jacobi amplitude MinSR,
self-consistent UV Ritz refresh, 4-component Hansen-Hurwitz mixture with lagged residual table,
bounded AnchorActionCache, and batched unbiased A/B/C audit with U_C screen.

Usage (requires optional PySCF for integral extraction only):
    uv run --no-sync python examples/nwo_phase2.py --case W9 --steps 20
    uv run --no-sync python examples/nwo_phase2.py --case W12 --steps 20
    uv run --no-sync python examples/nwo_phase2.py --case W23 --steps 10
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
    match_refreshed_uv,
    pattern_mean_diagonal,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    build_nwo_tangent_operator,
    eval_scaled_amplitudes,
    nwo_block_jacobi_metric_and_pullback,
    nwo_design_memory_bytes,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExcitationRankMeasure, LaggedResidualTable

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
    parser.add_argument("--refresh-at", type=int, default=5)
    parser.add_argument("--train-outer", type=int, default=256)
    parser.add_argument("--audit-outer", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter()
    H, n = build_h2o_hamiltonian(args.case)
    _, _, n_core, p = CASES[args.case]

    mem = estimate_nwo_reference_memory_bytes(H.space, n_core, p, dtype=torch.float64)
    print(
        f"[NWO Phase 2 {args.case}] dim={H.space.index.dimension:,}, core={n_core}, p={p}, "
        f"resident_ub={mem['resident_bytes_ub'] / (1024**2):.1f} MiB",
        flush=True,
    )

    rhf_pat = [2] * 4 + [0] * (n - 4)
    patterns = [tuple(rhf_pat)]
    for i in range(4):
        for a in range(4, n):
            pat = rhf_pat.copy()
            pat[i] = 1
            pat[a] = 1
            patterns.append(tuple(pat))

    ref = NWOReference.from_patterns(H, patterns, two_s=0, tile_size=32, device="cpu").to(dev)
    block = ref.initial(n_roots=4, downshift=0.0, version=0)
    anchor = NWOAnalyticAnchor.build(H, ref, block, min_denom_tol=1e-4)
    rhf_row = tuple([3] * 4 + [0] * (n - 4))
    anc_cache = AnchorActionCache.from_anchor(ref, anchor, pivot_row=rhf_row, device=dev)

    heads = []
    for k in range(4):
        torch.manual_seed(args.seed * 1009 + k * 97 + 17)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                two_sz=0,
                hidden_sizes=(32,),
                n_orbital_sets=3,
                dtype=torch.float64,
                device=dev,
            )
        )
    family = StateCollection(heads)
    q_family = QProjectedFamily(family, ref)
    head_models = [StateCollection([family.state_view(i)]) for i in range(4)]
    head_layouts = [RealParameterLayout(m) for m in head_models]
    full_layout = RealParameterLayout(family)
    optimizer = torch.optim.SGD(family.parameters(), lr=1.0)

    anc_tables = anchor.build_rank_anchor_tables(H.space, rhf_row, ranks=(0, 1, 2, 3, 4))
    lag_table = LaggedResidualTable(
        rhf_row, max_entries_per_rank=2048, decay=0.85, ranks=(0, 1, 2, 3, 4)
    )

    def make_train_policy(blk):
        return ExcitationRankMeasure(
            rhf_row=rhf_row,
            n_outer=args.train_outer,
            core_rows=ref.core_rows.cpu(),
            include_core=False,
            rank_start=0,
            anchor_tables=anc_tables,
            source_tables=blk.build_rank_source_tables(rhf_row, ranks=(0, 1, 2, 3, 4)),
            lagged_tables=lag_table.build_tables(),
            mixture_weights=(0.20, 0.35, 0.25, 0.20),
            zero_core_in_random_ranks=True,
        )

    audit_pol = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=args.audit_outer,
        core_rows=ref.core_rows.cpu(),
        include_core=True,
        rank_start=0,
        anchor_tables=anc_tables,
        zero_core_in_random_ranks=True,
    )

    # Two-pilot log_scales so ||F_i|| ~ 0.1 ||Z^0_i||
    train_pol = make_train_policy(block)
    with torch.no_grad():
        p_bat = train_pol.draw(H.space, args.seed + 7, device=dev)
        p_w = (-p_bat.log_measure).exp()
        p_raw = eval_scaled_amplitudes(q_family, p_bat.configurations, 0.0)
        raw_n = (p_w[:, None] * (p_raw * p_raw)).sum(dim=0).sqrt().clamp(min=1e-14)
        z0_n = torch.linalg.vector_norm(anchor.values, dim=0).clamp(min=1e-14)
        log_scales = (raw_n / (0.1 * z0_n)).log().detach()

    edge_rng = torch.Generator(device=dev).manual_seed(args.seed + 101)
    for step_idx in range(1, args.steps + 1):
        bat = train_pol.draw(H.space, args.seed * 1000 + step_idx, device=dev)
        x = bat.configurations
        w = (-bat.log_measure).exp()
        outside = (~ref.is_core_mask(x)) & (w > 0.0)
        V_t = block.effective_V()

        with torch.no_grad():
            f_x = eval_scaled_amplitudes(q_family, x, log_scales)
            hf = apply_operator(
                H,
                q_family,
                x,
                log_scale=log_scales.reshape(1, -1),
                chunk_size=1024,
                method="semistochastic",
                threshold=args.threshold,
                n_draws=args.draws,
                generator=edge_rng,
            )
            z_x = anchor.lookup(H.space, x) + f_x
            hz0_x, _ = anc_cache.evaluate(
                H,
                anchor.keys,
                anchor.values,
                x,
                hamiltonian_digest=ref.hamiltonian_digest,
                anchor_digest=anchor.digest,
            )
            hz_x = hz0_x + hf
            y_state = z_x @ V_t
            hy_state = hz_x @ V_t
            r_eq = (block.source(x) + hy_state - y_state * block.sigma[None, :]).masked_fill(
                ~outside[:, None], 0.0
            )
            bar_d = pattern_mean_diagonal(H, x)
            diag_pre = torch.where(
                outside[:, None], bar_d[:, None] - block.sigma[None, :], torch.ones_like(r_eq)
            )
            metric_m, pullback_g = nwo_block_jacobi_metric_and_pullback(r_eq, diag_pre, block.V)

        dirs = []
        dz_cols = []
        for i in range(4):
            des, tgt, sm_i, _ = build_nwo_preconditioned_design_and_target(
                head_models[i],
                x,
                w,
                outside,
                log_scales[i : i + 1],
                head_layouts[i],
                metric_col=metric_m[:, i],
                pullback_col=pullback_g[:, i],
                space=H.space,
                deduplicate_centers=True,
                chunk_size=64,
            )
            force = des.T @ tgt
            ridge = max(1e-12, 0.002 * float((des * des).sum().item()) / 256.0)
            tang = build_nwo_tangent_operator(
                des,
                layout=head_layouts[i],
                parallel=SampleParallel(),
                residual_shape=(des.shape[0], 1),
                complex_residual=False,
                design_peak_bytes=nwo_design_memory_bytes(
                    max(1, des.shape[0]), 1, head_layouts[i].n_parameters, is_complex=False
                ),
            )
            sol = solve_natural_gradient(
                MinSR(diag_shift=ridge),
                force=force,
                tangent=tang,
                target=tgt,
                parallel=SampleParallel(),
            )
            dz_cols.append(
                unpreconditioned_tangent_change(des, sol.direction, sm_i, is_complex=False)
            )
            dirs.append(sol.direction)
        full_dir = torch.cat(dirs, dim=0)
        dy_w = torch.stack(dz_cols, dim=1) @ V_t
        dy_norm = float(torch.linalg.vector_norm(dy_w).item())
        y_norm = float((w[:, None] * (y_state * y_state)).sum().sqrt().item())
        eta = min(
            args.lr,
            1.2 / max(float(torch.linalg.vector_norm(full_dir).item()), 1e-12),
            0.33 * max(y_norm, 1e-6) / max(dy_norm, 1e-12),
        )

        optimizer.zero_grad(set_to_none=True)
        apply_direction(optimizer, full_layout.parameters, full_layout.unflatten(eta * full_dir))
        lag_table.update(H.space, x, (r_eq * r_eq).sum(dim=1).detach(), outside_mask=outside)
        if step_idx % 5 == 0:
            train_pol = make_train_policy(block)

        if step_idx == args.refresh_at:
            pa1 = [audit_pol.draw(H.space, 4000 + g, device=dev) for g in range(2)]
            pa2 = [audit_pol.draw(H.space, 4100 + g, device=dev) for g in range(2)]
            pb = [audit_pol.draw(H.space, 4200 + g, device=dev) for g in range(2)]
            pc = [audit_pol.draw(H.space, 4300 + g, device=dev) for g in range(2)]
            rf_aud = audit_nwo_abc(
                H,
                reference=ref,
                states=family,
                log_scales=log_scales,
                n_roots=4,
                panels_a1=pa1,
                panels_a2=pa2,
                panels_b=pb,
                panels_c=pc,
                anchor=anchor,
                anchor_cache=anc_cache,
                batched_panels=True,
                action_method="semistochastic",
                threshold=args.threshold,
                n_draws=args.draws,
                generators={
                    "A1": edge_rng,
                    "A2": edge_rng,
                    "B": edge_rng,
                    "C_edges": edge_rng,
                    "C_edges_2": torch.Generator(device=dev).manual_seed(args.seed + 202),
                },
            )
            if rf_aud["status"] == "ok" and rf_aud.get("coefficients") is not None:
                c_t = torch.from_numpy(rf_aud["coefficients"]).to(device=dev, dtype=torch.float64)
                u_m, v_m, perm, _, _, _, ok, _ = match_refreshed_uv(
                    block.U, c_t[: ref.p, :], c_t[ref.p :, :]
                )
                if ok:
                    e_m = torch.tensor(
                        [rf_aud["B_energies_Eh"][i] for i in perm], dtype=torch.float64, device=dev
                    )
                    block = ref.from_ritz_update(
                        u_m, e_m, V=v_m, downshift=block.downshift, version=block.version + 1
                    )
                    train_pol = make_train_policy(block)
                    print(
                        f"  step {step_idx:3d}: UV refresh accepted (v={block.version})", flush=True
                    )

    # Final batched A/B/C audit with U_C screen.
    g1 = torch.Generator(device=dev).manual_seed(args.seed + 501)
    g2 = torch.Generator(device=dev).manual_seed(args.seed + 502)
    aud = audit_nwo_abc(
        H,
        reference=ref,
        states=family,
        log_scales=log_scales,
        n_roots=4,
        panels_a1=[audit_pol.draw(H.space, 6000 + g, device=dev) for g in range(4)],
        panels_a2=[audit_pol.draw(H.space, 6100 + g, device=dev) for g in range(4)],
        panels_b=[audit_pol.draw(H.space, 6200 + g, device=dev) for g in range(4)],
        panels_c=[audit_pol.draw(H.space, 6300 + g, device=dev) for g in range(8)],
        anchor=anchor,
        anchor_cache=anc_cache,
        batched_panels=True,
        action_method="semistochastic",
        threshold=args.threshold,
        n_draws=args.draws,
        generators={"A1": g1, "A2": g1, "B": g1, "C_edges": g1, "C_edges_2": g2},
    )
    print(
        f"[NWO Phase 2 {args.case}] status={aud['status']} U_C={aud.get('U_C_mEh')} mEh "
        f"B_E={aud.get('B_energies_Eh')} cache_hits={anc_cache.stats['cache_hits']} "
        f"elapsed={perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
