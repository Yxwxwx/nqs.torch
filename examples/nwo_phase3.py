"""Standalone Phase 3 NWO example: separated exterior columns [T, Z^0, F],
SDS-inspired one-shot internal back-substitution [Phi, Z^0, F, Theta],
anchor Galerkin training target Y_tr = Z^0 @ a + F, pattern-mean preconditioned
amplitude MinSR, and unified split-column A/B/C audit across all readout modes.

Usage (requires optional PySCF for integral extraction only):
    uv run --no-sync python examples/nwo_phase3.py --case W9 --steps 10
    uv run --no-sync python examples/nwo_phase3.py --case W12 --steps 10
"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    anchor_exact_gram_and_b_overlap,
    audit_nwo_split_abc,
    pattern_mean_diagonal,
    solve_anchor_galerkin,
)
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._nwo import (
    build_nwo_preconditioned_design_and_target,
    nwo_block_jacobi_metric_and_pullback,
    unpreconditioned_tangent_change,
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion
from nqs_torch.sampler import ExcitationRankMeasure

CASES = {
    "W9": ("6-31g", 9),
    "W12": ("6-31g", 12),
}


def build_h2o_hamiltonian(case_id: str):
    """Extract canonical RHF integrals for H2O (frozen O 1s, CAS(8e, n)) via PySCF."""
    from pyscf import ao2mo, gto, mcscf, scf

    basis, n = CASES[case_id]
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


def cis_patterns(n_orb: int) -> list[tuple[int, ...]]:
    pats = [tuple([2] * 4 + [0] * (n_orb - 4))]
    for hole in range(4):
        for part in range(4, n_orb):
            p = [2] * 4 + [0] * (n_orb - 4)
            p[hole] = 1
            p[part] = 1
            pats.append(tuple(p))
    return pats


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
    m = 4
    rhf_row = tuple([3] * 4 + [0] * (n - 4))
    ref = NWOReference.from_patterns(H, cis_patterns(n), two_s=0, tile_size=32, device=dev)
    blk = ref.initial(n_roots=m, downshift=0.0, version=0)
    anc = NWOAnalyticAnchor.build(H, ref, blk, min_denom_tol=1e-4)

    tree = Couple(Spin(4), Spin(4), 0)
    plan = prepare_spin_expansion(
        tree.slots, two_s=0, two_sz=0, spin_tree=tree, decomposition="fourier"
    )
    heads = []
    for k in range(m):
        torch.manual_seed(args.seed * 1009 + k * 97 + 17)
        heads.append(
            SpinAdaptedNNBF(
                H.space,
                two_s=0,
                two_sz=0,
                spin_tree=tree,
                spin_expansion=plan,
                decomposition=plan.decomposition,
                representation="electron",
                hidden_sizes=(24,),
                n_orbital_sets=2,
                dtype=torch.float64,
                device=dev,
            )
        )
    family = StateCollection(heads)
    q_fam = QProjectedFamily(family, ref)
    layouts = [RealParameterLayout(h) for h in heads]

    anc_tables = anc.build_rank_anchor_tables(ref.space, rhf_row, ranks=tuple(range(9)))
    train_pol = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=args.train_outer,
        core_rows=ref.core_rows.cpu(),
        include_core=False,
        rank_start=0,
        zero_core_in_random_ranks=True,
        uniform_floor=0.2,
        anchor_tables=anc_tables,
    )
    audit_pol = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=args.audit_outer,
        core_rows=ref.core_rows.cpu(),
        include_core=True,
        rank_start=0,
        zero_core_in_random_ranks=True,
        uniform_floor=0.2,
        anchor_tables=anc_tables,
    )
    cache = AnchorActionCache(
        hamiltonian_digest=ref.hamiltonian_digest,
        anchor_digest=anc.digest,
        n_roots=m,
        dtype=anc.dtype,
        max_entries=65536,
    )

    # Estimate frozen log_scales so ||F_i|| ~= 0.1 * ||Z0_i||, and solve anchor Galerkin a_mat.
    z0_norms = torch.linalg.vector_norm(anc.values, dim=0).to(torch.float64).clamp(min=1e-12)
    with torch.no_grad():
        p_bat = train_pol.draw(ref.space, args.seed + 1, device=dev)
        w_p = (-p_bat.log_measure.to(torch.float64)).exp()
        logs_p = family(p_bat.configurations).real.to(torch.float64)
        ell0 = torch.where(torch.isfinite(logs_p), logs_p, torch.full_like(logs_p, -1e9)).amax(
            dim=0
        )
        f_p = q_fam.amplitude(p_bat.configurations, log_scale=ell0.reshape(1, m))
        f_n = (w_p[:, None] * (f_p**2)).sum(dim=0).clamp(min=1e-30).sqrt()
        ell = (ell0 + torch.log(f_n / (0.1 * z0_norms))).detach()

        # Shifted pilot K_zz for anchor Galerkin target Y_tr = Z^0 @ a + F.
        s_zz_t, z0_b_t = anchor_exact_gram_and_b_overlap(ref, anc)
        c_shift = float(anc.sigma0.mean().item())
        z0_p = anc.lookup(ref.space, p_bat.configurations)
        hz0_p, _ = cache.evaluate(
            H,
            anc.keys,
            anc.values,
            p_bat.configurations,
            hamiltonian_digest=ref.hamiltonian_digest,
            anchor_digest=anc.digest,
        )
        k_zz = (w_p[:, None] * z0_p).T @ (hz0_p - c_shift * z0_p) + c_shift * s_zz_t
        a_np, _ = solve_anchor_galerkin(s_zz_t, k_zz, z0_b_t, blk.U, blk.sigma)
        a_mat = (
            torch.eye(m, dtype=blk.dtype, device=dev)
            if a_np is None
            else torch.from_numpy(a_np).to(device=dev, dtype=blk.dtype)
        )

    gen = torch.Generator(device=dev).manual_seed(args.seed + 100)
    for step in range(1, args.steps + 1):
        bat = train_pol.draw(ref.space, args.seed * 100 + step, device=dev)
        x = bat.configurations
        w = (-bat.log_measure.to(torch.float64)).exp()
        outside = ~ref.is_core_mask(x)
        with torch.no_grad():
            f_x = q_fam.amplitude(x, log_scale=ell.reshape(1, m))
            z0_x = anc.lookup(ref.space, x)
            hz0_x, _ = cache.evaluate(
                H,
                anc.keys,
                anc.values,
                x,
                hamiltonian_digest=ref.hamiltonian_digest,
                anchor_digest=anc.digest,
            )
            hf_x = apply_operator(
                H,
                q_fam,
                x,
                log_scale=ell.reshape(1, m),
                method="semistochastic",
                threshold=args.threshold,
                n_draws=args.draws,
                generator=gen,
            )
            y_tr = z0_x @ a_mat + f_x
            hy_tr = hz0_x @ a_mat + hf_x
            res = (blk.source(x) + hy_tr - y_tr * blk.sigma[None, :]).masked_fill(
                ~outside[:, None], 0.0
            )
            diag_pre = pattern_mean_diagonal(H, x)[:, None] - blk.sigma[None, :]
            metric, pullback = nwo_block_jacobi_metric_and_pullback(res, diag_pre, None)

        for a_idx in range(m):
            x_pre, t_pre, sqrt_m, _ = build_nwo_preconditioned_design_and_target(
                heads[a_idx],
                x,
                w,
                outside,
                ell[a_idx],
                layouts[a_idx],
                metric_col=metric[:, a_idx],
                pullback_col=pullback[:, a_idx],
                space=ref.space,
                deduplicate_centers=True,
            )
            lam = max(1e-12, 0.002 * float((x_pre * x_pre).sum().item()) / 256.0)
            g_dual = x_pre @ x_pre.T
            g_dual.diagonal().add_(lam)
            d_a = x_pre.T @ torch.linalg.solve(g_dual, t_pre)
            step_a = args.lr * d_a
            tan_n = float(
                torch.linalg.vector_norm(
                    unpreconditioned_tangent_change(x_pre, step_a, sqrt_m, is_complex=False)
                ).item()
            )
            y_n = float(
                (w * (y_tr[:, a_idx] ** 2))
                .masked_fill(~outside, 0.0)
                .sum()
                .clamp(min=1e-12)
                .sqrt()
                .item()
            )
            if tan_n / y_n > 0.33:
                step_a = step_a * (0.33 * y_n / tan_n)
            with torch.no_grad():
                new_p = layouts[a_idx].pack_parameters() - step_a
                for p_t, v_t in zip(
                    layouts[a_idx].parameters, layouts[a_idx].unflatten(new_p), strict=True
                ):
                    p_t.copy_(v_t)

    # Unified split-column A/B/C audit comparing anchor, rigid, full, preliminary, and sds modes!
    def _draw_group(tag: int, count: int):
        return [
            audit_pol.draw(ref.space, args.seed * 10000 + tag * 100 + g, device=dev)
            for g in range(count)
        ]

    gens = {
        r: torch.Generator(device=dev).manual_seed(args.seed * 5000 + i)
        for i, r in enumerate(
            ("M", "M_repeat", "A1", "A1_repeat", "A2", "B", "C_edges", "C_edges_2")
        )
    }
    aud = audit_nwo_split_abc(
        H,
        reference=ref,
        anchor=anc,
        states=family,
        log_scales=ell,
        n_roots=m,
        panels_m=_draw_group(1, 4),
        panels_m_repeat=_draw_group(2, 4),
        panels_a1=_draw_group(3, 4),
        panels_a1_repeat=_draw_group(4, 4),
        panels_a2=_draw_group(5, 4),
        panels_b=_draw_group(6, 6),
        panels_c=_draw_group(7, 8),
        primary_mode="sds",
        holdout_a2_groups=2,
        anchor_cache=cache,
        action_method="semistochastic",
        threshold=args.threshold,
        n_draws=args.draws,
        generators=gens,
    )
    print(
        f"[NWO Phase 3 {args.case}] {args.steps} steps + split audit done in {perf_counter() - t0:.1f}s"
    )
    for md, rep in aud["modes"].items():
        e_str = [round(v, 5) for v in (rep.get("B_energies_Eh") or [])]
        r_str = [None if v is None else round(v, 1) for v in (rep.get("C_residual_mEh") or [])]
        print(f"  mode={md:11s} status={rep['status']:10s} B_E={e_str} C_res_mEh={r_str}")


if __name__ == "__main__":
    main()
