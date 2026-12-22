"""Isolated CPU FCI judge for Phase 1 W9 and W12 ONLY (explicitly refuses W23)."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    pattern_mean_diagonal,
    solve_nwo_ritz_from_moments,
)
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.local_energy._one_hop import OneHop
from tools.validation.nwo_phase0.common import atomic_write_json, build_distinct_spin_heads

from .prepare import load_reference_and_anchor, load_water_hamiltonian


def compute_singlet_fci(npz_path: Path, n_roots: int = 4) -> dict[str, Any]:
    """Compute exact lowest S=0 singlet FCI roots via PySCF direct_spin1 with spin penalty."""
    from pyscf import fci

    with np.load(npz_path, allow_pickle=False) as d:
        h1e = np.ascontiguousarray(d["h1e"], dtype=np.float64)
        g2e = np.ascontiguousarray(d["g2e"], dtype=np.float64)
        ecore = float(d["ecore"])
        ncas = int(d["ncas"])
        nelec = tuple(int(v) for v in d["nelec"].tolist())
    if ncas > 14:
        raise RuntimeError(
            f"Refusing FCI on ncas={ncas} (W23 must remain strictly non-enumerative)"
        )

    t0 = perf_counter()
    solver = fci.direct_spin1.FCI()
    solver.spin = 0
    solver.nroots = n_roots + 2
    solver.conv_tol = 1e-13
    solver.max_cycle = 300
    solver = fci.addons.fix_spin_(solver, shift=0.5, ss=0.0)
    e_raw, ci_vecs = solver.kernel(h1e, g2e, ncas, nelec, ecore=ecore)
    e_arr = np.asarray(e_raw, dtype=np.float64)

    # Verify S^2 = 0 for all target roots.
    s2_vals = [float(fci.spin_op.spin_square0(v, ncas, nelec)[0]) for v in ci_vecs[: n_roots + 1]]
    if max(abs(v) for v in s2_vals[:n_roots]) > 1e-8:
        raise RuntimeError(f"FCI target roots not pure singlets: S^2={s2_vals[:n_roots]}")

    # Convert PySCF [Na_str, Nb_str] vectors to nqs.torch U1Fermi ranking order ONLY if needed for overlap.
    return {
        "ncas": ncas,
        "n_roots": n_roots,
        "fci_energies_Eh": [float(v) for v in e_arr[:n_roots].tolist()],
        "fci_gaps_mEh": [float(1e3 * (v - e_arr[0])) for v in e_arr[:n_roots].tolist()],
        "fci_boundary_gap_mEh": float(1e3 * (e_arr[n_roots] - e_arr[n_roots - 1])),
        "s2_values": s2_vals,
        "seconds": perf_counter() - t0,
    }


def evaluate_exact_subspace_w9_w12(
    case_dir: Path,
    *,
    fci_energies_Eh: np.ndarray,
    extra_columns_list: dict[str, torch.Tensor] | None = None,
    snapshot_path: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Exact full-space Ritz & residual audit on W9/W12 (explicitly forbids W23)."""
    H, meta = load_water_hamiltonian(case_dir / "input.npz")
    if meta["ncas"] > 14 or meta["dimension"] > 500_000:
        raise RuntimeError(f"Refusing full-space evaluation on dim={meta['dimension']:,}")
    dev = torch.device(device)
    ref, anchor = load_reference_and_anchor(case_dir, H.space, device=dev)
    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=dev))
    outside = ~ref.is_core_mask(all_x)
    op_ex = OneHop.build(H, all_x, torch.ones(dim, dtype=torch.float64, device=dev))
    T_all = ref.lookup_T(all_x)
    HT_all = ref.lookup_HT(all_x)
    fci_e = np.asarray(fci_energies_Eh, dtype=np.float64)
    fci_g = fci_e - fci_e[0]
    m = len(fci_e)

    def _score_ext(z_all: torch.Tensor) -> dict[str, Any]:
        with torch.no_grad():
            z_masked = z_all.masked_fill(~outside[:, None], 0.0)
            # Map all_x order to op_ex.states order (identical for ExactSum, verify via lookup if needed).
            zw, mhzw = op_ex.apply(z_masked, 0.0)
            hzw = -mhzw
            V = torch.cat((T_all, zw), dim=1) if z_masked.shape[1] > 0 else T_all
            HV = torch.cat((HT_all, hzw), dim=1) if z_masked.shape[1] > 0 else HT_all
            S = V.mH @ V
            K = V.mH @ HV
            L = HV.mH @ HV
            rd = solve_nwo_ritz_from_moments(S, K, L, p=ref.p, n_roots=m, rank_tol=1e-10)
        e = rd.energies.detach().cpu().numpy()
        res = rd.residuals.detach().cpu().numpy()
        return {
            "energies_Eh": [float(v) for v in e.tolist()],
            "gaps_mEh": [float(1e3 * (v - e[0])) for v in e.tolist()],
            "root_mEh": float(1e3 * np.max(np.abs(e - fci_e))),
            "gap_mEh": float(1e3 * np.max(np.abs((e - e[0]) - fci_g))),
            "res_mEh": float(1e3 * np.max(res)),
            "res_by_root_mEh": [float(1e3 * v) for v in res.tolist()],
            "effective_rank": int(rd.effective_rank),
        }

    # Zero-training baselines: [T], [T, Z^0], [T, R_0, C R_0], [T, Z^0, Z^1].
    z0_all = anchor.lookup(H.space, all_x)
    blk0 = ref.initial(n_roots=m, downshift=0.0)
    r0_all = blk0.source(all_x)
    _, mh_r0 = op_ex.apply(r0_all, 0.0)
    cr0_all = (-mh_r0).masked_fill(~outside[:, None], 0.0)
    _, mh_z0 = op_ex.apply(z0_all, 0.0)
    cz0_all = (-mh_z0).masked_fill(~outside[:, None], 0.0)
    res0_all = (r0_all + cz0_all - z0_all * anchor.sigma0[None, :]).masked_fill(
        ~outside[:, None], 0.0
    )
    bar_d_all = pattern_mean_diagonal(H, all_x)
    denom1 = (bar_d_all[:, None] - anchor.sigma0[None, :]).clamp(min=1e-6)
    z1_all = (-res0_all / denom1).masked_fill(~outside[:, None], 0.0)

    out: dict[str, Any] = {
        "T_only": _score_ext(torch.zeros((dim, 0), dtype=torch.float64, device=dev)),
        "T_Z0": _score_ext(z0_all),
        "T_R0_CR0": _score_ext(torch.cat((r0_all, cr0_all), dim=1)),
        "T_Z0_Z1": _score_ext(torch.cat((z0_all, z1_all), dim=1)),
    }

    if snapshot_path is not None:
        sd = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        fam = build_distinct_spin_heads(
            H.space, m, 0, width=int(sd["width"]), sets=int(sd["sets"]), device=dev
        )
        fam.load_state_dict(sd["model_state_dict"])
        fam.eval()
        ell = sd["log_scales"].to(device=dev, dtype=torch.float64)
        with torch.no_grad():
            f_all = torch.cat(
                [
                    eval_scaled_amplitudes(fam, all_x[s : s + 2048], ell)
                    for s in range(0, dim, 2048)
                ],
                dim=0,
            ).masked_fill(~outside[:, None], 0.0)
        has_anc = bool(sd.get("use_anchor", True))
        z_net = (z0_all + f_all) if has_anc else f_all
        out["snapshot_T_Z"] = _score_ext(z_net)
        if has_anc:
            out["snapshot_T_Z0_F"] = _score_ext(torch.cat((z0_all, f_all), dim=1))
        if "A_coefficients" in sd and sd["A_coefficients"] is not None:
            c_a = torch.as_tensor(sd["A_coefficients"], dtype=torch.float64, device=dev)
            with torch.no_grad():
                zw_n, mhzw_n = op_ex.apply(z_net, 0.0)
                V_n = torch.cat((T_all, zw_n), dim=1)
                HV_n = torch.cat((HT_all, -mhzw_n), dim=1)
                u_a = V_n @ c_a
                hu_a = HV_n @ c_a
                den = (u_a * u_a).sum(dim=0).clamp(min=1e-30)
                e_a = ((u_a * hu_a).sum(dim=0) / den).detach().cpu().numpy()
                r_a = (
                    (
                        torch.linalg.vector_norm(
                            hu_a - u_a * torch.from_numpy(e_a).to(dev)[None, :], dim=0
                        )
                        / den.sqrt()
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            out["snapshot_A_coeff_exact"] = {
                "energies_Eh": [float(v) for v in e_a.tolist()],
                "root_mEh": float(1e3 * np.max(np.abs(e_a - fci_e))),
                "gap_mEh": float(1e3 * np.max(np.abs((e_a - e_a[0]) - fci_g))),
                "res_mEh": float(1e3 * np.max(r_a)),
                "res_by_root_mEh": [float(1e3 * v) for v in r_a.tolist()],
            }

    if extra_columns_list:
        for name, col_t in extra_columns_list.items():
            out[name] = _score_ext(col_t.to(dev))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fci_res = compute_singlet_fci(args.case_dir / "input.npz", n_roots=4)
    print(
        f"[judge {args.case_dir.name}] FCI E={fci_res['fci_energies_Eh']} "
        f"gap45={fci_res['fci_boundary_gap_mEh']:.2f} mEh ({fci_res['seconds']:.2f}s)",
        flush=True,
    )
    sub_res = evaluate_exact_subspace_w9_w12(
        args.case_dir,
        fci_energies_Eh=np.asarray(fci_res["fci_energies_Eh"]),
        snapshot_path=args.snapshot,
        device="cpu",
    )
    for k, v in sub_res.items():
        print(
            f"  [{k:22s}] root={v['root_mEh']:6.2f} gap={v['gap_mEh']:6.2f} res={v['res_mEh']:6.2f} mEh",
            flush=True,
        )
    atomic_write_json(args.out, {"fci": fci_res, "subspaces": sub_res})


if __name__ == "__main__":
    main()
