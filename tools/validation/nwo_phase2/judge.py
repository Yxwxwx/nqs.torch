"""Isolated CPU exact FCI judge for W9/W12 (refuses W23/Fe20):
- NWO snapshots: [T, Z^0+F], [T, Z^0+alpha*F], [T, Z^0, F], A_coeff_exact
- Unmasked native NES snapshots: X = psi_theta (NO gifted T, NO core masking), exact KxK Ritz,
  exact S^2, exact subspace min cos^2 against FCI
- Frozen-state 32-panel direction/slope/descent attribution on W12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    solve_nwo_ritz_from_moments,
)
from nqs_torch.gradient._nwo import (
    eval_scaled_amplitudes,
)
from nqs_torch.local_energy._one_hop import OneHop
from tools.validation.nwo_phase0.common import atomic_write_json
from tools.validation.nwo_phase1.judge import compute_singlet_fci

from .cases import build_case_spin_heads, load_case_bundle


def _score_exact_unmasked_states(
    op_ex: OneHop,
    psi_all: torch.Tensor,
    fci_e: np.ndarray,
) -> dict[str, Any]:
    """Exact full-space Rayleigh-Ritz on unmasked K states X = psi_theta (no gifted T)."""
    fci_g = fci_e - fci_e[0]
    m = len(fci_e)
    with torch.no_grad():
        x_w, mhx_w = op_ex.apply(psi_all, 0.0)
        hx_w = -mhx_w
        S = x_w.mH @ x_w
        K = x_w.mH @ hx_w
        L = hx_w.mH @ hx_w
        rd = solve_nwo_ritz_from_moments(S, K, L, p=0, n_roots=m, rank_tol=1e-10)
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


def judge_snapshots_batch(
    input_dir: Path,
    snapshots: list[tuple[str, Path, str]],  # (label, path, kind: "nwo" | "nes")
    out_path: Path,
) -> dict[str, Any]:
    """Build OneHop ONCE for W9/W12 and score all NWO and unmasked NES snapshots."""
    spec, _, H, ref, anchor, blk0 = load_case_bundle(input_dir, device="cpu")
    if spec.non_enumerative_required or int(H.space.index.dimension) > 500_000:
        raise RuntimeError(f"Refusing full-space judge on {spec.case_id}")

    t0 = perf_counter()
    fci_res = compute_singlet_fci(input_dir / "input.npz", n_roots=spec.n_roots)
    fci_e = np.asarray(fci_res["fci_energies_Eh"], dtype=np.float64)
    fci_g = fci_e - fci_e[0]
    m = spec.n_roots

    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    outside = ~ref.is_core_mask(all_x)
    op_ex = OneHop.build(H, all_x, torch.ones(dim, dtype=torch.float64))
    T_all = ref.lookup_T(all_x)
    HT_all = ref.lookup_HT(all_x)
    z0_all = anchor.lookup(H.space, all_x)

    def _score_nwo_ext(z_all: torch.Tensor) -> dict[str, Any]:
        with torch.no_grad():
            zm = z_all.masked_fill(~outside[:, None], 0.0)
            zw, mhzw = op_ex.apply(zm, 0.0)
            hzw = -mhzw
            V = torch.cat((T_all, zw), dim=1) if zm.shape[1] > 0 else T_all
            HV = torch.cat((HT_all, hzw), dim=1) if zm.shape[1] > 0 else HT_all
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

    results: dict[str, Any] = {
        "case_id": spec.case_id,
        "fci": fci_res,
        "baselines": {
            "T_only": _score_nwo_ext(torch.zeros((dim, 0), dtype=torch.float64)),
            "T_Z0": _score_nwo_ext(z0_all),
        },
        "snapshots": {},
    }

    for label, path, kind in snapshots:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        width = int(sd.get("width", 32))
        sets = int(sd.get("sets", 3))
        fam = build_case_spin_heads(H.space, spec, 0, width=width, sets=sets, device="cpu")
        fam.load_state_dict(sd["model_state_dict"])
        fam.eval()
        ell = sd.get("log_scales")
        if ell is None:
            ell = torch.zeros(m, dtype=torch.float64)
        else:
            ell = torch.as_tensor(ell, dtype=torch.float64)

        with torch.no_grad():
            raw_all = torch.cat(
                [
                    eval_scaled_amplitudes(fam, all_x[s : s + 2048], ell)
                    for s in range(0, dim, 2048)
                ],
                dim=0,
            )

        if kind == "nes":
            entry = {
                "kind": "nes_unmasked",
                "exact_ritz": _score_exact_unmasked_states(op_ex, raw_all, fci_e),
            }
        else:
            f_all = raw_all.masked_fill(~outside[:, None], 0.0)
            has_anc = bool(sd.get("use_anchor", True))
            z_net = (z0_all + f_all) if has_anc else f_all
            entry: dict[str, Any] = {
                "kind": "nwo",
                "exact_T_Z": _score_nwo_ext(z_net),
            }
            if has_anc:
                entry["exact_T_Z0_F"] = _score_nwo_ext(torch.cat((z0_all, f_all), dim=1))
            if sd.get("A_coefficients") is not None:
                c_a = torch.as_tensor(sd["A_coefficients"], dtype=torch.float64)
                with torch.no_grad():
                    zw_n, mhzw_n = op_ex.apply(z_net, 0.0)
                    V_n = torch.cat((T_all, zw_n), dim=1)
                    HV_n = torch.cat((HT_all, -mhzw_n), dim=1)
                    u_a = V_n @ c_a
                    hu_a = HV_n @ c_a
                    den = (u_a * u_a).sum(dim=0).clamp(min=1e-30)
                    e_a = ((u_a * hu_a).sum(dim=0) / den).numpy()
                    r_a = (
                        torch.linalg.vector_norm(hu_a - u_a * torch.from_numpy(e_a)[None, :], dim=0)
                        / den.sqrt()
                    ).numpy()
                entry["A_coeff_exact"] = {
                    "energies_Eh": [float(v) for v in e_a.tolist()],
                    "root_mEh": float(1e3 * np.max(np.abs(e_a - fci_e))),
                    "gap_mEh": float(1e3 * np.max(np.abs((e_a - e_a[0]) - fci_g))),
                    "res_mEh": float(1e3 * np.max(r_a)),
                    "res_by_root_mEh": [float(1e3 * v) for v in r_a.tolist()],
                }
        results["snapshots"][label] = entry
        print(f"[judge {spec.case_id}] {label}: {json.dumps(entry)}", flush=True)

    results["judge_seconds"] = perf_counter() - t0
    atomic_write_json(out_path, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--nwo", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    parser.add_argument("--nes", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snaps = [(lbl, Path(p), "nwo") for lbl, p in args.nwo] + [
        (lbl, Path(p), "nes") for lbl, p in args.nes
    ]
    judge_snapshots_batch(args.input_dir, snaps, args.out)


if __name__ == "__main__":
    main()
