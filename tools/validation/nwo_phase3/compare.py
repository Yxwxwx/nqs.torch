"""Phase 3 paired statistical comparison (10,000-rep joint group bootstrap) and scorecard."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.validation.nwo_phase0.common import atomic_write_json


def _extract_arm_b_arrays(
    audit_payload: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    arm = audit_payload["arm"]
    res = audit_payload["result"]
    if arm == "nes":
        block = res
    else:
        block = res["primary"]
    if block.get("status") != "ok" or "B_group_numerators" not in block:
        raise ValueError(f"Unresolved audit for arm={arm}: {block.get('reason')}")
    nums = np.asarray(block["B_group_numerators"], dtype=np.float64)
    dens = np.asarray(block["B_group_denominators"], dtype=np.float64)
    return nums, dens, block


def paired_gap_bootstrap(
    nums_a: np.ndarray,
    dens_a: np.ndarray,
    nums_b: np.ndarray,
    dens_b: np.ndarray,
    ref_energies_Eh: np.ndarray,
    *,
    ref_gap_unc_mEh: float = 0.0,
    n_replicates: int = 10000,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Paired joint group bootstrap for d_gap(A) - d_gap(B) on shared B group indices.

    Positive ``diff = d_gap(A) - d_gap(B) > 0`` means arm B has smaller (better) max gap error.
    """
    if nums_a.shape != nums_b.shape or dens_a.shape != dens_b.shape:
        raise ValueError("Paired bootstrap requires matching [G_B, m] group arrays")
    g, m = nums_a.shape
    ref_e = np.asarray(ref_energies_Eh[:m], dtype=np.float64)
    ref_gaps = ref_e[1:] - ref_e[0]

    def _d_gap_mEh(n_sum: np.ndarray, d_sum: np.ndarray) -> np.ndarray:
        e = n_sum / d_sum
        gaps = e[..., 1:] - e[..., :1]
        return 1000.0 * np.max(np.abs(gaps - ref_gaps), axis=-1)

    point_a = float(_d_gap_mEh(nums_a.sum(axis=0), dens_a.sum(axis=0)))
    point_b = float(_d_gap_mEh(nums_b.sum(axis=0), dens_b.sum(axis=0)))
    point_diff = point_a - point_b

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, g, size=(int(n_replicates), g))
    na_boot = nums_a[idx].sum(axis=1)
    da_boot = dens_a[idx].sum(axis=1)
    nb_boot = nums_b[idx].sum(axis=1)
    db_boot = dens_b[idx].sum(axis=1)

    valid = (da_boot > 0.0).all(axis=1) & (db_boot > 0.0).all(axis=1)
    if not np.any(valid):
        return {"status": "unresolved", "reason": "nonpositive_bootstrap_denominator"}
    diffs = _d_gap_mEh(na_boot[valid], da_boot[valid]) - _d_gap_mEh(nb_boot[valid], db_boot[valid])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    cons_lo = float(lo - 2.0 * float(ref_gap_unc_mEh))
    return {
        "status": "ok",
        "d_gap_A_mEh": point_a,
        "d_gap_B_mEh": point_b,
        "point_diff_A_minus_B_mEh": point_diff,
        "ci95_lo_mEh": float(lo),
        "ci95_hi_mEh": float(hi),
        "conservative_lower_after_2x_ref_unc_mEh": cons_lo,
        "ref_gap_unc_mEh": float(ref_gap_unc_mEh),
        "n_replicates": int(n_replicates),
        "valid_replicates": int(np.sum(valid)),
    }


def build_scorecard(
    run_root: Path,
    *,
    seeds: list[int],
    arms: list[str] = ["sds", "full", "nes"],
    dmrg_ref_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Aggregate blind audits across seeds and arms, run paired bootstrap, write scorecard.csv."""
    out = out_dir or run_root
    out.mkdir(parents=True, exist_ok=True)

    ref_e: np.ndarray | None = None
    ref_gap_unc = 0.0
    dmrg_info = None
    if dmrg_ref_path is not None and dmrg_ref_path.exists():
        dmrg_info = json.loads(dmrg_ref_path.read_text(encoding="utf-8"))
        ref_e = np.asarray(dmrg_info["energies_Eh"][:3], dtype=np.float64)
        g_uncs = [
            float(v)
            for v in (dmrg_info.get("conservative_gap_uncertainty_mEh") or [])[1:3]
            if v is not None
        ]
        ref_gap_unc = max(g_uncs) if g_uncs else 0.0

    rows: list[dict[str, Any]] = []
    audits: dict[tuple[int, str], dict[str, Any]] = {}
    for seed in seeds:
        for arm in arms:
            p = run_root / f"seed_{seed}" / arm / "audit" / "audit.json"
            if not p.exists():
                rows.append({"seed": seed, "arm": arm, "status": "missing"})
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            audits[(seed, arm)] = data
            blk = data["result"] if arm == "nes" else data["result"]["primary"]
            e_b = blk.get("B_energies_Eh")
            gaps_b = blk.get("B_gaps_mEh")
            d_root = d_gap = None
            signed_gap_err = None
            if ref_e is not None and e_b is not None:
                ea = np.asarray(e_b[:3], dtype=np.float64)
                d_root = float(1000.0 * np.max(np.abs(ea - ref_e)))
                ga = ea[1:] - ea[0]
                gr = ref_e[1:] - ref_e[0]
                signed_gap_err = [float(1000.0 * v) for v in (ga - gr).tolist()]
                d_gap = float(np.max(np.abs(signed_gap_err)))
            c_res = blk.get("C_residual_mEh")
            max_res = None
            if isinstance(c_res, list) and all(v is not None for v in c_res):
                max_res = float(max(c_res))
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "status": blk.get("status"),
                    "reason": blk.get("reason"),
                    "E0_Eh": None if e_b is None else e_b[0],
                    "E1_Eh": None if e_b is None else e_b[1],
                    "E2_Eh": None if e_b is None else e_b[2],
                    "gap1_mEh": None if gaps_b is None else gaps_b[1],
                    "gap2_mEh": None if gaps_b is None else gaps_b[2],
                    "d_root_mEh": d_root,
                    "d_gap_mEh": d_gap,
                    "signed_gap_err_mEh": signed_gap_err,
                    "max_C_res_mEh": max_res,
                    "U_C_mEh": blk.get("U_C_mEh"),
                    "C_gate_pass": blk.get("C_gate_pass_bonferroni"),
                    "audit_seconds": data.get("audit_seconds"),
                }
            )

    paired_nes_vs_sds: dict[str, Any] = {}
    paired_full_vs_sds: dict[str, Any] = {}
    if ref_e is not None:
        for seed in seeds:
            if (seed, "nes") in audits and (seed, "sds") in audits:
                try:
                    na, da, _ = _extract_arm_b_arrays(audits[(seed, "nes")])
                    nb, db, _ = _extract_arm_b_arrays(audits[(seed, "sds")])
                    paired_nes_vs_sds[str(seed)] = paired_gap_bootstrap(
                        na, da, nb, db, ref_e, ref_gap_unc_mEh=ref_gap_unc, seed=7000 + seed
                    )
                except Exception as exc:
                    paired_nes_vs_sds[str(seed)] = {"status": "unresolved", "reason": str(exc)}
            if (seed, "full") in audits and (seed, "sds") in audits:
                try:
                    na, da, _ = _extract_arm_b_arrays(audits[(seed, "full")])
                    nb, db, _ = _extract_arm_b_arrays(audits[(seed, "sds")])
                    paired_full_vs_sds[str(seed)] = paired_gap_bootstrap(
                        na, da, nb, db, ref_e, ref_gap_unc_mEh=ref_gap_unc, seed=8000 + seed
                    )
                except Exception as exc:
                    paired_full_vs_sds[str(seed)] = {"status": "unresolved", "reason": str(exc)}

    csv_path = out / "scorecard.csv"
    fieldnames = [
        "seed",
        "arm",
        "status",
        "reason",
        "E0_Eh",
        "E1_Eh",
        "E2_Eh",
        "gap1_mEh",
        "gap2_mEh",
        "d_root_mEh",
        "d_gap_mEh",
        "max_C_res_mEh",
        "U_C_mEh",
        "C_gate_pass",
        "audit_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {
        "schema": "nwo.phase3.comparison.v1",
        "seeds": seeds,
        "arms": arms,
        "dmrg_available": ref_e is not None,
        "dmrg_ref_energies_Eh": None if ref_e is None else ref_e.tolist(),
        "dmrg_ref_gap_unc_mEh": ref_gap_unc,
        "rows": rows,
        "paired_NES_minus_SDS_d_gap": paired_nes_vs_sds,
        "paired_FullP_minus_SDS_d_gap": paired_full_vs_sds,
    }
    atomic_write_json(out / "comparison.json", summary)
    return summary
