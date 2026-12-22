"""Phase 3 small-molecule controls: W9/W12 exact blind judge + W9 NES positive control + W23 stress."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.linalg import eigh

from nqs_torch.estimator import (
    QProjectedFamily,
    build_sds_basis_map,
)
from nqs_torch.local_energy._one_hop import OneHop
from tools.validation.nwo_phase0.common import atomic_write_json
from tools.validation.nwo_phase1.judge import compute_singlet_fci
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle

from .nes_runner import Phase3NESRunner, run_nes_segment
from .prepare import estimate_anchor_kzz
from .runner import Phase3NWOTrainer, compute_phase3_pilot_scales, run_nwo_segment


def judge_water_split_checkpoint(
    input_dir: Path,
    checkpoint_path: Path,
    *,
    arm: str,
    seed: int,
    width: int = 32,
    sets: int = 3,
) -> dict[str, Any]:
    """Isolated CPU exact-FCI blind judge for W9/W12 checkpoints (NWO split modes or unmasked NES)."""
    spec, _, H, ref, anchor, _ = load_case_bundle(input_dir, device="cpu")
    if spec.non_enumerative_required or int(H.space.index.dimension) > 500_000:
        raise RuntimeError(f"Refusing full-space judge on {spec.case_id}")
    fci_info = compute_singlet_fci(input_dir / "input.npz", n_roots=spec.n_roots)
    ref_e = np.asarray(fci_info["fci_energies_Eh"][: spec.n_roots], dtype=np.float64)
    m = spec.n_roots
    dim = int(H.space.index.dimension)
    all_rows = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    op_ex = OneHop.build(H, all_rows, torch.ones(dim, dtype=torch.float64))

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    fam = build_case_spin_heads(
        H.space,
        spec,
        seed,
        width=int(ckpt.get("width", width)),
        sets=int(ckpt.get("sets", sets)),
        device="cpu",
    )
    fam.load_state_dict(ckpt["model_state_dict"])

    if arm == "nes":
        with torch.no_grad():
            logs = fam(all_rows).real.to(torch.float64)
            ell = torch.where(torch.isfinite(logs), logs, torch.full_like(logs, -1e9)).amax(dim=0)
            psi_t = fam.amplitude(all_rows, log_scale=ell.reshape(1, m))
            x_w, mhx_w = op_ex.apply(psi_t, 0.0)
            psi = x_w.numpy()
            h_psi = (-mhx_w).numpy()
        S = 0.5 * (psi.T @ psi + (psi.T @ psi).T)
        K = 0.5 * (psi.T @ h_psi + (psi.T @ h_psi).T)
        ev_s, vec_s = eigh(S)
        if ev_s[0] <= 1e-10 * ev_s[-1]:
            return {"status": "unresolved", "reason": "nes_rank_loss"}
        uw = vec_s / np.sqrt(ev_s)[None, :]
        ev, rot = eigh(0.5 * (uw.T @ K @ uw + (uw.T @ K @ uw).T))
        c = uw @ rot
        x = psi @ c
        hx = h_psi @ c
        res = hx - x * ev[None, :]
        de = 1000.0 * (ev[:m] - ref_e)
        return {
            "status": "ok",
            "arm": "nes",
            "seed": seed,
            "energies_Eh": ev[:m].tolist(),
            "root_err_mEh": float(np.max(np.abs(de))),
            "gap_err_mEh": float(np.max(np.abs(de[1:] - de[0]))),
            "max_res_mEh": float(1000.0 * np.max(np.linalg.norm(res[:, :m], axis=0))),
        }

    # NWO split exact evaluation across all 5 readout modes on the exact same frozen snapshot!
    q_fam = QProjectedFamily(fam, ref)
    ell = ckpt["log_scales"].to(dtype=torch.float64)
    with torch.no_grad():
        t_all = ref.lookup_T(all_rows)
        ht_all = ref.lookup_HT(all_rows)
        z0_all = anchor.lookup(H.space, all_rows)
        f_all = q_fam.amplitude(all_rows, log_scale=ell.reshape(1, m))
        ext_t = torch.cat((z0_all, f_all), dim=1)
        ew, mhew = op_ex.apply(ext_t, 0.0)
        V = torch.cat((t_all, ew), dim=1).numpy()
        HV = torch.cat((ht_all, -mhew), dim=1).numpy()
    S = 0.5 * (V.T @ V + (V.T @ V).T)
    K = 0.5 * (V.T @ HV + (V.T @ HV).T)
    a_evals, a_evecs = eigh(ref.A.numpy())

    out_modes: dict[str, Any] = {}
    for mode in ("anchor", "rigid", "full", "preliminary", "sds"):
        bm = build_sds_basis_map(S, K, a_evals, a_evecs, m=m, mode=mode)
        if bm.status != "ok" or bm.L is None:
            out_modes[mode] = {"status": bm.status, "reason": bm.reason}
            continue
        L = bm.L
        sp = 0.5 * (L.T @ S @ L + (L.T @ S @ L).T)
        kp = 0.5 * (L.T @ K @ L + (L.T @ K @ L).T)
        ev, vec = eigh(kp, sp)
        c_raw = L @ vec[:, :m]
        x = V @ c_raw
        hx = HV @ c_raw
        res = hx - x * ev[:m][None, :]
        de = 1000.0 * (ev[:m] - ref_e)
        out_modes[mode] = {
            "status": "ok",
            "dim": int(L.shape[1]),
            "energies_Eh": ev[:m].tolist(),
            "root_err_mEh": float(np.max(np.abs(de))),
            "gap_err_mEh": float(np.max(np.abs(de[1:] - de[0]))),
            "max_res_mEh": float(1000.0 * np.max(np.linalg.norm(res, axis=0))),
        }
    return {
        "status": "ok",
        "arm": arm,
        "seed": seed,
        "attempt": int(ckpt.get("attempt", 0)),
        "modes": out_modes,
    }


def run_water_controls(
    *,
    case_id: str,
    input_dir: Path,
    out_dir: Path,
    seeds: list[int],
    nwo_attempts: int = 120,
    nes_attempts: int = 600,
    run_nes: bool = True,
) -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, _, H, ref, anchor, block0 = load_case_bundle(input_dir, device=dev)
    kzz_path = input_dir / "anchor_kzz.json"
    if kzz_path.exists():
        kzz = json.loads(kzz_path.read_text(encoding="utf-8"))
    else:
        kzz = estimate_anchor_kzz(H, spec, ref, anchor, n_groups=4, n_outer=1024, device=dev)
        atomic_write_json(kzz_path, kzz)

    results: dict[str, Any] = {"case_id": case_id, "seeds": seeds, "runs": {}}
    for seed in seeds:
        for arm in ("sds", "full"):
            for target in ("galerkin", "unit"):
                if arm == "full" and target == "unit":
                    continue
                tag = f"{arm}_{target}_s{seed}"
                sub = out_dir / tag
                fam = build_case_spin_heads(H.space, spec, seed, width=32, sets=3, device=dev)
                ell, _, _ = compute_phase3_pilot_scales(
                    spec, ref, anchor, fam, seed=seed, device=dev
                )
                tr = Phase3NWOTrainer(
                    spec,
                    H,
                    ref,
                    anchor,
                    block0,
                    fam,
                    ell,
                    arm=arm,
                    seed=seed,
                    anchor_kzz=kzz,
                    target=target,
                    train_outer=512,
                    action_method="semistochastic",
                    threshold=0.02,
                    train_weak_draws=128,
                    lr=0.2,
                    refresh_period=40,
                    refresh_groups=4,
                    refresh_outer=512,
                    device=dev,
                )
                seg = run_nwo_segment(
                    tr,
                    out_dir=sub,
                    total_attempts=nwo_attempts,
                    save_attempts=(0, nwo_attempts),
                    width=32,
                    sets=3,
                )
                results["runs"][tag] = seg

        if run_nes and case_id == "W9":
            tag = f"nes_s{seed}"
            sub = out_dir / tag
            nes = Phase3NESRunner(
                spec,
                H,
                seed=seed,
                width=32,
                sets=3,
                n_tuples=128,
                n_chains=32,
                sweep_size=16,
                n_discard=32,
                lr=0.05,
                diag_shift=0.01,
                action_method="semistochastic",
                threshold=0.02,
                train_weak_draws=128,
                device=dev,
            )
            seg = run_nes_segment(
                nes,
                out_dir=sub,
                total_attempts=nes_attempts,
                save_attempts=(0, nes_attempts),
            )
            results["runs"][tag] = seg

    atomic_write_json(out_dir / "water_controls_train.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--case", choices=["W9", "W12", "W23"], required=True)
    p_run.add_argument("--input-dir", type=Path, required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    p_run.add_argument("--nwo-attempts", type=int, default=120)
    p_run.add_argument("--nes-attempts", type=int, default=600)
    p_run.add_argument("--no-nes", action="store_true")

    p_j = sub.add_parser("judge")
    p_j.add_argument("--input-dir", type=Path, required=True)
    p_j.add_argument("--run-dir", type=Path, required=True)
    p_j.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        res = run_water_controls(
            case_id=args.case,
            input_dir=args.input_dir,
            out_dir=args.out_dir,
            seeds=args.seeds,
            nwo_attempts=args.nwo_attempts,
            nes_attempts=args.nes_attempts,
            run_nes=not args.no_nes,
        )
        print(json.dumps({"case": args.case, "n_runs": len(res["runs"])}, indent=2), flush=True)
    else:
        meta = json.loads((args.run_dir / "water_controls_train.json").read_text(encoding="utf-8"))
        judged: dict[str, Any] = {"case_id": meta["case_id"], "judged": {}}
        for tag, info in meta["runs"].items():
            arm = info["arm"]
            seed = int(info["seed"])
            ckpt_p = args.run_dir / tag / "final_checkpoint.pt"
            if ckpt_p.exists():
                judged["judged"][tag] = judge_water_split_checkpoint(
                    args.input_dir, ckpt_p, arm=arm, seed=seed
                )
        atomic_write_json(args.out, judged)
        print(json.dumps(judged, indent=2), flush=True)


if __name__ == "__main__":
    main()
