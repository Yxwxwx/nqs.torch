"""Fe2S2 CAS(30e, 20o) S=Ms=0 admission preflight (shape_ready -> input_ready -> pilot_ready)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    estimate_nwo_reference_memory_bytes,
)
from nqs_torch.sampler import ExcitationRankMeasure
from tools.validation.nwo_phase0.common import atomic_write_json
from tools.validation.nwo_phase1.prepare import save_reference_and_anchor

from .cases import (
    build_case_spin_heads,
    build_fe2s2_hamiltonian_from_fcidump,
    load_case_bundle,
)
from .runner import Phase2NWOTrainer, compute_phase2_pilot_scales

DEFAULT_FCIDUMP = Path(
    "/home/Yxwxwx/code/nqs.torch/runs/local-energy/cpp-source/benchmark/fe2s2/inputs/FE2S2.FCIDUMP"
)
DOWNSHIFT_LADDER = (0.0, 0.05, 0.15, 0.30, 0.60, 1.00)


def fe2s2_active_pattern() -> tuple[int, ...]:
    """Physical Li-Chan Fe2S2 10-unpaired-electron pattern:
    - 10 singly occupied Fe 3d orbitals: {2,3,4,5,6} (Fe1) and {13,14,15,16,17} (Fe2)
    - 10 doubly occupied S 3p ligand orbitals: {0,1,7,8,9,10,11,12,18,19}
    """
    fe_3d = {2, 3, 4, 5, 6, 13, 14, 15, 16, 17}
    return tuple(1 if i in fe_3d else 2 for i in range(20))


def run_fe2s2_preflight(
    fcidump_path: Path,
    out_dir: Path,
    *,
    run_pilot: bool = True,
    pilot_attempts: int = 20,
    reuse_prepared: bool = False,
    width: int = 32,
    sets: int = 2,
    memory_budget_mib: int = 8192,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter()

    if reuse_prepared and (out_dir / "manifest.json").exists():
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        spec_tmp, _, H, ref, anchor, _ = load_case_bundle(out_dir, device="cpu")
        fci_info = {
            "sha256": manifest["fcidump_sha256"],
            "det0_diag_Eh": manifest["det0_diag_Eh"],
            "dimension": manifest["dimensions"]["dimension_ms0"],
        }
        chosen_s = float(manifest["initial_downshift_Eh"])
        t_ref_s = float(manifest["timings_s"]["reference_build_s"])
        rhf_row = spec_tmp.rhf_row
    else:
        H, h1, g2, ecore, fci_info = build_fe2s2_hamiltonian_from_fcidump(fcidump_path)
        expected_det0 = -107.108439105777
        det0_err = abs(fci_info["det0_diag_Eh"] - expected_det0)
        if det0_err > 1e-8:
            raise RuntimeError(
                f"Fe2S2 det0 diagonal check failed: {fci_info['det0_diag_Eh']} vs {expected_det0}"
            )

        pat = fe2s2_active_pattern()
        mem_est = estimate_nwo_reference_memory_bytes(
            H.space, 252, 42, dtype=torch.float64, tile_size=16
        )
        print(
            f"[Fe2S2 preflight] det0={fci_info['det0_diag_Eh']:.12f} Eh (err={det0_err:.2e}), "
            f"dim_ms0={fci_info['dimension']:,}, mem_est_resident_ub={mem_est['resident_bytes_ub'] / (1024**2):.1f} MiB",
            flush=True,
        )

        t_ref0 = perf_counter()
        ref_dev = NWOReference.from_patterns(
            H,
            [pat],
            two_s=0,
            memory_budget_bytes=memory_budget_mib * 1024 * 1024,
            tile_size=16,
            device=dev,
        )
        t_ref_s = perf_counter() - t_ref0
        assert ref_dev.n_core_rows == 252 and ref_dev.p == 42, (
            f"Expected (252, 42), got ({ref_dev.n_core_rows}, {ref_dev.p})"
        )

        ref_cpu = ref_dev.to("cpu")
        chosen_s = None
        block0 = None
        anchor = None
        for s_val in DOWNSHIFT_LADDER:
            cand_blk_cpu = ref_cpu.initial(n_roots=3, downshift=s_val, version=0)
            try:
                cand_anc = NWOAnalyticAnchor.build(
                    H, ref_dev, cand_blk_cpu.to(dev), min_denom_tol=1e-4
                )
                chosen_s = s_val
                block0 = cand_blk_cpu
                anchor = cand_anc.to("cpu")
                break
            except ValueError as exc:
                print(f"  [Fe2S2] downshift={s_val} rejected: {exc}", flush=True)
        ref = ref_cpu
        if anchor is None or block0 is None:
            raise RuntimeError(f"All downshifts failed for Fe2S2: {DOWNSHIFT_LADDER}")

        np.savez(
            out_dir / "input.npz",
            h1e=h1,
            g2e=g2,
            ecore=np.float64(ecore),
            nelec=np.array([15, 15], dtype=np.int64),
            two_s=np.int64(0),
            ncas=np.int64(20),
            ncore=np.int64(0),
        )
        save_reference_and_anchor(ref, anchor, out_dir)
        rhf_row = tuple([3] * 15 + [0] * 5)
        manifest = {
            "schema": "nwo.phase2.input_manifest.v1",
            "case_id": "Fe20",
            "ncas": 20,
            "ncore": 0,
            "nelec": [15, 15],
            "two_s": 0,
            "n_roots": 3,
            "n_guard": 2,
            "rhf_row": list(rhf_row),
            "representation": "hole",
            "spin_tree": [5, 5, 0],
            "non_enumerative_required": True,
            "fcidump_sha256": fci_info["sha256"],
            "det0_diag_Eh": fci_info["det0_diag_Eh"],
            "ecore_Eh": ecore,
            "hamiltonian_digest": ref.hamiltonian_digest,
            "reference_digest": ref.digest,
            "block0_digest": block0.digest,
            "anchor_digest": anchor.digest,
            "initial_downshift_Eh": chosen_s,
            "dimensions": {
                "dimension_ms0": fci_info["dimension"],
                "n_core_rows": ref.n_core_rows,
                "p": ref.p,
                "n_ht_rows": ref.n_support_rows,
                "ht_table_mib": float(ref.HT.numel() * 8 / (1024**2)),
                "n_anchor_rows": anchor.n_support_rows,
            },
            "anchor_metadata": anchor.metadata(),
            "timings_s": {"reference_build_s": t_ref_s},
        }
        atomic_write_json(out_dir / "manifest.json", manifest)

    # Verify multi-reference full-support sampler (d=0, 1 included; core zeroed without resampling).
    pol_test = ExcitationRankMeasure(
        rhf_row=rhf_row,
        n_outer=256,
        core_rows=ref.core_rows.cpu(),
        include_core=True,
        rank_start=0,
        zero_core_in_random_ranks=True,
    )
    bat_test, meta_test = pol_test.draw_with_metadata(H.space, 42, device="cpu")
    ranks_present = sorted({int(r) for r in meta_test["ranks"].tolist() if r >= 0})

    report: dict[str, Any] = {
        "shape_ready": True,
        "input_ready": True,
        "pilot_ready": False,
        "fcidump_info": fci_info,
        "reference_dims": manifest["dimensions"],
        "initial_downshift_Eh": chosen_s,
        "min_anchor_denom_Eh": float(anchor.min_denominator),
        "reference_build_s": t_ref_s,
        "sampler_ranks_covered": ranks_present,
        "sampler_random_core_hits": int(meta_test["n_random_core_hits"]),
    }

    if run_pilot:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        spec, _, H_p, ref_p, anc_p, blk0_p = load_case_bundle(out_dir, device=dev)
        fam = build_case_spin_heads(H_p.space, spec, 11, width=width, sets=sets, device=dev)
        n_params = sum(p.numel() for p in fam.parameters())
        ell, p_norms, _ = compute_phase2_pilot_scales(
            spec, ref_p, anc_p, fam, seed=11, n_outer_pilot=128, device=dev
        )
        trainer = Phase2NWOTrainer(
            spec,
            H_p,
            ref_p,
            blk0_p,
            fam,
            ell,
            p_norms,
            seed=11,
            anchor=anc_p,
            train_outer=256,
            audit_outer=512,
            action_method="semistochastic",
            threshold=0.05,
            train_weak_draws=64,
            audit_weak_draws=128,
            step_check_period=5,
            refresh_period=max(10, pilot_attempts // 2),
            refresh_groups=2,
            device=dev,
        )
        t_p0 = perf_counter()
        step_times = []
        refreshes = []
        for att in range(1, pilot_attempts + 1):
            rec = trainer.step()
            step_times.append(rec.seconds)
            rf = trainer.maybe_refresh(total_attempts=pilot_attempts)
            if rf.get("triggered"):
                refreshes.append(rf)
        # Checkpoint save + reload + 1-step deterministic replay check.
        ckpt_p = out_dir / "pilot_ckpt.pt"
        trainer.save_checkpoint(ckpt_p, width=width, sets=sets)
        rec_a = trainer.step()
        trainer.load_checkpoint(ckpt_p)
        rec_b = trainer.step()
        replay_diff = abs(rec_a.loss - rec_b.loss) + abs(
            rec_a.realized_displacement - rec_b.realized_displacement
        )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            peak_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024**2))
            peak_res = float(torch.cuda.max_memory_reserved(dev) / (1024**2))
        else:
            peak_alloc = peak_res = 0.0

        report["pilot_ready"] = bool(replay_diff < 1e-12 and trainer.accepted_steps > 0)
        report["pilot"] = {
            "device": str(dev),
            "n_params_total": int(n_params),
            "attempts": pilot_attempts,
            "accepted": trainer.accepted_steps,
            "rejected": trainer.rejected_steps,
            "median_step_s": float(np.median(step_times)),
            "total_pilot_s": perf_counter() - t_p0,
            "refreshes": refreshes,
            "checkpoint_replay_diff": float(replay_diff),
            "peak_memory_mib": {"allocated": peak_alloc, "reserved": peak_res},
        }

    report["total_seconds"] = perf_counter() - t0
    atomic_write_json(out_dir / "preflight_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fcidump", type=Path, default=DEFAULT_FCIDUMP)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/nwo_phase2/Fe20"))
    parser.add_argument("--no-pilot", action="store_true")
    parser.add_argument("--reuse-prepared", action="store_true")
    parser.add_argument("--pilot-attempts", type=int, default=20)
    args = parser.parse_args()
    run_fe2s2_preflight(
        args.fcidump,
        args.out_dir,
        run_pilot=not args.no_pilot,
        pilot_attempts=args.pilot_attempts,
        reuse_prepared=args.reuse_prepared,
    )


if __name__ == "__main__":
    main()
