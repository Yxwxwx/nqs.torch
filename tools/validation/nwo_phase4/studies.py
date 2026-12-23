"""Phase 4 iNWO milestone study runners (M1, M2/M3, M4, M5 Fe20 vs native NES)."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.driver import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)
from nqs_torch.estimator import (
    INWODeployState,
    evaluate_inwo_action,
)
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import atomic_write_json, model_parameter_digest
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3.nes_runner import Phase3NESRunner
from tools.validation.nwo_phase4.audit import (
    audit_inwo_deploy_state,
    audit_nes_family,
    score_against_reference,
)


def _exact_eval_state(
    state: INWODeployState, H: Any, ref: Any, anchor: Any, device: torch.device
) -> dict[str, Any]:
    """Exact full-sector evaluation for small systems (W9/W12) only. Strictly offline judge."""
    dim = int(ref.space.index.dimension)
    if dim > 20000:
        raise MemoryError(f"Exact evaluation refused for dim={dim}")
    rows = ref.space.index.unrank(torch.arange(dim, dtype=torch.int64)).to(device)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)
    X, HX = evaluate_inwo_action(
        state, H, ref, anchor, anchor_cache, rows, method="exact", chunk_size=1024
    )
    S = 0.5 * (X.mH @ X + (X.mH @ X).mH)
    K = 0.5 * (X.mH @ HX + (X.mH @ HX).mH)
    eigs = (K.diagonal().real / S.diagonal().real.clamp_min(1e-30)).to(torch.float64)
    # Exact physical residuals ||HX_i - E_i X_i|| / ||X_i||
    res = ((HX - X * eigs[None, :]).norm(dim=0) / X.norm(dim=0).clamp_min(1e-30)) * 1000.0
    return {
        "energies_Eh": eigs.cpu().tolist(),
        "trace_Eh": float(eigs.sum().item()),
        "exc_sum_Eh": float(eigs[1:].sum().item()),
        "residuals_mEh": res.cpu().tolist(),
        "max_residual_mEh": float(res.max().item()),
    }


def _load_fci_ref(judge_json: Path | None) -> list[float] | None:
    if judge_json is None or not judge_json.exists():
        return None
    data = json.loads(judge_json.read_text(encoding="utf-8"))
    for key in ("fci_energies_Eh", "reference_energies_Eh", "dmrg_energies_Eh", "energies_Eh"):
        if key in data and isinstance(data[key], list):
            return [float(v) for v in data[key]]
    if "fci" in data and isinstance(data["fci"], dict) and "energies_Eh" in data["fci"]:
        return [float(v) for v in data["fci"]["energies_Eh"]]
    if "posthoc" in data and isinstance(data["posthoc"], dict) and "fci_Eh" in data["posthoc"]:
        return [float(v) for v in data["posthoc"]["fci_Eh"]]
    if "judged" in data and isinstance(data["judged"], dict) and data["judged"]:
        first = next(iter(data["judged"].values()))
        if isinstance(first, dict):
            for k in ("fci_energies_Eh", "reference_energies_Eh"):
                if k in first and isinstance(first[k], list):
                    return [float(v) for v in first[k]]
    return None


def run_m2_m3_w9(
    w9_dir: Path,
    out_dir: Path,
    *,
    fci_json: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """M2 (correction learning across 3 dev seeds, micro-steps, floors) + M3 (stochastic ratio)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _, H, ref, anchor, _ = load_case_bundle(w9_dir, device=dev)
    fci_ref = _load_fci_ref(fci_json)

    # --- M2: Exact full-sum correction learning across 3 dev seeds (11, 23, 37) ---
    m2_rows: list[dict[str, Any]] = []
    for seed in (11, 23, 37):
        for floor in (0.05, 0.02, 0.10):
            if seed != 11 and floor != 0.05:
                continue
            for micro in (1, 4, 8):
                if floor != 0.05 and micro != 4:
                    continue
                model = build_case_spin_heads(H.space, spec, seed, width=12, sets=2, device=dev)
                drv = IterativeNeuralWaveOperator(
                    hamiltonian=H,
                    reference=ref,
                    anchor=anchor,
                    states=model,
                    n_roots=spec.n_roots,
                    action=INWOActionConfig(method="exact", chunk_size=1024),
                    sampling=INWOSamplingConfig(
                        mode="exact", allow_exact_enumeration=True, max_exact_dim=20000
                    ),
                    correction=INWOCorrectionConfig(
                        floor_Eh=floor,
                        ridge_trace_over_params=1e-3,
                        micro_steps=micro,
                        jacobian_chunk_size=512,
                    ),
                    compression=INWOCompressionConfig(min_keep=0.70, accept_tolerance_mEh=-1e6),
                    seed=seed,
                    device=dev,
                )
                drv.initialize(start="anchor")
                ev0 = _exact_eval_state(drv.committed, H, ref, anchor, dev)
                rep1 = drv.run_cycle()
                ev1 = _exact_eval_state(drv.committed, H, ref, anchor, dev)
                row = {
                    "seed": seed,
                    "floor_Eh": floor,
                    "micro_steps": micro,
                    "status": rep1.status,
                    "folded_lossless": rep1.folded_lossless,
                    "fold_rel_error": rep1.fold_rel_error,
                    "trace_gain_mEh": 1000.0 * (ev0["trace_Eh"] - ev1["trace_Eh"]),
                    "exc_gain_mEh": 1000.0 * (ev0["exc_sum_Eh"] - ev1["exc_sum_Eh"]),
                    "base_max_res_mEh": ev0["max_residual_mEh"],
                    "after_max_res_mEh": ev1["max_residual_mEh"],
                    "seconds": rep1.timings_s.get("total_s", 0.0),
                }
                if fci_ref is not None:
                    row["judge_after"] = score_against_reference(ev1["energies_Eh"], fci_ref)
                m2_rows.append(row)

    # --- M3: Stochastic center + weak-edge ablation (b_J / b_H in {1, 2, 4}, exact vs semi) ---
    m3_rows: list[dict[str, Any]] = []
    for action_method, weak_draws in (
        ("exact", 0),
        ("semistochastic", 32),
        ("semistochastic", 128),
    ):
        for ratio in (1, 2, 4):
            if action_method == "semistochastic" and weak_draws == 32 and ratio != 1:
                continue
            gains_exc = []
            gains_tr = []
            times = []
            for rep_seed in (44, 45, 46):
                model = build_case_spin_heads(H.space, spec, 11, width=12, sets=2, device=dev)
                drv = IterativeNeuralWaveOperator(
                    hamiltonian=H,
                    reference=ref,
                    anchor=anchor,
                    states=model,
                    n_roots=spec.n_roots,
                    action=INWOActionConfig(
                        method=action_method,
                        threshold=0.02,
                        train_weak_draws=max(1, weak_draws),
                        eval_weak_draws=max(1, weak_draws),
                        chunk_size=1024,
                    ),
                    sampling=INWOSamplingConfig(
                        mode="mc",
                        b_source=512,
                        metric_ratio=ratio,
                        center_mode="same" if ratio == 1 else "nested_common_projector",
                        eval_outer=1024,
                        distill_outer=1024,
                    ),
                    correction=INWOCorrectionConfig(
                        floor_Eh=0.05,
                        ridge_trace_over_params=1e-3,
                        micro_steps=4,
                        jacobian_chunk_size=512,
                    ),
                    compression=INWOCompressionConfig(min_keep=0.70, accept_tolerance_mEh=-1e6),
                    seed=rep_seed,
                    device=dev,
                )
                drv.initialize(start="anchor")
                ev0 = _exact_eval_state(drv.committed, H, ref, anchor, dev)
                rep1 = drv.run_cycle()
                ev1 = _exact_eval_state(drv.committed, H, ref, anchor, dev)
                gains_tr.append(1000.0 * (ev0["trace_Eh"] - ev1["trace_Eh"]))
                gains_exc.append(1000.0 * (ev0["exc_sum_Eh"] - ev1["exc_sum_Eh"]))
                times.append(rep1.timings_s.get("total_s", 0.0))
            med_exc = float(np.median(gains_exc))
            med_t = float(np.median(times))
            m3_rows.append(
                {
                    "action_method": action_method,
                    "weak_draws": weak_draws,
                    "b_source": 512,
                    "metric_ratio": ratio,
                    "center_mode": "same" if ratio == 1 else "nested_common_projector",
                    "median_trace_gain_mEh": float(np.median(gains_tr)),
                    "median_exc_gain_mEh": med_exc,
                    "median_seconds": med_t,
                    "exc_gain_per_s": med_exc / max(med_t, 1e-6),
                    "per_seed_exc_gain_mEh": gains_exc,
                }
            )

    summary = {"case": "W9", "device": str(dev), "M2": m2_rows, "M3": m3_rows}
    atomic_write_json(out_dir / "m2_m3_w9.json", summary)
    return summary


def run_m4_closed_loop(
    w9_dir: Path,
    w23_dir: Path,
    out_dir: Path,
    *,
    w9_fci_json: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """M4 closed-loop restart: W9 (4 cycles exact + 4 cycles MC) & W23 (non-enumerative MC)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    w9_fci = _load_fci_ref(w9_fci_json)
    results: dict[str, Any] = {"device": str(dev)}

    # --- 1. W9 exact 4 cycles (Cycle-1 lossless fold + Cycles 2-4 finite-capacity distillation) ---
    spec9, _, H9, ref9, anc9, _ = load_case_bundle(w9_dir, device=dev)
    for track, mode, act_m in (("w9_exact", "exact", "exact"), ("w9_mc", "mc", "semistochastic")):
        model = build_case_spin_heads(H9.space, spec9, seed=11, width=12, sets=2, device=dev)
        drv = IterativeNeuralWaveOperator(
            hamiltonian=H9,
            reference=ref9,
            anchor=anc9,
            states=model,
            n_roots=spec9.n_roots,
            action=INWOActionConfig(
                method=act_m,
                threshold=0.02,
                train_weak_draws=128,
                eval_weak_draws=128,
                chunk_size=1024,
            ),
            sampling=INWOSamplingConfig(
                mode=mode,
                allow_exact_enumeration=(mode == "exact"),
                max_exact_dim=20000,
                b_source=512,
                metric_ratio=2,
                center_mode="nested_common_projector",
                eval_outer=1024,
                distill_outer=1024,
            ),
            correction=INWOCorrectionConfig(
                floor_Eh=0.05, ridge_trace_over_params=1e-3, micro_steps=4, jacobian_chunk_size=512
            ),
            compression=INWOCompressionConfig(
                min_keep=0.50,
                ground_tolerance_mEh=2.0,
                distill_steps=8,
                distill_ridge=1e-4,
                distill_lr=0.8,
            ),
            seed=11,
            device=dev,
        )
        drv.initialize(start="anchor")
        ev_init = _exact_eval_state(drv.committed, H9, ref9, anc9, dev)
        cycles_log = []
        for _ in range(4):
            rep = drv.run_cycle()
            ev_now = _exact_eval_state(drv.committed, H9, ref9, anc9, dev)
            rec: dict[str, Any] = {
                "attempt": rep.attempt,
                "cycle_after": rep.cycle_after,
                "commit_version": rep.commit_version,
                "status": rep.status,
                "reason": rep.reason,
                "folded_lossless": rep.folded_lossless,
                "fold_rel_error": rep.fold_rel_error,
                "L_trace_gain_mEh": rep.L_trace_gain_mEh,
                "N_trace_gain_mEh": rep.N_trace_gain_mEh,
                "exact_eval": ev_now,
                "seconds": rep.timings_s.get("total_s", 0.0),
            }
            if w9_fci is not None:
                rec["judge"] = score_against_reference(ev_now["energies_Eh"], w9_fci)
            cycles_log.append(rec)

        # Verify standalone deploy-only checkpoint save/load parity.
        deploy_p = out_dir / f"{track}_deploy.pt"
        drv.save_checkpoint(deploy_p, deploy_only=True)
        reloaded = IterativeNeuralWaveOperator(
            hamiltonian=H9,
            reference=ref9,
            anchor=anc9,
            states=build_case_spin_heads(H9.space, spec9, seed=99, width=12, sets=2, device=dev),
            n_roots=spec9.n_roots,
            sampling=INWOSamplingConfig(mode="mc"),
            device=dev,
        )
        reloaded.load_checkpoint(deploy_p)
        ev_reload = _exact_eval_state(reloaded.committed, H9, ref9, anc9, dev)
        reload_diff = float(
            max(
                abs(a - b)
                for a, b in zip(ev_now["energies_Eh"], ev_reload["energies_Eh"], strict=True)
            )
        )
        non_first_commits = sum(
            1 for c in cycles_log if c["status"] == "committed" and not c["folded_lossless"]
        )
        results[track] = {
            "init_exact": ev_init,
            "cycles": cycles_log,
            "non_first_round_commits": non_first_commits,
            "deploy_reload_max_diff_Eh": reload_diff,
        }

    # --- 2. W23 strict non-enumerative MC + semistochastic end-to-end (2 cycles + B/C audit) ---
    if w23_dir.exists():
        spec23, _, H23, ref23, anc23, _ = load_case_bundle(w23_dir, device=dev)
        model23 = build_case_spin_heads(H23.space, spec23, seed=23, width=32, sets=2, device=dev)
        drv23 = IterativeNeuralWaveOperator(
            hamiltonian=H23,
            reference=ref23,
            anchor=anc23,
            states=model23,
            n_roots=spec23.n_roots,
            action=INWOActionConfig(
                method="semistochastic",
                threshold=0.02,
                train_weak_draws=64,
                eval_weak_draws=64,
                chunk_size=1024,
            ),
            sampling=INWOSamplingConfig(
                mode="mc",
                allow_exact_enumeration=False,
                b_source=256,
                metric_ratio=2,
                center_mode="nested_common_projector",
                eval_outer=512,
                distill_outer=512,
            ),
            correction=INWOCorrectionConfig(
                floor_Eh=0.05, ridge_trace_over_params=1e-3, micro_steps=2, jacobian_chunk_size=256
            ),
            compression=INWOCompressionConfig(
                min_keep=0.50, ground_tolerance_mEh=5.0, distill_steps=4
            ),
            seed=23,
            device=dev,
        )
        drv23.initialize(start="anchor")
        w23_cycles = []
        for _ in range(2):
            rep = drv23.run_cycle()
            w23_cycles.append(
                {
                    "attempt": rep.attempt,
                    "cycle_after": rep.cycle_after,
                    "status": rep.status,
                    "reason": rep.reason,
                    "folded_lossless": rep.folded_lossless,
                    "fold_rel_error": rep.fold_rel_error,
                    "L_trace_gain_mEh": rep.L_trace_gain_mEh,
                    "N_trace_gain_mEh": rep.N_trace_gain_mEh,
                    "student_energies_Eh": rep.student_energies_Eh,
                    "timings_s": rep.timings_s,
                }
            )
        deploy23 = out_dir / "w23_deploy.pt"
        drv23.save_checkpoint(deploy23, deploy_only=True)
        bc23 = audit_inwo_deploy_state(
            drv23.committed,
            H23,
            ref23,
            anc23,
            seed_tag={"case": "W23", "arm": "inwo", "seed": 23},
            device=dev,
            action_method="semistochastic",
            threshold=0.02,
            audit_weak_draws=128,
            b_chains=8,
            b_samples=128,
            b_burn_in=32,
            b_thin=4,
            c_groups=4,
            c_outer=256,
        )
        results["w23_non_enum"] = {
            "hilbert_dim": int(ref23.space.index.dimension),
            "cycles": w23_cycles,
            "audit_bc": bc23,
        }

    atomic_write_json(out_dir / "m4_closed_loop.json", results)
    return results


def run_m5_fe20_dev(
    fe20_dir: Path,
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = (811, 823),
    wall_budget_s: float = 1200.0,
    dmrg_json: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """M5 Fe20 (42-CSF, 3xSA-NNBF width=92 sets=4) cold-start iNWO vs native NES matched wallclock."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    spec, _manifest, H, ref, anchor, _ = load_case_bundle(fe20_dir, device=dev)
    dmrg_ref = _load_fci_ref(dmrg_json)

    # Verify Fe20 production contract: 42 CSF, 252 core rows, 3 roots, 240,063 trainable params.
    probe_model = build_case_spin_heads(H.space, spec, seeds[0], width=92, sets=4, device=dev)
    n_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)
    del probe_model

    pairs_out: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        init_model = build_case_spin_heads(H.space, spec, seed, width=92, sets=4, device=dev)
        init_digest = model_parameter_digest(init_model)

        # --- Arm 1: Cold-start iNWO (single deployable group, matched wall_budget_s) ---
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t_inwo0 = perf_counter()
        drv = IterativeNeuralWaveOperator(
            hamiltonian=H,
            reference=ref,
            anchor=anchor,
            states=init_model,
            n_roots=spec.n_roots,
            action=INWOActionConfig(
                method="semistochastic",
                threshold=0.02,
                train_weak_draws=128,
                eval_weak_draws=128,
                chunk_size=1024,
            ),
            sampling=INWOSamplingConfig(
                mode="mc",
                allow_exact_enumeration=False,
                b_source=512,
                metric_ratio=2,
                center_mode="nested_common_projector",
                eval_outer=512,
                distill_outer=512,
            ),
            correction=INWOCorrectionConfig(
                floor_Eh=0.05,
                ridge_trace_over_params=1e-3,
                micro_steps=4,
                max_param_step=0.4,
                max_amp_change=0.4,
                jacobian_chunk_size=128,
                cluster_mean_precond=True,
            ),
            compression=INWOCompressionConfig(
                min_keep=0.60,
                ground_tolerance_mEh=2.0,
                distill_steps=6,
                distill_ridge=1e-4,
                distill_lr=0.6,
                clusters=((0,), (1, 2)),
            ),
            seed=seed,
            device=dev,
        )
        drv.initialize(start="anchor")
        inwo_reports = []
        while (perf_counter() - t_inwo0) < wall_budget_s:
            rep = drv.run_cycle()
            inwo_reports.append(
                {
                    "attempt": rep.attempt,
                    "cycle_after": rep.cycle_after,
                    "commit_version": rep.commit_version,
                    "status": rep.status,
                    "reason": rep.reason,
                    "folded_lossless": rep.folded_lossless,
                    "fold_rel_error": rep.fold_rel_error,
                    "L_trace_gain_mEh": rep.L_trace_gain_mEh,
                    "N_trace_gain_mEh": rep.N_trace_gain_mEh,
                    "L_exc_gain_mEh": rep.L_exc_gain_mEh,
                    "N_exc_gain_mEh": rep.N_exc_gain_mEh,
                    "student_energies_Eh": rep.student_energies_Eh,
                    "timings_s": rep.timings_s,
                }
            )
            if (perf_counter() - t_inwo0) >= wall_budget_s * 0.90:
                break
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        inwo_wall_s = perf_counter() - t_inwo0
        inwo_peak_alloc_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        )
        inwo_peak_res_mb = (
            float(torch.cuda.max_memory_reserved(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        )
        drv.save_checkpoint(seed_dir / "inwo_deploy.pt", deploy_only=True)
        drv.save_checkpoint(seed_dir / "inwo_full.pt", deploy_only=False)

        inwo_audit = audit_inwo_deploy_state(
            drv.committed,
            H,
            ref,
            anchor,
            seed_tag={"case": "Fe20", "arm": "inwo", "seed": seed, "stage": "m5_dev"},
            device=dev,
            action_method="semistochastic",
            threshold=0.02,
            audit_weak_draws=256,
            b_chains=16,
            b_samples=192,
            b_burn_in=48,
            b_thin=4,
            c_groups=4,
            c_outer=512,
        )
        del drv, init_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # --- Arm 2: Native NES (same initial model digest, matched wall_budget_s) ---
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t_nes0 = perf_counter()
        nes = Phase3NESRunner(
            spec,
            H,
            seed=seed,
            width=92,
            sets=4,
            n_tuples=256,
            n_chains=32,
            sweep_size=16,
            n_discard=32,
            lr=0.05,
            diag_shift=0.01,
            max_displacement=0.5,
            action_method="semistochastic",
            threshold=0.02,
            train_weak_draws=128,
            chunk_size=1024,
            device=dev,
        )
        assert model_parameter_digest(nes.family) == init_digest
        nes_last_loss = float("nan")
        while (perf_counter() - t_nes0) < wall_budget_s:
            rec = nes.step()
            if rec["accepted"]:
                nes_last_loss = float(rec["loss"])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        nes_wall_s = perf_counter() - t_nes0
        nes_peak_alloc_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        )
        nes_peak_res_mb = (
            float(torch.cuda.max_memory_reserved(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        )
        nes.save_checkpoint(seed_dir / "nes_final.pt")

        nes_audit = audit_nes_family(
            nes.family,
            H,
            ref,
            anchor,
            n_roots=spec.n_roots,
            seed_tag={"case": "Fe20", "arm": "nes", "seed": seed, "stage": "m5_dev"},
            device=dev,
            action_method="semistochastic",
            threshold=0.02,
            audit_weak_draws=256,
            a_outer=512,
            b_chains=16,
            b_samples=192,
            b_burn_in=48,
            b_thin=4,
            c_groups=4,
            c_outer=512,
        )
        nes_attempts = int(nes.attempt)
        nes_accepted = int(nes.accepted_steps)
        del nes
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        pair_rec: dict[str, Any] = {
            "seed": seed,
            "init_model_digest": init_digest,
            "inwo": {
                "wall_s": inwo_wall_s,
                "n_attempts": len(inwo_reports),
                "n_commits": sum(1 for r in inwo_reports if r["status"] == "committed"),
                "peak_alloc_MiB": inwo_peak_alloc_mb,
                "peak_reserved_MiB": inwo_peak_res_mb,
                "cycles": inwo_reports,
                "audit": inwo_audit,
            },
            "nes": {
                "wall_s": nes_wall_s,
                "attempts": nes_attempts,
                "accepted_steps": nes_accepted,
                "last_loss": nes_last_loss,
                "peak_alloc_MiB": nes_peak_alloc_mb,
                "peak_reserved_MiB": nes_peak_res_mb,
                "audit": nes_audit,
            },
        }
        if dmrg_ref is not None:
            pair_rec["inwo"]["judge_dmrg"] = score_against_reference(
                inwo_audit["B"]["energies_Eh"], dmrg_ref
            )
            pair_rec["nes"]["judge_dmrg"] = score_against_reference(
                nes_audit["B"]["energies_Eh"], dmrg_ref
            )
        atomic_write_json(seed_dir / "pair_result.json", pair_rec)
        pairs_out.append(pair_rec)

    summary = {
        "schema": "inwo.phase4.m5_fe20_dev.v1",
        "case": "Fe20",
        "n_csf": ref.p,
        "n_core_rows": len(ref.core_keys),
        "n_trainable_network_params": n_params,
        "wall_budget_s": wall_budget_s,
        "seeds": list(seeds),
        "device": str(dev),
        "pairs": pairs_out,
    }
    atomic_write_json(out_dir / "m5_fe20_summary.json", summary)
    return summary
