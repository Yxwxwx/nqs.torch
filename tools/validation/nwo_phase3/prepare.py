"""Phase 3 pure input preparation (Fe20, W9, W12, W23) and anchor K_zz estimation.

Strictly separates data preparation from training/pilot runs. Reuses Phase 2
``cases.py`` and ``fe_preflight.py`` without modifying historical manifests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    anchor_exact_gram_and_b_overlap,
    estimate_nwo_reference_memory_bytes,
)
from nqs_torch.local_energy import AnchorActionCache, anchor_action_on_rows
from tools.validation.nwo_phase0.common import atomic_write_json, stream_seed
from tools.validation.nwo_phase1.prepare import save_reference_and_anchor
from tools.validation.nwo_phase2.cases import (
    CaseSpec,
    build_fe2s2_hamiltonian_from_fcidump,
    load_case_bundle,
)
from tools.validation.nwo_phase2.fe_preflight import (
    DEFAULT_FCIDUMP,
    DOWNSHIFT_LADDER,
    fe2s2_active_pattern,
)


def estimate_anchor_kzz(
    H,
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    n_groups: int = 8,
    n_outer: int = 2048,
    seed: int = 20261222,
    anchor_cache: AnchorActionCache | None = None,
    chunk_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Estimate Z0^H H Z0 [m, m] on independent full-support panels (no full HZ0 table).

    Also computes exact S_zz = Z0^H Z0 and Z0^H B directly from the sparse tables,
    plus split-half repeat diagnostics and anti-Hermitian defect.
    """
    dev = torch.device(device)
    ref_d = ref.to(dev)
    anc_d = anchor.to(dev)
    s_zz_t, z0_b_t = anchor_exact_gram_and_b_overlap(ref_d, anc_d)
    s_zz = s_zz_t.detach().cpu().numpy()
    z0_b = z0_b_t.detach().cpu().numpy()

    # Build full-support policy over exterior rows covering all non-empty excitation ranks.
    from .runner import build_phase3_rank_measure

    policy = build_phase3_rank_measure(
        spec, ref_d, anc_d, n_outer=int(n_outer), include_core=False, rank_start=0
    )

    # Shift by c = mean(sigma0) so large constant energy (-116 Eh for Fe2S2) cancels row-by-row
    # before adding c * S_zz_exact back, eliminating O(c * delta S_zz) curvature noise.
    c_shift = float(anc_d.sigma0.mean().item())
    k_shift_groups: list[np.ndarray] = []
    s_mc_groups: list[np.ndarray] = []
    t0 = perf_counter()
    with torch.no_grad():
        for g in range(int(n_groups)):
            bat = policy.draw(
                ref_d.space,
                stream_seed(
                    {"stream": "p3_anchor_kzz", "case": spec.case_id, "seed": seed, "g": g}
                ),
                device=dev,
            )
            x = bat.configurations
            w = (-bat.log_measure.to(torch.float64)).exp()
            z0_x = anc_d.lookup(ref_d.space, x)
            if anchor_cache is not None:
                hz0_x, _ = anchor_cache.evaluate(
                    H,
                    anc_d.keys,
                    anc_d.values,
                    x,
                    hamiltonian_digest=ref_d.hamiltonian_digest,
                    anchor_digest=anc_d.digest,
                    chunk_size=chunk_size,
                )
            else:
                hz0_x, _ = anchor_action_on_rows(
                    H, anc_d.keys, anc_d.values, x, chunk_size=chunk_size
                )
            wz = w.to(z0_x.dtype)[:, None] * z0_x
            hz0_shifted = hz0_x.to(z0_x.dtype) - c_shift * z0_x
            k_shift_groups.append((wz.mH @ hz0_shifted).detach().cpu().numpy())
            s_mc_groups.append((z0_x.mH @ wz).detach().cpu().numpy())

    k_arr = np.stack(k_shift_groups, axis=0) + c_shift * s_zz[None, :, :]
    k_mean = k_arr.mean(axis=0)
    half = max(1, len(k_arr) // 2)
    k_h1 = k_arr[:half].mean(axis=0)
    k_h2 = k_arr[half:].mean(axis=0)
    anti_h = float(np.max(np.abs(k_mean - k_mean.conj().T)))
    half_diff = float(np.max(np.abs(k_h1 - k_h2)))
    s_mc_mean = np.stack(s_mc_groups, axis=0).mean(axis=0)
    s_mc_rel_err = float(np.linalg.norm(s_mc_mean - s_zz) / max(np.linalg.norm(s_zz), 1e-30))
    return {
        "S_zz_exact": s_zz.tolist(),
        "Z0_dag_B_exact": z0_b.tolist(),
        "K_zz_mc": k_mean.tolist(),
        "K_zz_half1": k_h1.tolist(),
        "K_zz_half2": k_h2.tolist(),
        "anti_hermitian_error": anti_h,
        "split_half_max_diff": half_diff,
        "S_zz_mc_rel_err": s_mc_rel_err,
        "n_groups": int(n_groups),
        "n_outer": int(n_outer),
        "seconds": perf_counter() - t0,
    }


def prepare_fe20_input(
    fcidump_path: Path = DEFAULT_FCIDUMP,
    out_dir: Path = Path("runs/nwo_phase3/Fe20"),
    *,
    reuse_dir: Path | None = Path("runs/nwo_phase2/Fe20"),
    memory_budget_mib: int = 8192,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Prepare verified Fe20 input directory with frozen manifest and anchor_kzz.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = perf_counter()

    # Reuse already-built Phase 2 verified reference/anchor files if present and valid.
    if (
        reuse_dir is not None
        and reuse_dir.exists()
        and (reuse_dir / "manifest.json").exists()
        and not (out_dir / "manifest.json").exists()
    ):
        for fname in ("input.npz", "reference.pt", "anchor.pt", "manifest.json"):
            src = reuse_dir / fname
            dst = out_dir / fname
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())

    if (out_dir / "manifest.json").exists():
        spec, manifest, H, ref, anchor, block0 = load_case_bundle(out_dir, device=dev)
        t_ref_s = float(manifest.get("timings_s", {}).get("reference_build_s", 0.0))
    else:
        H, h1, g2, ecore, fci_info = build_fe2s2_hamiltonian_from_fcidump(fcidump_path)
        expected_det0 = -107.108439105777
        if abs(fci_info["det0_diag_Eh"] - expected_det0) > 1e-8:
            raise RuntimeError(f"det0 mismatch: {fci_info['det0_diag_Eh']} != {expected_det0}")
        pat = fe2s2_active_pattern()
        mem_est = estimate_nwo_reference_memory_bytes(
            H.space, 252, 42, dtype=torch.float64, tile_size=16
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
        ref_cpu = ref_dev.to("cpu")
        chosen_s = None
        block0_cpu = None
        anchor_cpu = None
        for s_val in DOWNSHIFT_LADDER:
            cand_blk = ref_cpu.initial(n_roots=3, downshift=s_val, version=0)
            try:
                cand_anc = NWOAnalyticAnchor.build(H, ref_dev, cand_blk.to(dev), min_denom_tol=1e-4)
                chosen_s = s_val
                block0_cpu = cand_blk
                anchor_cpu = cand_anc.to("cpu")
                break
            except ValueError:
                continue
        if anchor_cpu is None or block0_cpu is None or chosen_s is None:
            raise RuntimeError("No valid downshift found for Fe20 anchor")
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
        save_reference_and_anchor(ref_cpu, anchor_cpu, out_dir)
        rhf_row = [3] * 15 + [0] * 5
        manifest = {
            "schema": "nwo.phase3.input_manifest.v1",
            "case_id": "Fe20",
            "ncas": 20,
            "ncore": 0,
            "nelec": [15, 15],
            "two_s": 0,
            "n_roots": 3,
            "n_guard": 2,
            "rhf_row": rhf_row,
            "representation": "hole",
            "spin_tree": [5, 5, 0],
            "non_enumerative_required": True,
            "fcidump_sha256": fci_info["sha256"],
            "det0_diag_Eh": fci_info["det0_diag_Eh"],
            "ecore_Eh": ecore,
            "hamiltonian_digest": ref_cpu.hamiltonian_digest,
            "reference_digest": ref_cpu.digest,
            "block0_digest": block0_cpu.digest,
            "anchor_digest": anchor_cpu.digest,
            "initial_downshift_Eh": chosen_s,
            "memory_estimate_bytes": mem_est,
            "dimensions": {
                "dimension_ms0": fci_info["dimension"],
                "n_core_rows": ref_cpu.n_core_rows,
                "p": ref_cpu.p,
                "n_ht_rows": ref_cpu.n_support_rows,
                "ht_table_mib": float(ref_cpu.HT.numel() * 8 / (1024**2)),
                "n_anchor_rows": anchor_cpu.n_support_rows,
            },
            "anchor_metadata": anchor_cpu.metadata(),
            "timings_s": {"reference_build_s": t_ref_s},
        }
        atomic_write_json(out_dir / "manifest.json", manifest)
        spec, manifest, H, ref, anchor, block0 = load_case_bundle(out_dir, device=dev)

    kzz_path = out_dir / "anchor_kzz.json"
    if kzz_path.exists():
        kzz_info = json.loads(kzz_path.read_text(encoding="utf-8"))
    else:
        cache = AnchorActionCache(
            hamiltonian_digest=ref.hamiltonian_digest,
            anchor_digest=anchor.digest,
            n_roots=anchor.n_roots,
            dtype=anchor.dtype,
            max_entries=131072,
        )
        kzz_info = estimate_anchor_kzz(
            H, spec, ref, anchor, n_groups=8, n_outer=2048, anchor_cache=cache, device=dev
        )
        atomic_write_json(kzz_path, kzz_info)

    manifest_sha = hashlib.sha256((out_dir / "manifest.json").read_bytes()).hexdigest()
    return {
        "case_id": spec.case_id,
        "out_dir": str(out_dir.resolve()),
        "manifest_sha256": manifest_sha,
        "reference_digest": spec.reference_digest,
        "anchor_digest": spec.anchor_digest,
        "block0_digest": spec.block0_digest,
        "initial_downshift_Eh": spec.downshift,
        "reference_build_s": t_ref_s,
        "anchor_kzz_seconds": kzz_info["seconds"],
        "anchor_kzz_anti_hermitian": kzz_info["anti_hermitian_error"],
        "anchor_kzz_split_half_diff": kzz_info["split_half_max_diff"],
        "total_prepare_s": perf_counter() - t0,
    }
