"""Phase 3 independent blind audit (shared paired centers, role-isolated weak edges).

Evaluates SDS-NWO, Full-P NWO, Native NES (unmasked), and zero-training anchor controls
using the exact same frozen center panels per seed. Saves raw unsymmetrized group moments
and full audit JSON. Also provides an isolated exact CPU FCI blind judge for W9/W12.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    audit_nwo_split_abc,
    audit_unmasked_states_abc,
)
from nqs_torch.local_energy import AnchorActionCache
from nqs_torch.sampler import MeasureBatch
from tools.validation.nwo_phase0.common import atomic_write_json, stream_seed
from tools.validation.nwo_phase2.cases import (
    CaseSpec,
    build_case_spin_heads,
    load_case_bundle,
)

from .runner import build_phase3_rank_measure


def draw_paired_audit_panels(
    spec: CaseSpec,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    seed: int,
    audit_cfg: dict[str, Any],
    stream_tag: str = "p3_final_audit",
    device: str | torch.device = "cpu",
) -> dict[str, list[MeasureBatch]]:
    """Draw frozen full-support center panels shared across all arms for a given seed."""
    dev = torch.device(device)
    outer = int(audit_cfg["outer_per_group"])
    groups = audit_cfg["groups"]
    pol = build_phase3_rank_measure(
        spec,
        ref,
        anchor,
        n_outer=outer,
        include_core=bool(audit_cfg.get("core_exact_centers", True)),
        rank_start=0,
        uniform_floor=0.2,
        zero_core_in_random_ranks=True,
    )
    out: dict[str, list[MeasureBatch]] = {}
    for role in ("M", "M_repeat", "A1", "A1_repeat", "A2", "B", "C"):
        n_g = int(groups[role])
        out[role] = [
            pol.draw(
                ref.space,
                stream_seed(
                    {
                        "stream": stream_tag,
                        "case": spec.case_id,
                        "seed": int(seed),
                        "role": role,
                        "g": g,
                    }
                ),
                device=dev,
            )
            for g in range(n_g)
        ]
    return out


def _make_role_generators(
    case_id: str,
    seed: int,
    arm: str,
    *,
    stream_tag: str,
    device: torch.device,
) -> dict[str, torch.Generator]:
    roles = ("M", "M_repeat", "A1", "A1_repeat", "A2", "A", "A_repeat", "B", "C_edges", "C_edges_2")
    gens: dict[str, torch.Generator] = {}
    for r in roles:
        g = torch.Generator(device=device)
        g.manual_seed(
            stream_seed(
                {
                    "stream": f"{stream_tag}_edges",
                    "case": case_id,
                    "seed": int(seed),
                    "arm": arm,
                    "role": r,
                }
            )
        )
        gens[r] = g
    return gens


def _strip_numpy_for_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {
            k: _strip_numpy_for_json(v)
            for k, v in obj.items()
            if k not in ("coefficients_raw", "coefficients", "raw_group_moments")
        }
    if isinstance(obj, list):
        return [_strip_numpy_for_json(v) for v in obj]
    return obj


def audit_checkpoint(
    *,
    input_dir: Path,
    checkpoint_path: Path | None,
    arm: str,
    seed: int,
    audit_cfg: dict[str, Any],
    action_cfg: dict[str, Any],
    out_dir: Path,
    width: int = 92,
    sets: int = 4,
    stream_tag: str = "p3_final_audit",
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run independent blind audit on a frozen NWO/NES checkpoint or zero-training anchor."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = perf_counter()

    spec, _, H, ref, anchor, _ = load_case_bundle(input_dir, device=dev)
    panels = draw_paired_audit_panels(
        spec, ref, anchor, seed=seed, audit_cfg=audit_cfg, stream_tag=stream_tag, device=dev
    )
    gens = _make_role_generators(spec.case_id, seed, arm, stream_tag=stream_tag, device=dev)
    method = str(action_cfg["method"])
    threshold = float(action_cfg["threshold_Eh"])
    n_draws = int(action_cfg["audit_weak_draws"])
    chunk_size = int(action_cfg.get("forward_chunk", 1024))

    if arm == "nes":
        if checkpoint_path is None:
            raise ValueError("NES audit requires checkpoint_path")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        w_use = int(ckpt.get("width", width))
        s_use = int(ckpt.get("sets", sets))
        fam = build_case_spin_heads(H.space, spec, seed, width=w_use, sets=s_use, device=dev)
        fam.load_state_dict(
            {
                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                for k, v in ckpt["model_state_dict"].items()
            }
        )
        # Compute frozen log_scales on a dedicated scale-only draw (not A/B/C).
        with torch.no_grad():
            pol_s = build_phase3_rank_measure(spec, ref, anchor, n_outer=1024, include_core=True)
            bat_s = pol_s.draw(
                ref.space,
                stream_seed(
                    {"stream": f"{stream_tag}_nes_scale", "case": spec.case_id, "seed": seed}
                ),
                device=dev,
            )
            logs_s = fam(bat_s.configurations).real.to(torch.float64)
            finite_s = torch.where(torch.isfinite(logs_s), logs_s, torch.full_like(logs_s, -1e9))
            log_scales = finite_s.amax(dim=0).detach()

        raw_res = audit_unmasked_states_abc(
            H,
            states=fam,
            log_scales=log_scales,
            panels_a=panels["A1"],
            panels_b=panels["B"],
            panels_c=panels["C"],
            panels_a_repeat=panels["A1_repeat"],
            action_method=method,
            threshold=threshold,
            n_draws=n_draws,
            generators={
                "A": gens["A"],
                "A_repeat": gens["A_repeat"],
                "B": gens["B"],
                "C_edges": gens["C_edges"],
                "C_edges_2": gens["C_edges_2"],
            },
            rank_tol=float(audit_cfg.get("rank_rtol", 1e-10)),
            residual_gate_Eh=float(audit_cfg.get("strict_residual_mEh", 10.0)) / 1000.0,
            alpha_family=float(audit_cfg.get("alpha", 0.05)),
            looks=int(audit_cfg.get("looks", 1)),
            max_group_abs_share_warning=float(audit_cfg.get("max_group_abs_share_warning", 0.25)),
            chunk_size=chunk_size,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        res_clean = _strip_numpy_for_json(raw_res)
        payload = {
            "schema": "nwo.phase3.audit_report.v1",
            "case_id": spec.case_id,
            "arm": "nes",
            "seed": int(seed),
            "checkpoint_path": str(checkpoint_path),
            "attempt": int(ckpt.get("attempt", 0)),
            "stream_tag": stream_tag,
            "audit_seconds": perf_counter() - t0,
            "peak_memory_mib": _peak_mem(dev),
            "result": res_clean,
        }
        atomic_write_json(out_dir / "audit.json", payload)
        return payload

    # NWO arms: 'sds', 'full', 'anchor_only'
    include_f = arm != "anchor_only"
    primary_mode = "anchor" if arm == "anchor_only" else arm
    compare_modes = (
        ("anchor",) if arm == "anchor_only" else ("anchor", "rigid", "full", "preliminary", "sds")
    )
    fam = None
    log_scales = None
    attempt_num = 0
    if include_f:
        if checkpoint_path is None:
            raise ValueError(f"Audit for arm={arm!r} requires checkpoint_path")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        attempt_num = int(ckpt.get("attempt", 0))
        w_use = int(ckpt.get("width", width))
        s_use = int(ckpt.get("sets", sets))
        fam = build_case_spin_heads(H.space, spec, seed, width=w_use, sets=s_use, device=dev)
        fam.load_state_dict(
            {
                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                for k, v in ckpt["model_state_dict"].items()
            }
        )
        log_scales = ckpt["log_scales"].to(device=dev, dtype=torch.float64)

    cache = AnchorActionCache(
        hamiltonian_digest=ref.hamiltonian_digest,
        anchor_digest=anchor.digest,
        n_roots=anchor.n_roots,
        dtype=anchor.dtype,
        max_entries=131072,
    )
    raw_res = audit_nwo_split_abc(
        H,
        reference=ref,
        anchor=anchor,
        states=fam,
        log_scales=log_scales,
        n_roots=spec.n_roots,
        panels_m=panels["M"],
        panels_m_repeat=panels["M_repeat"],
        panels_a1=panels["A1"],
        panels_a1_repeat=panels["A1_repeat"],
        panels_a2=panels["A2"],
        panels_b=panels["B"],
        panels_c=panels["C"],
        primary_mode=primary_mode,
        compare_modes=compare_modes,
        holdout_a2_groups=int(audit_cfg.get("holdout_a2_groups", 4)),
        anchor_cache=cache,
        batched_panels=True,
        panel_batch_size=8,
        action_method=method,
        threshold=threshold,
        n_draws=n_draws,
        generators=gens,
        n_guard=int(audit_cfg.get("nwo_guards", spec.n_guard)),
        rank_tol=float(audit_cfg.get("rank_rtol", 1e-10)),
        guard_tol=float(audit_cfg.get("guard_Eh", 1e-7)),
        cluster_tol=float(audit_cfg.get("cluster_Eh", 1e-3)),
        secondary_min_gap=float(audit_cfg.get("secondary_min_gap_Eh", 1e-6)),
        repeat_min_cos2=float(audit_cfg.get("min_repeat_cos2", 0.95)),
        residual_gate_Eh=float(audit_cfg.get("strict_residual_mEh", 10.0)) / 1000.0,
        alpha_family=float(audit_cfg.get("alpha", 0.05)),
        looks=int(audit_cfg.get("looks", 1)),
        max_group_abs_share_warning=float(audit_cfg.get("max_group_abs_share_warning", 0.25)),
        include_f=include_f,
        chunk_size=chunk_size,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # Save raw unsymmetrized group moments as compressed NPZ.
    raw_moms = raw_res["raw_group_moments"]
    np.savez_compressed(out_dir / "raw_moments.npz", **raw_moms)

    payload = {
        "schema": "nwo.phase3.audit_report.v1",
        "case_id": spec.case_id,
        "arm": arm,
        "primary_mode": primary_mode,
        "seed": int(seed),
        "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
        "attempt": attempt_num,
        "stream_tag": stream_tag,
        "audit_seconds": perf_counter() - t0,
        "peak_memory_mib": _peak_mem(dev),
        "anchor_cache_stats": dict(cache.stats),
        "result": _strip_numpy_for_json(raw_res),
    }
    atomic_write_json(out_dir / "audit.json", payload)
    return payload


def _peak_mem(dev: torch.device) -> dict[str, float]:
    if dev.type == "cuda":
        return {
            "allocated": float(torch.cuda.max_memory_allocated(dev) / (1024**2)),
            "reserved": float(torch.cuda.max_memory_reserved(dev) / (1024**2)),
        }
    return {"allocated": 0.0, "reserved": 0.0}
