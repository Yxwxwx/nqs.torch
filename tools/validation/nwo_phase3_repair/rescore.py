"""Development-only frozen Phase 3 rescoring. Use trusted local checkpoints.

Each invocation compares the original rank law and two-stage HH on new panels.
--freeze-selection replays M/A from repeat zero for both laws and every repeat.
Check same_coefficients_as_original before interpreting fixed-column scores.
--joint-a2 requests one joint target cluster for NWO on both arms.
The original production lock and checkpoint are read only. No training.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqs_torch.estimator import audit_nwo_split_abc, audit_unmasked_states_abc
from nqs_torch.estimator._nwo import _evaluate_model_amplitudes
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    file_sha256,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3.audit import (
    _make_role_generators,
    _peak_mem,
    _strip_numpy_for_json,
)
from tools.validation.nwo_phase3.lock import load_and_verify_lock
from tools.validation.nwo_phase3.runner import build_phase3_rank_measure

from .pooling import pool_panel


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.generic, np.ndarray)):
        return _clean(v.tolist())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _diagnostics(report):
    out = {}
    for key in ("B", "C"):
        if key + "_group_numerators" not in report:
            continue
        n = np.asarray(report[key + "_group_numerators"])
        d = np.asarray(report[key + "_group_denominators"])
        total = d.sum(0)
        if (
            not np.isfinite(n).all()
            or not np.isfinite(d).all()
            or np.any(total <= 0)
            or np.any(total - d <= 0)
        ):
            out[key] = {"status": "unresolved_delete_one"}
            continue
        ratio = n.sum(0) / total
        loo = (n.sum(0) - n) / (total - d)
        row = {
            "max_group_denominator_share": d.max(0) / total,
            "effective_groups": total**2 / (d * d).sum(0),
            "delete_one_ratios": loo,
        }
        if key == "B":
            row["max_delete_one_mEh"] = 1000 * np.abs(loo - ratio).max(0)
            row["max_gap_delete_one_mEh"] = 1000 * np.abs(
                (loo - loo[:, 0:1]) - (ratio - ratio[0])
            ).max(0)
            row["unordered_labels"] = bool(np.any(np.diff(ratio) < 0))
        else:
            row["max_delete_one_Eh2"] = np.abs(loo - ratio).max(0)
        out[key] = row
    return out


def _coverage(batch, ref, anchor, rhf):
    x = batch.configurations
    valid = torch.isfinite(batch.log_measure)
    ext = x[valid & ~ref.is_core_mask(x)]
    rank_counts = []
    hits = 0
    if len(ext):
        difference = ext ^ rhf
        rank = ((difference & 1) + (difference >> 1)).sum(dim=1) // 2
        rank_counts = torch.bincount(rank, minlength=x.shape[1] + 1).cpu().tolist()
        hits = int((anchor.lookup(ref.space, ext).abs().amax(dim=1) > 0).sum())
    return {
        "outer_counts_by_excitation_rank": rank_counts,
        "outer_with_nonzero_anchor": hits,
        "outer_positive": len(ext),
        "unique_outer": int(ref.space.index.rank(ext).unique().numel()) if len(ext) else 0,
    }


@torch.no_grad()
def rescore(args):
    dev = torch.device(args.device)
    lock = load_and_verify_lock(args.lock, arm=args.arm, seed=args.seed)
    cfg = lock["resolved_config"]
    path = Path(lock["input_manifest_path"])
    if not path.is_file() or path.name != "manifest.json":
        raise ValueError("expected locked manifest.json")
    spec, _, H, ref, anchor, _ = load_case_bundle(path.parent, device=dev)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    is_nes = args.arm == "nes"
    schema = "nwo.phase3.nes_checkpoint.v1" if is_nes else "nwo.phase3.checkpoint.v1"
    if args.development:
        if is_nes or ck.get("summary", {}).get("parent", {}).get("lock") != file_sha256(args.lock):
            raise ValueError("Expected a development branch of this specific NWO lock")
        schema = "nwo.repair.development.v1"
    expect = dict(
        schema=schema,
        arm=args.arm,
        case_id=spec.case_id,
        seed=args.seed,
        width=cfg["model"]["width"],
        sets=cfg["model"]["sets"],
    )
    if not is_nes:
        expect.update(reference_digest=ref.digest, anchor_digest=anchor.digest)
    for k, v in expect.items():
        if ck[k] != v:
            raise ValueError(f"checkpoint mismatch {k}")
    fam = build_case_spin_heads(
        H.space, spec, args.seed, width=ck["width"], sets=ck["sets"], device=dev
    )
    fam.load_state_dict(ck["model_state_dict"])
    if model_parameter_digest(fam) != ck["model_digest"]:
        raise ValueError("model digest mismatch")
    fam.eval()
    action = cfg["action"]
    ac = cfg["audit"]
    if action["method"] != "semistochastic" or action["threshold_Eh"] <= 0:
        raise ValueError("semistochastic action required")
    chunk = int(action.get("forward_chunk", 1024))
    top = args.out_dir
    top.mkdir(parents=True, exist_ok=False)
    tag = f"repair_rescore_{args.repeat}"
    fit_tag = "repair_rescore_0" if args.freeze_selection else tag
    rhf = torch.as_tensor(spec.rhf_row, dtype=torch.int64, device=dev)
    info = {
        "scope": "development, conditional scores only; no root assignment or certification",
        "source_schema": schema,
        "lock_id": lock["lock_id"],
        "lock_sha256": file_sha256(args.lock),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "arm": args.arm,
        "seed": args.seed,
        "attempt": ck["attempt"],
        "model_digest": ck["model_digest"],
        "case_id": spec.case_id,
        "device": str(dev),
        "pool": args.pool,
        "outer": args.outer,
        "groups": args.groups,
        "weak_draws": args.weak_draws,
        "repeat": args.repeat,
        "freeze_selection": args.freeze_selection,
        "joint_a2": args.joint_a2 and not is_nes,
        "threshold_Eh": action["threshold_Eh"],
        "forward_chunk": chunk,
    }

    def policy(mult):
        return build_phase3_rank_measure(
            spec, ref, anchor, n_outer=args.outer * mult, include_core=True
        )

    pol = policy(1)
    pilot = pol.draw(
        ref.space,
        stream_seed(dict(stream=fit_tag + "_scale", seed=args.seed, case=spec.case_id)),
        device=dev,
    )
    if is_nes:
        logs = torch.cat([fam(block).real.double() for block in pilot.configurations.split(chunk)])
        ell = logs.amax(0)
    else:
        ell = ck["log_scales"].to(dev, torch.float64)
    if not torch.isfinite(ell).all():
        raise ValueError("invalid scales")

    def features(batch):
        x = batch.configurations
        cols = _evaluate_model_amplitudes(fam, x, ell, chunk_size=chunk)
        if not is_nes:
            cols = torch.cat(
                (anchor.lookup(ref.space, x), cols.masked_fill(ref.is_core_mask(x)[:, None], 0.0)),
                dim=1,
            )
        return cols

    scale = ((-pilot.log_measure).exp()[:, None] * features(pilot).abs().square()).sum(0).sqrt()
    if not is_nes:
        # Z0 is sparse and known exactly. A small pilot can miss its support.
        scale[: anchor.n_roots] = torch.linalg.vector_norm(anchor.values, dim=0).to(dev)
    # A pilot-zero column gets unit scale and keeps its amplitude when encountered.
    if not torch.isfinite(scale).all():
        raise ValueError("nonfinite pilot norms")
    scale = torch.where(scale > 0, scale, 1.0)
    info["balance"] = scale.cpu().tolist()
    info["log_scales"] = ell.cpu().tolist()
    roles = (
        ("A1", "A1_repeat", "B", "C")
        if is_nes
        else ("M", "M_repeat", "A1", "A1_repeat", "A2", "B", "C")
    )
    baseline_coeff = None
    summary = {}
    for name in ("original", "pooled"):
        directory = top / name
        directory.mkdir()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        start = perf_counter()
        panels = {}
        metadata = {}
        large = policy(args.pool) if name == "pooled" else pol
        gens = _make_role_generators(spec.case_id, args.seed, args.arm, stream_tag=tag, device=dev)
        pooled_gens = _make_role_generators(
            spec.case_id, args.seed, args.arm, stream_tag=tag + "_pool", device=dev
        )
        if args.freeze_selection:
            fit_gens = _make_role_generators(
                spec.case_id, args.seed, args.arm, stream_tag=fit_tag, device=dev
            )
            for k in gens:
                if k not in ("B", "C_edges", "C_edges_2"):
                    gens[k] = fit_gens[k]
        if name == "pooled":
            for k in gens:
                if not args.freeze_selection or k in ("B", "C_edges", "C_edges_2"):
                    gens[k] = pooled_gens[k]
        for role in roles:
            use_pool = name == "pooled" and (not args.freeze_selection or role in ("B", "C"))
            rows = []
            stats = []
            for group in range(args.groups):
                key = dict(
                    stream=(tag if role in ("B", "C") else fit_tag) + ("_pool" if use_pool else ""),
                    case=spec.case_id,
                    seed=args.seed,
                    role=role,
                    g=group,
                )
                batch = (large if use_pool else pol).draw(ref.space, stream_seed(key), device=dev)
                stat = {"center_key": stream_seed(key), "pre": _coverage(batch, ref, anchor, rhf)}
                if use_pool:
                    key["stream"] = tag + "_indices"
                    gen = torch.Generator(device=dev).manual_seed(stream_seed(key))
                    batch, ss = pool_panel(
                        batch,
                        ref.is_core_mask(batch.configurations),
                        features(batch) / scale,
                        draws=args.outer,
                        generator=gen,
                    )
                    stat.update(
                        ss, index_key=stream_seed(key), post=_coverage(batch, ref, anchor, rhf)
                    )
                stats.append(stat)
                rows.append(batch)
            panels[role] = rows
            metadata[role] = stats
        common = dict(
            states=fam,
            log_scales=ell,
            action_method="semistochastic",
            threshold=action["threshold_Eh"],
            n_draws=args.weak_draws,
            generators=gens,
            panels_b=panels["B"],
            panels_c=panels["C"],
            rank_tol=float(ac.get("rank_rtol", 1e-10)),
            chunk_size=chunk,
            residual_gate_Eh=float(ac.get("strict_residual_mEh", 10)) / 1000.0,
            max_group_abs_share_warning=float(ac.get("max_group_abs_share_warning", 0.25)),
        )
        if is_nes:
            raw = audit_unmasked_states_abc(
                H, panels_a=panels["A1"], panels_a_repeat=panels["A1_repeat"], **common
            )
            modes = {"nes": raw}
        else:
            cache = AnchorActionCache(
                hamiltonian_digest=ref.hamiltonian_digest,
                anchor_digest=anchor.digest,
                n_roots=anchor.n_roots,
                dtype=anchor.dtype,
                max_entries=131072,
            )
            raw = audit_nwo_split_abc(
                H,
                reference=ref,
                anchor=anchor,
                n_roots=spec.n_roots,
                panels_m=panels["M"],
                panels_m_repeat=panels["M_repeat"],
                panels_a1=panels["A1"],
                panels_a1_repeat=panels["A1_repeat"],
                panels_a2=panels["A2"],
                holdout_a2_groups=args.groups // 2,
                primary_mode=args.arm,
                compare_modes=("anchor", "full", "sds"),
                anchor_cache=cache,
                batched_panels=False,
                panel_batch_size=1,
                n_guard=int(ac.get("nwo_guards", spec.n_guard)),
                guard_tol=float(ac.get("guard_Eh", 1e-7)),
                cluster_tol=math.inf if args.joint_a2 else float(ac.get("cluster_Eh", 1e-3)),
                secondary_min_gap=float(ac.get("secondary_min_gap_Eh", 1e-6)),
                repeat_min_cos2=float(ac.get("min_repeat_cos2", 0.95)),
                **common,
            )
            modes = raw["modes"]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        coeff = {
            k: v.get("coefficients" if is_nes else "coefficients_raw") for k, v in modes.items()
        }
        coeff = {k: v for k, v in coeff.items() if v is not None}
        np.savez_compressed(
            directory / "raw.npz",
            **raw.get("raw_group_moments", {}),
            **{"coeff_" + k: v for k, v in coeff.items()},
        )
        if name == "original":
            baseline_coeff = coeff
        match = (
            coeff.keys() == baseline_coeff.keys()
            and args.arm in coeff
            and all(
                np.allclose(v, baseline_coeff[k], rtol=1e-9, atol=1e-11) for k, v in coeff.items()
            )
        )
        payload = dict(
            info,
            law=name,
            seconds=perf_counter() - start,
            peak_memory_mib=_peak_mem(dev),
            same_coefficients_as_original=match,
            panels=metadata,
            diagnostics={k: _diagnostics(v) for k, v in modes.items()},
            result=_strip_numpy_for_json(raw),
        )
        atomic_write_json(directory / "audit.json", _clean(payload))
        primary = modes[args.arm]
        summary[name] = {
            k: primary.get(k)
            for k in ("status", "reason", "B_energies_Eh", "B_gap_se_mEh", "C_residual_mEh")
        }
        summary[name].update(same_coefficients_as_original=match, seconds=payload["seconds"])
    atomic_write_json(top / "comparison.json", _clean(dict(info, comparison=summary)))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "checkpoint", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("sds", "full", "nes"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name, n in [("pool", 8), ("groups", 8), ("outer", 768), ("weak-draws", 128), ("repeat", 0)]:
        p.add_argument("--" + name, type=int, default=n)
    p.add_argument("--freeze-selection", action="store_true")
    p.add_argument("--joint-a2", action="store_true")
    p.add_argument(
        "--development",
        action="store_true",
        help="Read a separate correct.py checkpoint and refit its columns on new panels",
    )
    args = p.parse_args()
    if min(args.outer, args.pool, args.weak_draws) <= 0 or args.groups < 2 or args.repeat < 0:
        p.error("require positive budgets, groups>=2 and repeat>=0")
    print(rescore(args))


if __name__ == "__main__":
    main()
