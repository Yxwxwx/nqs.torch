"""Replay one *pre-refresh* NWO snapshot on a disposable trainer. No training.

Example (use the device type of the original trusted checkpoint):
python -m tools.validation.nwo_phase3_repair.diagnose --lock LOCK \
    --checkpoint snapshot_0100.pt --arm sds --seed 731 --out-dir NEW

The original Phase 3 panel law is deliberately retained for this diagnostic.
Conditional jackknife errors do not account for missed modes or selection bias.
Use one process per replay. Temporary instrumentation is process-local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.linalg import eigh

from nqs_torch.estimator._nwo_sds import _orthonormalize_block
from tools.validation.nwo_phase0.common import model_parameter_digest, stream_seed
from tools.validation.nwo_phase3 import runner
from tools.validation.nwo_phase3.lock import load_and_verify_lock


def _herm(a):
    return (a + a.conj().T) / 2


def _project(s, k, c):
    """Per-group Gram and single-sided projected matrices."""
    return c.conj().T @ s @ c, c.conj().T @ k @ c


def _energies(s, k, c):
    """Fixed-column readout. Index order is preserved even for crossed roots."""
    g, h = _project(s, k, c)
    num = h.diagonal(axis1=1, axis2=2).real
    den = g.diagonal(axis1=1, axis2=2).real
    n, d = num.sum(axis=0), den.sum(axis=0)
    if not np.isfinite(n).all() or not np.isfinite(d).all() or (d <= 0).any():
        return {"status": "invalid_energy_moments"}
    e = n / d
    out = {
        "status": "ok",
        "energies_Eh": e.tolist(),
        "max_group_denominator_share": (den.max(axis=0) / d).tolist(),
    }
    if ((d - den) <= 0).any():
        out["status"] = "unresolved_delete_one"
    else:
        loo = (n - num) / (d - den)
        out["conditional_se_Eh"] = (loo.std(axis=0) * np.sqrt(len(num) - 1)).tolist()
        out["max_abs_delete_one_change_Eh"] = np.abs(loo - e).max(axis=0).tolist()
    return out


def _candidate(captured, raw):
    """Reconstruct the exact Phase 3 trial columns and fit a joint gauge on A2 only."""
    if "map" not in captured or "selection" not in captured:
        return {"status": "basis_unavailable"}
    c = captured["selection"].coefficients
    if c is None:
        return {"status": "selection_unavailable"}
    c = captured["map"].L @ c
    raw["columns_A1_A2"] = c
    if "track" in captured:
        perm, phases, u, e, _, ok = captured["track"]
        raw.update(U_proposed=u, E_proposed=e, perm=perm, phases=phases)
        c = c[:, perm] * phases[None, :]
    else:
        ok = False
    g, k = _project(raw["S_A2"].mean(axis=0), raw["K_A2"].mean(axis=0), c)
    g, k = _herm(g), _herm(k)
    report = {"status": "ok", "tracked": bool(ok)}
    if np.any(np.diag(g).real <= 0):
        return {"status": "nonpositive_gram"}
    c_norm = c / np.sqrt(np.diag(g).real)[None, :]
    raw["columns_tracked"] = c_norm
    sv, kv = raw["S_V"], raw["K_V"]
    report["fixed_V"] = _energies(sv, kv, c_norm)
    report["A2_normed_gram"] = (c_norm.T @ raw["S_A2"].mean(axis=0) @ c_norm).tolist()
    if np.linalg.eigvalsh(g)[0] <= 1e-10 * np.linalg.norm(g, 2):
        report["status"] = "joint_rank_loss"
        return report
    e_joint, rotation = eigh(k, g)
    cj = c @ rotation
    raw["columns_joint"] = cj
    report["joint_A2_Eh"] = e_joint.tolist()
    report["joint_V"] = _energies(sv, kv, cj)
    return report


def _witnesses(raw, p, shifts, rank_tol):
    """Select each direction once on its own A2 half. Never minimize on V."""
    out = {}
    sa, ka = raw["S_A2"][:, p:, p:], raw["K_A2"][:, p:, p:]
    sv, kv = raw["S_V"][:, p:, p:], raw["K_V"][:, p:, p:]
    mid = len(sa) // 2
    for label, sl in (("half1", slice(0, mid)), ("half2", slice(mid, None))):
        s, k = sa[sl].mean(axis=0), ka[sl].mean(axis=0)
        w, _ = _orthonormalize_block(s, rank_tol)
        if w.shape[1] == 0:
            out[label] = {"status": "zero_external_rank"}
            continue
        eig, basis = eigh(_herm(w.conj().T @ _herm(k) @ w))
        direction = w @ basis[:, :1]
        raw["direction_" + label] = direction
        v = _energies(sv, kv, direction)
        item = {"rank": w.shape[1], "lambda_fit_Eh": float(eig[0]), "fixed_direction_V": v}
        for key in ("E_old", "E_proposed"):
            if key not in raw:
                continue
            worst = float(np.max(raw[key]))
            item[key] = {
                "max_Eh": worst,
                "fit_margin_Eh": [float(eig[0] - worst + s0) for s0 in shifts],
                "V_margin_Eh": None
                if "energies_Eh" not in v
                else [float(v["energies_Eh"][0] - worst + s0) for s0 in shifts],
            }
        out[label] = item
    return out


def diagnose_refresh(trainer, *, total_attempts, groups=8, outer=2048, weak_draws=256, repeat=0):
    """Runs exactly one original refresh in memory, then independent validation."""
    t = trainer
    if (
        t.refresh_period <= 0
        or not 0 < t.attempt < total_attempts
        or t.attempt % t.refresh_period
        or t.refresh_attempts != t.attempt // t.refresh_period - 1
    ):
        raise ValueError("Expected an interior PRE-refresh snapshot, not a resumed or final state")
    if t.refresh_groups < 2 or groups < 2 or outer <= 0 or weak_draws <= 0 or repeat < 0:
        raise ValueError(
            "Need two or more refresh and validation groups, positive budgets and repeat>=0"
        )
    if t.spec.non_enumerative_required and t.action_method != "semistochastic":
        raise ValueError("Large systems require semistochastic action")
    shifts = t._candidate_downshifts()
    raw = {
        "U_old": t.block.U.detach().cpu().numpy().copy(),
        "E_old": t.block.energies.detach().cpu().numpy().copy(),
        "a_old": t.a_mat.detach().cpu().numpy().copy(),
    }
    captured = {}
    tags = iter(("M", "A1", "A2"))
    original = runner.collect_split_panel_moments

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        tag = next(tags)
        raw["S_" + tag], raw["K_" + tag] = result[:2]
        return result

    def observe(key, fn):
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            captured[key] = result
            return result

        return wrapped

    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "collect_split_panel_moments", record))
        for key, name in (
            ("map", "build_sds_basis_map"),
            ("selection", "select_nwo_a1_a2"),
            ("track", "track_roots_by_u"),
        ):
            stack.enter_context(patch.object(runner, name, observe(key, getattr(runner, name))))
        replay = t.maybe_refresh(total_attempts=total_attempts)
    if "S_A2" not in raw:
        raise RuntimeError("Replay did not capture Phase 3 M/A1/A2 moments")
    if captured.get("map") is not None and captured["map"].L is not None:
        raw["basis_L"] = captured["map"].L
    key = {
        "stream": "repair_refresh_validation",
        "case": t.spec.case_id,
        "seed": t.seed,
        "arm": t.arm,
        "attempt": t.attempt,
        "repeat": repeat,
    }
    pol = runner.build_phase3_rank_measure(
        t.spec, t.reference, t.anchor, n_outer=outer, include_core=True
    )
    centers = [stream_seed({**key, "role": "center", "group": i}) for i in range(groups)]
    edge = stream_seed({**key, "role": "edges"})
    panels = [pol.draw(t.reference.space, k, device=t.device) for k in centers]
    raw["S_V"], raw["K_V"], _ = original(
        t.H,
        reference=t.reference,
        anchor=t.anchor,
        q_family=t.q_family,
        log_scales=t.log_scales,
        panels=panels,
        anchor_cache=t.anchor_cache,
        action_method=t.action_method,
        threshold=t.threshold,
        n_draws=weak_draws,
        generator=torch.Generator(device=t.device).manual_seed(edge),
        chunk_size=t.forward_chunk,
    )
    report = {
        "schema": "nwo.repair.refresh_diagnostic.v1",
        "replay": replay,
        "candidate_shifts_Eh": shifts,
        "validation": {
            **key,
            "center_keys": centers,
            "edge_key": edge,
            "outer": outer,
            "groups": groups,
            "weak_draws": weak_draws,
            "measure": "legacy_rank_hh",
        },
        "readout": _candidate(captured, raw),
    }
    report["E_old_Eh"] = raw["E_old"].tolist()
    report["E_proposed_Eh"] = raw["E_proposed"].tolist() if "E_proposed" in raw else None
    report["curvature"] = _witnesses(raw, t.reference.p, shifts, t.rank_tol)
    return report, raw


def _sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arm", choices=("sds", "full"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--outer", type=int, default=2048)
    parser.add_argument("--weak-draws", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args(argv)
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(args.out_dir)
    from tools.validation.nwo_phase3.cli import _build_nwo_trainer_from_cfg

    lock = load_and_verify_lock(args.lock, arm=args.arm, seed=args.seed)
    cfg = lock["resolved_config"]
    directory = Path(lock["input_manifest_path"]).parent
    kzz = directory / "anchor_kzz.json"
    if not kzz.is_file() or not (directory / "manifest.json").is_file():
        raise FileNotFoundError(
            "Existing manifest and anchor_kzz.json required for read-only replay"
        )
    tr, _ = _build_nwo_trainer_from_cfg(
        directory, cfg, arm=args.arm, seed=args.seed, device=torch.device(args.device)
    )
    ckpt = tr.load_checkpoint(args.checkpoint)
    if (
        ckpt["case_id"] != tr.spec.case_id
        or ckpt["target"] != tr.target
        or ckpt["model_digest"] != model_parameter_digest(tr.family)
        or ckpt["width"] != cfg["model"]["width"]
        or ckpt["sets"] != cfg["model"]["sets"]
    ):
        raise ValueError("Checkpoint/configuration mismatch")
    report, raw = diagnose_refresh(
        tr,
        total_attempts=int(cfg["design"]["attempts"]),
        groups=args.groups,
        outer=args.outer,
        weak_draws=args.weak_draws,
        repeat=args.repeat,
    )
    report["identity"] = {
        "lock_id": lock["lock_id"],
        "lock_sha256": _sha(args.lock),
        "checkpoint_sha256": _sha(args.checkpoint),
        "kzz_sha256": _sha(kzz),
        "device": str(tr.device),
        "block_version": ckpt["block_version"],
        "original_block_digest": ckpt["block_digest"],
        "model_digest": ckpt["model_digest"],
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (args.out_dir / "raw_moments.npz").open("xb") as fh:
        np.savez_compressed(fh, **raw)
    with (args.out_dir / "diagnose.json").open("x", encoding="utf-8") as fh:
        fh.write(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
