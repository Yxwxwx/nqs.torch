"""Development counterfactual only. Replay the complete refresh on a disposable
trainer. Preserve original M,A1,A2 and every other gate, replace the projected
curvature samples alone with independent anchor-corrected V halves and also
require delete-one stability. Optional paired local continuation stops at the next pre-refresh boundary.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from tools.validation.nwo_phase0.common import model_parameter_digest
from tools.validation.nwo_phase3 import runner
from tools.validation.nwo_phase3.cli import _build_nwo_trainer_from_cfg
from tools.validation.nwo_phase3.lock import load_and_verify_lock

from .blocks import independent_projection, replace
from .diagnose import _sha


def guarded_replay(t, raw, blocks, stop, margin_floor=1e-9, nse=2.0, mode="orthogonal"):
    """Sequential API mirrored for v1 only. The nse rule is a screen, not coverage."""
    if nse < 0 or margin_floor < 1e-9 or "K_ZZ" not in blocks or len(raw["S_V"]) < 4:
        raise ValueError("requires exact Kzz, >=4 V groups and nonnegative buffers")
    if not np.allclose(t.block.energies.cpu().numpy(), raw["E_old"], atol=1e-9, rtol=0):
        raise ValueError("wrong pre-refresh state")
    if np.linalg.cond(blocks["S_ZZ"]) > 1e10:
        raise ValueError("unresolved anchor rank")
    p = t.reference.p
    s, k = replace(raw["S_V"], raw["K_V"], blocks, float(raw["E_old"].mean()), mode)
    hi = float(raw["E_proposed"].max())
    d = independent_projection(s, k, p, hi, [0.0])
    splits = (
        np.array_split(np.arange(len(s)), 2)
        if len(s) % 2 == 0
        else (np.arange(len(s) // 2), np.arange(len(s) // 2, len(s)))
    )
    gates = []
    saved = runner.check_projected_curvature
    shifts = list(t._candidate_downshifts())

    def independent(s0, k0, sig, **kw):
        half = len(gates) % 2
        shift = hi - float(np.max(sig))
        if not any(np.allclose(raw["E_proposed"] - val, sig, atol=1e-8, rtol=0) for val in shifts):
            raise ValueError("original A2 proposal changed, check device and replay")
        old = saved(s0, k0, sig, **kw)
        idx = splits[half]
        new = saved(s[idx, p:, p:].mean(0), k[idx, p:, p:].mean(0), sig, **kw)
        passed = False
        if d["status"] == "estimated":
            passed = bool(
                d["min_over_half_and_loo_Eh"][0] + shift > margin_floor
                and d["unshifted_margin_Eh"] + shift - nse * d["conditional_jackknife_se_Eh"]
                > margin_floor
            )
        gates.append(
            dict(
                half=half + 1,
                shift=shift,
                original=old["margin_Eh"],
                new=new["margin_Eh"],
                stable=passed,
            )
        )
        return {**new, "positive": new["positive"] and passed}

    with patch.object(runner, "check_projected_curvature", independent):
        result = t.maybe_refresh(total_attempts=stop)
    if result.get("accepted") and len(gates) < 2:
        raise RuntimeError("v1 curvature call path changed")
    return {
        "refresh": result,
        "gates": gates,
        "independent": d,
        "nse": nse,
        "mode": mode,
        "margin_floor": margin_floor,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "checkpoint", "diagnostic", "blocks", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--mode", choices=["anchor", "orthogonal"], default="orthogonal")
    ap.add_argument(
        "--follow-steps",
        type=int,
        default=0,
        help="Also branch v1 and trial to at most the next scheduled PRE-refresh",
    )
    ap.add_argument("--nse", type=float, default=2.0)
    ap.add_argument("--margin-floor", type=float, default=1e-9)
    args = ap.parse_args()
    branch = args.out.with_suffix(".branches")
    if args.follow_steps < 0 or (args.follow_steps and (branch.exists() or branch.is_symlink())):
        raise ValueError("require nonnegative follow length and fresh branch directory")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    info = json.loads((args.diagnostic / "diagnose.json").read_text())
    who = info["identity"]
    meta = json.loads((args.blocks / "blocks.json").read_text())
    if (
        meta["identity"] != who
        or meta["raw_moments_sha256"] != _sha(args.diagnostic / "raw_moments.npz")
        or meta["blocks_sha256"] != _sha(args.blocks / "blocks.npz")
        or not meta["exact_zz"]
    ):
        raise ValueError("incompatible block metadata")
    if _sha(args.lock) != who["lock_sha256"] or _sha(args.checkpoint) != who["checkpoint_sha256"]:
        raise ValueError("mismatched lock or checkpoint")
    v = info["validation"]
    lock = load_and_verify_lock(args.lock, arm=v["arm"], seed=v["seed"])
    cfg = lock["resolved_config"]
    data = Path(lock["input_manifest_path"]).parent
    if _sha(data / "anchor_kzz.json") != who["kzz_sha256"]:
        raise ValueError("pilot Kzz changed")
    t, _ = _build_nwo_trainer_from_cfg(
        data, cfg, arm=v["arm"], seed=v["seed"], device=torch.device(who["device"])
    )
    t.load_checkpoint(args.checkpoint)
    if (
        model_parameter_digest(t.family) != who["model_digest"]
        or t.block.digest != who["original_block_digest"]
        or t.attempt != v["attempt"]
    ):
        raise ValueError("replay identity mismatch")
    with np.load(args.diagnostic / "raw_moments.npz", allow_pickle=False) as f:
        raw = dict(f)
    with np.load(args.blocks / "blocks.npz", allow_pickle=False) as f:
        d = dict(f)
    stop = int(cfg["design"]["attempts"])
    if args.follow_steps > min(stop - t.attempt, t.refresh_period):
        raise ValueError("stop at or before next PRE snapshot and original endpoint")
    trial = guarded_replay(
        t, raw, d, int(cfg["design"]["attempts"]), args.margin_floor, args.nse, args.mode
    )
    result = dict(
        scope="development only, uses V for decision, requires another independent audit",
        identity=who,
        original=info["replay"],
        trial=trial,
    )
    if args.follow_steps:
        branch.mkdir(parents=True, exist_ok=False)
        results = {}
        for label in ("guarded", "original"):
            if label == "original":
                t.load_checkpoint(args.checkpoint)
                rf = t.maybe_refresh(total_attempts=stop)
                if (rf["accepted"], rf["reason"]) != (
                    info["replay"]["accepted"],
                    info["replay"]["reason"],
                ):
                    raise ValueError("legacy replay did not match")
            else:
                rf = trial["refresh"]
            start = perf_counter()
            log = [asdict(t.step()) for _ in range(args.follow_steps)]
            if t.device.type == "cuda":
                torch.cuda.synchronize(t.device)
            digest = model_parameter_digest(t.family)
            summary = {
                "scope": "development fork",
                "parent": {"lock": who["lock_sha256"], "input": who["checkpoint_sha256"]},
                "label": label,
                "steps": log,
                "refresh": rf,
                "follow_seconds": perf_counter() - start,
                "model_digest": digest,
            }
            results[label] = summary
            torch.save(
                {
                    "schema": "nwo.repair.development.v1",
                    "arm": t.arm,
                    "case_id": t.spec.case_id,
                    "seed": t.seed,
                    "width": cfg["model"]["width"],
                    "sets": cfg["model"]["sets"],
                    "attempt": t.attempt,
                    "reference_digest": t.reference.digest,
                    "anchor_digest": t.anchor.digest,
                    "model_digest": digest,
                    "model_state_dict": t.family.state_dict(),
                    "log_scales": t.log_scales,
                    "summary": summary,
                },
                branch / (label + ".pt"),
            )
        result["follow"] = results
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(trial["refresh"])


if __name__ == "__main__":
    main()
