"""Read-only forensic review of Fe20 repair rescoring. No training or checkpoint loads.

Use --root logs/nwo_phase3_repair/fe20_dev01 --reference DMRG.json --lock LOCK.json
--out NEW.json. Never certifies a root, matches a budget or ranks methods by filename.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Keep independent fits, sampling laws, model revisions, and audit costs separate.
KEYS = (
    "case_id",
    "arm",
    "seed",
    "attempt",
    "model_digest",
    "source_schema",
    "lock_id",
    "lock_sha256",
    "checkpoint_sha256",
    "freeze_selection",
    "joint_a2",
    "pool",
    "outer",
    "groups",
    "weak_draws",
    "threshold_Eh",
    "forward_chunk",
    "device",
    "law",
)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def errors(e, ref):
    delta = (np.asarray(e) - ref) * 1000
    return {
        "d_root_mEh": float(abs(delta).max()),
        "d_gap_mEh": float(abs(delta[1:] - delta[0]).max()),
    }


def moments(n, d):
    """Jackknife a ratio of sums by deleting a complete independent group."""
    n, d = np.asarray(n, dtype=float), np.asarray(d, dtype=float)
    if n.ndim != 2 or n.shape != d.shape or n.shape[1] != 3 or len(n) < 2:
        raise ValueError("expected at least two Fe20 groups of three roots")
    if np.any(d < 0) or not np.isfinite(n).all() or not np.isfinite(d).all():
        raise ValueError("nonfinite or negative B weight")
    nt, dt = n.sum(0), d.sum(0)
    if np.any(dt <= 0):
        raise ValueError("nonpositive B norm")
    e = nt / dt
    row = {
        "E_Eh": e.tolist(),
        "gaps_mEh": (1000 * (e[1:] - e[0])).tolist(),
        "reversed": bool(np.any(np.diff(e) < 0)),
        "max_group_share": float((d.max(0) / dt).max()),
        "effective_groups": (dt**2 / (d * d).sum(0)).tolist(),
        "conditional_gap_se_mEh": None,
    }
    if np.all(dt - d > 0):
        loo = (nt - n) / (dt - d)
        gap = (loo[:, 1:] - loo[:, :1]) * 1000
        cov = (len(n) - 1) / len(n) * ((gap - gap.mean(0)).T @ (gap - gap.mean(0)))
        row.update(
            conditional_gap_se_mEh=np.sqrt(cov.diagonal()).tolist(),
            gap_jackknife_cov_mEh2=cov.tolist(),
            max_gap_delete_one_change_mEh=float(abs(gap - row["gaps_mEh"]).max()),
        )
    return row


def _branch(top, a):
    """Optional provenance, never join on directory labels alone."""
    if not top.name.startswith("judge_"):
        return None
    run = top.with_name(top.name.removeprefix("judge_"))
    if not (run / "summary.json").is_file():
        return {"status": "missing_training_summary"}
    s = _load(run / "summary.json")
    args = s.get("args", {})
    parent = s.get("parent", {})
    steps = s.get("steps", s.get("correction_attempts"))
    start = s.get("start_attempt", s.get("source_attempt"))
    ck = run / "development.pt"
    issues = []
    if not ck.is_file() or _sha(ck) != a["checkpoint_sha256"]:
        issues.append("unverified_checkpoint")
    if not parent.get("input") or parent.get("lock") != a["lock_sha256"]:
        issues.append("unverified_parent")
    for k in ("arm", "seed", "model_digest"):
        if s.get(k, args.get(k)) != a[k]:
            issues.append("unverified_" + k)
    if type(start) is not int or type(steps) is not int or start + steps != a["attempt"]:
        issues.append("unverified_attempts")
    return {
        "run": run.name,
        "summary_sha256": _sha(run / "summary.json"),
        "status": "unverified" if issues else "linked",
        "issues": issues,
        "parent_input": parent.get("input"),
        "start": start,
        "steps": steps,
        "accepted": s.get("accepted_steps", s.get("accepted")),
        "reported_train_s": s.get("seconds", s.get("seconds_excluding_load_io")),
        "downshift_Eh": s.get("downshift_Eh"),
        "work": s.get("work"),
    }


def _record(top, comp, law, branch, ref):
    path = top / law / "audit.json"
    a = _load(path)
    row = {k: a[k] for k in KEYS}
    row.update(
        path=str(path),
        repeat=a["repeat"],
        audit_sha256=_sha(path),
        branch=branch,
        reported_audit_s=a.get("seconds"),
    )
    if a["law"] != law or any(a[k] != comp[k] for k in (*KEYS[:-1], "repeat")):
        raise ValueError("inconsistent audit and comparison identities")
    arm = a["arm"]
    b = a["result"] if arm == "nes" else a["result"]["modes"][arm]
    summary = comp["comparison"][law]
    if any(b.get(k) != summary.get(k) for k in ("status", "B_energies_Eh")):
        raise ValueError("audit and comparison disagree")
    row.update(
        status=b.get("status"),
        reason=b.get("reason"),
        C_gate_pass=b.get("C_gate_pass_bonferroni"),
        C_signed_r2_Eh2=b.get("C_signed_r2_Eh2"),
    )
    if b.get("B_energies_Eh") is None:
        return row, None
    n = b["B_group_numerators"]
    d = b["B_group_denominators"]
    rec = moments(n, d)
    if len(n) != a["groups"] or not np.allclose(rec["E_Eh"], b["B_energies_Eh"], atol=1e-9, rtol=0):
        raise ValueError("B moment replay mismatch")
    row.update(rec, **errors(rec["E_Eh"], ref))
    keys = [g["center_key"] for g in a["panels"]["B"]]
    if len(keys) != len(n) or len(set(keys)) != len(n):
        raise ValueError("missing or repeated B center keys")
    row["B_center_keys"] = keys
    if a["freeze_selection"]:
        if a.get("same_coefficients_as_original") is not True:
            row["unverified_fixed_selection"] = True
        raw = path.parent / "raw.npz"
        if raw.is_file():
            with np.load(raw, allow_pickle=False) as arrays:
                name = "coeff_" + arm
                coeff = arrays[name] if name in arrays.files else None
            if coeff is not None and np.isfinite(coeff).all():
                # Include log scales. Differences block pooling rather than assuming a common gauge.
                row["gauge_sha256"] = hashlib.sha256(
                    coeff.tobytes() + np.asarray(a["log_scales"], dtype=float).tobytes()
                ).hexdigest()
        if not row.get("gauge_sha256"):
            row["unverified_fixed_selection"] = True
    return row, (n, d)


def summarize(records, ref):
    rows = [x[0] for x in records]
    out = {k: rows[0][k] for k in KEYS}
    out.update(
        repeats=[r["repeat"] for r in rows],
        status_counts=dict(Counter(str(r["status"]) for r in rows)),
        n_archived=len(rows),
        n_with_B=sum(m is not None for _, m in records),
        ranking_allowed=False,
    )
    issues = []
    if any(r.get("branch") and r["branch"]["status"] != "linked" for r in rows):
        issues.append("training_link_unverified")
    if any(r["status"] != "ok" for r in rows):
        issues.append("non_ok_included")
    if any(r.get("reversed") for r in rows):
        issues.append("reversed_unverified_labels")
    if any(r.get("max_group_share", 0) > 0.25 for r in rows):
        issues.append("group_dominance")
    if any(
        r.get("conditional_gap_se_mEh") is None or max(r["conditional_gap_se_mEh"]) > 5
        for r in rows
    ):
        issues.append("coarse_precision_unresolved")
    out["warnings"] = issues
    keys = [k for r in rows for k in r.get("B_center_keys", [])]
    if len(set(keys)) != len(keys) or len(set(out["repeats"])) != len(rows):
        issues.append("duplicate_stream_or_repeat")
        return out
    if out["n_with_B"] != len(rows):
        issues.append("missing_B_no_subset_average")
        return out
    if out["freeze_selection"] and (
        any(r.get("unverified_fixed_selection") for r in rows)
        or len({r["gauge_sha256"] for r in rows}) != 1
    ):
        issues.append("fixed_columns_not_verified")
        return out
    e = np.array([r["E_Eh"] for r in rows])
    mu = e.mean(0)
    out.update(
        mean_E_Eh=mu.tolist(),
        error_of_mean_E=errors(mu, ref),
        mean_of_repeat_errors={
            k: float(np.mean([r[k] for r in rows])) for k in ("d_root_mEh", "d_gap_mEh")
        },
    )
    if len(rows) > 1:
        gaps = (e[:, 1:] - e[:, :1]) * 1000
        out["between_repeat_gap_sd_mEh"] = gaps.std(axis=0, ddof=1).tolist()
        out["nominal_repeat_mean_gap_se_mEh"] = (
            gaps.std(axis=0, ddof=1) / np.sqrt(len(rows))
        ).tolist()
    if out["freeze_selection"]:
        all_n, all_d = zip(*(m for _, m in records), strict=True)
        out["fixed_gauge_ratio_of_all_group_sums"] = moments(np.vstack(all_n), np.vstack(all_d))
    return out


def branch_budgets(rows):
    """Group verified timing labels only, never treat attempts as elapsed budgets."""
    by_parent = defaultdict(dict)
    for r in rows:
        b = r.get("branch")
        if not b or b["status"] != "linked":
            continue
        key = (r["arm"], r["seed"], b["start"], b["parent_input"])
        by_parent[key][b["run"]] = b
    results = []
    for (arm, seed, start, parent), runs in by_parent.items():
        times = [r["reported_train_s"] for r in runs.values()]
        ratio = None
        if len(times) > 1 and all(isinstance(t, (int, float)) and t > 0 for t in times):
            ratio = max(times) / min(times)
        results.append(
            dict(
                arm=arm,
                seed=seed,
                start=start,
                declared_parent=parent,
                train_max_min_ratio=ratio,
                wall_match_verified=False,
                runs=list(runs.values()),
            )
        )
    return results


def review(root, lock, reference):
    lock_data = _load(lock)
    ref = np.asarray(_load(reference)["energies_Eh"][:3], dtype=float)
    if ref.shape != (3,) or not np.isfinite(ref).all() or np.any(np.diff(ref) < 0):
        raise ValueError("invalid Fe20 reference")
    digest = _sha(lock)
    groups = defaultdict(list)
    rejected = []
    files = sorted((root / "rescore").glob("*/comparison.json")) + sorted(
        root.glob("judge_*/comparison.json")
    )
    if not files:
        raise ValueError("no c89a8e1 repair comparison archives under root")
    for path in files:
        try:
            comp = _load(path)
            if (
                comp["lock_sha256"] != digest
                or comp["lock_id"] != lock_data["lock_id"]
                or comp["case_id"] != "Fe20"
            ):
                raise ValueError("archive case or lock mismatch")
            branch = _branch(path.parent, comp)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rejected.append({"path": str(path), "reason": str(exc)})
            continue
        for law in ("original", "pooled"):
            try:
                item = _record(path.parent, comp, law, branch, ref)
                groups[tuple(item[0][k] for k in KEYS)].append(item)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                rejected.append({"path": str(path.parent / law), "reason": str(exc)})
    rows = [r for entries in groups.values() for r, _ in entries]
    return {
        "branch_budgets": branch_budgets(rows),
        "scope": "Conditional Fe20 audit. No root certification, ranking, cross-arm pairing or equal-wall claim. Repeats share one trained model. Check denominators, labels and independent seeds.",
        "reference_Eh": ref.tolist(),
        "reference_sha256": _sha(reference),
        "lock_sha256": digest,
        "rejected": rejected,
        "rows": rows,
        "aggregates": [summarize(entries, ref) for entries in groups.values()]
        if not rejected
        else [],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "lock", "reference", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(a.out)
    report = review(a.root, a.lock, a.reference)
    body = json.dumps(report, indent=2, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        f.write(body + "\n")
    if report["rejected"]:
        raise SystemExit("Invalid archives. See rejected. No repeat means generated.")


if __name__ == "__main__":
    main()
