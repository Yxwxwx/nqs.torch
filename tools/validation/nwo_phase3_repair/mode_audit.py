"""Frozen PRE snapshot diagnostics. No trainer writes, root reassignment or gate override.

Example: python -m tools.validation.nwo_phase3_repair.mode_audit \
  --diagnostic dev/dg8 --blocks dev/b8 --out dev/mode8.json --shifts 0 .15 .30 .60
The observed columns are those in diagnose.raw_moments, not a subsequent fitted model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, null_space

from .blocks import replace
from .diagnose import _sha

RTOL = 1e-10


def _herm(a):
    return (a + a.conj().swapaxes(-1, -2)) / 2


def _white(g, label):
    """Scale before checking rank. Never drop a near-null direction silently."""
    g = _herm(g)
    m = g.diagonal().real
    if not np.all(np.isfinite(g)) or np.any(m <= 0):
        raise ValueError(f"invalid Gram {label}")
    scale = 1 / np.sqrt(m)
    val, w = eigh(g * scale[:, None] * scale[None, :])
    if val[0] <= RTOL * val[-1]:
        raise ValueError(f"rank loss in {label}: {val[0] / val[-1]:.2g}")
    return (scale[:, None] * w) / np.sqrt(val), float(val[-1] / val[0])


def _ritz(s, k, label):
    w, cond = _white(s, label)
    e, r = eigh(_herm(w.conj().T @ k @ w))
    return e, w @ r, cond


def _proj(y, s, w):
    """Fraction of each physical column in span(Y) measured on s."""
    u, _ = _white(y.conj().T @ s @ y, "target exterior Y")
    overlaps = (y @ u).conj().T @ s @ w
    norm = np.sum(w.conj() * (s @ w), axis=0).real
    if np.any(norm <= 0):
        raise ValueError("zero witness")
    value = np.sum(abs(overlaps) ** 2, axis=0) / norm
    if np.any(value > 1 + 1e-7):
        raise ValueError("invalid projected norm")
    return np.clip(value, 0, 1)


def _energies(a, s, k):
    g = a.conj().T @ s @ a
    _white(g, "held columns")
    return (a.conj().T @ k @ a).diagonal().real / g.diagonal().real


def _holdout(a, s, k):
    """Evaluate fixed columns. Only the fit side was allowed to choose them."""
    sm, km = s.mean(0), k.mean(0)
    e = _energies(a, sm, km)
    out = {"rayleigh_Eh": e.tolist()}
    if len(s) >= 2:
        jack = np.stack(
            [_energies(a, sm * len(s) - si, km * len(s) - ki) for si, ki in zip(s, k, strict=True)]
        )
        out["conditional_jackknife_se_Eh"] = (jack.std(0) * np.sqrt(len(s) - 1)).tolist()
    return out


def _table(e, goals, shifts):
    """Number of strictly negative directions for each root, and worst margins."""
    out = {}
    for name, goal in goals.items():
        margin = e[None, :, None] - goal[None, None, :] + shifts[:, None, None]
        out[name] = dict(
            min_margin_by_shift_root_Eh=margin.min(1).tolist(),
            negative_count_by_shift_root=(margin < 0).sum(1).tolist(),
        )
    return out


def _slice(s, k, p, a, old, prop, shifts, hold=None):
    m = len(old)
    s = _herm(s.mean(0))
    k = _herm(k.mean(0))
    sd, kd = s[p:, p:], k[p:, p:]
    y = a[p:, :]
    # The target basis is never reselected using V. A target-only Ritz rotation
    # changes the individual Rayleigh quotients while preserving the trace.
    sc = a.conj().T @ s @ a
    kc = a.conj().T @ k @ a
    et, rot, _ = _ritz(sc, kc, "target")
    fixed = _energies(a, s, k)
    efull, full, cfull = _ritz(s, k, "[T,Z,F]")
    dval, d, cd = _ritz(sd, kd, "[Z,F]")
    fval, f, cf = _ritz(sd[m:, m:], kd[m:, m:], "[F]")
    f_ext = np.vstack((np.zeros_like(f), f))
    u, cg = _white(y.conj().T @ sd @ y, "Y")
    # The complement basis lives in the whitened D coordinates.
    z = null_space((y @ u).conj().T @ sd @ d, rcond=RTOL)
    if z.shape[1] != len(sd) - m:
        raise ValueError("unexpected complement rank")
    q = d @ z
    eval_perp, b, cp = _ritz(q.conj().T @ sd @ q, q.conj().T @ kd @ q, "D perpendicular to Y")
    perp = q @ b
    if np.linalg.norm((y @ u).conj().T @ sd @ perp) > 1e-7:
        raise ValueError("projection residual")
    if np.any(efull[:m] > et + 1e-7):
        raise ValueError("Ritz interlacing violation")
    fpart = np.linalg.svd((a @ rot)[:p], compute_uv=False)
    cos2 = np.linalg.svd((a @ rot).conj().T @ s @ full[:, :m], compute_uv=False) ** 2
    goals = {
        "old": old,
        "proposed": prop,
        "tracked_on_V": fixed,
        "target_ritz": et,
        "full_ritz": efull[:m],
    }
    result = {
        "tracked_Eh": fixed.tolist(),
        "tracked_minus_old_mEh": (1000 * (fixed - old)).tolist(),
        "tracked_minus_proposed_mEh": (1000 * (fixed - prop)).tolist(),
        "target_ritz_Eh": et.tolist(),
        "target_internal_splittings_mEh": (1000 * np.diff(et)).tolist(),
        "target_T_projection_singular_values": fpart.tolist(),
        "target_full_principal_cos2": cos2.tolist(),
        "target_minus_full_trace_mEh": float(1000 * (et - efull[:m]).sum()),
        "full_ritz_with_guard_Eh": efull[: m + 1].tolist(),
        "full_guard_gap_mEh": float(1000 * (efull[m] - efull[m - 1])),
        "normalized_gram_conditions": {"D": cd, "F": cf, "full": cfull, "Y": cg, "perp": cp},
        "Y_norm2": (y.conj().T @ sd @ y).diagonal().real.tolist(),
    }
    for name, e, w in (("D", dval, d), ("F", fval, f_ext), ("D_perp_Y", eval_perp, perp)):
        sub = dict(
            spectrum_Eh=e.tolist(),
            fraction_in_Y=_proj(y, sd, w).tolist(),
            comparison=_table(e, goals, shifts),
        )
        if hold is not None:
            sh, kh = hold[0][:, p:, p:], hold[1][:, p:, p:]
            test = _holdout(w, sh, kh)
            test["fraction_in_Y"] = _proj(y, sh.mean(0), w).tolist()
            test["frozen_margin_vs_max_proposed_Eh"] = (
                np.asarray(test["rayleigh_Eh"]) - prop.max()
            ).tolist()
            sub["held_fixed_vectors"] = test
        result[name] = sub
    if hold is not None:
        result["full_held_fixed_vectors"] = _holdout(full[:, : m + 1], *hold)
        result["target_held_fixed_vectors"] = _holdout(a @ rot, *hold)
    return result


def _triage(folds, prop, shifts):
    """Descriptive, intentionally conservative. Neither hypothesis has physical labels."""
    out = []
    for shift in shifts:
        rows = []
        for fold in folds:
            d = fold["D"]
            n = int(np.sum(np.array(d["spectrum_Eh"]) + shift < prop.max()))
            dh = d["held_fixed_vectors"]
            ch = fold["D_perp_Y"]["held_fixed_vectors"]

            def neg(v):
                return (
                    np.asarray(v["rayleigh_Eh"])
                    + shift
                    - prop.max()
                    + 2 * np.asarray(v["conditional_jackknife_se_Eh"])
                    < 0
                )

            # Opposite-half Y contamination can make a frozen complement
            # witness spurious. Suppress claims when contamination is large.
            leak = bool(np.any(neg(ch) & (np.asarray(ch["fraction_in_Y"]) < 0.1)))
            repeated = bool(n and np.all(neg(dh)[:n]))
            captured = bool(
                repeated
                and np.min(dh["fraction_in_Y"][:n]) >= 0.9
                and fold["D_perp_Y"]["spectrum_Eh"][0] + shift > prop.max()
            )
            rows.append((n, leak, captured, repeated))
        label = "inconclusive"
        if all(r[1] for r in rows):
            label = "negative_witness_outside_Y"
        elif all(r[2] for r in rows) and rows[0][0] == rows[1][0]:
            label = "negative_witness_mostly_in_Y"
        elif all(r[0] == 0 for r in rows):
            label = "no_negative_mode_observed_in_halves"
        elif all(r[3] for r in rows):
            label = "negative_witness_mixed_or_unresolved"
        out.append(
            {
                "shift_Eh": float(shift),
                "fit_negative_counts_vs_max_proposed": [r[0] for r in rows],
                "pattern": label,
            }
        )
    return out


def inspect_modes(s, k, p, a, old, prop, shifts):
    try:
        if len(s) < 4:
            raise ValueError("need >=4 independent V groups")
        mid = len(s) // 2
        center = _slice(s, k, p, a, old, prop, shifts)
        folds = [
            _slice(s[x], k[x], p, a, old, prop, shifts, (s[t], k[t]))
            for x, t in ((slice(None, mid), slice(mid, None)), (slice(mid, None), slice(None, mid)))
        ]
        return {
            "status": "diagnostic",
            "all_V": center,
            "cross_fits": folds,
            "patterns": _triage(folds, prop, shifts),
        }
    except (np.linalg.LinAlgError, ValueError) as exc:
        return {"status": "unresolved", "reason": str(exc)}


def audit(diagnostic, blocks, shifts):
    info = json.loads((diagnostic / "diagnose.json").read_text())
    meta = json.loads((blocks / "blocks.json").read_text())
    who = info["identity"]
    if (
        info.get("schema") != "nwo.repair.refresh_diagnostic.v1"
        or not who.get("model_digest")
        or meta["identity"] != who
        or not meta["exact_zz"]
        or meta["raw_moments_sha256"] != _sha(diagnostic / "raw_moments.npz")
        or meta["blocks_sha256"] != _sha(blocks / "blocks.npz")
    ):
        raise ValueError("incompatible archives or missing exact Kzz")
    with np.load(diagnostic / "raw_moments.npz", allow_pickle=False) as file:
        raw = dict(file)
    with np.load(blocks / "blocks.npz", allow_pickle=False) as file:
        d = dict(file)
    p, m = len(d["A"]), len(raw["E_old"])
    n = p + 2 * m
    old, prop = raw["E_old"], raw["E_proposed"]
    a = raw["columns_tracked"]
    s, k = raw["S_V"], raw["K_V"]
    v = info["validation"]
    shifts = np.asarray(shifts, dtype=float)
    if shifts.ndim != 1 or not shifts.size or np.any(shifts < 0) or not np.isfinite(shifts).all():
        raise ValueError("invalid shifts")
    if not all(np.isfinite(x).all() for x in (s, k, a, old, prop, *d.values())):
        raise ValueError("nonfinite input")
    if (
        s.shape != (v["groups"], n, n)
        or s.shape != k.shape
        or a.shape != (n, m)
        or p < m
        or m < 1
        or prop.shape != (m,)
        or old.shape != (m,)
        or d["S_ZZ"].shape != (m, m)
        or d["K_ZZ"].shape != (m, m)
        or d["S_ZF"].shape != (m, m)
        or d["K_TD"].shape != (p, 2 * m)
        or len(set(v["center_keys"])) != len(s)
        or not np.allclose(s[:, :p, :p], np.eye(p), rtol=0, atol=1e-8)
        or not np.allclose(k[:, :p, :p], d["A"], rtol=0, atol=1e-8)
        or np.max(abs(s[:, :p, p:])) > 1e-8
        or not np.allclose(prop, info["E_proposed_Eh"], rtol=0, atol=1e-10)
        or not np.allclose(old, info["E_old_Eh"], rtol=0, atol=1e-10)
    ):
        raise ValueError("archive shape, deterministic block or metadata mismatch")
    result = {
        "schema": "nwo.repair.mode_audit.v1",
        "scope": "diagnostic only, no gate override. Candidate energies are the original PRE proposal, never the separately fitted compensated model.",
        "interpretation": "Rows follow shifts, columns follow root order. Old, proposed and tracked use original labels. Ritz spectra are sorted. Cross-fits train on each V half and evaluate fixed vectors on the other. Counts belong to the fit half. Pattern screens use two conditional jackknife SE and 90% Y projection. No LMCT or global positivity inference.",
        "identity": who,
        "validation": v,
        "shifts_Eh": shifts.tolist(),
        "E_proposed_Eh": prop.tolist(),
        "E_old_Eh": old.tolist(),
        "proposed_minus_old_mEh": (1000 * (prop - old)).tolist(),
        "raw_moments_sha256": meta["raw_moments_sha256"],
        "blocks_sha256": meta["blocks_sha256"],
        "original": inspect_modes(s, k, p, a, old, prop, shifts),
    }
    try:
        _white(d["S_ZZ"], "ZZ")
        sg, kg = replace(s, k, d, float(old.mean()), "orthogonal")
        result["orthogonal"] = inspect_modes(sg, kg, p, a, old, prop, shifts)
    except (np.linalg.LinAlgError, ValueError) as exc:
        result["orthogonal"] = {"status": "unresolved", "reason": str(exc)}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("diagnostic", "blocks", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.15, 0.30, 0.60])
    args = ap.parse_args()
    result = audit(args.diagnostic, args.blocks, args.shifts)
    body = json.dumps(result, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as fh:
        fh.write(body + "\n")
    for mode in ("original", "orthogonal"):
        d = result[mode]
        print(mode, d.get("patterns", d.get("reason")))


if __name__ == "__main__":
    main()
