"""Read-only CPU replay of Phase 3 Fe20 v1 B-panel scores.

Run python -m tools.validation.nwo_phase3_repair.replay --demo or pass
--run-root logs/nwo_phase3/fe20_prod_v1 --out logs/repair/replay.json.
Only M, A1 and original A2 gauge groups enter fitting. No reference data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import build_sds_basis_map, select_nwo_a1_a2, subspace_overlap_cos2

P, M = 42, 3
RANK_TOL = 1e-10


def _gram(g: np.ndarray) -> dict:
    g = (g + g.conj().T) * 0.5
    d = g.diagonal().real
    if np.any(d <= 0):
        return {"gram_status": "nonpositive_diagonal"}
    gn = g / np.sqrt(d[:, None] * d[None, :])
    ev = np.linalg.eigvalsh(gn)
    return {
        "gram_status": "ok" if ev[0] > RANK_TOL * ev[-1] else "rank_loss",
        "normalized_gram_abs": np.abs(gn).tolist(),
        "max_offdiag_abs": float(np.abs(gn - np.eye(M)).max()),
        "normalized_gram_eigenvalues": ev.tolist(),
        "normalized_gram_cond": float(ev[-1] / ev[0]) if ev[0] > 0 else None,
    }


def _b_diagnostics(nums: np.ndarray, dens: np.ndarray) -> dict[str, Any]:
    """B-only estimates in the frozen fit order. Delete entire shared groups."""
    if nums.ndim != 2 or nums.shape != dens.shape or nums.shape[1] != M or not len(nums):
        raise ValueError("expected aligned [groups, 3] B numerators and denominators")
    if not np.isfinite(nums).all() or not np.isfinite(dens).all() or (dens < 0).any():
        raise ValueError("nonfinite B moment or negative norm")
    n, d = nums.sum(axis=0), dens.sum(axis=0)
    if np.any(d <= 0):
        raise ValueError("nonpositive B denominator")
    e = n / d
    gaps = (e[1:] - e[0]) * 1000
    result: dict[str, Any] = {
        "groups": len(nums),
        "energies_Eh": e.tolist(),
        "gaps_mEh": gaps.tolist(),
        "inverted_pairs_zero_based": [
            [i, j] for i in range(M) for j in range(i + 1, M) if e[j] < e[i]
        ],
        "max_group_norm_share": (dens.max(axis=0) / d).tolist(),
    }
    if len(nums) < 2 or np.any(d - dens <= 0):
        return {**result, "delete_one": {"status": "insufficient_norm_or_groups"}}
    loo = (n - nums) / (d - dens)
    loo_gaps = (loo[:, 1:] - loo[:, :1]) * 1000
    shift = np.abs(loo_gaps - gaps)
    result["delete_one"] = {
        "status": "ok",
        "max_abs_energy_change_mEh": (1000 * np.abs(loo - e).max(axis=0)).tolist(),
        "max_abs_gap_change_mEh": shift.max(axis=0).tolist(),
        "most_influential_gap_group_zero_based": shift.argmax(axis=0).tolist(),
        "gap_jackknife_se_mEh": (np.sqrt(len(nums) - 1) * np.std(loo_gaps, axis=0)).tolist(),
        "order_changes_on_deletion": bool(
            np.any(np.sign(loo[:, :, None] - loo[:, None, :]) != np.sign(e[:, None] - e[None, :]))
        ),
    }
    return result


def _readout(
    raw: dict[str, np.ndarray], L: np.ndarray, n_holdout: int, joint: bool
) -> tuple[dict[str, Any], np.ndarray | None]:
    s2 = raw["S_A2"][:-n_holdout].mean(axis=0)
    k2 = raw["K_A2"][:-n_holdout].mean(axis=0)
    sv = raw["S_A2"][-n_holdout:].mean(axis=0)
    sel = select_nwo_a1_a2(
        L.conj().T @ raw["S_A1"].mean(axis=0) @ L,
        L.conj().T @ raw["K_A1"].mean(axis=0) @ L,
        L.conj().T @ s2 @ L,
        L.conj().T @ k2 @ L,
        n_roots=M,
        n_guard=min(2, L.shape[1] - M),
        clusters=[M] if joint else None,
        rank_tol=RANK_TOL,
        guard_tol=1e-7,
        cluster_tol=1e-3,
    )
    if sel.coefficients is None:
        return {"fit_status": sel.status, "reason": sel.reason}, None
    c = L @ sel.coefficients
    gs = c.conj().T @ raw["S_B"] @ c
    ks = c.conj().T @ raw["K_B"] @ c
    g, k = gs.mean(axis=0), ks.mean(axis=0)
    info = _gram(g)
    trace = None
    if info["gram_status"] == "ok":
        trace = float(np.trace(np.linalg.solve(g, k)).real)
    b = _b_diagnostics(ks.diagonal(axis1=1, axis2=2).real, gs.diagonal(axis1=1, axis2=2).real)
    out = {
        "fit_status": sel.status,
        "cluster_widths": [int(block["width"]) for block in sel.clusters],
        "guard_gap_Eh": sel.min_guard_gap_Eh,
        "A2_fit": _gram(c.conj().T @ s2 @ c),
        "A2_holdout": _gram(c.conj().T @ sv @ c),
        "B": {**b, **info, "physical_trace_Eh": trace, "sum_individual_Eh": sum(b["energies_Eh"])},
    }
    return out, c


def _replay_space(raw: dict, L: np.ndarray, n_holdout: int) -> dict[str, Any]:
    if L.shape[1] <= M:
        return {"error": "no guard root"}
    old, c_old = _readout(raw, L, n_holdout, False)
    joint, c_joint = _readout(raw, L, n_holdout, True)
    result: dict[str, Any] = {"original": old, "joint_three": joint}
    if c_old is not None and c_joint is not None:
        sv = raw["S_A2"][-n_holdout:].mean(axis=0)
        try:
            result["same_span_min_cos2_holdout"] = subspace_overlap_cos2(c_old, c_joint, sv)
        except ValueError as exc:
            result["same_span_check_error"] = str(exc)
        a, b = old["B"]["physical_trace_Eh"], joint["B"]["physical_trace_Eh"]
        result["abs_trace_difference_mEh"] = None if a is None or b is None else 1000 * abs(a - b)
        result["joint_minus_original_mEh"] = (
            1000 * (np.array(joint["B"]["energies_Eh"]) - old["B"]["energies_Eh"])
        ).tolist()
    return result


def _match(energies: list[float] | None, archive: dict) -> dict:
    saved = archive.get("B_energies_Eh")
    if energies is None or saved is None:
        return {"status": "not_available"}
    err = float(np.max(np.abs(np.asarray(energies) - np.asarray(saved))))
    return {"status": "matched" if err <= 1e-8 else "mismatch", "max_abs_error_Eh": err}


def _load_raw(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    raw = {}
    with np.load(path, allow_pickle=False) as file:
        for role in ("M", "A1", "A2", "B"):
            s, k = file["S_" + role], file["K_" + role]
            if (
                s.ndim != 3
                or s.shape[1:] != (P + 2 * M, P + 2 * M)
                or not len(s)
                or s.shape != k.shape
            ):
                raise ValueError(f"{role} requires [groups, 48, 48] split moments")
            if not np.isfinite(s).all() or not np.isfinite(k).all():
                raise ValueError(f"nonfinite {role} moments")
            raw["S_" + role], raw["K_" + role] = s, k
    # Exact core block T†HT. Only M defines the reference split.
    a = raw["K_M"].mean(axis=0)[:P, :P]
    for role in ("M", "A1", "A2", "B"):
        if not np.allclose(raw["S_" + role][:, :P, :P], np.eye(P), atol=1e-9, rtol=0):
            raise ValueError(f"{role} core is incomplete")
        if not np.allclose(raw["K_" + role][:, :P, :P], a, atol=1e-8, rtol=0):
            raise ValueError(f"{role} core Hamiltonian differs")
    if np.max(np.abs(a.imag)) > 1e-10 or np.max(np.abs(a - a.conj().T)) > 1e-8:
        raise ValueError("invalid real Fe20 core Hamiltonian")
    eps, u = torch.linalg.eigh(torch.from_numpy(np.ascontiguousarray((a.real + a.real.T) / 2)))
    return raw, eps.numpy(), u.numpy()


def replay_audit(path: Path, holdout_a2_groups: int = 4) -> dict:
    """Inspect one v1 archive without training, checkpoint loading or DMRG access."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["case_id"] != "Fe20" or record["schema"] != "nwo.phase3.audit_report.v1":
        raise ValueError("requires a Fe20 nwo.phase3.audit_report.v1 archive")
    arm = record["arm"]
    res = record["result"]
    primary = res if arm == "nes" else res["primary"]
    meta = {k: record.get(k) for k in ("arm", "seed", "attempt", "stream_tag")}
    meta.update(archive_status=primary.get("status"), archive_reason=primary.get("reason"))
    if arm == "nes":
        meta["coverage"] = (
            "B ratios only. No raw NES A or B matrices for re-fitting or Gram checks."
        )
        if "B_group_numerators" in primary:
            b = _b_diagnostics(
                np.asarray(primary["B_group_numerators"]),
                np.asarray(primary["B_group_denominators"]),
            )
            meta.update(B=b, original_match=_match(b["energies_Eh"], primary))
        return meta
    raw, eps, u = _load_raw(path.with_name("raw_moments.npz"))
    n_holdout = min(max(1, holdout_a2_groups), len(raw["S_A2"]) - 1)
    if n_holdout <= 0:
        raise ValueError("separate A2 fit and holdout required")
    modes = {}
    for name, archived in res["modes"].items():
        bm = build_sds_basis_map(
            raw["S_M"].mean(axis=0), raw["K_M"].mean(axis=0), eps, u, m=M, mode=name
        )
        report: dict[str, Any] = {
            "archive_status": archived.get("status"),
            "dimension": bm.total_dim,
        }
        if bm.L is None or bm.status != "ok":
            report["basis_error"] = bm.reason
        else:
            try:
                report.update(_replay_space(raw, bm.L, n_holdout))
            except (ValueError, np.linalg.LinAlgError) as exc:
                report["error"] = str(exc)
        old = report.get("original", {}).get("B", {}).get("energies_Eh")
        report["original_match"] = _match(old, archived)
        modes[name] = report
    name = res["primary_mode"]
    meta.update(
        primary_mode=name,
        primary_original_match=modes[name]["original_match"],
        holdout_a2_groups=n_holdout,
        modes=modes,
    )
    return meta


def demo() -> dict:
    """Unbiased two-point A1 perturbations with exact A2 and B, in a five-state model."""
    s = np.eye(5)
    k = np.diag([0.0, 0.060, 0.062, 0.090, 0.100])
    cases = []
    for sign in (-1, 1):
        k1 = k.copy()
        k1[0, 1:3] = sign * np.array([0.30, 0.29])
        raw = {
            f"{label}_{role}": np.stack([arr] * 4)
            for role in ("A1", "A2", "B")
            for label, arr in (("S", s), ("K", k1 if role == "A1" else k))
        }
        data = _replay_space(raw, s, 2)
        np.testing.assert_allclose(
            data["joint_three"]["B"]["gaps_mEh"], [60.0, 62.0], atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(data["same_span_min_cos2_holdout"], 1.0, atol=1e-12)
        if max(data["original"]["B"]["gaps_mEh"]) > 3 or data["abs_trace_difference_mEh"] > 1e-8:
            raise AssertionError("unexpected demo behavior")
        cases.append({"sign": sign, **data})
    return {
        "scope": "synthetic equal-probability A1 perturbations only, no molecular evidence",
        "S": "I5",
        "diag_K_Eh": k.diagonal().tolist(),
        "K1_row0_cols12_Eh_before_sign": [0.30, 0.29],
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--run-root", "--root", type=Path, help="directory tree or one audit.json")
    parser.add_argument("--holdout-a2-groups", type=int, default=4)
    parser.add_argument("--out", type=Path, help="new file, defaults to stdout")
    args = parser.parse_args()
    if args.demo:
        result = demo()
    else:
        root = args.run_root
        paths = [root] if root.is_file() else sorted(root.rglob("audit.json"))
        if not paths:
            parser.error("no audit.json found")
        rows = []
        for path in paths:
            try:
                report = replay_audit(path, args.holdout_a2_groups)
            except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as exc:
                report = {"error": str(exc)}
            rows.append({"path": str(path), **report})
        result = {
            "schema": "nwo.phase3_repair.replay.v1",
            "scope": "diagnostic only, A-order held fixed on B, no repeat or C replay, no identity certification",
            "warning": "Inspect original_match before interpreting a joint readout. Archived failures remain failures.",
            "audits": rows,
        }
    body = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.out is None:
        print(body)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(body + "\n")


if __name__ == "__main__":
    main()
