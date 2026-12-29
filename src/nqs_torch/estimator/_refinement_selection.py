"""Select frozen Ritz candidates from exact energies or paired validation data only."""

from math import comb
from typing import Literal

import numpy as np
from scipy.stats import t as student_t

RefinementStatus = Literal["accepted", "no_gain", "unresolved", "invalid"]
type Selection = tuple[str, RefinementStatus, str]


def select_exact(fits, *, energy_tol, drift_tol) -> Selection:
    """Compare nested spaces using E0 for one root and the excited centroid otherwise."""
    if fits["bare"]["status"] != "ok":
        return "bare", "invalid", "bare_subspace_invalid"
    if len(fits) == 1:
        return "bare", "no_gain", "no_refinement_basis_provided"

    def score(energies):
        return energies[0] if len(energies) == 1 else np.mean(energies[1:])

    bare = fits["bare"]["energies_Eh"]
    best = score(bare)
    choice: Selection = "bare", "no_gain", "no_statistically_resolvable_gain"
    for name in ("reference", "reference_anchor"):
        if name not in fits:
            continue
        if fits[name]["status"] != "ok":
            if choice[0] == "bare":
                return "bare", "unresolved", f"{name}_unresolved_on_A"
            break
        energies = fits[name]["energies_Eh"]
        current = score(energies)
        drift = 1000.0 * (energies[0] - bare[0])
        if best - current > energy_tol and drift <= drift_tol + 1e-9:
            best = current
            suffix = "_with_anchor" if name == "reference_anchor" else ""
            choice = name, "accepted", f"exact_variational_improvement{suffix}"
    return choice


def select_paired(fits, panel, *, n_roots, groups, family_alpha, drift_tol) -> Selection:
    """Require each candidate to beat every planned smaller space on the same panel."""
    n_tests = comb(len(fits), 2)
    critical = float(student_t.ppf(1.0 - family_alpha / n_tests, groups - 1))
    panel["bonferroni_tests"] = n_tests
    panel["t_crit"] = critical

    def compare(a: str, b: str) -> tuple[RefinementStatus, str]:
        pair = panel["paired"].get(f"{a}_minus_{b}", {})
        if pair.get("status") != "ok":
            return "unresolved", "unresolved"
        gain = pair["gain_mEh"] - critical * pair["se_gain_mEh"]
        drift = pair["gs_drift_mEh"] + critical * pair["gs_drift_se_mEh"]
        if not (np.isfinite(gain) and np.isfinite(drift)):
            return "unresolved", "nonfinite"
        if gain <= 0.0:
            return "no_gain", f"no_gain(lcb={gain:+.3f})"
        if n_roots > 1 and drift > drift_tol:
            return "no_gain", f"gs_drift_exceeded(ub={drift:+.3f}>{drift_tol})"
        return "accepted", f"accepted(lcb={gain:+.3f})"

    planned = list(fits)
    choice: Selection = "bare", "no_gain", "no_statistically_resolvable_gain"
    for i, name in enumerate(planned[1:], start=1):
        reasons = []
        for other in planned[:i]:
            status, reason = compare(other, name)
            if status != "accepted":
                if choice[0] == "bare":
                    choice = "bare", status, f"{name}_{reason}"
                break
            reasons.append(reason)
        else:
            detail = reasons[0] if len(reasons) == 1 else f"beats_both({';'.join(reasons)})"
            choice = name, "accepted", f"{name}_{detail}"
    return choice
