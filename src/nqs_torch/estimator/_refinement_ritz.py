"""Column balancing, rank checks and Ritz fits on nested model spaces."""

from typing import Any, Sequence

import numpy as np


def _solve_balanced_subspace_ritz(
    S: np.ndarray,
    K_c: np.ndarray,
    c_shift: float,
    n_roots: int,
    *,
    bare_indices: Sequence[int] = (),
    rank_tol: float = 1e-10,
) -> dict[str, Any]:
    """Column-balanced, Hermitianized generalized Ritz preserving the bare-head subspace first.

    Returns dict with ``status``, ``energies_Eh``, ``coeffs`` ([dim, n_roots]), ``effective_rank``,
    ``cond_raw``, ``cond_balanced``, ``anti_herm_S``, ``anti_herm_K``, ``bare_recon_err``.
    """
    dim = S.shape[0]
    if dim < n_roots or not (np.isfinite(S).all() and np.isfinite(K_c).all()):
        return {"status": "invalid", "reason": "nonfinite_or_insufficient_dim"}

    anti_S = float(np.max(np.abs(S - S.conj().T)))
    anti_K = float(np.max(np.abs(K_c - K_c.conj().T)))
    S_h = 0.5 * (S + S.conj().T)
    K_h = 0.5 * (K_c + K_c.conj().T)

    diag_s = np.real(np.diag(S_h))
    if np.any(diag_s < -1e-12 * max(float(np.max(np.abs(diag_s))), 1.0)):
        return {
            "status": "invalid",
            "reason": "negative_overlap_diagonal",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Drop exact-zero columns cleanly while checking bare columns remain active
    active = np.flatnonzero(diag_s > 0.0)
    if len(active) < n_roots:
        return {
            "status": "unresolved",
            "reason": "insufficient_nonzero_columns",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Prioritize bare_indices first so redundant added columns are pruned before bare columns
    bare_set = [i for i in bare_indices if i in active]
    added_set = [i for i in active if i not in bare_set]
    order = np.array(bare_set + added_set, dtype=np.int64)

    S_sub = S_h[np.ix_(order, order)]
    K_sub = K_h[np.ix_(order, order)]
    d_sub = np.real(np.diag(S_sub))
    inv_sqrt = 1.0 / np.sqrt(d_sub)
    S_bal = (inv_sqrt[:, None] * S_sub) * inv_sqrt[None, :]
    S_bal = 0.5 * (S_bal + S_bal.conj().T)

    ev_raw = np.linalg.eigvalsh(S_sub)
    cond_raw = float(ev_raw[-1] / ev_raw[0]) if ev_raw[0] > 0 else float("inf")
    ev_bal, U_bal = np.linalg.eigh(S_bal)
    cond_bal = float(ev_bal[-1] / ev_bal[0]) if ev_bal[0] > 0 else float("inf")

    if ev_bal[0] < -1e-6 * max(float(ev_bal[-1]), 1.0):
        return {
            "status": "unresolved",
            "reason": f"negative_overlap_eigenvalue:{ev_bal[0]:.3e}",
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Build whitening transform prioritizing bare columns first via Gram-Schmidt/Cholesky in S_bal
    # First check bare block rank
    n_bare = len(bare_set)
    if n_bare > 0:
        ev_b, U_b = np.linalg.eigh(S_bal[:n_bare, :n_bare])
        keep_b = ev_b > rank_tol * max(float(ev_b[-1]), 1e-300)
        if int(np.sum(keep_b)) < min(n_bare, n_roots):
            return {
                "status": "unresolved",
                "reason": "bare_subspace_rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_b = U_b[:, keep_b] / np.sqrt(ev_b[keep_b])[None, :]  # [n_bare, r_b]
        r_b = W_b.shape[1]
        if len(added_set) > 0:
            # Project added columns orthogonal to retained bare subspace in S_bal
            S_ba = S_bal[:n_bare, n_bare:]
            S_aa = S_bal[n_bare:, n_bare:]
            P_ba = W_b.conj().T @ S_ba  # [r_b, n_add]
            S_perp = S_aa - P_ba.conj().T @ P_ba
            S_perp = 0.5 * (S_perp + S_perp.conj().T)
            ev_p, U_p = np.linalg.eigh(S_perp)
            keep_p = ev_p > rank_tol * max(float(ev_bal[-1]), 1e-300)
            r_p = int(np.sum(keep_p))
            if r_p > 0:
                W_p = U_p[:, keep_p] / np.sqrt(ev_p[keep_p])[None, :]
                W_bal = np.zeros((len(order), r_b + r_p), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
                W_bal[:n_bare, r_b:] = -(W_b @ (P_ba @ W_p))
                W_bal[n_bare:, r_b:] = W_p
            else:
                W_bal = np.zeros((len(order), r_b), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
        else:
            W_bal = W_b
    else:
        keep = ev_bal > rank_tol * max(float(ev_bal[-1]), 1e-300)
        if int(np.sum(keep)) < n_roots:
            return {
                "status": "unresolved",
                "reason": "rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_bal = U_bal[:, keep] / np.sqrt(ev_bal[keep])[None, :]

    eff_rank = int(W_bal.shape[1])
    if eff_rank < n_roots:
        return {
            "status": "unresolved",
            "reason": f"effective_rank_{eff_rank}_lt_{n_roots}",
            "effective_rank": eff_rank,
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Map back to unbalanced active coordinates: W = diag(1/sqrt(d_sub)) @ W_bal
    W = inv_sqrt[:, None] * W_bal
    K_w = W.conj().T @ K_sub @ W
    K_w = 0.5 * (K_w + K_w.conj().T)
    evals, evecs = np.linalg.eigh(K_w)
    C_sub = W @ evecs[:, :n_roots]

    # Canonicalize phase of each root column
    for r in range(n_roots):
        v = C_sub[:, r]
        idx = int(np.argmax(np.abs(v)))
        if abs(v[idx]) > 0.0:
            if np.iscomplexobj(C_sub):
                C_sub[:, r] = v * np.conj(v[idx] / abs(v[idx]))
            elif v[idx] < 0:
                C_sub[:, r] = -v

    C_full = np.zeros((dim, n_roots), dtype=C_sub.dtype)
    C_full[order, :] = C_sub

    # Verify bare-subspace reconstruction error in the retained metric W_bal
    bare_recon_err = 0.0
    if n_bare > 0:
        # Projection of bare unit vectors onto retained W_bal in S_bal
        B_eye = np.eye(len(order), n_bare, dtype=S_bal.dtype)
        proj = W_bal @ (W_bal.conj().T @ (S_bal @ B_eye))
        diff = B_eye - proj
        bare_recon_err = float(
            np.sqrt(max(0.0, float(np.real(np.trace(diff.conj().T @ S_bal @ diff)))))
            / max(np.sqrt(float(n_bare)), 1.0)
        )

    return {
        "status": "ok",
        "energies_Eh": (c_shift + evals[:n_roots]).astype(np.float64),
        "coeffs": C_full,
        "effective_rank": eff_rank,
        "cond_raw": cond_raw,
        "cond_balanced": cond_bal,
        "anti_herm_S": anti_S,
        "anti_herm_K": anti_K,
        "bare_recon_err": bare_recon_err,
        "truncation_dropped": int(len(order) - eff_rank),
    }


def fit_subspaces(
    overlap: np.ndarray,
    shifted: np.ndarray,
    slices: dict[str, slice],
    *,
    c_shift: float,
    n_roots: int,
    rank_tol: float,
    outer_unestimated: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Fit the nested spaces in selection order and embed the roots in the full column layout."""

    def indices(key: str) -> list[int]:
        block = slices.get(key)
        return list(range(block.start, block.stop)) if block is not None else []

    net = indices("net")
    ref, extra = indices("ref"), indices("extra")
    anchor, extra_anchor = indices("anchor"), indices("extra_anchor")
    spaces = {"bare": net}
    if ref or extra:
        spaces["reference"] = ref + extra + net
    if anchor or extra_anchor:
        spaces["reference_anchor"] = ref + anchor + extra + extra_anchor + net

    fits: dict[str, dict[str, Any]] = {}
    coefficients: dict[str, np.ndarray] = {}
    for name, columns in spaces.items():
        if outer_unestimated:
            fits[name] = {"status": "unresolved", "reason": "outer_space_unestimated"}
            continue
        block = np.ix_(columns, columns)
        fit = _solve_balanced_subspace_ritz(
            overlap[block],
            shifted[block],
            c_shift,
            n_roots,
            bare_indices=range(len(columns) - len(net), len(columns)),
            rank_tol=rank_tol,
        )
        if fit["status"] == "ok":
            roots = fit.pop("coeffs")
            full = np.zeros((len(overlap), n_roots), dtype=roots.dtype)
            full[columns] = roots
            coefficients[name] = full
        fits[name] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()}
    return fits, coefficients
