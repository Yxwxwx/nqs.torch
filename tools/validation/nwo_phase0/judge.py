"""Strictly isolated CPU PySCF FCI blind audit for NWO Phase 0.

NEVER import this module from any training script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from pyscf import fci

from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.local_energy._one_hop import OneHop

from .common import (
    atomic_write_json,
    build_distinct_spin_heads,
    load_hamiltonian_from_npz,
)
from .prepare import load_reference


def build_fci_reference_in_nqs_basis(
    npz_path: Path,
    *,
    n_roots: int,
    deg_tol_Eh: float = 1e-8,
) -> dict[str, Any]:
    """Compute exact PySCF FCI eigenstates in target (nelec, two_s) and map to nqs.torch basis."""
    t0 = perf_counter()
    with np.load(npz_path, allow_pickle=False) as data:
        h1e = np.asarray(data["h1e"], dtype=np.float64)
        g2e = np.asarray(data["g2e"], dtype=np.float64)
        ecore = float(data["ecore"])
        nelec = (int(data["nelec"][0]), int(data["nelec"][1]))
        two_s = int(data["two_s"])
        ncas = int(h1e.shape[0])

    H = load_hamiltonian_from_npz(npz_path)
    dim = int(H.space.index.dimension)
    target_s2 = 0.25 * float(two_s * (two_s + 2))

    # Request extra roots to detect any degenerate boundary cluster above n_roots - 1.
    n_req = min(dim, max(n_roots + 6, 12))
    solver = fci.direct_spin1.FCI()
    solver = fci.addons.fix_spin_(solver, shift=0.5, ss=target_s2)
    solver.conv_tol = 1e-14
    solver.max_cycle = 500
    evals, evecs = solver.kernel(h1e, g2e, ncas, nelec, nroots=n_req, ecore=ecore)
    if n_req == 1:
        evals = [evals]
        evecs = [evecs]
    evals = np.asarray(evals, dtype=np.float64)

    # Map PySCF (alpha_str, beta_str) civec into nqs.torch interleaved (0, 1, 2, 3) basis.
    na, nb = nelec
    strs_a = fci.cistring.make_strings(range(ncas), na)
    strs_b = fci.cistring.make_strings(range(ncas), nb)
    n_a_str, n_b_str = len(strs_a), len(strs_b)
    assert n_a_str * n_b_str == dim

    # Build nqs.torch determinant rows and fermionic interleaving sign for every (ia, ib).
    bits_a = ((strs_a[:, None] >> np.arange(ncas)) & 1).astype(np.int64)  # [Na, L]
    bits_b = ((strs_b[:, None] >> np.arange(ncas)) & 1).astype(np.int64)  # [Nb, L]

    # Interleaving phase: moving alpha_p past beta_q for q < p (matching h6_fixture.py).
    rows_np = np.empty((dim, ncas), dtype=np.int64)
    phase_np = np.empty(dim, dtype=np.float64)
    cumsum_b_strict = np.cumsum(bits_b, axis=1) - bits_b  # [Nb, L]: count of beta in sites < p
    for ia in range(n_a_str):
        sl = slice(ia * n_b_str, (ia + 1) * n_b_str)
        rows_np[sl] = bits_a[ia][None, :] + 2 * bits_b
        swaps = np.sum(bits_a[ia][None, :] * cumsum_b_strict, axis=1) % 2
        phase_np[sl] = 1.0 - 2.0 * swaps

    rows_t = torch.from_numpy(rows_np)
    ranks = H.space.index.rank(rows_t).numpy()
    # Build inverse permutation: nqs_idx -> pyscf flat idx
    nqs_vecs = np.zeros((dim, len(evals)), dtype=np.float64)
    for k, cv in enumerate(evecs):
        flat = np.asarray(cv, dtype=np.float64).reshape(-1) * phase_np
        nqs_vecs[ranks, k] = flat

    # Filter strictly to eigenstates with S^2 == target_s2 via exact SpinSquaredOperator.
    all_rows = H.space.index.unrank(torch.arange(dim, dtype=torch.int64))
    s2_op = SpinSquaredOperator(H.space)
    ones = torch.ones(dim, dtype=torch.float64)
    op_h = OneHop.build(H, all_rows, ones)
    op_s2 = OneHop.build(s2_op, all_rows, ones)

    kept_e: list[float] = []
    kept_v: list[np.ndarray] = []
    for k in range(len(evals)):
        v = torch.from_numpy(nqs_vecs[:, k : k + 1])
        v = v / torch.linalg.vector_norm(v)
        _, minus_hv = op_h.apply(v, 0.0)
        hv = -minus_hv
        _, minus_s2v = op_s2.apply(v, 0.0)
        s2v = -minus_s2v
        e_chk = float((v.T @ hv).item())
        s2_chk = float((v.T @ s2v).item())
        res_h = float(torch.linalg.vector_norm(hv - e_chk * v).item())
        res_s2 = float(torch.linalg.vector_norm(s2v - target_s2 * v).item())
        if abs(s2_chk - target_s2) < 1e-6 and res_s2 < 1e-6:
            assert abs(e_chk - float(evals[k])) < 1e-8, (
                f"PySCF-to-nqs.torch Hamiltonian sign mismatch: {e_chk} vs {evals[k]}"
            )
            assert res_h < 1e-5, f"FCI eigenstate residual too large: {res_h:.3e}"
            kept_e.append(e_chk)
            kept_v.append(v[:, 0].numpy())

    assert len(kept_e) >= n_roots, (
        f"found only {len(kept_e)} FCI roots in spin sector for n_roots={n_roots}"
    )
    fci_e = np.array(kept_e, dtype=np.float64)
    fci_v = np.column_stack(kept_v)  # [dim, n_kept]

    # Identify degenerate boundary cluster at root n_roots - 1 within deg_tol_Eh.
    e_bound = fci_e[n_roots - 1]
    lower_non_boundary = [i for i in range(n_roots) if (e_bound - fci_e[i]) > deg_tol_Eh]
    boundary_cluster = [i for i in range(len(fci_e)) if abs(fci_e[i] - e_bound) <= deg_tol_Eh]
    boundary_degenerate = (len(boundary_cluster) > 1) and (max(boundary_cluster) >= n_roots)

    return {
        "H": H,
        "all_rows": all_rows,
        "op_h": op_h,
        "op_s2": op_s2,
        "target_s2": target_s2,
        "fci_energies_Eh": fci_e,
        "fci_vectors": fci_v,
        "n_roots": n_roots,
        "lower_non_boundary": lower_non_boundary,
        "boundary_cluster": boundary_cluster,
        "boundary_degenerate": boundary_degenerate,
        "fci_seconds": perf_counter() - t0,
    }


def subspace_overlap_sq(
    x_cols: np.ndarray,
    fci_info: dict[str, Any],
) -> float:
    """Compute min principal cosine^2 (handling degenerate boundary clusters via two inclusions)."""
    q_x, _ = np.linalg.qr(x_cols)
    n_roots = int(fci_info["n_roots"])
    fci_v = fci_info["fci_vectors"]
    if not fci_info["boundary_degenerate"]:
        q_t = fci_v[:, :n_roots]
        sv = np.linalg.svd(q_t.T @ q_x, compute_uv=False)
        return float(np.min(sv) ** 2)

    # Degenerate boundary:
    # 1. Lower non-boundary block must be fully contained in span(X).
    # 2. span(X) must be fully contained in expanded true space (lower + full boundary cluster).
    lower_idx = fci_info["lower_non_boundary"]
    expanded_idx = sorted(set(lower_idx) | set(fci_info["boundary_cluster"]))
    scores = []
    if lower_idx:
        sv_low = np.linalg.svd(fci_v[:, lower_idx].T @ q_x, compute_uv=False)
        scores.append(float(np.min(sv_low) ** 2))
    sv_exp = np.linalg.svd(fci_v[:, expanded_idx].T @ q_x, compute_uv=False)
    scores.append(float(np.min(sv_exp) ** 2))
    return float(min(scores))


def audit_snapshot(
    snapshot_path: Path,
    fci_info: dict[str, Any],
    *,
    ref_path: Path,
    width: int = 32,
    sets: int = 3,
    head_seed_stride: int = 1000,
) -> dict[str, Any]:
    """Blindly audit one sealed snapshot against exact FCI on CPU."""
    snap = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    H = fci_info["H"]
    all_rows = fci_info["all_rows"]
    op_h = fci_info["op_h"]
    op_s2 = fci_info["op_s2"]
    target_s2 = float(fci_info["target_s2"])
    n_roots = int(fci_info["n_roots"])
    fci_e = fci_info["fci_energies_Eh"][:n_roots]
    fci_gaps = fci_e - fci_e[0]

    arm = str(snap["arm"])
    seed = int(snap["seed"])
    ref = load_reference(ref_path, H.space, device="cpu")
    family = build_distinct_spin_heads(
        H.space,
        n_roots,
        seed,
        width=width,
        sets=sets,
        head_seed_stride=head_seed_stride,
        device="cpu",
    )
    family.load_state_dict(snap["model_state_dict"])
    family.eval()

    # Reconstruct full-space basis V and A-selected states X = V @ D_A.
    coeff_a = snap["a_coefficients"].to(torch.float64)
    b_energies = np.asarray(snap["b_energies_Eh"], dtype=np.float64)
    b_gaps = b_energies - b_energies[0]

    with torch.no_grad():
        if arm in ("nwo", "ritz"):
            ell = snap["log_scales"].to(torch.float64)
            outside = ~ref.is_core_mask(all_rows)
            raw = eval_scaled_amplitudes(family, all_rows, ell)
            Z = raw.masked_fill(~outside[:, None], 0.0)
            T = ref.lookup_T(all_rows)
            V = torch.cat((T, Z), dim=1)
        else:
            shifts = torch.tensor(snap["nes_global_shifts"], dtype=torch.float64)
            V = eval_scaled_amplitudes(family, all_rows, shifts)

        X = V @ coeff_a  # [dim, n_roots]
        # Exact normalization, energy, residual, and spin defect for each A-selected column.
        _, minus_hx = op_h.apply(X, 0.0)
        HX = -minus_hx
        _, minus_s2x = op_s2.apply(X, 0.0)
        S2X = -minus_s2x

        norms = torch.linalg.vector_norm(X, dim=0)
        exact_e = ((X.conj() * HX).real.sum(dim=0) / (norms**2)).numpy()
        exact_res = (
            torch.linalg.vector_norm(HX - X * torch.from_numpy(exact_e)[None, :], dim=0) / norms
        ).numpy()
        exact_spin_defect = (torch.linalg.vector_norm(S2X - target_s2 * X, dim=0) / norms).numpy()

        # Exact Ritz inside the same snapshot's span(V) for diagnostic decomposition.
        _, minus_hv = op_h.apply(V, 0.0)
        HV = -minus_hv
        S_ex = V.mH @ V
        K_ex = V.mH @ HV
        L_ex = HV.mH @ HV
        from nqs_torch.estimator import solve_nwo_ritz_from_moments

        p_ref = ref.p if arm in ("nwo", "ritz") else 0
        ex_ritz = solve_nwo_ritz_from_moments(S_ex, K_ex, L_ex, p=p_ref, n_roots=n_roots)
        exact_ritz_e = ex_ritz.energies.numpy()
        exact_ritz_res = ex_ritz.residuals.numpy()

    ov_sq = subspace_overlap_sq(X.numpy(), fci_info)
    gap_mEh = float(1e3 * np.max(np.abs(b_gaps - fci_gaps)))
    root_mEh = float(1e3 * np.max(np.abs(b_energies - fci_e)))
    b_vs_exact_mEh = float(1e3 * np.max(np.abs(b_energies - exact_e)))
    res_mEh = float(1e3 * np.max(exact_res))
    spin_max = float(np.max(exact_spin_defect))

    return {
        "arm": arm,
        "seed": seed,
        "attempt": int(snap["attempt"]),
        "gap_mEh": gap_mEh,
        "root_mEh": root_mEh,
        "res_mEh": res_mEh,
        "spin": spin_max,
        "overlap_sq": ov_sq,
        "b_vs_exact_mEh": b_vs_exact_mEh,
        "b_energies_Eh": b_energies.tolist(),
        "exact_a_state_energies_Eh": exact_e.tolist(),
        "exact_a_state_residuals_mEh": (1e3 * exact_res).tolist(),
        "exact_ritz_energies_Eh": exact_ritz_e.tolist(),
        "exact_ritz_max_root_err_mEh": float(1e3 * np.max(np.abs(exact_ritz_e - fci_e))),
        "exact_ritz_max_res_mEh": float(1e3 * np.max(exact_ritz_res)),
        "fci_energies_Eh": fci_e.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    npz_path = Path(lock["input_npz"])
    ref_path = Path(lock["reference_pt"])
    n_roots = int(lock["n_roots"])
    width = int(lock.get("width", 32))
    sets = int(lock.get("sets", 3))
    stride = int(lock.get("head_seed_stride", 1000))

    fci_info = build_fci_reference_in_nqs_basis(npz_path, n_roots=n_roots)
    results = []
    for snap_path in sorted(args.root.glob("**/snapshot_*.pt")):
        res = audit_snapshot(
            snap_path,
            fci_info,
            ref_path=ref_path,
            width=width,
            sets=sets,
            head_seed_stride=stride,
        )
        res["snapshot"] = str(snap_path)
        atomic_write_json(snap_path.with_suffix(".judge.json"), res)
        results.append(res)

    summary = {
        "lock_digest": lock["lock_digest"],
        "fci_energies_Eh": fci_info["fci_energies_Eh"][:n_roots].tolist(),
        "boundary_degenerate": bool(fci_info["boundary_degenerate"]),
        "fci_seconds": fci_info["fci_seconds"],
        "audited_snapshots": len(results),
    }
    atomic_write_json(args.root / "judge_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
