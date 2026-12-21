"""Prepare frozen integrals, shell-boundary checks, NWOReference, and zero-training baselines.

No FCI energies or labels are written into input.npz or manifest.json.
"""

from __future__ import annotations

import argparse
import itertools as it
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy.linalg as la
import torch
from scipy.special import erf

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import NWOReference, solve_generalized_ritz
from nqs_torch.local_energy._one_hop import OneHop

from .common import (
    CASE_SPECS,
    atomic_torch_save,
    atomic_write_json,
    file_sha256,
    git_head_sha,
)

BOHR_A = 0.529177210903


def _h6_lowdin_ao_integrals(
    n: int = 6, spacing: float = 1.8
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Hydrogen STO-3G in the symmetric Löwdin AO basis (identical to reference/h6_fixture.py)."""
    z = np.arange(n, dtype=np.float64) * spacing / BOHR_A
    exp = np.array([3.425250914, 0.6239137298, 0.1688554040], dtype=np.float64)
    coeff = np.array([0.1543289673, 0.5353281423, 0.4446345422], dtype=np.float64)
    x, y, i, j = (v.ravel() for v in np.indices((n, n, 3, 3)))
    p = exp[i] + exp[j]
    mu = exp[i] * exp[j] / p
    R = (exp[i] * z[x] + exp[j] * z[y]) / p
    t = mu * (z[x] - z[y]) ** 2
    b = coeff * (2 * exp / np.pi) ** 0.75
    pref = b[i] * b[j] * np.exp(-t)

    def f0(u: np.ndarray) -> np.ndarray:
        s = np.sqrt(u)
        return (
            np.sqrt(np.pi)
            / 2
            * np.divide(erf(s), s, out=np.full_like(s, 2 / np.sqrt(np.pi)), where=s > 0)
        )

    def contract2(val: np.ndarray) -> np.ndarray:
        return val.reshape(n, n, 9).sum(-1)

    ov = pref * (np.pi / p) ** 1.5
    T = ov * mu * (3 - 2 * t)
    V = -pref * 2 * np.pi / p * f0(p[:, None] * (R[:, None] - z) ** 2).sum(1)
    S = contract2(ov)
    h = contract2(T + V)
    sum_p = p[:, None] + p
    rho = (p[:, None] * p) / sum_p
    b2 = pref / p
    g = 2 * np.pi**2.5 * (b2[:, None] * b2) / np.sqrt(sum_p) * f0(rho * (R[:, None] - R) ** 2)
    g = g.reshape(n, n, 9, n, n, 9).sum((2, 5))
    e, U = la.eigh(S)
    assert e[0] > 1e-10
    L = (U * e ** (-0.5)) @ U.T
    orth_err = float(np.max(np.abs(L.T @ S @ L - np.eye(n))))
    assert orth_err < 1e-12
    h1e = L.T @ h @ L
    g2e = np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, L, L, L, L, optimize=True)
    ecore = float(sum(1.0 / abs(a - b) for a, b in it.combinations(z, 2)))
    meta = {
        "mo_coeff": L,
        "mo_energy": np.zeros(n, dtype=np.float64),
        "mo_occ": np.ones(n, dtype=np.float64),
        "ao_orth_error": orth_err,
        "core_boundary_gap_Eh": None,
        "active_boundary_gap_Eh": None,
        "input_split_shell": False,
        "rohf_energy_Eh": None,
    }
    return h1e, g2e, ecore, meta


def _pyscf_cas_integrals(
    case_id: str,
    spec: dict[str, Any],
    *,
    shell_tol_Eh: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    from pyscf import ao2mo, gto, mcscf, scf

    dist = float(spec["distance_angstrom"])
    basis = str(spec["basis"])
    two_s = int(spec["two_s"])
    ncore = int(spec["ncore"])
    ncas = int(spec["ncas"])
    nelec = tuple(int(v) for v in spec["nelec"])

    if case_id == "h2":
        atom = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, dist))]
        mol = gto.M(atom=atom, basis=basis, spin=two_s, symmetry=False, verbose=0)
        mf = scf.RHF(mol)
    else:
        atom = [("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, dist))]
        mol = gto.M(atom=atom, basis=basis, spin=two_s, symmetry=False, verbose=0)
        mf = scf.ROHF(mol)

    mf.conv_tol = 1e-12
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge for {case_id}")

    mo_energy = np.asarray(mf.mo_energy, dtype=np.float64)
    mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
    mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64)

    # Verify core orbitals are all doubly occupied and no occupied orbital is dropped into virtuals.
    act_end = ncore + ncas
    if ncore > 0 and not np.allclose(mo_occ[:ncore], 2.0):
        raise RuntimeError(
            f"{case_id}: core orbitals are not all doubly occupied: {mo_occ[:ncore]}"
        )
    if act_end < len(mo_occ) and not np.allclose(mo_occ[act_end:], 0.0):
        raise RuntimeError(
            f"{case_id}: virtual orbitals have nonzero occupation: {mo_occ[act_end:]}"
        )

    core_gap = float(mo_energy[ncore] - mo_energy[ncore - 1]) if ncore > 0 else None
    act_gap = (
        float(mo_energy[act_end] - mo_energy[act_end - 1]) if act_end < len(mo_energy) else None
    )
    split_shell = bool(
        (core_gap is not None and core_gap < shell_tol_Eh)
        or (act_gap is not None and act_gap < shell_tol_Eh)
    )

    cas = mcscf.CASCI(mf, ncas=ncas, nelecas=nelec)
    cas.ncore = ncore
    h1e, ecore = cas.get_h1eff(mo_coeff)
    g2e_packed = cas.get_h2eff(mo_coeff)
    g2e = ao2mo.restore(1, g2e_packed, ncas)
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e = np.asarray(g2e, dtype=np.float64)
    ecore = float(ecore)

    meta = {
        "mo_coeff": mo_coeff,
        "mo_energy": mo_energy,
        "mo_occ": mo_occ,
        "core_boundary_gap_Eh": core_gap,
        "active_boundary_gap_Eh": act_gap,
        "input_split_shell": split_shell,
        "rohf_energy_Eh": float(mf.e_tot),
    }
    return h1e, g2e, ecore, meta


def _generate_patterns(case_id: str, spec: dict[str, Any]) -> list[tuple[int, ...]]:
    ncas = int(spec["ncas"])
    n_alpha, n_beta = (int(v) for v in spec["nelec"])
    ref_kind = str(spec["reference"])
    if ref_kind == "all_singly_occupied":
        return [tuple([1] * ncas)]
    if ref_kind == "rohf_plus_singles_spin_complete":
        # ROHF determinant in interleaved encoding: 3 (doubly occ), 1 (alpha singly occ), 0 (empty).
        n_double = n_beta
        n_open = n_alpha - n_beta
        n_empty = ncas - n_double - n_open
        seed = [3] * n_double + [1] * n_open + [0] * n_empty
        keys = {tuple(seed)}
        for bit in (1, 2):
            for i, a in enumerate(seed):
                for j, b in enumerate(seed):
                    if (a & bit) and not (b & bit):
                        row = list(seed)
                        row[i] ^= bit
                        row[j] ^= bit
                        keys.add(tuple(row))
        groups = sorted({tuple((n & 1) + (n >> 1) for n in row) for row in keys})
        return groups
    raise ValueError(f"unknown reference kind: {ref_kind}")


def _zero_training_baselines(H, ref: NWOReference, n_roots: int) -> dict[str, Any]:
    """Compute zero-training T-only and [T, B U_0] Ritz baselines (no FCI labels)."""
    t0 = perf_counter()
    evals_t, _ = torch.linalg.eigh(ref.A)
    e_t = evals_t[:n_roots].to(torch.float64)
    block0 = ref.initial(n_roots=n_roots, downshift=0.0)
    r_norms = block0.source_norms
    # Exact eigen-residual of T u_i is ||B u_i|| because H (T u_i) - e_i (T u_i) = B u_i.
    t_only_sec = perf_counter() - t0

    # [T, B U_0] one-hop expansion Ritz baseline.
    t1 = perf_counter()
    R0 = block0.R  # [Ns, m] on ref.ht_keys
    # Evaluate H on R0 via OneHop.build(H, ht_rows, ones) and pull.
    ext_mask = ~ref.is_core_mask(H.space.index.unrank(ref.ht_keys))
    ext_keys = ref.ht_keys[ext_mask]
    R_ext = R0[ext_mask]
    ext_rows = H.space.index.unrank(ext_keys)
    # Build H R_ext via tiled OneHop.
    tile = 64
    hr_keys_list, hr_vals_list = [], []
    for s in range(0, len(ext_rows), tile):
        tx = ext_rows[s : s + tile]
        tr = R_ext[s : s + tile]
        op = OneHop.build(H, tx, torch.ones(len(tx), dtype=torch.float64))
        part = -op.pull(torch.stack((torch.zeros_like(tr), tr)), 0.0)
        hr_keys_list.append(H.space.index.rank(op.states))
        hr_vals_list.append(part.to(ref.dtype))
    all_k = torch.cat(hr_keys_list, dim=0)
    all_v = torch.cat(hr_vals_list, dim=0)
    hr_keys, inv = torch.unique(all_k, sorted=True, return_inverse=True)
    HR = torch.zeros((len(hr_keys), n_roots), dtype=ref.dtype)
    HR.index_add_(0, inv, all_v)

    # Assemble exact Gram S and Hamiltonian K on V = [T, R_ext]:
    # S_TT = I, S_TR = 0, S_RR = R_ext^H R_ext
    # K_TT = A, K_TR = B^H R_ext = R_ext^H B (so K_TR = (B_ext)^H R_ext), K_RR = R_ext^H (H R_ext)
    p = ref.p
    B_ext = ref.B[ext_mask]
    S_rr = R_ext.mH @ R_ext
    K_tr = B_ext.mH @ R_ext
    # Extract HR on ext_keys for K_rr
    pos = torch.searchsorted(hr_keys, ext_keys)
    found = (pos < len(hr_keys)) & (hr_keys[pos.clamp(max=len(hr_keys) - 1)] == ext_keys)
    HR_on_ext = torch.zeros_like(R_ext)
    HR_on_ext[found] = HR[pos[found]]
    K_rr = R_ext.mH @ HR_on_ext

    S = torch.zeros((p + n_roots, p + n_roots), dtype=ref.dtype)
    S[:p, :p] = torch.eye(p, dtype=ref.dtype)
    S[p:, p:] = S_rr
    K = torch.zeros((p + n_roots, p + n_roots), dtype=ref.dtype)
    K[:p, :p] = ref.A
    K[:p, p:] = K_tr
    K[p:, :p] = K_tr.mH
    K[p:, p:] = 0.5 * (K_rr + K_rr.mH)

    ritz = solve_generalized_ritz(
        S, K, rank_tol=1e-10, require_full_rank=False, compute_nes_direct=False
    )
    e_tb = ritz.energies[:n_roots].to(torch.float64)
    coeff = ritz.eigenvectors[:, :n_roots]
    # Exact residual ||(H - E_i) (T d_P + R d_R)|| on merged keys of HT and HR:
    # We compute L = (HV)^H (HV) exact on merged keys!
    merged_keys = torch.unique(torch.cat((ref.ht_keys, hr_keys)), sorted=True)
    HV = torch.zeros((len(merged_keys), p + n_roots), dtype=ref.dtype)
    pos_ht = torch.searchsorted(merged_keys, ref.ht_keys)
    HV[pos_ht, :p] = ref.HT
    pos_hr = torch.searchsorted(merged_keys, hr_keys)
    HV[pos_hr, p:] = HR
    L = HV.mH @ HV
    x_s = (coeff.mH @ S @ coeff).diagonal().real
    x_k = (coeff.mH @ K @ coeff).diagonal().real
    x_l = (coeff.mH @ L @ coeff).diagonal().real
    res_tb = ((x_l - 2.0 * e_tb * x_k + (e_tb**2) * x_s).clamp(min=0.0) / x_s).sqrt()
    tb_sec = perf_counter() - t1

    probe = ref.check_negative_curvature_probe(H, block0)
    return {
        "T_only": {
            "energies_Eh": [float(v) for v in e_t.tolist()],
            "gaps_mEh": [float(1e3 * (v - e_t[0])) for v in e_t.tolist()],
            "residuals_mEh": [float(1e3 * v) for v in r_norms.tolist()],
            "seconds": t_only_sec,
        },
        "T_plus_BU0": {
            "energies_Eh": [float(v) for v in e_tb.tolist()],
            "gaps_mEh": [float(1e3 * (v - e_tb[0])) for v in e_tb.tolist()],
            "residuals_mEh": [float(1e3 * v) for v in res_tb.tolist()],
            "effective_rank": int(ritz.effective_rank),
            "seconds": tb_sec,
        },
        "initial_negative_curvature_probe": probe,
    }


def prepare_case(case_id: str, out_dir: Path, *, shell_tol_Eh: float = 1e-8) -> dict[str, Any]:
    if case_id not in CASE_SPECS:
        raise ValueError(f"unknown case {case_id!r}; expected one of {sorted(CASE_SPECS)}")
    spec = CASE_SPECS[case_id]
    out_dir.mkdir(parents=True, exist_ok=True)
    t_int0 = perf_counter()
    if case_id == "h6":
        h1e, g2e, ecore, meta = _h6_lowdin_ao_integrals(6, float(spec["distance_angstrom"]))
    else:
        h1e, g2e, ecore, meta = _pyscf_cas_integrals(case_id, spec, shell_tol_Eh=shell_tol_Eh)
    integral_sec = perf_counter() - t_int0

    npz_path = out_dir / "input.npz"
    np.savez_compressed(
        npz_path,
        h1e=h1e,
        g2e=g2e,
        ecore=np.float64(ecore),
        nelec=np.array(spec["nelec"], dtype=np.int64),
        two_s=np.int64(spec["two_s"]),
        ncore=np.int64(spec["ncore"]),
        ncas=np.int64(spec["ncas"]),
        mo_coeff=meta["mo_coeff"],
        mo_energy=meta["mo_energy"],
        mo_occ=meta["mo_occ"],
    )

    ne_total = int(spec["nelec"][0] + spec["nelec"][1])
    two_sz = int(spec["nelec"][0] - spec["nelec"][1])
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(int(spec["ncas"]), target=driver.Q(ne_total, two_sz))
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)
    assert int(H.space.index.dimension) == int(spec["dimension"]), (
        f"dimension mismatch: {H.space.index.dimension} != {spec['dimension']}"
    )

    patterns = _generate_patterns(case_id, spec)
    ref = NWOReference.from_patterns(H, patterns, two_s=int(spec["two_s"]))
    if "core_rows" in spec:
        assert ref.n_core_rows == int(spec["core_rows"]), (
            f"{case_id}: core_rows {ref.n_core_rows} != {spec['core_rows']}"
        )
    if "p" in spec:
        assert ref.p == int(spec["p"]), f"{case_id}: p {ref.p} != {spec['p']}"

    n_roots = len(spec["roots"])
    baselines = _zero_training_baselines(H, ref, n_roots)

    ref_path = out_dir / "reference.pt"
    atomic_torch_save(
        ref_path,
        {
            "case_id": case_id,
            "two_s": ref.two_s,
            "patterns": ref.patterns,
            "core_rows": ref.core_rows.cpu(),
            "core_keys": ref.core_keys.cpu(),
            "T_core": ref.T_core.cpu(),
            "A": ref.A.cpu(),
            "ht_keys": ref.ht_keys.cpu(),
            "HT": ref.HT.cpu(),
            "B": ref.B.cpu(),
            "hamiltonian_digest": ref.hamiltonian_digest,
            "digest": ref.digest,
            "anti_hermitian_error": ref.anti_hermitian_error,
            "orthogonality_error": ref.orthogonality_error,
            "core_b_error": ref.core_b_error,
            "build_seconds": ref.build_seconds,
        },
    )

    manifest = {
        "case_id": case_id,
        "git_head": git_head_sha(),
        "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
        "input_npz": str(npz_path),
        "input_npz_sha256": file_sha256(npz_path),
        "reference_pt": str(ref_path),
        "reference_pt_sha256": file_sha256(ref_path),
        "ecore_Eh": ecore,
        "integral_seconds": integral_sec,
        "rohf_energy_Eh": meta["rohf_energy_Eh"],
        "core_boundary_gap_Eh": meta["core_boundary_gap_Eh"],
        "active_boundary_gap_Eh": meta["active_boundary_gap_Eh"],
        "input_split_shell": bool(meta["input_split_shell"]),
        "mo_energy_Eh": [float(v) for v in meta["mo_energy"].tolist()],
        "mo_occ": [float(v) for v in meta["mo_occ"].tolist()],
        "reference": ref.metadata(),
        "zero_training_baselines": baselines,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def load_reference(ref_path: Path, space, *, device: str | torch.device = "cpu") -> NWOReference:
    """Reload a frozen NWOReference from reference.pt onto ``device``."""
    data = torch.load(ref_path, map_location="cpu", weights_only=False)
    ref = NWOReference(
        space=space,
        two_s=int(data["two_s"]),
        patterns=tuple(tuple(int(x) for x in p) for p in data["patterns"]),
        core_rows=data["core_rows"],
        core_keys=data["core_keys"],
        T_core=data["T_core"],
        A=data["A"],
        ht_keys=data["ht_keys"],
        HT=data["HT"],
        B=data["B"],
        hamiltonian_digest=str(data["hamiltonian_digest"]),
        digest=str(data["digest"]),
        spin_complete=True,
        mask_exact=True,
        anti_hermitian_error=float(data["anti_hermitian_error"]),
        orthogonality_error=float(data["orthogonality_error"]),
        core_b_error=float(data["core_b_error"]),
        build_seconds=float(data["build_seconds"]),
    )
    return ref.to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, choices=sorted(CASE_SPECS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = prepare_case(args.case, args.out)
    print(
        json.dumps(
            {
                "case_id": manifest["case_id"],
                "input_split_shell": manifest["input_split_shell"],
                "core_rows": manifest["reference"]["n_core_rows"],
                "p": manifest["reference"]["p"],
                "support_rows": manifest["reference"]["n_support_rows"],
                "support_fraction": manifest["reference"]["support_fraction"],
                "T_only_energies_Eh": manifest["zero_training_baselines"]["T_only"]["energies_Eh"],
                "T_plus_BU0_energies_Eh": manifest["zero_training_baselines"]["T_plus_BU0"][
                    "energies_Eh"
                ],
                "T_plus_BU0_residuals_mEh": manifest["zero_training_baselines"]["T_plus_BU0"][
                    "residuals_mEh"
                ],
                "neg_curv_probe": manifest["zero_training_baselines"][
                    "initial_negative_curvature_probe"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
