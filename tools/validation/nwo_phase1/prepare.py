"""Phase 1 frozen H2O input generator (W9, W12, W23) with memory pre-check, NWOReference, and Z^0."""

from __future__ import annotations

import argparse
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    estimate_nwo_reference_memory_bytes,
)
from tools.validation.nwo_phase0.common import atomic_torch_save, atomic_write_json

WATER_CASES: dict[str, dict[str, Any]] = {
    "W9": {"basis": "6-31g", "ncas": 9, "dim_ms0": 15876, "core_rows": 41, "p": 21},
    "W12": {"basis": "6-31g", "ncas": 12, "dim_ms0": 245025, "core_rows": 65, "p": 33},
    "W23": {"basis": "cc-pvdz", "ncas": 23, "dim_ms0": 78411025, "core_rows": 153, "p": 77},
}

DOWNSHIFT_LADDER: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30)


def single_excitation_patterns(n_orb: int, n_occ: int = 4) -> list[tuple[int, ...]]:
    """RHF + all single-excitation spatial occupation patterns for closed-shell (n_occ, n_occ)."""
    rhf = [2] * n_occ + [0] * (n_orb - n_occ)
    pats = [tuple(rhf)]
    for i in range(n_occ):
        for a in range(n_occ, n_orb):
            p = rhf.copy()
            p[i] = 1
            p[a] = 1
            pats.append(tuple(p))
    return pats


def load_water_hamiltonian(npz_path: Path) -> tuple[Any, dict[str, Any]]:
    """Load frozen H2O integrals from NPZ into a QC Hamiltonian (no PySCF needed)."""
    with np.load(npz_path, allow_pickle=False) as data:
        h1e = np.ascontiguousarray(data["h1e"], dtype=np.float64)
        g2e = np.ascontiguousarray(data["g2e"], dtype=np.float64)
        ecore = float(data["ecore"])
        nelec = tuple(int(v) for v in data["nelec"].tolist())
        two_s = int(data["two_s"])
        ncas = int(data["ncas"])
        ncore = int(data["ncore"])
    n_alpha, n_beta = nelec
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(ncas, target=driver.Q(n_alpha + n_beta, n_alpha - n_beta))
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)
    meta = {
        "ncas": ncas,
        "ncore": ncore,
        "nelec": list(nelec),
        "two_s": two_s,
        "ecore": ecore,
        "dimension": int(H.space.index.dimension),
    }
    return H, meta


def save_reference_and_anchor(
    ref: NWOReference, anchor: NWOAnalyticAnchor, out_dir: Path
) -> tuple[Path, Path]:
    ref_path = out_dir / "reference.pt"
    anc_path = out_dir / "anchor.pt"
    atomic_torch_save(
        ref_path,
        {
            "version": 1,
            "two_s": ref.two_s,
            "patterns": [list(p) for p in ref.patterns],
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
    atomic_torch_save(
        anc_path,
        {
            "version": 1,
            "keys": anchor.keys.cpu(),
            "values": anchor.values.cpu(),
            "sigma0": anchor.sigma0.cpu(),
            "min_denominator": float(anchor.min_denominator),
            "reference_digest": anchor.reference_digest,
            "block0_digest": anchor.block0_digest,
            "digest": anchor.digest,
        },
    )
    return ref_path, anc_path


def load_reference_and_anchor(
    out_dir: Path, space, *, device: str | torch.device = "cpu"
) -> tuple[NWOReference, NWOAnalyticAnchor]:
    dev = torch.device(device)
    rp = torch.load(out_dir / "reference.pt", map_location="cpu", weights_only=True)
    ref = NWOReference(
        space=space,
        two_s=int(rp["two_s"]),
        patterns=tuple(tuple(int(v) for v in p) for p in rp["patterns"]),
        core_rows=rp["core_rows"].to(dev),
        core_keys=rp["core_keys"].to(dev),
        T_core=rp["T_core"].to(dev),
        A=rp["A"].to(dev),
        ht_keys=rp["ht_keys"].to(dev),
        HT=rp["HT"].to(dev),
        B=rp["B"].to(dev),
        hamiltonian_digest=str(rp["hamiltonian_digest"]),
        digest=str(rp["digest"]),
        spin_complete=True,
        mask_exact=True,
        anti_hermitian_error=float(rp["anti_hermitian_error"]),
        orthogonality_error=float(rp["orthogonality_error"]),
        core_b_error=float(rp["core_b_error"]),
        build_seconds=float(rp["build_seconds"]),
    )
    ap = torch.load(out_dir / "anchor.pt", map_location="cpu", weights_only=True)
    anc = NWOAnalyticAnchor(
        keys=ap["keys"].to(dev),
        values=ap["values"].to(dev),
        sigma0=ap["sigma0"].to(dev),
        min_denominator=float(ap["min_denominator"]),
        reference_digest=str(ap["reference_digest"]),
        block0_digest=str(ap["block0_digest"]),
        digest=str(ap["digest"]),
    )
    return ref, anc


def prepare_water_case(
    case_id: str, out_dir: Path, *, memory_budget_mib: int = 2048
) -> dict[str, Any]:
    """Generate frozen RHF integrals, NWOReference, and v=0 NWOAnalyticAnchor for W9/W12/W23."""
    import pyscf
    from pyscf import ao2mo, gto, mcscf, scf

    if case_id not in WATER_CASES:
        raise ValueError(f"Unknown Phase 1 water case {case_id!r}; expected {list(WATER_CASES)}")
    spec = WATER_CASES[case_id]
    n = int(spec["ncas"])
    basis = str(spec["basis"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    angle_rad = np.deg2rad(104.5 / 2.0)
    x_coord = 0.958 * np.sin(angle_rad)
    z_coord = 0.958 * np.cos(angle_rad)
    mol = gto.M(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (x_coord, 0.0, z_coord)),
            ("H", (-x_coord, 0.0, z_coord)),
        ],
        basis=basis,
        spin=0,
        unit="Angstrom",
        symmetry=False,
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF failed to converge for {case_id}")

    mo_e = np.asarray(mf.mo_energy, dtype=np.float64)
    gaps = np.diff(mo_e)
    core_gap = float(gaps[0])
    virt_gap = float(gaps[n]) if n < len(gaps) else None
    if core_gap <= 1e-8 or (virt_gap is not None and virt_gap <= 1e-8):
        raise ValueError(
            f"Unresolved MO boundary gap for {case_id}: core={core_gap}, virt={virt_gap}"
        )

    # Canonicalize MO column phases so largest-magnitude entry is positive.
    mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64).copy()
    for col in range(mo_coeff.shape[1]):
        idx = int(np.argmax(np.abs(mo_coeff[:, col])))
        if mo_coeff[idx, col] < 0.0:
            mo_coeff[:, col] *= -1.0

    cas = mcscf.CASCI(mf, ncas=n, nelecas=(4, 4))
    cas.ncore = 1
    h1e, ecore = cas.get_h1eff(mo_coeff)
    g2e = ao2mo.restore(1, cas.get_h2eff(mo_coeff), n)
    h1e = 0.5 * (h1e + h1e.T)
    g2e = 0.5 * (g2e + g2e.transpose(2, 3, 0, 1))
    integral_s = perf_counter() - t0

    npz_path = out_dir / "input.npz"
    np.savez(
        npz_path,
        h1e=np.ascontiguousarray(h1e, dtype=np.float64),
        g2e=np.ascontiguousarray(g2e, dtype=np.float64),
        ecore=np.float64(ecore),
        nelec=np.array([4, 4], dtype=np.int64),
        two_s=np.int64(0),
        ncas=np.int64(n),
        ncore=np.int64(1),
        mo_energy=mo_e,
        mo_occ=np.asarray(mf.mo_occ, dtype=np.float64),
        mo_coeff=mo_coeff,
        rhf_energy=np.float64(mf.e_tot),
    )
    npz_sha = sha256(npz_path.read_bytes()).hexdigest()
    mo_sha = sha256(np.ascontiguousarray(mo_coeff).tobytes()).hexdigest()

    H, h_meta = load_water_hamiltonian(npz_path)
    if h_meta["dimension"] != spec["dim_ms0"]:
        raise RuntimeError(
            f"dim mismatch for {case_id}: {h_meta['dimension']} != {spec['dim_ms0']}"
        )

    pats = single_excitation_patterns(n, n_occ=4)
    mem_est = estimate_nwo_reference_memory_bytes(
        H.space, spec["core_rows"], spec["p"], dtype=torch.float64, tile_size=32
    )
    print(
        f"[prepare {case_id}] dim={h_meta['dimension']:,} core={spec['core_rows']} p={spec['p']} "
        f"mem_est: resident_ub={mem_est['resident_bytes_ub'] / (1024**2):.1f} MiB, "
        f"peak_ub={mem_est['peak_bytes_ub'] / (1024**2):.1f} MiB",
        flush=True,
    )

    ref = NWOReference.from_patterns(
        H,
        pats,
        two_s=0,
        memory_budget_bytes=memory_budget_mib * 1024 * 1024,
        tile_size=32,
        device="cpu",
    )
    if ref.n_core_rows != spec["core_rows"] or ref.p != spec["p"]:
        raise RuntimeError(
            f"reference shape mismatch: got ({ref.n_core_rows}, {ref.p}), expected ({spec['core_rows']}, {spec['p']})"
        )

    # Build v=0 initial block & frozen analytic anchor Z^0 using downshift ladder if needed.
    chosen_s = None
    anchor = None
    block0 = None
    for s_val in DOWNSHIFT_LADDER:
        cand_blk = ref.initial(n_roots=4, downshift=s_val, version=0)
        try:
            cand_anc = NWOAnalyticAnchor.build(H, ref, cand_blk, min_denom_tol=1e-4)
            chosen_s = s_val
            block0 = cand_blk
            anchor = cand_anc
            break
        except ValueError as exc:
            print(f"  [prepare {case_id}] downshift={s_val} rejected: {exc}", flush=True)
    if anchor is None or block0 is None:
        raise RuntimeError(
            f"model_space_failure: all downshifts in {DOWNSHIFT_LADDER} failed for {case_id}"
        )

    ref_path, anc_path = save_reference_and_anchor(ref, anchor, out_dir)
    a_eigs = torch.linalg.eigvalsh(ref.A).detach().cpu().numpy()
    p_gap_45_mEh = float(1e3 * (a_eigs[4] - a_eigs[3])) if len(a_eigs) >= 5 else None

    manifest = {
        "schema": "nwo.phase1.input_manifest.v1",
        "case_id": case_id,
        "basis": basis,
        "ncas": n,
        "ncore": 1,
        "nelec": [4, 4],
        "two_s": 0,
        "geometry": {
            "atoms": ["O", "H(+x)", "H(-x)"],
            "r_oh_angstrom": 0.958,
            "angle_hoh_deg": 104.5,
            "unit": "Angstrom",
            "cart": False,
            "point_group": False,
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pyscf": pyscf.__version__,
        },
        "ecore_Eh": float(ecore),
        "rhf_energy_Eh": float(mf.e_tot),
        "mo_boundary_gaps_Eh": {"core": core_gap, "virtual": virt_gap},
        "mo_coeff_sha256": mo_sha,
        "input_npz_sha256": npz_sha,
        "reference_pt_sha256": sha256(ref_path.read_bytes()).hexdigest(),
        "anchor_pt_sha256": sha256(anc_path.read_bytes()).hexdigest(),
        "hamiltonian_digest": ref.hamiltonian_digest,
        "reference_digest": ref.digest,
        "block0_digest": block0.digest,
        "anchor_digest": anchor.digest,
        "dimensions": {
            "dimension_ms0": int(h_meta["dimension"]),
            "n_core_rows": ref.n_core_rows,
            "p": ref.p,
            "n_ht_rows": ref.n_support_rows,
            "ht_support_fraction": ref.support_fraction,
            "ht_table_bytes": int(ref.HT.numel() * ref.HT.element_size()),
            "n_anchor_rows": anchor.n_support_rows,
        },
        "memory_estimate": mem_est,
        "initial_A_lowest5_Eh": [float(v) for v in a_eigs[:5].tolist()],
        "initial_P_gap_4_5_mEh": p_gap_45_mEh,
        "initial_downshift_Eh": chosen_s,
        "anchor_metadata": anchor.metadata(),
        "timings_s": {
            "integrals_s": integral_s,
            "reference_build_s": ref.build_seconds,
            "total_s": perf_counter() - t0,
        },
        "non_enumerative_required": case_id == "W23",
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    print(
        f"[prepare {case_id}] DONE: n_ht={ref.n_support_rows:,} ({ref.HT.numel() * 8 / (1024**2):.1f} MiB), "
        f"n_anc={anchor.n_support_rows:,}, min_denom={anchor.min_denominator:.4f} Eh, "
        f"P_gap_45={p_gap_45_mEh:.2f} mEh, total={manifest['timings_s']['total_s']:.2f}s",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["W9", "W12", "W23"])
    parser.add_argument("--out-root", type=Path, default=Path("runs/nwo_phase1"))
    parser.add_argument("--memory-budget-mib", type=int, default=2048)
    args = parser.parse_args()
    for cid in args.cases:
        prepare_water_case(cid, args.out_root / cid, memory_budget_mib=args.memory_budget_mib)


if __name__ == "__main__":
    main()
