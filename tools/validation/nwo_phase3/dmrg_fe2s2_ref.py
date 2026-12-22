"""Isolated SU(2) Block2 4-root SA-DMRG reference for Li-Chan Fe2S2 CAS(30e, 20o).

This script is strictly offline and isolated from all NWO/NES training processes.
Outputs are written only to ``logs/nwo_phase3/dmrg_ref/`` and never fed to training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

DEFAULT_FCIDUMP = Path(
    "/home/Yxwxwx/code/nqs.torch/runs/local-energy/cpp-source/benchmark/fe2s2/inputs/FE2S2.FCIDUMP"
)
EXPECTED_SHA256 = "95d8786af06eeea2107e19ffd98c66a6ca97fc8c9864175a4f6d64512b6f2df9"


def run_su2_dmrg(
    fcidump_path: Path,
    out_json: Path,
    *,
    n_roots: int = 4,
    bond_dims: tuple[int, ...] = (500, 1000, 2000, 4000),
    n_threads: int = 16,
    scratch_root: Path | None = None,
) -> dict[str, Any]:
    import pyblock2
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    sha = hashlib.sha256(fcidump_path.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"FCIDUMP SHA256 mismatch: {sha} != {EXPECTED_SHA256}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()

    with tempfile.TemporaryDirectory(
        prefix="block2_fe2s2_", dir=str(scratch_root) if scratch_root else None
    ) as tmpdir:
        driver = DMRGDriver(
            scratch=tmpdir,
            symm_type=SymmetryTypes.SU2,
            n_threads=int(n_threads),
            stack_mem=int(32 * 1024**3),
        )
        driver.read_fcidump(filename=str(fcidump_path), pg="c1")
        ncas = int(driver.n_sites)
        nelec = int(driver.n_elec)
        ms2 = int(driver.spin)
        ecore = float(driver.ecore)
        orb_sym = [0] * ncas
        driver.initialize_system(
            n_sites=ncas,
            n_elec=nelec,
            spin=ms2,
            orb_sym=orb_sym,
        )
        mpo = driver.get_qc_mpo(
            h1e=driver.h1e,
            g2e=driver.g2e,
            ecore=ecore,
            iprint=1,
        )
        ket = driver.get_random_mps(
            tag="SA_SINGLET",
            bond_dim=min(250, bond_dims[0]),
            nroots=int(n_roots),
        )

        stages: list[dict[str, Any]] = []
        for idx, bdim in enumerate(bond_dims):
            ts0 = perf_counter()
            if idx == 0:
                b_sched = [min(250, bdim), bdim, bdim]
                n_sched = [1e-4, 1e-5, 0.0]
                t_sched = [1e-5, 1e-6, 1e-8]
                n_sweeps = 16
            else:
                b_sched = [bdim, bdim]
                n_sched = [1e-5, 0.0]
                t_sched = [1e-7, 1e-9]
                n_sweeps = 12

            energies = driver.dmrg(
                mpo,
                ket,
                n_sweeps=n_sweeps,
                bond_dims=b_sched,
                noises=n_sched,
                thrds=t_sched,
                tol=1e-9,
                iprint=1,
            )
            energies_arr = np.asarray(energies, dtype=np.float64).reshape(-1)
            dt = perf_counter() - ts0
            # Extract discarded weight from driver if available.
            try:
                dw = float(driver.get_dmrg_results()[1][-1])
            except Exception:
                dw = None
            stage_rec = {
                "bond_dim": int(bdim),
                "n_sweeps": int(n_sweeps),
                "energies_Eh": [float(v) for v in energies_arr.tolist()],
                "gaps_mEh": [float(1e3 * (v - energies_arr[0])) for v in energies_arr.tolist()],
                "discarded_weight": dw,
                "seconds": dt,
            }
            stages.append(stage_rec)
            print(
                f"[DMRG M={bdim}] E={[round(v, 7) for v in energies_arr.tolist()]} "
                f"gaps_mEh={[round(1e3 * (v - energies_arr[0]), 3) for v in energies_arr.tolist()]} "
                f"dw={dw} ({dt:.1f}s)",
                flush=True,
            )
            # Persist intermediate progress after every bond dimension stage.
            _write_report(
                out_json,
                fcidump_path=fcidump_path,
                sha=sha,
                ncas=ncas,
                nelec=nelec,
                ecore=ecore,
                n_roots=n_roots,
                pyblock2_file=str(pyblock2.__file__),
                stages=stages,
                total_seconds=perf_counter() - t0,
                complete=(idx == len(bond_dims) - 1),
            )

    return json.loads(out_json.read_text(encoding="utf-8"))


def _write_report(
    out_json: Path,
    *,
    fcidump_path: Path,
    sha: str,
    ncas: int,
    nelec: int,
    ecore: float,
    n_roots: int,
    pyblock2_file: str,
    stages: list[dict[str, Any]],
    total_seconds: float,
    complete: bool,
) -> None:
    last = stages[-1]
    e_last = np.asarray(last["energies_Eh"], dtype=np.float64)
    g_last = np.asarray(last["gaps_mEh"], dtype=np.float64)
    if len(stages) >= 2:
        e_prev = np.asarray(stages[-2]["energies_Eh"], dtype=np.float64)
        g_prev = np.asarray(stages[-2]["gaps_mEh"], dtype=np.float64)
        root_delta_mEh = [float(1e3 * abs(a - b)) for a, b in zip(e_last, e_prev, strict=True)]
        gap_delta_mEh = [float(abs(a - b)) for a, b in zip(g_last, g_prev, strict=True)]
    else:
        root_delta_mEh = [None] * n_roots
        gap_delta_mEh = [None] * n_roots

    # Conservative uncertainty envelope: 2x last-step change (diagnostic scale, not strict bound).
    root_unc_mEh = [None if v is None else float(max(0.05, 2.0 * v)) for v in root_delta_mEh]
    gap_unc_mEh = [None if v is None else float(max(0.05, 2.0 * v)) for v in gap_delta_mEh]
    converged = bool(
        complete
        and all(v is not None and v <= 0.5 for v in root_delta_mEh[:3])
        and all(v is not None and v <= 0.2 for v in gap_delta_mEh[:3])
    )
    payload = {
        "schema": "nwo.phase3.dmrg_reference.v1",
        "complete": complete,
        "converged": converged,
        "case_id": "Fe20",
        "fcidump_path": str(fcidump_path),
        "fcidump_sha256": sha,
        "ncas": ncas,
        "nelec": nelec,
        "two_s": 0,
        "ecore_Eh": ecore,
        "point_group": "c1",
        "symmetry": "SU2",
        "n_roots": n_roots,
        "pyblock2_file": pyblock2_file,
        "stages": stages,
        "final_bond_dim": last["bond_dim"],
        "energies_Eh": last["energies_Eh"],
        "gaps_mEh": last["gaps_mEh"],
        "s3_s2_guard_gap_mEh": float(1e3 * (e_last[3] - e_last[2])) if len(e_last) >= 4 else None,
        "last_stage_root_delta_mEh": root_delta_mEh,
        "last_stage_gap_delta_mEh": gap_delta_mEh,
        "conservative_root_uncertainty_mEh": root_unc_mEh,
        "conservative_gap_uncertainty_mEh": gap_unc_mEh,
        "li_chan_s0_ref_Eh": -116.6056091,
        "s0_diff_vs_li_chan_mEh": float(1e3 * (e_last[0] - (-116.6056091))),
        "total_seconds": total_seconds,
    }
    tmp = out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fcidump", type=Path, default=DEFAULT_FCIDUMP)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/nwo_phase3/dmrg_ref/fe2s2_su2_dmrg.json"),
    )
    parser.add_argument("--n-roots", type=int, default=4)
    parser.add_argument("--bond-dims", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--scratch-root", type=Path, default=None)
    args = parser.parse_args()
    run_su2_dmrg(
        args.fcidump,
        args.out,
        n_roots=args.n_roots,
        bond_dims=tuple(args.bond_dims),
        n_threads=args.n_threads,
        scratch_root=args.scratch_root,
    )


if __name__ == "__main__":
    main()
