"""M1 ExactSum small-system benchmark on h6 and o2_6 (3 seeds, 80 attempts, 3 arms + refresh ablation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy.linalg as la
import torch

from .block import DirectRitzTrainer, NativeNESRunner, NWOBlockTrainer
from .common import (
    CASE_SPECS,
    atomic_torch_save,
    atomic_write_json,
    build_distinct_spin_heads,
    compute_pilot_log_scales,
    load_hamiltonian_from_npz,
)
from .judge import build_fci_reference_in_nqs_basis, subspace_overlap_sq
from .prepare import load_reference


def exact_network_free_control(
    H, ref, fci_info: dict[str, Any], shifts=(0.0, 0.2), cycles: int = 3
) -> dict[str, Any]:
    """Network-free exact Löwdin response control in the target spin sector (offline diagnostic)."""
    dim = int(H.space.index.dimension)
    all_rows = fci_info["all_rows"]
    op_h = fci_info["op_h"]
    op_s2 = fci_info["op_s2"]
    target_s2 = float(fci_info["target_s2"])
    n_roots = int(fci_info["n_roots"])
    fci_e = fci_info["fci_energies_Eh"][:n_roots]
    fci_gaps = fci_e - fci_e[0]

    eye = torch.eye(dim, dtype=torch.float64)
    _, minus_h = op_h.apply(eye, 0.0)
    H_mat = (-minus_h).numpy()
    _, minus_s2 = op_s2.apply(eye, 0.0)
    S2_mat = (-minus_s2).numpy()

    # Build complete orthonormal basis of target spin sector, then split into T and Q_spin.
    s2_vals, s2_vecs = la.eigh(0.5 * (S2_mat + S2_mat.T))
    spin_basis = s2_vecs[:, np.abs(s2_vals - target_s2) < 1e-8]
    T_full = ref.lookup_T(all_rows).numpy()
    # Exterior basis Q_spin = orthonormal complement of T_full inside spin_basis.
    proj_t = spin_basis.T @ T_full
    ext_in_spin = la.null_space(proj_t.T)
    Q_spin = spin_basis @ ext_in_spin
    assert Q_spin.shape[1] == spin_basis.shape[1] - T_full.shape[1]
    C = Q_spin.T @ H_mat @ Q_spin
    C = 0.5 * (C + C.T)
    B_q = Q_spin.T @ H_mat @ T_full
    A = T_full.T @ H_mat @ T_full
    A = 0.5 * (A + A.T)
    lmin_C = float(la.eigvalsh(C)[0])

    out: dict[str, Any] = {
        "spin_sector_dim": int(spin_basis.shape[1]),
        "p": int(T_full.shape[1]),
        "exterior_dim": int(Q_spin.shape[1]),
        "lambda_min_C_Eh": lmin_C,
        "shifts": {},
    }
    for s in shifts:
        e_init, u_init = la.eigh(A)
        roots = e_init[:n_roots]
        u = u_init[:, :n_roots]
        cyc_rows = []
        for cyc in range(1, cycles + 1):
            sigma = roots - float(s)
            margin = float(lmin_C - np.max(sigma))
            if margin <= 1e-12:
                cyc_rows.append({"cycle": cyc, "margin_Eh": margin, "status": "indefinite"})
                break
            Z = Q_spin @ np.column_stack(
                [
                    la.solve(C - sig * np.eye(len(C)), -(B_q @ col), assume_a="pos")
                    for sig, col in zip(sigma, u.T, strict=True)
                ]
            )
            basis = la.orth(np.c_[T_full, Z])
            evals, evecs = la.eigh(basis.T @ H_mat @ basis)
            roots = evals[:n_roots]
            X = basis @ evecs[:, :n_roots]
            u = T_full.T @ X
            err = roots - fci_e
            gap_err = (roots - roots[0]) - fci_gaps
            res = la.norm(H_mat @ X - X * roots[None, :], axis=0)
            cyc_rows.append(
                {
                    "cycle": cyc,
                    "margin_Eh": margin,
                    "max_root_mEh": float(1e3 * np.max(np.abs(err))),
                    "max_gap_mEh": float(1e3 * np.max(np.abs(gap_err))),
                    "max_res_mEh": float(1e3 * np.max(res)),
                    "min_u_sv": float(la.svdvals(u)[-1]),
                }
            )
        out["shifts"][str(s)] = cyc_rows
    return out


def _eval_exact_subspace(
    H, ref, family, log_scales, arm: str, fci_info: dict[str, Any]
) -> dict[str, Any]:
    all_rows = fci_info["all_rows"]
    op_h = fci_info["op_h"]
    op_s2 = fci_info["op_s2"]
    target_s2 = float(fci_info["target_s2"])
    n_roots = int(fci_info["n_roots"])
    fci_e = fci_info["fci_energies_Eh"][:n_roots]
    fci_gaps = fci_e - fci_e[0]

    with torch.no_grad():
        if arm in ("nwo", "nwo_refresh40", "ritz"):
            outside = ~ref.is_core_mask(all_rows)
            raw = family.amplitude(all_rows, log_scale=log_scales.reshape(1, -1))
            Z = raw.masked_fill(~outside[:, None], 0.0)
            V = torch.cat((ref.lookup_T(all_rows), Z), dim=1)
        else:
            logs = family(all_rows)
            shifts = logs.real.max(dim=0).values.detach()
            V = family.amplitude(all_rows, log_scale=shifts.reshape(1, -1))

        _, minus_hv = op_h.apply(V, 0.0)
        HV = -minus_hv
        S = V.mH @ V
        K = V.mH @ HV
        L = HV.mH @ HV
        from nqs_torch.estimator import solve_nwo_ritz_from_moments

        p_ref = ref.p if arm in ("nwo", "nwo_refresh40", "ritz") else 0
        rd = solve_nwo_ritz_from_moments(S, K, L, p=p_ref, n_roots=n_roots)
        X = V @ rd.coefficients
        _, minus_s2x = op_s2.apply(X, 0.0)
        S2X = -minus_s2x
        norms = torch.linalg.vector_norm(X, dim=0)
        spin_def = (torch.linalg.vector_norm(S2X - target_s2 * X, dim=0) / norms).numpy()

    e_np = rd.energies.numpy()
    gaps = e_np - e_np[0]
    return {
        "energies_Eh": e_np.tolist(),
        "max_root_mEh": float(1e3 * np.max(np.abs(e_np - fci_e))),
        "max_gap_mEh": float(1e3 * np.max(np.abs(gaps - fci_gaps))),
        "max_res_mEh": float(1e3 * float(rd.residuals.max().item())),
        "max_spin_defect": float(np.max(spin_def)),
        "overlap_sq": subspace_overlap_sq(X.numpy(), fci_info),
        "effective_rank": int(rd.effective_rank),
    }


def run_m1_case(
    case_id: str,
    input_dir: Path,
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    attempts: int = 80,
    width: int = 32,
    sets: int = 3,
    device: str = "cpu",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = CASE_SPECS[case_id]
    n_roots = len(spec["roots"])
    b_per_head = int(spec["b"])
    b_joint = n_roots * b_per_head

    H = load_hamiltonian_from_npz(input_dir / "input.npz")
    ref = load_reference(input_dir / "reference.pt", H.space, device=device)
    fci_info = build_fci_reference_in_nqs_basis(input_dir / "input.npz", n_roots=n_roots)
    control = exact_network_free_control(H, ref, fci_info, shifts=(0.0, 0.2), cycles=3)

    arms_cfg = [
        ("nwo", {"lr": 0.2, "relative_ridge": 0.002, "refresh_period": 0, "downshift": 0.0}),
        (
            "nwo_refresh40",
            {"lr": 0.2, "relative_ridge": 0.002, "refresh_period": 40, "downshift": 0.0},
        ),
        ("ritz", {"lr": 0.2, "relative_ridge": 0.002, "coefficient_period": 1}),
        ("nes", {"lr": 0.05, "diag_shift": 0.001}),
    ]

    results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in arms_cfg}
    snap_dir = out_dir / "m2_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        # Shared initial network across all arms for this seed.
        base_family = build_distinct_spin_heads(
            H.space, n_roots, seed, width=width, sets=sets, device=device
        )
        base_sd = {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in base_family.state_dict().items()
        }
        block0 = ref.initial(n_roots=n_roots, downshift=0.0)
        ell, pilot_norms, _ = compute_pilot_log_scales(
            H,
            ref,
            block0,
            base_family,
            case_id=case_id,
            seed=seed,
            exact=True,
            panel_size=b_per_head,
            device=device,
        )

        for arm_name, cfg in arms_cfg:
            t0 = perf_counter()
            fam = build_distinct_spin_heads(
                H.space, n_roots, seed, width=width, sets=sets, device=device
            )
            fam.load_state_dict(base_sd)

            if arm_name in ("nwo", "nwo_refresh40"):
                trainer: Any = NWOBlockTrainer(
                    H,
                    ref,
                    block0,
                    fam,
                    ell,
                    pilot_norms,
                    case_id=case_id,
                    seed=seed,
                    exact=True,
                    b_per_head=b_per_head,
                    lr=cfg["lr"],
                    relative_ridge=cfg["relative_ridge"],
                    refresh_period=cfg["refresh_period"],
                    device=device,
                )
            elif arm_name == "ritz":
                trainer = DirectRitzTrainer(
                    H,
                    ref,
                    block0,
                    fam,
                    ell,
                    pilot_norms,
                    case_id=case_id,
                    seed=seed,
                    exact=True,
                    b_joint=b_joint,
                    lr=cfg["lr"],
                    relative_ridge=cfg["relative_ridge"],
                    coefficient_period=1,
                    device=device,
                )
            else:
                trainer = NativeNESRunner(
                    H,
                    fam,
                    case_id=case_id,
                    seed=seed,
                    exact=True,
                    b_tuples=b_per_head,
                    lr=cfg["lr"],
                    diag_shift=cfg["diag_shift"],
                    device=device,
                )

            def _maybe_save_m2_snap(step_idx: int) -> None:
                if seed == 0 and arm_name in ("nwo", "ritz", "nes") and step_idx in (0, 20, 80):
                    atomic_torch_save(
                        snap_dir / f"{case_id}_{arm_name}_s0_step{step_idx:03d}.pt",
                        {
                            "case_id": case_id,
                            "arm": arm_name,
                            "seed": seed,
                            "step": step_idx,
                            "width": width,
                            "sets": sets,
                            "model_state_dict": {
                                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                                for k, v in fam.state_dict().items()
                            },
                            "log_scales": ell.detach().cpu(),
                            "pilot_norms": pilot_norms.detach().cpu(),
                        },
                    )

            _maybe_save_m2_snap(0)
            init_ev = _eval_exact_subspace(H, ref, fam, ell, arm_name, fci_info)
            refresh_events = []
            for att in range(1, attempts + 1):
                trainer.step()
                if arm_name == "nwo_refresh40":
                    r_info = trainer.maybe_refresh(
                        total_attempts=attempts, panel_size_joint=b_joint
                    )
                    if r_info.get("triggered"):
                        refresh_events.append({"attempt": att, **r_info})
                _maybe_save_m2_snap(att)

            final_ev = _eval_exact_subspace(H, ref, fam, ell, arm_name, fci_info)
            wall_s = perf_counter() - t0
            results[arm_name].append(
                {
                    "seed": seed,
                    "wall_s": wall_s,
                    "init": init_ev,
                    "final": final_ev,
                    "refresh_events": refresh_events,
                }
            )
            print(
                f"[M1 {case_id}] arm={arm_name:14s} seed={seed} "
                f"gap={final_ev['max_gap_mEh']:.4f} mEh  root={final_ev['max_root_mEh']:.4f} mEh  "
                f"res={final_ev['max_res_mEh']:.4f} mEh  ov2={final_ev['overlap_sq']:.6f}  "
                f"t={wall_s:.2f}s",
                flush=True,
            )

    report = {
        "case_id": case_id,
        "fci_energies_Eh": fci_info["fci_energies_Eh"][:n_roots].tolist(),
        "network_free_control": control,
        "results": results,
    }
    atomic_write_json(out_dir / f"m1_{case_id}_report.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, choices=("h6", "o2_6"))
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--attempts", type=int, default=80)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    run_m1_case(
        args.case,
        args.input_dir,
        args.out_dir,
        attempts=args.attempts,
        width=args.width,
        sets=args.sets,
        device=args.device,
    )


if __name__ == "__main__":
    main()
