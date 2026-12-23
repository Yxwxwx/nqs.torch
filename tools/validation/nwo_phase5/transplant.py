"""M0 frozen transplant, readout attribution, and response-capture diagnostics (Phase V Sec 4 M0).

Verifies historical checkpoints (seed 731 4,000-step NES, seeds 811/823 1,200 s NES,
Repair II 351930 deployed head), verifies core/anchor/tail F reconstruction < 1e-10,
and evaluates ``B``, ``N`` (unmasked bare F!), ``NT``, ``N+`` / ``I+`` on a common paired
Role B/C audit plus independent ``A`` vs ``A'`` selection stability.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    VNWODeployState,
    physical_subspace_angles,
)
from nqs_torch.estimator._nwo import _evaluate_model_amplitudes
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    model_parameter_digest,
)
from tools.validation.nwo_phase2.cases import CaseSpec, build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz, load_exact_b0_blocks
from tools.validation.nwo_phase5.audit import evaluate_paired_bc_audit
from tools.validation.nwo_phase5.sampler import select_vnwo_full


def _load_blocks(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arc:
        return {k: np.asarray(arc[k]) for k in arc.files}


def load_historical_head(
    ckpt_path: Path,
    H: Any,
    spec: CaseSpec,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.Tensor, dict[str, Any]]:
    """Load and identity-verify a historical NES or Repair II checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    schema = str(ck.get("schema", "unknown"))
    seed = int(ck.get("seed", 0))
    width = int(ck.get("width", 92))
    sets = int(ck.get("sets", 4))
    model = build_case_spin_heads(H.space, spec, seed, width=width, sets=sets, device=device)

    sd = ck.get("model_state_dict") or ck.get("state_dict")
    if sd is None:
        raise ValueError(f"No model_state_dict in {ckpt_path}")
    model.load_state_dict(
        {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in sd.items()}
    )
    model.eval()
    actual_digest = model_parameter_digest(model)
    expected_digest = ck.get("model_digest")
    if expected_digest is not None and str(expected_digest) != actual_digest:
        raise ValueError(f"Digest mismatch for {ckpt_path}: {expected_digest} != {actual_digest}")

    ls = ck.get("log_scales")
    if ls is not None:
        log_scales = torch.as_tensor(ls, dtype=torch.float64, device=device).reshape(-1)
    else:
        log_scales = torch.zeros(spec.n_roots, dtype=torch.float64, device=device)

    meta = {
        "path": str(ckpt_path),
        "schema": schema,
        "seed": seed,
        "width": width,
        "sets": sets,
        "attempt": int(ck.get("attempt", ck.get("step", -1))),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "model_digest": actual_digest,
        "log_scales": log_scales.cpu().tolist(),
    }
    return model, log_scales, meta


@torch.no_grad()
def verify_core_and_f_reconstruction(
    model: torch.nn.Module,
    log_scales: torch.Tensor,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    L_Z: np.ndarray,
    U_TF: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Verify F = T(T^H F) + Z L_Z + R on all core rows, anchor sample, and random tail rows."""
    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device, dtype=torch.float64)[None, :]
    L_t = torch.tensor(L_Z, dtype=torch.float64, device=device)
    U_t = torch.tensor(U_TF, dtype=torch.float64, device=device)

    # 1) All core rows
    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(device)
    f_raw_c = _evaluate_model_amplitudes(model, core_rows, ls).real.to(torch.float64)
    f_proj_c = ref.lookup_T(core_rows).to(device, dtype=torch.float64) @ U_t
    core_rel_err = float(
        (f_raw_c - f_proj_c).norm().item() / max(float(f_raw_c.norm().item()), 1e-30)
    )

    # 2) Sample of 512 anchor rows + 512 random sector rows
    gen = torch.Generator(device="cpu").manual_seed(20261223)
    anc_idx = torch.randperm(len(anchor.keys), generator=gen)[: min(512, len(anchor.keys))]
    anc_rows = ref.space.index.unrank(anchor.keys.cpu()[anc_idx]).to(device)
    tail_ids = torch.randint(ref.space.index.dimension, (512,), generator=gen)
    tail_rows = ref.space.index.unrank(tail_ids).to(device)
    test_rows = torch.cat((core_rows, anc_rows, tail_rows), dim=0)

    f_raw = _evaluate_model_amplitudes(model, test_rows, ls).real.to(torch.float64)
    f_c = q_fam.amplitude(test_rows, log_scale=ls).real.to(torch.float64)
    t_v = ref.lookup_T(test_rows).to(device=device, dtype=torch.float64)
    z_v = anchor.lookup(ref.space, test_rows).to(device=device, dtype=torch.float64)
    r_v = f_c - z_v @ L_t
    f_rec = t_v @ U_t + z_v @ L_t + r_v
    rec_rel_err = float((f_raw - f_rec).norm().item() / max(float(f_raw.norm().item()), 1e-30))
    return {"core_rel_err": core_rel_err, "full_f_rec_rel_err": rec_rel_err}


@torch.no_grad()
def run_m0_frozen_transplant(
    case_dir: Path,
    blocks_path: Path,
    checkpoints: dict[str, Path],
    out_dir: Path,
    *,
    device: str = "cuda",
    b_groups: int = 16,
    b_samples_per_group: int = 512,
    c_groups: int = 16,
    c_outer_per_group: int = 512,
    a_chains: int = 16,
    a_keep: int = 128,
    weak_draws: int = 128,
    audit_weak_draws: int = 256,
    lock_id: str = "dev_v1",
) -> dict[str, Any]:
    """Run M0 frozen transplant across all available historical checkpoints."""
    dev = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, _, H, ref, anchor, _ = load_case_bundle(case_dir, device=dev)
    blocks = load_exact_b0_blocks(blocks_path, spec.n_roots)
    b0 = exact_b0_ritz(blocks, spec.n_roots)
    center_Eh = float(np.mean(b0["energies_Eh"]))
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=dev)
    proposal = Independence(ref, anchor)

    # Exact T energies for reference
    ev_t = np.linalg.eigvalsh(0.5 * (blocks["A"] + blocks["A"].T))[: spec.n_roots]
    b0_state = VNWODeployState(
        n_roots=spec.n_roots,
        D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=dev),
        D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev),
        W=None,
        log_scales=None,
        model=None,
        mask_core=True,
        label="B",
    )

    results: dict[str, Any] = {
        "case_id": spec.case_id,
        "sector_D": int(ref.space.index.dimension),
        "T_exact_Eh": ev_t.tolist(),
        "B_exact_Eh": b0["energies_Eh"].tolist(),
        "B_exact_centroid_gap_mEh": float(
            1000.0 * (b0["energies_Eh"][1:].mean() - b0["energies_Eh"][0])
        ),
        "heads": {},
    }

    for tag, ckpt_path in checkpoints.items():
        if not ckpt_path.exists():
            results["heads"][tag] = {"status": "unavailable", "path": str(ckpt_path)}
            continue
        t0 = perf_counter()
        model, log_scales, meta = load_historical_head(ckpt_path, H, spec, dev)

        # Independent A and A' selections
        a_res = select_vnwo_full(
            model,
            log_scales,
            H,
            ref,
            anchor,
            anchor_cache,
            blocks,
            seed_tag={"lock": lock_id, "role": "M0_A", "tag": tag},
            device=dev,
            n_roots=spec.n_roots,
            n_chains=a_chains,
            samples_per_chain=a_keep,
            weak_draws=weak_draws,
            cached_proposal=proposal,
            include_comoment=True,
        )
        ap_res = select_vnwo_full(
            model,
            log_scales,
            H,
            ref,
            anchor,
            anchor_cache,
            blocks,
            seed_tag={"lock": lock_id, "role": "M0_Ap", "tag": tag},
            device=dev,
            n_roots=spec.n_roots,
            n_chains=a_chains,
            samples_per_chain=a_keep,
            weak_draws=weak_draws,
            cached_proposal=proposal,
            include_comoment=False,
        )

        rec_check = verify_core_and_f_reconstruction(
            model, log_scales, ref, anchor, a_res["L_Z"], a_res["U_TF"], dev
        )

        # Selection angle A vs A' on third common metric S_V (using average of A and A' S_full if both ok)
        sel_angles: dict[str, Any] = {"status": "unresolved"}
        if a_res["status"] == "ok" and ap_res["status"] == "ok":
            # Build third independent S_full? Here use A's S_full and A''s S_full avg as diagnostic;
            # full Vref check is done on B's common panel.
            s_avg = 0.5 * (a_res["S_full"] + ap_res["S_full"])
            c1 = torch.tensor(a_res["C_orth"], dtype=torch.float64)
            c2 = torch.tensor(ap_res["C_orth"], dtype=torch.float64)
            met = torch.tensor(s_avg, dtype=torch.float64)
            sel_angles = {"status": "ok", **physical_subspace_angles(c1, c2, met, spec.n_roots)}

        # Assemble deploy states for B, N (bare unmasked F), NT (comoment [T,F]), and N+/I+ ([T,Z,R])
        states_to_audit: dict[str, VNWODeployState] = {"B": b0_state}

        # Bare N: raw unmasked F with identity W (internal 3D Ritz on B resolves optimal rotation!)
        states_to_audit["N"] = VNWODeployState(
            n_roots=spec.n_roots,
            D_T=None,
            D_Z=None,
            W=torch.eye(spec.n_roots, dtype=torch.float64, device=dev),
            log_scales=log_scales,
            model=model,
            mask_core=False,
            label="N",
        )

        if a_res.get("comoment_TF", {}).get("status") == "ok":
            cm_tf = a_res["comoment_TF"]
            states_to_audit["NT"] = VNWODeployState(
                n_roots=spec.n_roots,
                D_T=torch.tensor(cm_tf["D_T"], dtype=torch.float64, device=dev),
                D_Z=None,
                W=torch.tensor(cm_tf["W"], dtype=torch.float64, device=dev),
                log_scales=log_scales,
                model=model,
                mask_core=True,
                label="NT",
            )

        ext_label = "I+" if "inwo" in tag or "351930" in tag else "N+"
        if a_res["status"] == "ok":
            states_to_audit[ext_label] = VNWODeployState(
                n_roots=spec.n_roots,
                D_T=torch.tensor(a_res["D_T"], dtype=torch.float64, device=dev),
                D_Z=torch.tensor(a_res["D_Z"], dtype=torch.float64, device=dev),
                W=torch.tensor(a_res["W"], dtype=torch.float64, device=dev),
                log_scales=log_scales,
                model=model,
                mask_core=True,
                label=ext_label,
            )

        bc_summary, bc_blocks = evaluate_paired_bc_audit(
            states_to_audit,
            H,
            ref,
            anchor,
            anchor_cache,
            seed_tag={"lock": lock_id, "role": "M0_BC", "tag": tag},
            device=dev,
            center_Eh=center_Eh,
            exact_anchor_energies_Eh=b0["energies_Eh"],
            anchor_key="B",
            b_groups=b_groups,
            b_samples_per_group=b_samples_per_group,
            c_groups=c_groups,
            c_outer_per_group=c_outer_per_group,
            audit_weak_draws=audit_weak_draws,
            cached_proposal=proposal,
        )
        np.savez_compressed(out_dir / f"m0_{tag}_audit_blocks.npz", **bc_blocks)

        results["heads"][tag] = {
            "status": "ok",
            "meta": meta,
            "reconstruction": rec_check,
            "A": {
                "status": a_res["status"],
                "reason": a_res.get("reason"),
                "neural_rank": a_res.get("neural_rank"),
                "energies_Eh": a_res.get("energies_Eh"),
                "guard_gap_mEh": a_res.get("guard_gap_mEh"),
                "external_mass_per_root": a_res.get("external_mass_per_root"),
                "external_mass_exc_mean": a_res.get("external_mass_exc_mean"),
                "wave_op_sigma_min_A": a_res.get("wave_op_sigma_min_A"),
                "comoment_F_energies_Eh": a_res.get("comoment_F", {}).get("energies_Eh"),
                "comoment_TF_energies_Eh": a_res.get("comoment_TF", {}).get("energies_Eh"),
                "timing": a_res.get("timing"),
            },
            "A_vs_Ap_angles": sel_angles,
            "audit": bc_summary,
            "wall_s": perf_counter() - t0,
        }
        atomic_write_json(out_dir / "m0_transplant.json", results)

    return results
