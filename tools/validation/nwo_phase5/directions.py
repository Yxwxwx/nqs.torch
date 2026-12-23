"""M2 direction screening on W9 (actual MCMC, 16 reps) and Fe20 (independent 2048-row V panel, 8 reps).

Implements Section 4 M2 of the Phase V specification:
  - W9: Compare G0 vs G1 using actual ``VNWOMixtureSampler`` MCMC + real ``semistochastic``
    action (128 draws) over 16 frozen replicates. Gate: >= 12/16 exact negative trace slopes
    AND positive median exact excited-cluster single-step gain.
  - Fe20: Evaluate 8 independent direction draws at the development starting point (direct
    cold start; if external mass < 1e-4 and direct fails, run the single allowed bare-F
    physical-trace warm-up <= 32 steps / 180 s and re-screen). Gate: >= 5/8 negative slopes
    on independent 2,048-row V panel AND positive median trace gain.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import eigh as sp_eigh

from nqs_torch.estimator import (
    QProjectedFamily,
    VNWODeployState,
    evaluate_vnwo_action,
)
from nqs_torch.gradient import (
    RealParameterLayout,
    apply_vnwo_dual_cap,
    vnwo_fixed_coeff_joint_step,
)
from nqs_torch.gradient._amplitude import parameter_jacobian_rows
from nqs_torch.gradient._nwo import eval_scaled_amplitudes
from nqs_torch.local_energy import AnchorActionCache
from tools.validation.nwo_phase0.common import (
    atomic_write_json,
    model_parameter_digest,
    stream_seed,
)
from tools.validation.nwo_phase2.cases import build_case_spin_heads, load_case_bundle
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase4_repair.selector import load_exact_b0_blocks
from tools.validation.nwo_phase5.audit import evaluate_paired_v_panel
from tools.validation.nwo_phase5.sampler import (
    VNWOMixtureSampler,
    build_vnwo_guide,
)
from tools.validation.nwo_phase5.trainer import VNWOConfig, VNWOTrainer


def _w9_sparse_h(H: Any, idx: Any, rows: torch.Tensor) -> sparse.csr_matrix:
    parts = []
    diags = []
    for batch in rows.split(512):
        diag, offsets, dst, values = H.connections(batch)
        parts.append(
            sparse.csr_matrix(
                (values.numpy(), idx.rank(dst).numpy(), offsets.numpy()),
                shape=(len(batch), len(rows)),
            )
        )
        diags.append(diag)
    mat = sparse.vstack(parts, format="csr") + sparse.diags(torch.cat(diags).numpy())
    return mat


def _w9_exact_solve(
    ham: sparse.csr_matrix, basis: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(basis, axis=0)
    x = basis / np.maximum(norms, 1e-30)
    k = x.T @ (ham @ x)
    e, c = sp_eigh(0.5 * (k + k.T), x.T @ x)
    return e[:m], c[:, :m] / np.maximum(norms[:, None], 1e-30)


def run_m2_w9_mcmc_screening(
    w9_dir: Path,
    snapshot_path: Path,
    out_path: Path,
    *,
    reps: int = 16,
    g_chains: int = 16,
    g_keep: int = 32,
    g_burn: int = 48,
    g_thin: int = 2,
    weak_draws: int = 128,
) -> dict[str, Any]:
    """Run W9 M2 actual-MCMC screening for G0 and G1 (16 replicates each)."""
    spec, _, H, ref, anchor, _ = load_case_bundle(w9_dir, device="cpu", verify_digests=False)
    idx = ref.space.index
    m = spec.n_roots
    rows_all = idx.unrank(torch.arange(idx.dimension))
    ham = _w9_sparse_h(H, idx, rows_all)

    ck = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    model = build_case_spin_heads(
        H.space, spec, ck["seed"], width=ck["width"], sets=ck["sets"], device="cpu"
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    scales = ck["log_scales"].double().reshape(-1)
    q_fam = QProjectedFamily(model, ref)
    heads = list(model.states)
    layouts = [RealParameterLayout(h) for h in heads]
    orig = [lay.pack_parameters().detach().clone() for lay in layouts]

    # Exact B_0 blocks for W9
    T_all = ref.lookup_T(rows_all).double().numpy()
    Z_all = anchor.lookup(ref.space, rows_all).double().numpy()
    B_all = np.column_stack((T_all, Z_all))
    blocks = {
        "A": T_all.T @ (ham @ T_all),
        "S_ZZ": Z_all.T @ Z_all,
        "K_ZZ": Z_all.T @ (ham @ Z_all),
        "K_TZ": T_all.T @ (ham @ Z_all),
    }
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=torch.device("cpu"))
    proposal = Independence(ref, anchor)

    @torch.no_grad()
    def _eval_all_f() -> np.ndarray:
        return torch.cat(
            [
                q_fam.amplitude(xx, log_scale=scales[None, :]).real.double()
                for xx in rows_all.split(512)
            ]
        ).numpy()

    f_all = _eval_all_f()
    v_all = np.column_stack((B_all, f_all))
    ee, cc = _w9_exact_solve(ham, v_all, m)
    w_exact = torch.from_numpy(cc[-m:])
    x_all = v_all @ cc
    r_all = (ham @ x_all) - x_all * ee[None, :]
    model.zero_grad(set_to_none=True)
    for xx, gg in zip(
        rows_all.split(512), torch.from_numpy(2.0 * r_all @ cc[-m:].T).split(512), strict=True
    ):
        q_fam.amplitude(xx, log_scale=scales[None, :]).real.backward(gg)
    true_grad = torch.cat([lay.flatten([p.grad for p in lay.parameters]) for lay in layouts])

    # Build exact A result dict for guide construction
    L_Z = np.linalg.solve(blocks["S_ZZ"], Z_all.T @ f_all)
    r_orth = f_all - Z_all @ L_Z
    S_full = np.eye(ref.p + 2 * m, dtype=np.float64)
    S_full[ref.p : ref.p + m, ref.p : ref.p + m] = blocks["S_ZZ"]
    S_full[ref.p + m :, ref.p + m :] = r_orth.T @ r_orth
    a_exact = {"status": "ok", "neural_rank": m, "L_Z": L_Z, "S_full": S_full}

    deploy_exact = VNWODeployState(
        n_roots=m,
        D_T=torch.from_numpy(cc[: ref.p]),
        D_Z=torch.from_numpy(cc[ref.p : ref.p + m]),
        W=w_exact,
        log_scales=scales,
        model=model,
        mask_core=True,
        label="W9_exact",
    )

    @torch.no_grad()
    def _assign(steps: tuple[torch.Tensor, ...], eta: float) -> None:
        for ds, lay, th in zip(steps, layouts, orig, strict=True):
            for p, u in zip(lay.parameters, lay.unflatten(th + eta * ds), strict=True):
                p.copy_(u)

    report: dict[str, Any] = {
        "case": "W9",
        "reps": reps,
        "model_digest": model_parameter_digest(model),
        "exact_energies_Eh": ee.tolist(),
        "guides": {},
    }

    for guide_kind in ("G0", "G1"):
        t0 = perf_counter()
        _, h_fn = build_vnwo_guide(
            deploy_exact,
            ref,
            anchor,
            blocks,
            a_exact,
            kind=guide_kind,
            H=H,
            anchor_cache=anchor_cache,
            pilot_seed_tag={"role": "m2_w9_pilot", "guide": guide_kind},
            pilot_outer=2048,
        )
        rows_out = []
        for rep in range(reps):
            sampler = VNWOMixtureSampler(
                ref,
                anchor,
                proposal,
                n_chains=g_chains,
                device=torch.device("cpu"),
                seed=stream_seed({"role": "m2_w9_mh", "guide": guide_kind, "rep": rep}),
            )
            samp = sampler.sample(
                h_fn, samples_per_chain=g_keep, burn_in=g_burn, thin=g_thin, reinit=True
            )
            xx = samp["rows"]
            ww = samp["weights"]
            gen_act = torch.Generator(device="cpu").manual_seed(
                stream_seed({"role": "m2_w9_act", "guide": guide_kind, "rep": rep})
            )
            X, HX = evaluate_vnwo_action(
                deploy_exact,
                H,
                ref,
                anchor,
                anchor_cache,
                xx,
                method="semistochastic",
                threshold=0.02,
                draws=weak_draws,
                generator=gen_act,
            )
            active = ~ref.is_core_mask(xx)
            n_act = int(active.sum().item())
            jlist = []
            for ih, (head, lay) in enumerate(zip(heads, layouts, strict=True)):
                j_mat = torch.zeros((len(xx), lay.n_parameters), dtype=torch.float64)
                if n_act > 0:
                    ls_i = scales[ih]

                    def _f(mod, a, ls_i=ls_i):
                        return eval_scaled_amplitudes(mod, a, ls_i).real

                    jj = parameter_jacobian_rows(
                        lambda a, _f=_f, h=head: _f(h, a),
                        xx[active],
                        lay,
                        chunk_size=128,
                        functional_eval=_f,
                    )
                    j_mat[active] = jj.detach().reshape(n_act, -1).to(torch.float64)
                jlist.append(j_mat)

            res = vnwo_fixed_coeff_joint_step(
                X.double(),
                HX.double(),
                w_exact,
                jlist,
                ww,
                damping=1e-3,
                reference_rows=g_chains * g_keep,
            )
            eta, _, _, _ = apply_vnwo_dual_cap(
                res.steps, res.tangent_norm, max_param_norm=0.05, max_tangent_norm=0.05
            )
            d_cat = torch.cat(res.steps)
            true_slope = float((true_grad @ d_cat).item())
            _assign(res.steps, eta)
            try:
                ft = _eval_all_f()
                e_new, _ = _w9_exact_solve(ham, np.column_stack((B_all, ft)), m)
            finally:
                _assign(res.steps, 0.0)
            gain = 1000.0 * (ee - e_new)
            rows_out.append(
                {
                    "rep": rep,
                    "n_unique": samp["n_unique"],
                    "accept_local": samp["accept_local"],
                    "accept_global": samp["accept_global"],
                    "predicted_slope": res.predicted_slope,
                    "true_slope": true_slope,
                    "eta": eta,
                    "true_trace_gain_mEh": float(gain.sum()),
                    "true_exc_gain_mEh": float(gain[1:].mean()),
                }
            )
        neg_slopes = sum(r["true_slope"] < 0 for r in rows_out)
        med_trace = float(np.median([r["true_trace_gain_mEh"] for r in rows_out]))
        med_exc = float(np.median([r["true_exc_gain_mEh"] for r in rows_out]))
        passed = (neg_slopes >= 12) and (med_exc > 0.0)
        report["guides"][guide_kind] = {
            "passed": passed,
            "neg_true_slopes": neg_slopes,
            "reps": reps,
            "median_trace_gain_mEh": med_trace,
            "median_exc_gain_mEh": med_exc,
            "wall_s": perf_counter() - t0,
            "rows": rows_out,
        }

    atomic_write_json(out_path, report)
    return report


def run_m2_fe20_screening(
    case_dir: Path,
    blocks_path: Path,
    out_dir: Path,
    *,
    seed: int = 811,
    guide: str = "G0",
    repeats: int = 8,
    v_groups: int = 16,
    v_keep: int = 128,  # 16 * 128 = 2048 rows!
    param_cap: float = 0.05,
    device: str = "cuda",
    lock_id: str = "dev_v1",
) -> dict[str, Any]:
    """Run Fe20 M2 8-repeat independent 2,048-row V-panel direction screening + optional bare-F warm-up."""
    dev = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, _, H, ref, anchor, _ = load_case_bundle(case_dir, device=dev)
    blocks = load_exact_b0_blocks(blocks_path, spec.n_roots)

    cfg = VNWOConfig(guide=guide, v_groups=v_groups, v_keep=v_keep, param_cap=param_cap)
    trainer = VNWOTrainer(
        spec, H, ref, anchor, blocks, seed=seed, cfg=cfg, device=dev, lock_id=lock_id
    )

    def _screen_current(stage_label: str) -> dict[str, Any]:
        t0 = perf_counter()
        a0 = trainer.initialize_a0()
        ext_mass = float(a0.get("external_mass_exc_mean", 0.0))
        prev_params = trainer._pack_params()
        prev_deploy = trainer.current_deploy_state(label="prev")
        _, h_fn = build_vnwo_guide(
            prev_deploy,
            ref,
            anchor,
            blocks,
            a0,
            kind=guide,
            H=H,
            anchor_cache=trainer.anchor_cache,
            pilot_seed_tag={"lock": lock_id, "role": f"m2_fe20_guide_{stage_label}", "seed": seed},
            pilot_outer=cfg.pilot_outer,
        )

        # Build a separate model copy for prev in paired V
        prev_copy = build_case_spin_heads(
            H.space, spec, seed, width=trainer.width, sets=trainer.sets, device=dev
        )
        prev_copy.eval()
        with torch.no_grad():
            for lay_c, th in zip(
                [RealParameterLayout(h) for h in prev_copy.states], prev_params, strict=True
            ):
                for p, v in zip(lay_c.parameters, lay_c.unflatten(th), strict=True):
                    p.copy_(v)
        prev_eval = VNWODeployState(
            n_roots=spec.n_roots,
            D_T=trainer.D_T.detach().clone(),
            D_Z=trainer.D_Z.detach().clone(),
            W=trainer.W.detach().clone(),
            log_scales=trainer.log_scales.detach().clone(),
            model=prev_copy,
            mask_core=True,
            label="prev",
        )

        rep_rows = []
        for rep in range(repeats):
            samp_r = VNWOMixtureSampler(
                ref,
                anchor,
                trainer.proposal,
                n_chains=cfg.g_chains,
                device=dev,
                seed=stream_seed(
                    {"lock": lock_id, "role": f"m2_fe20_G_{stage_label}", "seed": seed, "rep": rep}
                ),
            )
            samp = samp_r.sample(
                h_fn, samples_per_chain=cfg.g_keep, burn_in=cfg.g_burn, thin=cfg.g_thin, reinit=True
            )
            xx, ww = samp["rows"], samp["weights"]
            gen_act = torch.Generator(device=dev).manual_seed(
                stream_seed(
                    {
                        "lock": lock_id,
                        "role": f"m2_fe20_act_{stage_label}",
                        "seed": seed,
                        "rep": rep,
                    }
                )
            )
            X, HX = evaluate_vnwo_action(
                prev_deploy,
                H,
                ref,
                anchor,
                trainer.anchor_cache,
                xx,
                method=cfg.action_method,
                threshold=cfg.threshold,
                draws=cfg.train_weak_draws,
                generator=gen_act,
            )
            jlist = trainer._compute_head_jacobians(xx, mask_core=True)
            try:
                step_res = vnwo_fixed_coeff_joint_step(
                    X.double(),
                    HX.double(),
                    trainer.W,
                    jlist,
                    ww,
                    damping=cfg.damping,
                    reference_rows=cfg.reference_rows,
                    rtol=cfg.rtol,
                )
            except (ValueError, ArithmeticError) as exc:
                rep_rows.append({"rep": rep, "status": "solve_fail", "reason": str(exc)})
                continue

            eta, scaled, p_norm, clip_by = apply_vnwo_dual_cap(
                step_res.steps,
                step_res.tangent_norm,
                max_param_norm=cfg.param_cap,
                max_tangent_norm=cfg.tangent_cap,
            )
            trainer._load_params([p + s for p, s in zip(prev_params, scaled, strict=True)])
            kept_eval = trainer.current_deploy_state(label="kept")
            v_res = evaluate_paired_v_panel(
                prev_eval,
                kept_eval,
                None,
                H,
                ref,
                anchor,
                trainer.anchor_cache,
                seed_tag={
                    "lock": lock_id,
                    "role": f"m2_fe20_V_{stage_label}",
                    "seed": seed,
                    "rep": rep,
                },
                device=dev,
                center_Eh=trainer.center_Eh,
                n_groups=v_groups,
                samples_per_group=v_keep,
                burn_in=24,
                thin=2,
                action_method=cfg.action_method,
                threshold=cfg.threshold,
                weak_draws=cfg.train_weak_draws,
                cached_proposal=trainer.proposal,
            )
            trainer._load_params(prev_params)
            kmp = v_res["kept_minus_prev"]
            # Trace gain = prev - kept = -d_trace_mEh
            trace_gain = -float(kmp["d_trace_mEh"]) if kmp.get("status") == "ok" else float("nan")
            exc_gain = -float(kmp["d_exc_mEh"]) if kmp.get("status") == "ok" else float("nan")
            rep_rows.append(
                {
                    "rep": rep,
                    "status": kmp.get("status", "unresolved"),
                    "predicted_slope": step_res.predicted_slope,
                    "eta": eta,
                    "param_norm": p_norm,
                    "clipped_by": clip_by,
                    "v_trace_gain_mEh": trace_gain,
                    "v_trace_se_mEh": kmp.get("d_trace_se_mEh"),
                    "v_exc_gain_mEh": exc_gain,
                    "v_gs_drift_mEh": kmp.get("d_gs_mEh"),
                }
            )
        del prev_copy
        valid = [r for r in rep_rows if r["status"] == "ok" and np.isfinite(r["v_trace_gain_mEh"])]
        n_pos_gain = sum(r["v_trace_gain_mEh"] > 0.0 for r in valid)
        med_gain = (
            float(np.median([r["v_trace_gain_mEh"] for r in valid])) if valid else float("nan")
        )
        passed = (n_pos_gain >= 5) and (np.isfinite(med_gain) and med_gain > 0.0)
        return {
            "stage": stage_label,
            "a0_status": a0["status"],
            "a0_energies_Eh": a0.get("energies_Eh"),
            "external_mass_exc_mean": ext_mass,
            "n_improved": n_pos_gain,
            "repeats": repeats,
            "median_trace_gain_mEh": med_gain,
            "passed": passed,
            "wall_s": perf_counter() - t0,
            "rows": rep_rows,
        }

    direct = _screen_current("direct")
    out: dict[str, Any] = {
        "case": "Fe20",
        "seed": seed,
        "guide": guide,
        "direct": direct,
        "warmup": None,
        "post_warmup": None,
        "final_passed": direct["passed"],
        "use_warmup": False,
    }

    # Sec 4 M2: Only if external_mass < 1e-4 AND direct failed (or zero coupling), run single bare-F warm-up
    if (not direct["passed"]) and (
        direct["external_mass_exc_mean"] < 1e-4 or direct["a0_status"] != "ok"
    ):
        warm_info = trainer.run_bare_f_warmup()
        post_w = _screen_current("post_warmup")
        out["warmup"] = warm_info
        out["post_warmup"] = post_w
        out["final_passed"] = post_w["passed"]
        out["use_warmup"] = post_w["passed"]

    tag_cap = f"_p{param_cap:.2f}".replace(".", "p") if param_cap != 0.05 else ""
    atomic_write_json(out_dir / f"m2_fe20_s{seed}_{guide}{tag_cap}.json", out)
    return out
