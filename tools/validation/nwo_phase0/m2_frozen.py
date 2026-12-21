"""M2 frozen-snapshot stochastic diagnostics (unbiasedness, cosine, descent, neighbor coverage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import NWOBlock, NWOReference
from nqs_torch.gradient._amplitude import FrozenSnapshot, RealParameterLayout
from nqs_torch.models import StateCollection
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

from .block import _compute_bounded_step_scale, _verify_primal_solve
from .common import (
    CASE_SPECS,
    atomic_write_json,
    build_distinct_spin_heads,
    compute_pilot_log_scales,
    explicit_solver_budget_bytes,
    load_hamiltonian_from_npz,
    stream_seed,
)
from .prepare import load_reference


def diagnose_nwo_snapshot(
    H,
    ref: NWOReference,
    block: NWOBlock,
    family: StateCollection,
    log_scales: torch.Tensor,
    pilot_z_norms: torch.Tensor,
    *,
    case_id: str,
    b_per_head: int,
    lr: float = 0.2,
    relative_ridge: float = 0.002,
    repeats: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run offline frozen-snapshot stochastic diagnostics comparing StratifiedMeasure vs ExactSum."""
    dev = torch.device(device)
    ref = ref.to(dev)
    block = block.to(dev)
    family = family.to(dev)
    log_scales = log_scales.to(dev)
    m = family.n_states
    layout = RealParameterLayout(family)
    n_params = layout.n_parameters
    solver_cap = explicit_solver_budget_bytes(dev)
    pilot_z_norm = float(torch.linalg.vector_norm(pilot_z_norms.to(torch.float64)).item())

    head_models = [StateCollection([family.state_view(i)]) for i in range(m)]
    head_layouts = [RealParameterLayout(hm) for hm in head_models]
    param_offsets: dict[int, tuple[int, int]] = {}
    off = 0
    for p in layout.parameters:
        w_p = p.numel() * (2 if p.is_complex() else 1)
        param_offsets[id(p)] = (off, off + w_p)
        off += w_p
    head_slices = [[param_offsets[id(p)] for p in hl.parameters] for hl in head_layouts]

    # 1. Exact full-space force, loss, and primal Gram X_i^T X_i per head (offline diagnostic only).
    exact_forces = []
    exact_primal_gram = []
    exact_loss_base = 0.0
    for i in range(m):
        st_ex = MultiState(
            H.space, model=head_models[i], sampling=ExactSum(), action_method="exact"
        )
        ev_ex = NWO(block, log_scales=log_scales[i : i + 1], columns=(i,)).evaluate(
            H, st_ex, need_tangent=True, diagnostics=True
        )
        assert ev_ex.tangent is not None and ev_ex.target is not None
        exact_forces.append(ev_ex.force.detach().clone())
        X_ex_i = ev_ex.tangent.design_matrix()
        exact_primal_gram.append((X_ex_i.T @ X_ex_i).detach().clone())
        exact_loss_base += float(ev_ex.loss.item())
        ev_ex.tangent.release_cache()

    g_exact = torch.zeros(n_params, dtype=torch.float64, device=dev)
    for i in range(m):
        pos = 0
        for s_i, e_i in head_slices[i]:
            g_exact[s_i:e_i] = exact_forces[i][pos : pos + (e_i - s_i)]
            pos += e_i - s_i

    # 4 pre-fixed random parameter projection vectors for unbiasedness check.
    rng_proj = np.random.default_rng(20261221)
    proj_vecs = torch.from_numpy(rng_proj.normal(size=(4, n_params))).to(dev, dtype=torch.float64)
    proj_vecs = proj_vecs / torch.linalg.vector_norm(proj_vecs, dim=1, keepdim=True)
    exact_projs = (proj_vecs @ g_exact).cpu().numpy()

    policies = [block.build_stratified_policy(b_per_head, column=i) for i in range(m)]
    snap_base = FrozenSnapshot(family)

    # Pre-build the full-space OneHop stencil ONCE for fast exact loss evaluation after each candidate step.
    from nqs_torch.gradient._nwo import eval_scaled_amplitudes
    from nqs_torch.local_energy._one_hop import OneHop

    dim = int(H.space.index.dimension)
    all_x = H.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=dev))
    all_ones = torch.ones(dim, dtype=torch.float64, device=dev)
    op_ex = OneHop.build(H, all_x, all_ones)
    ket_core_ex = ref.is_core_mask(op_ex.states)
    r_all_ex = block.source(all_x)
    sigma_all_ex = block.sigma

    def _eval_exact_loss_current() -> float:
        with torch.no_grad():
            raw_k = torch.cat(
                [
                    eval_scaled_amplitudes(family, op_ex.states[s : s + 1024], log_scales)
                    for s in range(0, len(op_ex.states), 1024)
                ],
                dim=0,
            )
            z_k = raw_k.masked_fill(ket_core_ex[:, None], 0.0)
            zw, minus_hzw = op_ex.apply(z_k, 0.0)
            kw = -minus_hzw - zw * sigma_all_ex.to(zw.dtype)[None, :]
            return float((zw.conj() * (0.5 * kw + r_all_ex.to(zw.dtype))).real.sum().item())

    sampled_projs = []
    cosines_raw = []
    cosines_clipped = []
    norm_ratios = []
    descent_flags = []
    delta_losses = []
    coverages = []

    for rep in range(int(repeats)):
        g_mc = torch.zeros(n_params, dtype=torch.float64, device=dev)
        d_mc = torch.zeros(n_params, dtype=torch.float64, device=dev)
        d_ex_matched = torch.zeros(n_params, dtype=torch.float64, device=dev)
        xd2_mc = 0.0
        z2_mc = 0.0
        rep_cov = []

        for i in range(m):
            key = stream_seed({"stream": "m2_diag", "case": case_id, "head": i, "rep": rep})
            batch = policies[i].draw(H.space, key, device=dev)
            st_mc = MultiState(
                H.space,
                model=head_models[i],
                sampling=policies[i],
                n_samples=b_per_head,
                action_method="exact",
            )
            st_mc._fixed_measure_batch = batch
            ev_mc = NWO(
                block, log_scales=log_scales[i : i + 1], columns=(i,), allow_fixed_panel=True
            ).evaluate(H, st_mc, need_tangent=True, diagnostics=True)
            assert ev_mc.tangent is not None and ev_mc.target is not None
            X_mc = ev_mc.tangent.design_matrix()
            ridge = max(
                1e-12,
                relative_ridge * float((X_mc * X_mc).sum().item()) / max(1, int(X_mc.shape[0])),
            )
            sol = solve_natural_gradient(
                MinSR(diag_shift=ridge, memory_budget_bytes=solver_cap),
                force=ev_mc.force,
                tangent=ev_mc.tangent,
                target=ev_mc.target,
                parallel=SampleParallel(),
                memory_budget_bytes=solver_cap,
            )
            d_i, _ = _verify_primal_solve(X_mc, ev_mc.target, ev_mc.force, sol.direction, ridge)
            xd_i = X_mc @ d_i
            xd2_mc += float((xd_i * xd_i).sum().item())
            z2_mc += float(ev_mc.diagnostics["z_weighted_norm2"])
            rep_cov.append(float(ev_mc.diagnostics["neighbor_coverage"]))
            ev_mc.tangent.release_cache()

            # Matched exact direction at the EXACT SAME absolute damping `ridge`!
            P_ex_i = exact_primal_gram[i].clone()
            P_ex_i.diagonal().add_(ridge)
            d_ex_i = torch.linalg.solve(P_ex_i, exact_forces[i])

            pos = 0
            for s_i, e_i in head_slices[i]:
                w_p = e_i - s_i
                g_mc[s_i:e_i] = ev_mc.force[pos : pos + w_p]
                d_mc[s_i:e_i] = d_i[pos : pos + w_p]
                d_ex_matched[s_i:e_i] = d_ex_i[pos : pos + w_p]
                pos += w_p

        sampled_projs.append((proj_vecs @ g_mc).cpu().numpy())
        dn_mc = float(torch.linalg.vector_norm(d_mc).item())
        dn_ex = float(torch.linalg.vector_norm(d_ex_matched).item())
        cos_raw = float((d_mc @ d_ex_matched).item() / max(dn_mc * dn_ex, 1e-30))
        cosines_raw.append(cos_raw)
        norm_ratios.append(dn_mc / max(dn_ex, 1e-30))
        coverages.append(float(np.mean(rep_cov)))

        eta_eff, _ = _compute_bounded_step_scale(
            lr=lr,
            d_norm=dn_mc,
            xd_norm=float(np.sqrt(max(0.0, xd2_mc))),
            z_norm=float(np.sqrt(max(0.0, z2_mc))),
            pilot_z_norm=pilot_z_norm,
        )
        step_vec = eta_eff * d_mc
        cosines_clipped.append(cos_raw)  # scalar scaling preserves cosine

        # Apply candidate step to check true ExactSum response loss descent, then restore.
        with torch.no_grad():
            for p, delta in zip(layout.parameters, layout.unflatten(step_vec), strict=True):
                p.sub_(delta)
        loss_after = _eval_exact_loss_current()
        snap_base.restore()
        dl = loss_after - exact_loss_base
        delta_losses.append(dl)
        descent_flags.append(int(dl < 0.0))

    sp_arr = np.stack(sampled_projs, axis=0)
    mean_p = sp_arr.mean(axis=0)
    se_p = sp_arr.std(axis=0, ddof=1) / np.sqrt(len(sp_arr))
    z_scores = np.abs(mean_p - exact_projs) / np.maximum(se_p, 1e-15)
    bias_flags = [
        (abs(mean_p[k] - exact_projs[k]) > 1e-9) and (z_scores[k] > 4.0) for k in range(4)
    ]

    med_cos = float(np.median(cosines_raw))
    desc_frac = float(np.mean(descent_flags))
    med_cov = float(np.median(coverages))
    return {
        "case_id": case_id,
        "repeats": int(repeats),
        "b_per_head": int(b_per_head),
        "exact_loss_base": exact_loss_base,
        "exact_force_norm": float(torch.linalg.vector_norm(g_exact).item()),
        "unbiased_check": {
            "exact_projections": exact_projs.tolist(),
            "mc_mean_projections": mean_p.tolist(),
            "mc_se_projections": se_p.tolist(),
            "z_scores": z_scores.tolist(),
            "max_z_score": float(np.max(z_scores)),
            "any_bias_flag_4se": bool(any(bias_flags)),
        },
        "median_cosine": med_cos,
        "p10_cosine": float(np.quantile(cosines_raw, 0.1)),
        "median_norm_ratio": float(np.median(norm_ratios)),
        "descent_fraction": desc_frac,
        "median_delta_loss": float(np.median(delta_losses)),
        "median_neighbor_coverage": med_cov,
        "source_support_fraction": float(ref.support_fraction),
        "pass_cosine_gt_0": bool(med_cos > 0.0),
        "pass_descent_gt_05": bool(desc_frac > 0.5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, choices=("h6", "o2_6", "o2_8", "o2_9"))
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--repeats", type=int, default=32)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    spec = CASE_SPECS[args.case]
    n_roots = len(spec["roots"])
    b_per_head = int(spec["b"])
    H = load_hamiltonian_from_npz(args.input_dir / "input.npz")
    ref = load_reference(args.input_dir / "reference.pt", H.space, device=args.device)
    block0 = ref.initial(n_roots=n_roots, downshift=0.0)
    fam = build_distinct_spin_heads(
        H.space, n_roots, 0, width=args.width, sets=args.sets, device=args.device
    )
    if args.snapshot is not None:
        sd = torch.load(args.snapshot, map_location="cpu", weights_only=False)
        fam.load_state_dict(sd["model_state_dict"])
        ell = sd["log_scales"]
        pilot_n = sd["pilot_norms"]
    else:
        ell, pilot_n, _ = compute_pilot_log_scales(
            H,
            ref,
            block0,
            fam,
            case_id=args.case,
            seed=0,
            exact=False,
            panel_size=b_per_head,
            device=args.device,
        )

    res = diagnose_nwo_snapshot(
        H,
        ref,
        block0,
        fam,
        ell,
        pilot_n,
        case_id=args.case,
        b_per_head=b_per_head,
        repeats=args.repeats,
        device=args.device,
    )
    atomic_write_json(args.out, res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
