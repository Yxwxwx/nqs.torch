"""Column-balanced exact-block selector, common-V selection loss, and direct coupling J.

Implements Section 3.1 & 3.2 of Phase 4-Repair II:
  - Exact sparse S_ZF, K_TF, and column support scales s_j^2 = sum_{x in supp(Z)} |D_j(x)|^2
    for D = [Z, R], R = F - Z L_Z, with independent full-support pilot fallback for near-zero
    support columns.
  - Column-balanced guide h_A(x) = sum_{j active} |D_j(x) / s_j|^2 (vs raw guide ablation)
    where MH acceptance, proposal, and weights all match the actual guide, while raw physical
    columns D and centered (H - c) D remain unscaled.
  - Exact preservation of S_{B0,B0}, K_{B0,B0}, K_{TR} = K_{TF} - K_{TZ} L_Z, and S_{RZ} = 0
    (so K_{RZ} = K_{RZ,hat} - c S_{RZ,hat} uses exact zero add-back; K_{RR} adds back c S_{RR}).
  - Slice-then-whiten physical principal angles via ``physical_subspace_angles``.
  - Common-V selection trace loss 1000 * [Phi_V(C_A) - Phi_V(C_ref)] with leave-one-chain-out SE.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    INWODeployState,
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    compute_residual_coupling,
    draw_fixed_quota_full_support_panel,
    physical_subspace_angles,
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@torch.no_grad()
def compute_exact_sparse_couplings_and_scales(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
    pilot_seed_tag: dict[str, Any] | None = None,
    pilot_outer: int = 512,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Compute exact S_ZF, K_TF, L_Z = S_ZZ^{-1} S_ZF, and column support scales for D=[Z, R].

    For each column j of D=[Z, R] (R = F - Z L_Z):
      - Z columns: s_j^2 = (S_ZZ)_{jj} exactly.
      - R columns: s_j^2 = sum_{x in supp(Z)} |R_j(x)|^2 computed in a single scan over anchor.keys
        (after computing S_ZF and L_Z). If any R column has tiny support norm on supp(Z), an
        independent full-support pilot estimates its scale with a relative floor (never silently
        dropping an unverified column).
    """
    dev = ref.device
    _sync_cuda(dev)
    t0 = perf_counter()
    p = ref.p
    m = anchor.n_roots
    S_ZZ = np.asarray(blocks["S_ZZ"], dtype=np.float64)
    z_scales = np.sqrt(np.maximum(np.diag(S_ZZ), 1e-30))

    if model is None:
        return {
            "S_ZF": np.zeros((m, m), dtype=np.float64),
            "K_TF": np.zeros((p, m), dtype=np.float64),
            "L_Z": np.zeros((m, m), dtype=np.float64),
            "z_scales": z_scales,
            "r_scales": np.ones(m, dtype=np.float64),
            "d_scales": np.concatenate((z_scales, np.ones(m, dtype=np.float64))),
            "r_support_norms": np.zeros(m, dtype=np.float64),
            "used_pilot": False,
            "sparse_s": perf_counter() - t0,
            "pilot_s": 0.0,
        }

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(dev)
    anc_keys = anchor.keys.cpu()
    anc_vals = anchor.values.to(dev, dtype=torch.float64)

    # Pass 1: S_ZF and F_anc^T F_anc on supp(Z) in a single scan!
    # Note: ||R_j||^2_{supp(Z)} = (F^T F - L_Z^T S_ZF - S_ZF^T L_Z + L_Z^T S_ZZ L_Z)_{jj}
    #                           = (F^T F - S_ZF^T L_Z)_{jj}  (since S_ZZ L_Z = S_ZF)!
    # That avoids a second pass over anchor.keys completely!
    s_zf = torch.zeros((m, m), dtype=torch.float64, device=dev)
    f_anc_gram = torch.zeros((m, m), dtype=torch.float64, device=dev)
    for start in range(0, len(anc_keys), chunk_size):
        sl = slice(start, min(start + chunk_size, len(anc_keys)))
        rows = ref.space.index.unrank(anc_keys[sl]).to(dev)
        f_blk = q_fam.amplitude(rows, log_scale=ls[None, :]).real.to(torch.float64)
        s_zf.add_(anc_vals[sl].T @ f_blk)
        f_anc_gram.add_(f_blk.T @ f_blk)

    # Pass 2: Exact K_TF = (HT)^H F = B_ref^H F on ref.ht_keys.
    k_tf = torch.zeros((p, m), dtype=torch.float64, device=dev)
    ht_keys = ref.ht_keys.cpu()
    ht_vals = ref.B.to(dev, dtype=torch.float64)
    for start in range(0, len(ht_keys), chunk_size):
        sl = slice(start, min(start + chunk_size, len(ht_keys)))
        rows = ref.space.index.unrank(ht_keys[sl]).to(dev)
        f_blk = q_fam.amplitude(rows, log_scale=ls[None, :]).real.to(torch.float64)
        k_tf.add_(ht_vals[sl].T @ f_blk)

    _sync_cuda(dev)
    t_sparse = perf_counter() - t0

    S_ZF_np = s_zf.cpu().numpy()
    K_TF_np = k_tf.cpu().numpy()
    F_gram_np = f_anc_gram.cpu().numpy()
    L_Z = np.linalg.solve(S_ZZ, S_ZF_np)
    # Exact R^T R on supp(Z):
    r_sup_gram = 0.5 * ((F_gram_np - S_ZF_np.T @ L_Z) + (F_gram_np - S_ZF_np.T @ L_Z).T)
    r_sup_sq = np.maximum(np.diag(r_sup_gram), 0.0)
    r_sup_norms = np.sqrt(r_sup_sq)

    used_pilot = False
    t_pilot = 0.0
    r_scales = r_sup_norms.copy()
    floor_thresh = 1e-10 * max(float(np.median(z_scales)), 1e-12)
    need_pilot = r_scales <= floor_thresh
    if bool(np.any(need_pilot)):
        _sync_cuda(dev)
        tp0 = perf_counter()
        used_pilot = True
        tag = {**(pilot_seed_tag or {}), "role": "scale_pilot"}
        gen_p = torch.Generator(device="cpu").manual_seed(stream_seed(tag))
        x_p, w_p = draw_fixed_quota_full_support_panel(
            ref, anchor, int(pilot_outer), gen_p, dev, anchor_fraction=0.50
        )
        z_p = anchor.lookup(ref.space, x_p).to(torch.float64)
        f_p = q_fam.amplitude(x_p, log_scale=ls[None, :]).real.to(torch.float64)
        L_t = torch.tensor(L_Z, dtype=torch.float64, device=dev)
        r_p = f_p - z_p @ L_t
        est_norms = torch.sqrt((w_p[:, None] * r_p.square()).sum(dim=0)).cpu().numpy()
        active_vals = np.concatenate((z_scales, r_scales[~need_pilot]))
        rel_floor = 1e-4 * max(float(np.median(active_vals)), 1e-12)
        for j in range(m):
            if need_pilot[j]:
                r_scales[j] = max(float(est_norms[j]), rel_floor)
        _sync_cuda(dev)
        t_pilot = perf_counter() - tp0

    d_scales = np.concatenate((z_scales, r_scales))
    return {
        "S_ZF": S_ZF_np,
        "K_TF": K_TF_np,
        "L_Z": L_Z,
        "z_scales": z_scales,
        "r_scales": r_scales,
        "d_scales": d_scales,
        "r_support_norms": r_sup_norms,
        "used_pilot": used_pilot,
        "sparse_s": t_sparse,
        "pilot_s": t_pilot,
    }


def assemble_and_solve_from_moments(
    blocks: dict[str, np.ndarray],
    S_ZF: np.ndarray,
    K_TF: np.ndarray,
    L_Z: np.ndarray,
    s_mean: np.ndarray,
    k_c_mean: np.ndarray,
    center_Eh: float,
    *,
    rtol: float = 1e-8,
    min_boundary_gap_Eh: float = 1e-7,
) -> dict[str, Any]:
    """Assemble exact+MH [T, Z^0, R] moments and solve both full48 and sds9 Ritz.

    Supports both real float64 and complex128 moments. Uses exact S_{RZ} = 0 so K_{RZ}
    adds back ZERO shift term, while K_{RR} adds back ``center_Eh * S_rr``.
    """
    A_blk = blocks["A"]
    S_ZZ = blocks["S_ZZ"]
    K_ZZ = blocks["K_ZZ"]
    K_TZ = blocks["K_TZ"]
    p = A_blk.shape[0]
    m = S_ZZ.shape[0]
    b0 = exact_b0_ritz(blocks, m)

    anc_fac = float(
        np.mean(np.real(np.diag(s_mean[:m, :m])) / np.maximum(np.real(np.diag(S_ZZ)), 1e-30))
    )
    if not np.isfinite(anc_fac) or anc_fac <= 1e-14:
        raise ValueError("unresolved anchor normalizer")
    g_ext = s_mean / anc_fac
    h_c_ext = k_c_mean / anc_fac

    dtype = np.result_type(A_blk, S_ZZ, S_ZF, g_ext, h_c_ext)
    S_full = np.eye(p + 2 * m, dtype=dtype)
    S_full[p : p + m, p : p + m] = 0.5 * (S_ZZ + S_ZZ.conj().T)
    S_rr = 0.5 * (g_ext[m:, m:] + g_ext[m:, m:].conj().T)
    S_full[p + m :, p + m :] = S_rr

    K_full = np.zeros((p + 2 * m, p + 2 * m), dtype=dtype)
    K_full[:p, :p] = 0.5 * (A_blk + A_blk.conj().T)
    K_full[:p, p : p + m] = K_TZ
    K_full[p : p + m, :p] = K_TZ.conj().T
    K_tr = K_TF - K_TZ @ L_Z
    K_full[:p, p + m :] = K_tr
    K_full[p + m :, :p] = K_tr.conj().T
    K_full[p : p + m, p : p + m] = 0.5 * (K_ZZ + K_ZZ.conj().T)
    # Exact S_{RZ} == 0 => R^H H Z = R^H (H - center) Z = h_c_ext[m:, :m] (zero add-back!)
    K_rz = h_c_ext[m:, :m]
    K_full[p + m :, p : p + m] = K_rz
    K_full[p : p + m, p + m :] = K_rz.conj().T
    K_full[p + m :, p + m :] = 0.5 * (h_c_ext[m:, m:] + h_c_ext[m:, m:].conj().T) + center_Eh * S_rr

    if not (np.isfinite(S_full).all() and np.isfinite(K_full).all()):
        raise ValueError("non-finite assembled moments")

    ev_r, vec_r = np.linalg.eigh(S_rr)
    max_ev_r = float(ev_r.max()) if len(ev_r) else 0.0
    if max_ev_r <= 1e-14:
        c0_orth = np.vstack((b0["D_T"], b0["D_Z"], np.zeros((m, m), dtype=dtype)))
        return {
            "status": "ok",
            "reason": "zero_neural_fallback",
            "neural_rank": 0,
            "full48_energies_Eh": b0["energies_Eh"],
            "full48_guard_Eh": b0["guard_Eh"],
            "full48_D_T": b0["D_T"],
            "full48_D_Z": b0["D_Z"],
            "full48_W": np.zeros((m, m), dtype=dtype),
            "full48_C_orth": c0_orth,
            "sds9_energies_Eh": b0["energies_Eh"],
            "sds9_guard_Eh": b0["guard_Eh"],
            "sds9_D_T": b0["D_T"],
            "sds9_D_Z": b0["D_Z"],
            "sds9_W": np.zeros((m, m), dtype=dtype),
            "sds9_C_orth": c0_orth,
            "anchor_factor": anc_fac,
            "cond_full48": 1.0,
            "cond_sds9": 1.0,
            "S_full": S_full,
            "K_full": K_full,
        }

    # Column-normalized rank check on S_rr so scale differences don't hide rank loss.
    r_diag = np.real(np.diag(S_rr))
    active_r = r_diag > 1e-30
    if not bool(np.any(active_r)):
        raise ValueError("S_rr has non-positive diagonal")
    keep_r = ev_r > (rtol * max_ev_r)
    r_eff = int(keep_r.sum())
    if r_eff == 0:
        raise ValueError("S_rr lost all rank")
    Q_r = vec_r[:, keep_r]

    P_act = np.zeros((p + 2 * m, p + m + r_eff), dtype=dtype)
    P_act[: p + m, : p + m] = np.eye(p + m, dtype=dtype)
    P_act[p + m :, p + m :] = Q_r

    S_a = 0.5 * (P_act.conj().T @ S_full @ P_act + (P_act.conj().T @ S_full @ P_act).conj().T)
    K_a = 0.5 * (P_act.conj().T @ K_full @ P_act + (P_act.conj().T @ K_full @ P_act).conj().T)
    ev_s, vec_s = np.linalg.eigh(S_a)
    if ev_s[0] <= 1e-12 * ev_s[-1]:
        raise ValueError(f"rank loss in full48 S_a: {ev_s[0] / ev_s[-1]:.2e}")
    w_s = vec_s / np.sqrt(ev_s)[None, :]
    kw_48 = w_s.conj().T @ K_a @ w_s
    e_48, r_48 = np.linalg.eigh(0.5 * (kw_48 + kw_48.conj().T))
    c_48_orth = P_act @ (w_s @ r_48[:, :m])
    D_T_48 = c_48_orth[:p, :]
    W_48 = c_48_orth[p + m :, :]
    D_Z_48 = c_48_orth[p : p + m, :] - L_Z @ W_48
    guard_48 = float(e_48[m]) if len(e_48) > m else float("nan")
    guard_gap_48 = guard_48 - float(e_48[m - 1]) if np.isfinite(guard_48) else float("nan")

    # 9-dim contracted [X_0, R Q_r, Theta]
    C0 = b0["C0"]
    K_b0_r = K_full[: p + m, p + m :] @ Q_r
    S_b0_inv_K = np.linalg.solve(b0["S_B0"], K_b0_r)
    Theta_b0 = S_b0_inv_K - C0 @ (C0.conj().T @ K_b0_r)

    V_9 = np.zeros((p + 2 * m, m + 2 * r_eff), dtype=dtype)
    V_9[: p + m, :m] = C0
    V_9[p + m :, m : m + r_eff] = Q_r
    V_9[: p + m, m + r_eff :] = Theta_b0

    S_9 = 0.5 * (V_9.conj().T @ S_full @ V_9 + (V_9.conj().T @ S_full @ V_9).conj().T)
    K_9 = 0.5 * (V_9.conj().T @ K_full @ V_9 + (V_9.conj().T @ K_full @ V_9).conj().T)
    ev_9, vec_9 = np.linalg.eigh(S_9)
    keep_9 = ev_9 > (rtol * max(float(ev_9[-1]), 1e-30))
    if int(keep_9.sum()) < m:
        raise ValueError("rank loss in sds9 S_9")
    w_9 = vec_9[:, keep_9] / np.sqrt(ev_9[keep_9])[None, :]
    kw_9 = w_9.conj().T @ K_9 @ w_9
    e_9, r_9 = np.linalg.eigh(0.5 * (kw_9 + kw_9.conj().T))
    c_9_orth = V_9 @ (w_9 @ r_9[:, :m])
    D_T_9 = c_9_orth[:p, :]
    W_9 = c_9_orth[p + m :, :]
    D_Z_9 = c_9_orth[p : p + m, :] - L_Z @ W_9
    guard_9 = float(e_9[m]) if len(e_9) > m else float("nan")
    guard_gap_9 = guard_9 - float(e_9[m - 1]) if np.isfinite(guard_9) else float("nan")

    status_48 = (
        "ok"
        if (not np.isfinite(guard_gap_48) or guard_gap_48 > min_boundary_gap_Eh)
        else "unresolved"
    )
    status_9 = (
        "ok"
        if (not np.isfinite(guard_gap_9) or guard_gap_9 > min_boundary_gap_Eh)
        else "unresolved"
    )

    return {
        "status": status_48,
        "status_sds9": status_9,
        "reason": "ok" if status_48 == "ok" else f"boundary_gap={guard_gap_48:.3e}",
        "neural_rank": r_eff,
        "full48_energies_Eh": e_48[:m],
        "full48_guard_Eh": guard_48,
        "full48_guard_gap_mEh": float(1000.0 * guard_gap_48)
        if np.isfinite(guard_gap_48)
        else float("nan"),
        "full48_D_T": D_T_48,
        "full48_D_Z": D_Z_48,
        "full48_W": W_48,
        "full48_C_orth": c_48_orth,
        "sds9_energies_Eh": e_9[:m],
        "sds9_guard_Eh": guard_9,
        "sds9_guard_gap_mEh": float(1000.0 * guard_gap_9)
        if np.isfinite(guard_gap_9)
        else float("nan"),
        "sds9_D_T": D_T_9,
        "sds9_D_Z": D_Z_9,
        "sds9_W": W_9,
        "sds9_C_orth": c_9_orth,
        "anchor_factor": anc_fac,
        "cond_full48": float(ev_s[-1] / ev_s[0]),
        "cond_sds9": float(ev_9[keep_9][-1] / ev_9[keep_9][0]),
        "S_full": S_full,
        "K_full": K_full,
    }


@torch.no_grad()
def sample_exterior_moments_mh(
    model: torch.nn.Module,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    sparse_info: dict[str, Any],
    *,
    guide_mode: str = "balanced",
    seed_tag: dict[str, Any],
    device: torch.device,
    n_chains: int = 16,
    n_samples: int = 128,
    burn_in: int = 48,
    thin: int = 4,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    weak_draws: int = 128,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Sample exterior [Z, R] moments with either ``balanced`` or ``raw`` MH guide."""
    _sync_cuda(device)
    t0 = perf_counter()
    m = anchor.n_roots
    b0 = exact_b0_ritz(blocks, m)
    center_Eh = float(np.mean(b0["energies_Eh"]))
    L_t = torch.tensor(sparse_info["L_Z"], dtype=torch.float64, device=device)
    if guide_mode == "balanced":
        d_scales = torch.tensor(sparse_info["d_scales"], dtype=torch.float64, device=device)
    elif guide_mode == "raw":
        d_scales = torch.ones(2 * m, dtype=torch.float64, device=device)
    else:
        raise ValueError(f"Unsupported guide_mode: {guide_mode!r}")

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    def _guide_amp(x: torch.Tensor) -> torch.Tensor:
        z_x = anchor.lookup(ref.space, x).to(torch.float64)
        f_x = q_fam.amplitude(x, log_scale=ls[None, :]).real.to(torch.float64)
        r_x = f_x - z_x @ L_t
        d_x = torch.cat((z_x, r_x), dim=1)
        return d_x / d_scales[None, :]

    prop = Independence(ref, anchor, amplitudes=_guide_amp, chunk=chunk_size)
    gen_mc = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": f"mh_{guide_mode}"})
    )
    gen_act = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": f"act_{guide_mode}"})
    )
    rows_c, moved_c, attempts_c = chains(
        _guide_amp,
        prop,
        count=n_chains,
        burn=burn_in,
        samples=n_samples,
        thin=thin,
        generator=gen_mc,
    )
    _sync_cuda(device)
    t_mh = perf_counter() - t0

    raw_S = np.zeros((n_chains, 2 * m, 2 * m), dtype=np.float64)
    raw_K_centered = np.zeros((n_chains, 2 * m, 2 * m), dtype=np.float64)
    visit_shares = np.zeros(2 * m, dtype=np.float64)
    max_weight = 0.0
    t_hz = 0.0
    t_hf = 0.0

    for ci in range(n_chains):
        xc = rows_c[ci]
        zc = anchor.lookup(ref.space, xc).to(torch.float64)
        fc = q_fam.amplitude(xc, log_scale=ls[None, :]).real.to(torch.float64)
        rc = fc - zc @ L_t
        dc = torch.cat((zc, rc), dim=1)
        dc_guide = dc / d_scales[None, :]
        h_a = dc_guide.square().sum(dim=-1).clamp_min(1e-300)
        wc = 1.0 / (float(len(xc)) * h_a)
        max_weight = max(max_weight, float(wc.max().item()))
        visit_shares += (dc_guide.square() / h_a[:, None]).mean(dim=0).cpu().numpy() / float(
            n_chains
        )

        _sync_cuda(device)
        tz0 = perf_counter()
        hzc, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, xc, chunk_size=256)
        _sync_cuda(device)
        t_hz += perf_counter() - tz0

        tf0 = perf_counter()
        hfc = apply_operator(
            H,
            q_fam,
            xc,
            log_scale=ls[None, :],
            method=action_method,
            threshold=threshold,
            n_draws=weak_draws,
            generator=gen_act,
            chunk_size=chunk_size,
        ).real.to(torch.float64)
        _sync_cuda(device)
        t_hf += perf_counter() - tf0

        hrc = hfc - hzc.to(torch.float64) @ L_t
        hdc = torch.cat((hzc.to(torch.float64), hrc), dim=1)
        hdc_centered = hdc - center_Eh * dc

        raw_S[ci] = (dc.T @ (wc[:, None] * dc)).cpu().numpy()
        raw_K_centered[ci] = (dc.T @ (wc[:, None] * hdc_centered)).cpu().numpy()

    _sync_cuda(device)
    t_tot = perf_counter() - t0
    return {
        "guide_mode": guide_mode,
        "center_Eh": center_Eh,
        "raw_S": raw_S,
        "raw_K_centered": raw_K_centered,
        "d_scales": d_scales.cpu().numpy().tolist(),
        "visit_shares": visit_shares.tolist(),
        "max_weight": max_weight,
        "local_accept_rate": float(moved_c[0].mean() / max(1, attempts_c[0])),
        "global_accept_rate": float(moved_c[1].mean() / max(1, attempts_c[1])),
        "mh_s": t_mh,
        "hz_s": t_hz,
        "hf_s": t_hf,
        "total_s": t_tot,
    }


@torch.no_grad()
def select_repair_ii(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
    guide_mode: str = "balanced",
    sparse_info: dict[str, Any] | None = None,
    seed_tag: dict[str, Any],
    device: torch.device,
    n_chains: int = 16,
    n_samples: int = 128,
    burn_in: int = 48,
    thin: int = 4,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    weak_draws: int = 128,
    chunk_size: int = 1024,
    rtol: float = 1e-8,
) -> dict[str, Any]:
    """Full Repair-II exact-block selector supporting ``balanced`` and ``raw`` guides."""
    t0 = perf_counter()
    m = anchor.n_roots
    b0 = exact_b0_ritz(blocks, m)
    if model is None:
        st = INWODeployState(
            D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=device),
            D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=device),
            W=None,
            log_scales=log_scales.clone().to(device),
            model=None,
            energies_Eh=torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=device),
            cycle=0,
            commit_version=0,
        )
        c0_orth = np.vstack((b0["D_T"], b0["D_Z"], np.zeros((m, m), dtype=np.float64)))
        return {
            "status": "ok",
            "mode": f"{guide_mode}_zero_fallback",
            "neural_rank": 0,
            "full48_energies_Eh": b0["energies_Eh"].tolist(),
            "sds9_energies_Eh": b0["energies_Eh"].tolist(),
            "full48_C_orth": c0_orth,
            "sds9_C_orth": c0_orth,
            "half_split_gs_cos2": 1.0,
            "half_split_exc_cos2": 1.0,
            "half_split_all_cos2": 1.0,
            "deploy_state_full48": st,
            "deploy_state_sds9": st,
            "seconds": perf_counter() - t0,
        }

    sp = (
        sparse_info
        if sparse_info is not None
        else compute_exact_sparse_couplings_and_scales(
            model,
            log_scales,
            ref,
            anchor,
            blocks,
            pilot_seed_tag=seed_tag,
            chunk_size=2048,
        )
    )
    mh = sample_exterior_moments_mh(
        model,
        log_scales,
        H,
        ref,
        anchor,
        blocks,
        sp,
        guide_mode=guide_mode,
        seed_tag=seed_tag,
        device=device,
        n_chains=n_chains,
        n_samples=n_samples,
        burn_in=burn_in,
        thin=thin,
        action_method=action_method,
        threshold=threshold,
        weak_draws=weak_draws,
        chunk_size=chunk_size,
    )
    try:
        sol = assemble_and_solve_from_moments(
            blocks,
            sp["S_ZF"],
            sp["K_TF"],
            sp["L_Z"],
            mh["raw_S"].mean(axis=0),
            mh["raw_K_centered"].mean(axis=0),
            mh["center_Eh"],
            rtol=rtol,
        )
    except ValueError as exc:
        st_fb = INWODeployState(
            D_T=torch.tensor(b0["D_T"], dtype=torch.float64, device=device),
            D_Z=torch.tensor(b0["D_Z"], dtype=torch.float64, device=device),
            W=None,
            log_scales=log_scales.clone().to(device),
            model=None,
            energies_Eh=torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=device),
            cycle=0,
            commit_version=0,
        )
        c0_orth = np.vstack((b0["D_T"], b0["D_Z"], np.zeros((m, m), dtype=np.float64)))
        return {
            "status": "unresolved",
            "status_sds9": "unresolved",
            "reason": str(exc),
            "guide_mode": guide_mode,
            "neural_rank": 0,
            "anchor_factor": 0.0,
            "cond_full48": float("nan"),
            "cond_sds9": float("nan"),
            "full48_energies_Eh": [float("nan")] * m,
            "full48_guard_Eh": float("nan"),
            "full48_guard_gap_mEh": float("nan"),
            "sds9_energies_Eh": [float("nan")] * m,
            "sds9_guard_Eh": float("nan"),
            "sds9_guard_gap_mEh": float("nan"),
            "full48_C_orth": c0_orth,
            "sds9_C_orth": c0_orth,
            "S_full": None,
            "K_full": None,
            "raw_S": mh["raw_S"],
            "raw_K_centered": mh["raw_K_centered"],
            "center_Eh": mh["center_Eh"],
            "d_scales": mh["d_scales"],
            "visit_shares": mh["visit_shares"],
            "max_weight": mh["max_weight"],
            "local_accept_rate": mh["local_accept_rate"],
            "global_accept_rate": mh["global_accept_rate"],
            "half_split_gs_cos2": float("nan"),
            "half_split_exc_cos2": float("nan"),
            "half_split_all_cos2": float("nan"),
            "half_split_sds9_exc_cos2": float("nan"),
            "sparse_s": sp["sparse_s"],
            "pilot_s": sp["pilot_s"],
            "mh_s": mh["mh_s"],
            "hz_s": mh["hz_s"],
            "hf_s": mh["hf_s"],
            "deploy_state_full48": st_fb,
            "deploy_state_sds9": st_fb,
            "seconds": perf_counter() - t0,
        }

    # Split-half repeatability diagnostic using slice-then-whiten physical_subspace_angles.
    h1, h2 = np.array_split(np.arange(n_chains), 2)
    try:
        s1 = assemble_and_solve_from_moments(
            blocks,
            sp["S_ZF"],
            sp["K_TF"],
            sp["L_Z"],
            mh["raw_S"][h1].mean(axis=0),
            mh["raw_K_centered"][h1].mean(axis=0),
            mh["center_Eh"],
            rtol=rtol,
        )
        s2 = assemble_and_solve_from_moments(
            blocks,
            sp["S_ZF"],
            sp["K_TF"],
            sp["L_Z"],
            mh["raw_S"][h2].mean(axis=0),
            mh["raw_K_centered"][h2].mean(axis=0),
            mh["center_Eh"],
            rtol=rtol,
        )
        ang48 = physical_subspace_angles(s1["full48_C_orth"], s2["full48_C_orth"], sol["S_full"], m)
        ang9 = physical_subspace_angles(s1["sds9_C_orth"], s2["sds9_C_orth"], sol["S_full"], m)
    except Exception:
        ang48 = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}
        ang9 = {"gs": float("nan"), "exc": float("nan"), "all": float("nan")}

    st_48 = INWODeployState(
        D_T=torch.tensor(sol["full48_D_T"], dtype=torch.float64, device=device),
        D_Z=torch.tensor(sol["full48_D_Z"], dtype=torch.float64, device=device),
        W=torch.tensor(sol["full48_W"], dtype=torch.float64, device=device)
        if sol["neural_rank"] > 0
        else None,
        log_scales=log_scales.clone().to(device),
        model=model if sol["neural_rank"] > 0 else None,
        energies_Eh=torch.tensor(sol["full48_energies_Eh"], dtype=torch.float64, device=device),
        cycle=1,
        commit_version=1,
    )
    st_9 = INWODeployState(
        D_T=torch.tensor(sol["sds9_D_T"], dtype=torch.float64, device=device),
        D_Z=torch.tensor(sol["sds9_D_Z"], dtype=torch.float64, device=device),
        W=torch.tensor(sol["sds9_W"], dtype=torch.float64, device=device)
        if sol["neural_rank"] > 0
        else None,
        log_scales=log_scales.clone().to(device),
        model=model if sol["neural_rank"] > 0 else None,
        energies_Eh=torch.tensor(sol["sds9_energies_Eh"], dtype=torch.float64, device=device),
        cycle=1,
        commit_version=1,
    )
    return {
        "status": sol["status"],
        "status_sds9": sol.get("status_sds9", sol["status"]),
        "reason": sol["reason"],
        "guide_mode": guide_mode,
        "neural_rank": sol["neural_rank"],
        "anchor_factor": sol["anchor_factor"],
        "cond_full48": sol["cond_full48"],
        "cond_sds9": sol.get("cond_sds9", float("nan")),
        "full48_energies_Eh": sol["full48_energies_Eh"].tolist(),
        "full48_guard_Eh": sol["full48_guard_Eh"],
        "full48_guard_gap_mEh": sol.get("full48_guard_gap_mEh", float("nan")),
        "sds9_energies_Eh": sol["sds9_energies_Eh"].tolist(),
        "sds9_guard_Eh": sol["sds9_guard_Eh"],
        "sds9_guard_gap_mEh": sol.get("sds9_guard_gap_mEh", float("nan")),
        "full48_C_orth": sol["full48_C_orth"],
        "sds9_C_orth": sol["sds9_C_orth"],
        "S_full": sol["S_full"],
        "K_full": sol["K_full"],
        "raw_S": mh["raw_S"],
        "raw_K_centered": mh["raw_K_centered"],
        "center_Eh": mh["center_Eh"],
        "d_scales": mh["d_scales"],
        "visit_shares": mh["visit_shares"],
        "max_weight": mh["max_weight"],
        "local_accept_rate": mh["local_accept_rate"],
        "global_accept_rate": mh["global_accept_rate"],
        "half_split_gs_cos2": ang48["gs"],
        "half_split_exc_cos2": ang48["exc"],
        "half_split_all_cos2": ang48["all"],
        "half_split_sds9_exc_cos2": ang9["exc"],
        "sparse_s": sp["sparse_s"],
        "pilot_s": sp["pilot_s"],
        "mh_s": mh["mh_s"],
        "hz_s": mh["hz_s"],
        "hf_s": mh["hf_s"],
        "deploy_state_full48": st_48,
        "deploy_state_sds9": st_9,
        "seconds": perf_counter() - t0,
    }


def evaluate_common_v_selection_loss(
    c_cand: np.ndarray,
    c_ref: np.ndarray,
    blocks: dict[str, np.ndarray],
    sparse_info: dict[str, Any],
    v_mh: dict[str, Any],
    *,
    z_one_sided: float = 1.6448536269514722,
) -> dict[str, Any]:
    """Evaluate paired selection trace loss 1000 * [Phi_V(C_cand) - Phi_V(C_ref)] on common V.

    Uses leave-one-chain-out jackknife on the independent V chains, re-scaling each LOO
    estimate by the exact ``diag(S_ZZ)`` normalizer.
    """
    m = blocks["S_ZZ"].shape[0]
    raw_S = v_mh["raw_S"]
    raw_Kc = v_mh["raw_K_centered"]
    center_Eh = v_mh["center_Eh"]
    n_chains = len(raw_S)
    b0 = exact_b0_ritz(blocks, m)
    exact_b0_trace = float(b0["energies_Eh"].sum())
    exact_b0_exc = float(b0["energies_Eh"][1:].mean())
    exact_b0_gs = float(b0["energies_Eh"][0])

    def _phi(s_m: np.ndarray, k_m: np.ndarray, c: np.ndarray) -> tuple[float, float, float]:
        sc = 0.5 * (c.T @ s_m @ c + (c.T @ s_m @ c).T)
        kc = 0.5 * (c.T @ k_m @ c + (c.T @ k_m @ c).T)
        ev = np.linalg.eigvalsh(sc)
        if ev[0] <= 1e-12 * max(float(ev[-1]), 1e-30):
            raise ValueError("rank-deficient C^T S_V C")
        tr = float(np.trace(np.linalg.solve(sc, kc)))
        gs = float(kc[0, 0] / max(sc[0, 0], 1e-30))
        # Ground-projected excited mean
        s_ex = sc[1:, 1:] - np.outer(sc[1:, 0], sc[0, 1:]) / max(sc[0, 0], 1e-30)
        k_ex = (
            kc[1:, 1:]
            - (np.outer(sc[1:, 0], kc[0, 1:]) + np.outer(kc[1:, 0], sc[0, 1:]))
            / max(sc[0, 0], 1e-30)
            + (kc[0, 0] / max(sc[0, 0], 1e-30) ** 2) * np.outer(sc[1:, 0], sc[0, 1:])
        )
        exc = float(np.trace(np.linalg.solve(s_ex, k_ex)) / max(1, m - 1))
        return tr, exc, gs

    def _eval_subset(s_sub: np.ndarray, kc_sub: np.ndarray) -> np.ndarray:
        sol = assemble_and_solve_from_moments(
            blocks,
            sparse_info["S_ZF"],
            sparse_info["K_TF"],
            sparse_info["L_Z"],
            s_sub,
            kc_sub,
            center_Eh,
        )
        sv, kv = sol["S_full"], sol["K_full"]
        tr_c, ex_c, gs_c = _phi(sv, kv, c_cand)
        tr_r, ex_r, gs_r = _phi(sv, kv, c_ref)
        return np.array(
            [
                1000.0 * (tr_c - tr_r),  # selection trace loss (mEh)
                1000.0 * (ex_c - ex_r),  # selection exc loss (mEh)
                1000.0 * (gs_c - gs_r),  # selection gs diff (mEh)
                1000.0 * (exact_b0_trace - tr_c),  # net trace gain over exact anchor (mEh)
                1000.0 * (exact_b0_exc - ex_c),  # net exc gain over exact anchor (mEh)
                1000.0 * (gs_c - exact_b0_gs),  # gs drift vs exact anchor (mEh)
                1000.0 * (exact_b0_exc - ex_r),  # ref net exc gain over exact anchor (mEh)
            ],
            dtype=np.float64,
        )

    try:
        full_v = _eval_subset(raw_S.mean(axis=0), raw_Kc.mean(axis=0))
        tot_s = raw_S.sum(axis=0)
        tot_k = raw_Kc.sum(axis=0)
        loo = np.stack(
            [
                _eval_subset(
                    (tot_s - raw_S[i]) / (n_chains - 1), (tot_k - raw_Kc[i]) / (n_chains - 1)
                )
                for i in range(n_chains)
            ],
            axis=0,
        )
        se = loo.std(axis=0, ddof=0) * np.sqrt(n_chains - 1.0)
    except Exception as exc:
        return {"status": "unresolved", "reason": str(exc)}

    return {
        "status": "ok",
        "trace_loss_mEh": float(full_v[0]),
        "trace_loss_se_mEh": float(se[0]),
        "trace_loss_ucb95_mEh": float(full_v[0] + z_one_sided * se[0]),
        "exc_loss_mEh": float(full_v[1]),
        "exc_loss_se_mEh": float(se[1]),
        "gs_diff_mEh": float(full_v[2]),
        "net_trace_gain_vs_anchor_mEh": float(full_v[3]),
        "net_exc_gain_vs_anchor_mEh": float(full_v[4]),
        "net_exc_gain_se_mEh": float(se[4]),
        "gs_drift_vs_anchor_mEh": float(full_v[5]),
        "ref_net_exc_gain_vs_anchor_mEh": float(full_v[6]),
    }


@torch.no_grad()
def evaluate_direct_coupling_j_balanced(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
    guide_mode: str = "balanced",
    sparse_info: dict[str, Any] | None = None,
    seed_tag: dict[str, Any],
    device: torch.device,
    n_chains: int = 16,
    n_samples: int = 128,
    burn_in: int = 48,
    thin: int = 4,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Evaluate direct residual-coupling J = R_0^H R and whitened J S_{RR}^{-1/2} (ZERO HF!).

    Also reports ``||R_0||_2`` on the same sample to verify the algebraic bound
    ``||J S_{RR}^{-1/2}||_2 <= ||R_0||_2`` and excited-cluster Frobenius bound.
    """
    _sync_cuda(device)
    t0 = perf_counter()
    m = anchor.n_roots
    if model is None:
        return {
            "guide_mode": guide_mode,
            "effective_rank": 0,
            "stable_rank": 0.0,
            "whitened_sv": [],
            "per_root_coupling": [0.0] * m,
            "excited_cluster_coupling": 0.0,
            "r0_spectral_norm_Eh": 0.0,
            "r0_exc_frob_norm_Eh": 0.0,
            "bound_satisfied": True,
            "seconds": perf_counter() - t0,
        }

    sp = (
        sparse_info
        if sparse_info is not None
        else compute_exact_sparse_couplings_and_scales(
            model, log_scales, ref, anchor, blocks, pilot_seed_tag=seed_tag, chunk_size=2048
        )
    )
    b0 = exact_b0_ritz(blocks, m)
    D_T = torch.tensor(b0["D_T"], dtype=torch.float64, device=device)
    D_Z = torch.tensor(b0["D_Z"], dtype=torch.float64, device=device)
    E_0 = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=device)
    S_ZZ = torch.tensor(blocks["S_ZZ"], dtype=torch.float64, device=device)
    L_t = torch.tensor(sp["L_Z"], dtype=torch.float64, device=device)
    d_scales = (
        torch.tensor(sp["d_scales"], dtype=torch.float64, device=device)
        if guide_mode == "balanced"
        else torch.ones(2 * m, dtype=torch.float64, device=device)
    )

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    def _guide_amp(x: torch.Tensor) -> torch.Tensor:
        z_x = anchor.lookup(ref.space, x).to(torch.float64)
        f_x = q_fam.amplitude(x, log_scale=ls[None, :]).real.to(torch.float64)
        r_x = f_x - z_x @ L_t
        return torch.cat((z_x, r_x), dim=1) / d_scales[None, :]

    prop = Independence(ref, anchor, amplitudes=_guide_amp, chunk=chunk_size)
    gen_mc = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": f"dir_J_{guide_mode}"})
    )
    rows_c, _, _ = chains(
        _guide_amp,
        prop,
        count=n_chains,
        burn=burn_in,
        samples=n_samples,
        thin=thin,
        generator=gen_mc,
    )
    x_all = rows_c.reshape(-1, rows_c.shape[-1])
    z_all = anchor.lookup(ref.space, x_all).to(torch.float64)
    f_all = q_fam.amplitude(x_all, log_scale=ls[None, :]).real.to(torch.float64)
    r_all = f_all - z_all @ L_t
    d_guide = torch.cat((z_all, r_all), dim=1) / d_scales[None, :]
    h_a = d_guide.square().sum(dim=-1).clamp_min(1e-300)
    w_raw = 1.0 / (float(len(x_all)) * h_a)

    raw_szz_diag = (w_raw[:, None] * z_all.square()).sum(dim=0)
    anc_factor = float((raw_szz_diag / S_ZZ.diagonal().clamp_min(1e-30)).mean().item())
    if not np.isfinite(anc_factor) or anc_factor <= 1e-14:
        return {
            "guide_mode": guide_mode,
            "status": "unresolved_anchor_norm",
            "effective_rank": 0,
            "stable_rank": 0.0,
            "whitened_sv": [],
            "per_root_coupling": [0.0] * m,
            "excited_cluster_coupling": 0.0,
            "seconds": perf_counter() - t0,
        }
    w_norm = w_raw / anc_factor

    T_x = ref.lookup_T(x_all).to(torch.float64)
    HT_x = ref.lookup_HT(x_all).to(torch.float64)
    HZ_x, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, x_all, chunk_size=256)
    X0_x = T_x @ D_T + z_all @ D_Z
    HX0_x = HT_x @ D_T + HZ_x.to(torch.float64) @ D_Z
    R0_x = HX0_x - X0_x * E_0[None, :]

    cpl = compute_residual_coupling(R0_x, r_all, weights=w_norm, rtol=1e-9)
    # Same-panel weighted norms of R_0 for algebraic bound verification:
    sw = w_norm.sqrt()
    r0_w = R0_x * sw[:, None]
    r0_spec = float(torch.linalg.svdvals(r0_w)[0].item())
    r0_exc_frob = float(r0_w[:, 1:].norm().item()) if m > 1 else 0.0
    sv_max = (
        float(cpl.whitened_singular_values[0].item()) if len(cpl.whitened_singular_values) else 0.0
    )
    bound_ok = (sv_max <= r0_spec + 1e-9) and (cpl.excited_cluster_coupling <= r0_exc_frob + 1e-9)

    _sync_cuda(device)
    return {
        "status": "ok",
        "guide_mode": guide_mode,
        "effective_rank": cpl.effective_rank,
        "stable_rank": cpl.stable_rank,
        "whitened_sv": cpl.whitened_singular_values.cpu().tolist(),
        "per_root_coupling": cpl.per_root_coupling.cpu().tolist(),
        "excited_cluster_coupling": cpl.excited_cluster_coupling,
        "r0_spectral_norm_Eh": r0_spec,
        "r0_exc_frob_norm_Eh": r0_exc_frob,
        "bound_satisfied": bool(bound_ok),
        "s_rr_diag": cpl.S_xi.diagonal().real.cpu().tolist(),
        "anchor_factor": anc_factor,
        "seconds": perf_counter() - t0,
    }
