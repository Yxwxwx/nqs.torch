"""Exact-block + anchor-orthogonalized selector and direct residual-coupling probe (Sec 2.2 & 3).

Preserves exact S_{B0,B0}, K_{B0,B0}, exact sparse S_{ZF} = Z^H F, and exact sparse
K_{TF} = (HT)^H F on the anchor/HT supports; uses wavefunction-guided multi-chain MH
(normalized by known exact S_{ZZ} diagonal) for exterior neural moments S_{RR}, K_{RR}, K_{ZR}.

Supports BOTH:
  - Full 48-dim [T, Z^0, F] Ritz (exact recovery of [T, Z^0] when F == 0 or F in span(Z^0))
  - 9-dim contracted [X_0, Xi, Theta] Ritz from the same assembled exact+MH blocks
  - Direct residual-coupling J = R_0^H F and whitened singular values J S_{Xi,Xi}^{-1/2} (zero HF!)
"""

from __future__ import annotations

from pathlib import Path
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
)
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains


def load_exact_b0_blocks(blocks_npz: Path, n_roots: int) -> dict[str, np.ndarray]:
    """Load exact A, S_ZZ, K_ZZ, K_TZ from verified Phase 3-repair blocks.npz."""
    with np.load(blocks_npz, allow_pickle=False) as f:
        A = np.asarray(f["A"], dtype=np.float64)
        S_ZZ = np.asarray(f["S_ZZ"], dtype=np.float64)
        K_ZZ = np.asarray(f["K_ZZ"], dtype=np.float64)
        K_TD = np.asarray(f["K_TD"], dtype=np.float64)
        K_TZ = K_TD[:, :n_roots]
    return {"A": A, "S_ZZ": S_ZZ, "K_ZZ": K_ZZ, "K_TZ": K_TZ}


def exact_b0_ritz(blocks: dict[str, np.ndarray], n_roots: int) -> dict[str, Any]:
    """Compute exact [T, Z^0] Ritz energies and eigenvectors C_0 = [D_T; D_Z]."""
    A, S_ZZ, K_ZZ, K_TZ = blocks["A"], blocks["S_ZZ"], blocks["K_ZZ"], blocks["K_TZ"]
    p, m = A.shape[0], S_ZZ.shape[0]
    S = np.eye(p + m, dtype=np.float64)
    S[p:, p:] = 0.5 * (S_ZZ + S_ZZ.T)
    K = np.zeros((p + m, p + m), dtype=np.float64)
    K[:p, :p] = 0.5 * (A + A.T)
    K[:p, p:] = K_TZ
    K[p:, :p] = K_TZ.T
    K[p:, p:] = 0.5 * (K_ZZ + K_ZZ.T)
    ev, vec = np.linalg.eigh(S)
    w = vec / np.sqrt(np.maximum(ev, 1e-14))[None, :]
    e, r = np.linalg.eigh(0.5 * (w.T @ K @ w + (w.T @ K @ w).T))
    c = w @ r[:, :n_roots]
    return {
        "S_B0": S,
        "K_B0": K,
        "energies_Eh": e[:n_roots],
        "guard_Eh": float(e[n_roots]) if len(e) > n_roots else float("nan"),
        "C0": c,
        "D_T": c[:p, :],
        "D_Z": c[p:, :],
    }


@torch.no_grad()
def compute_exact_sparse_couplings(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    *,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact sparse S_ZF = Z^H F and K_TF = (HT)^H F on anchor and HT supports.

    Returns ``(S_ZF [m, m], K_TF [p, m], seconds)``. If ``model is None``, returns zeros.
    """
    t0 = perf_counter()
    p = ref.p
    m = anchor.n_roots
    if model is None:
        return (
            np.zeros((m, m), dtype=np.float64),
            np.zeros((p, m), dtype=np.float64),
            perf_counter() - t0,
        )
    dev = ref.device
    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(dev)

    # 1. Exact S_ZF on anchor.keys (all anchor rows are strictly outside core T).
    s_zf = torch.zeros((m, m), dtype=torch.float64, device=dev)
    anc_keys = anchor.keys.cpu()
    anc_vals = anchor.values.to(dev, dtype=torch.float64)
    for start in range(0, len(anc_keys), chunk_size):
        sl = slice(start, min(start + chunk_size, len(anc_keys)))
        rows = ref.space.index.unrank(anc_keys[sl]).to(dev)
        f_blk = q_fam.amplitude(rows, log_scale=ls[None, :]).real.to(torch.float64)
        s_zf.add_(anc_vals[sl].T @ f_blk)

    # 2. Exact K_TF = (HT)^H F = B_ref^H F on ref.ht_keys (since F is zero on core).
    k_tf = torch.zeros((p, m), dtype=torch.float64, device=dev)
    ht_keys = ref.ht_keys.cpu()
    ht_vals = ref.B.to(dev, dtype=torch.float64)
    for start in range(0, len(ht_keys), chunk_size):
        sl = slice(start, min(start + chunk_size, len(ht_keys)))
        rows = ref.space.index.unrank(ht_keys[sl]).to(dev)
        f_blk = q_fam.amplitude(rows, log_scale=ls[None, :]).real.to(torch.float64)
        k_tf.add_(ht_vals[sl].T @ f_blk)

    return s_zf.cpu().numpy(), k_tf.cpu().numpy(), perf_counter() - t0


@torch.no_grad()
def evaluate_direct_coupling_j(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
    seed_tag: dict[str, Any],
    device: torch.device,
    n_chains: int = 16,
    n_samples: int = 128,
    burn_in: int = 48,
    thin: int = 4,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Compute direct residual-coupling J = R_0^H F and whitened singular values J S_{Xi,Xi}^{-1/2}.

    Uses ONLY HT, HZ^0, and center F (ZERO HF calls!). Samples Q with anchor+neural MH
    normalized by exact S_ZZ diagonal.
    """
    t0 = perf_counter()
    m = anchor.n_roots
    if model is None:
        return {
            "effective_rank": 0,
            "stable_rank": 0.0,
            "whitened_sv": [],
            "per_root_coupling": [0.0] * m,
            "excited_cluster_coupling": 0.0,
            "seconds": perf_counter() - t0,
        }

    b0 = exact_b0_ritz(blocks, m)
    D_T = torch.tensor(b0["D_T"], dtype=torch.float64, device=device)
    D_Z = torch.tensor(b0["D_Z"], dtype=torch.float64, device=device)
    E_0 = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=device)
    S_ZZ = torch.tensor(blocks["S_ZZ"], dtype=torch.float64, device=device)

    s_zf_np, _, t_sp = compute_exact_sparse_couplings(
        model, log_scales, ref, anchor, chunk_size=2048
    )
    L_proj = torch.linalg.solve(
        S_ZZ, torch.tensor(s_zf_np, dtype=torch.float64, device=device)
    )  # [m, m]: Xi = F - Z^0 L_proj (exact orthogonalization to B_0!)

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    def _guide_amp(x: torch.Tensor) -> torch.Tensor:
        z_x = anchor.lookup(ref.space, x).to(torch.float64)
        f_x = q_fam.amplitude(x, log_scale=ls[None, :]).real.to(torch.float64)
        r_x = f_x - z_x @ L_proj
        return torch.cat((z_x, r_x), dim=1)

    prop = Independence(ref, anchor, amplitudes=_guide_amp, chunk=chunk_size)
    gen_mc = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "dir_J_mh"})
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
    # Flatten [n_chains, n_samples, L] -> unique-free weighted sum with exact g_guide weights.
    x_all = rows_c.reshape(-1, rows_c.shape[-1])
    z_all = anchor.lookup(ref.space, x_all).to(torch.float64)
    f_all = q_fam.amplitude(x_all, log_scale=ls[None, :]).real.to(torch.float64)
    xi_all = f_all - z_all @ L_proj
    g_all = (z_all.square().sum(dim=-1) + xi_all.square().sum(dim=-1)).clamp_min(1e-300)
    w_raw = 1.0 / (float(len(x_all)) * g_all)

    # Normalize w_raw so diagonal of Z^H W Z matches exact diag(S_ZZ)!
    raw_szz_diag = (w_raw[:, None] * z_all.square()).sum(dim=0)
    anc_factor = float((raw_szz_diag / S_ZZ.diagonal().clamp_min(1e-30)).mean().item())
    if not np.isfinite(anc_factor) or anc_factor <= 1e-14:
        return {
            "effective_rank": 0,
            "stable_rank": 0.0,
            "whitened_sv": [],
            "per_root_coupling": [0.0] * m,
            "excited_cluster_coupling": 0.0,
            "status": "unresolved_anchor_norm",
            "seconds": perf_counter() - t0,
        }
    w_norm = w_raw / anc_factor

    # Compute R_0 = H X_0 - X_0 E_0 on x_all using ONLY HT and cached HZ^0 (ZERO HF!).
    T_x = ref.lookup_T(x_all).to(torch.float64)
    HT_x = ref.lookup_HT(x_all).to(torch.float64)
    HZ_x, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, x_all, chunk_size=256)
    X0_x = T_x @ D_T + z_all @ D_Z
    HX0_x = HT_x @ D_T + HZ_x.to(torch.float64) @ D_Z
    R0_x = HX0_x - X0_x * E_0[None, :]

    cpl = compute_residual_coupling(R0_x, xi_all, weights=w_norm, rtol=1e-9)
    return {
        "effective_rank": cpl.effective_rank,
        "stable_rank": cpl.stable_rank,
        "whitened_sv": cpl.whitened_singular_values.cpu().tolist(),
        "per_root_coupling": cpl.per_root_coupling.cpu().tolist(),
        "excited_cluster_coupling": cpl.excited_cluster_coupling,
        "anchor_factor": anc_factor,
        "sparse_coupling_s": t_sp,
        "seconds": perf_counter() - t0,
    }


@torch.no_grad()
def select_exact_block_balanced(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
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
    """Exact-block + anchor-orthogonalized selector supporting BOTH 48-dim [T,Z,F] and 9-dim [X,Xi,Theta].

    If ``model is None`` or ``Xi`` has zero retained rank, recovers the EXACT ``[T, Z^0]`` Ritz
    solution identically (zero spurious neural gain!).
    """
    t0 = perf_counter()
    p = ref.p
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
        return {
            "status": "ok",
            "mode": "exact_b0_fallback",
            "full48_energies_Eh": b0["energies_Eh"].tolist(),
            "sds9_energies_Eh": b0["energies_Eh"].tolist(),
            "deploy_state_full48": st,
            "deploy_state_sds9": st,
            "neural_rank": 0,
            "seconds": perf_counter() - t0,
        }

    # 1. Exact sparse couplings S_ZF and K_TF.
    S_ZF, K_TF, t_sp = compute_exact_sparse_couplings(
        model, log_scales, ref, anchor, chunk_size=2048
    )
    S_ZZ = blocks["S_ZZ"]
    K_ZZ = blocks["K_ZZ"]
    A_blk = blocks["A"]
    K_TZ = blocks["K_TZ"]
    L_proj = np.linalg.solve(S_ZZ, S_ZF)  # R = F - Z^0 L_proj is EXACTLY orthogonal to [T, Z^0]!
    L_t = torch.tensor(L_proj, dtype=torch.float64, device=device)

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device)
    anchor_cache = AnchorActionCache.from_anchor(ref, anchor, device=device)

    def _guide_amp(x: torch.Tensor) -> torch.Tensor:
        z_x = anchor.lookup(ref.space, x).to(torch.float64)
        f_x = q_fam.amplitude(x, log_scale=ls[None, :]).real.to(torch.float64)
        r_x = f_x - z_x @ L_t
        return torch.cat((z_x, r_x), dim=1)

    prop = Independence(ref, anchor, amplitudes=_guide_amp, chunk=chunk_size)
    gen_mc = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "bal_A_mh"})
    )
    gen_act = torch.Generator(device=device).manual_seed(
        stream_seed({**seed_tag, "role": "bal_A_act"})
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

    # Center Hamiltonian at mean exact anchor energy to eliminate ~116 Eh diagonal variance!
    center_Eh = float(np.mean(b0["energies_Eh"]))

    # Accumulate per-chain raw exterior moments for D = [Z^0, R] (centered H - center_Eh * I)!
    raw_S = np.zeros((n_chains, 2 * m, 2 * m), dtype=np.float64)
    raw_K_centered = np.zeros((n_chains, 2 * m, 2 * m), dtype=np.float64)
    for ci in range(n_chains):
        xc = rows_c[ci]
        zc = anchor.lookup(ref.space, xc).to(torch.float64)
        fc = q_fam.amplitude(xc, log_scale=ls[None, :]).real.to(torch.float64)
        rc = fc - zc @ L_t
        dc = torch.cat((zc, rc), dim=1)
        gc = dc.square().sum(dim=-1).clamp_min(1e-300)
        wc = 1.0 / (float(len(xc)) * gc)

        hzc, _ = anchor_cache.evaluate(H, anchor.keys, anchor.values, xc, chunk_size=256)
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
        hrc = hfc - hzc.to(torch.float64) @ L_t
        hdc = torch.cat((hzc.to(torch.float64), hrc), dim=1)
        hdc_centered = hdc - center_Eh * dc

        raw_S[ci] = (dc.T @ (wc[:, None] * dc)).cpu().numpy()
        raw_K_centered[ci] = (dc.T @ (wc[:, None] * hdc_centered)).cpu().numpy()

    def _assemble_and_solve(s_mean: np.ndarray, k_c_mean: np.ndarray) -> dict[str, Any]:
        anc_fac = float(np.mean(np.diag(s_mean[:m, :m]) / np.maximum(np.diag(S_ZZ), 1e-30)))
        if not np.isfinite(anc_fac) or anc_fac <= 1e-14:
            raise ValueError("unresolved anchor normalizer")
        g_ext = s_mean / anc_fac
        h_c_ext = k_c_mean / anc_fac

        # Assemble exact+MH 48-dim moments in orthogonalized basis [T, Z^0, R] where R = F - Z^0 L:
        # S_{TR} = 0, S_{ZR} = 0 (exact!), K_{TR} = K_{TF} - K_{TZ} L (exact!),
        # K_{RZ} = R^H (H - c) Z^0 + c * S_{RZ}(=0 exact!) = h_c_ext[m:, :m],
        # K_{RR} = sym(h_c_ext[m:, m:]) + center_Eh * S_rr!
        S_full = np.eye(p + 2 * m, dtype=np.float64)
        S_full[p : p + m, p : p + m] = 0.5 * (S_ZZ + S_ZZ.T)
        S_rr = 0.5 * (g_ext[m:, m:] + g_ext[m:, m:].T)
        S_full[p + m :, p + m :] = S_rr

        K_full = np.zeros((p + 2 * m, p + 2 * m), dtype=np.float64)
        K_full[:p, :p] = 0.5 * (A_blk + A_blk.T)
        K_full[:p, p : p + m] = K_TZ
        K_full[p : p + m, :p] = K_TZ.T
        K_tr = K_TF - K_TZ @ L_proj
        K_full[:p, p + m :] = K_tr
        K_full[p + m :, :p] = K_tr.T
        K_full[p : p + m, p : p + m] = 0.5 * (K_ZZ + K_ZZ.T)
        # Note: since S_{RZ} == 0 identically, R^H H Z^0 == R^H (H - center) Z^0 = h_c_ext[m:, :m]!
        K_rz = h_c_ext[m:, :m]
        K_full[p + m :, p : p + m] = K_rz
        K_full[p : p + m, p + m :] = K_rz.T
        K_full[p + m :, p + m :] = 0.5 * (h_c_ext[m:, m:] + h_c_ext[m:, m:].T) + center_Eh * S_rr

        # Check rank of S_rr; drop near-zero neural columns cleanly (never add artificial ridge!).
        ev_r, vec_r = np.linalg.eigh(S_rr)
        max_ev_r = float(ev_r.max()) if len(ev_r) else 0.0
        if max_ev_r <= 1e-14:
            # Zero neural columns -> exact [T, Z^0] recovery!
            return {
                "neural_rank": 0,
                "full48_energies_Eh": b0["energies_Eh"],
                "full48_D_T": b0["D_T"],
                "full48_D_Z": b0["D_Z"],
                "full48_W": np.zeros((m, m), dtype=np.float64),
                "sds9_energies_Eh": b0["energies_Eh"],
                "sds9_D_T": b0["D_T"],
                "sds9_D_Z": b0["D_Z"],
                "sds9_W": np.zeros((m, m), dtype=np.float64),
                "anchor_factor": anc_fac,
                "cond_full48": 1.0,
            }
        keep_r = ev_r > (rtol * max_ev_r)
        r_eff = int(keep_r.sum())
        Q_r = vec_r[:, keep_r]  # [m, r_eff]

        # Project [T, Z^0, R] onto active columns [T, Z^0, R Q_r]:
        P_act = np.zeros((p + 2 * m, p + m + r_eff), dtype=np.float64)
        P_act[: p + m, : p + m] = np.eye(p + m)
        P_act[p + m :, p + m :] = Q_r

        S_a = 0.5 * (P_act.T @ S_full @ P_act + (P_act.T @ S_full @ P_act).T)
        K_a = 0.5 * (P_act.T @ K_full @ P_act + (P_act.T @ K_full @ P_act).T)
        ev_s, vec_s = np.linalg.eigh(S_a)
        if ev_s[0] <= 1e-12 * ev_s[-1]:
            raise ValueError(f"rank loss in assembled S_a: {ev_s[0] / ev_s[-1]:.2e}")
        w_s = vec_s / np.sqrt(ev_s)[None, :]
        e_48, r_48 = np.linalg.eigh(0.5 * (w_s.T @ K_a @ w_s + (w_s.T @ K_a @ w_s).T))
        c_48_orth = P_act @ (w_s @ r_48[:, :m])  # in [T, Z^0, R] coords
        # Map back from [T, Z^0, R] to [T, Z^0, F] since R = F - Z^0 L:
        D_T_48 = c_48_orth[:p, :]
        W_48 = c_48_orth[p + m :, :]
        D_Z_48 = c_48_orth[p : p + m, :] - L_proj @ W_48

        # Also solve 9-dim contracted [X_0, R Q_r, Theta] using exact same S_full, K_full!
        # In [T, Z^0, R] coords: X_0 = [C0; 0], R_act = [0; Q_r],
        # Theta = (P_B0 - P_{X0}) H R_act = B0 (S_B0^{-1} K_{B0, R_act}) - X_0 (X_0^T K_{B0, R_act}).
        C0 = b0["C0"]  # [p+m, m]
        K_b0_r = K_full[: p + m, p + m :] @ Q_r  # [p+m, r_eff]
        S_b0_inv_K = np.linalg.solve(b0["S_B0"], K_b0_r)
        Theta_b0 = S_b0_inv_K - C0 @ (C0.T @ K_b0_r)  # [p+m, r_eff]

        V_9 = np.zeros((p + 2 * m, m + 2 * r_eff), dtype=np.float64)
        V_9[: p + m, :m] = C0
        V_9[p + m :, m : m + r_eff] = Q_r
        V_9[: p + m, m + r_eff :] = Theta_b0

        S_9 = 0.5 * (V_9.T @ S_full @ V_9 + (V_9.T @ S_full @ V_9).T)
        K_9 = 0.5 * (V_9.T @ K_full @ V_9 + (V_9.T @ K_full @ V_9).T)
        ev_9, vec_9 = np.linalg.eigh(S_9)
        keep_9 = ev_9 > (rtol * max(float(ev_9[-1]), 1e-30))
        w_9 = vec_9[:, keep_9] / np.sqrt(ev_9[keep_9])[None, :]
        e_9, r_9 = np.linalg.eigh(0.5 * (w_9.T @ K_9 @ w_9 + (w_9.T @ K_9 @ w_9).T))
        c_9_orth = V_9 @ (w_9 @ r_9[:, :m])
        D_T_9 = c_9_orth[:p, :]
        W_9 = c_9_orth[p + m :, :]
        D_Z_9 = c_9_orth[p : p + m, :] - L_proj @ W_9

        return {
            "neural_rank": r_eff,
            "full48_energies_Eh": e_48[:m],
            "full48_guard_Eh": float(e_48[m]) if len(e_48) > m else float("nan"),
            "full48_D_T": D_T_48,
            "full48_D_Z": D_Z_48,
            "full48_W": W_48,
            "sds9_energies_Eh": e_9[:m],
            "sds9_guard_Eh": float(e_9[m]) if len(e_9) > m else float("nan"),
            "sds9_D_T": D_T_9,
            "sds9_D_Z": D_Z_9,
            "sds9_W": W_9,
            "anchor_factor": anc_fac,
            "cond_full48": float(ev_s[-1] / ev_s[0]),
            "S_full": S_full,
            "K_full": K_full,
        }

    sol = _assemble_and_solve(raw_S.mean(axis=0), raw_K_centered.mean(axis=0))

    # Split-half repeatability check on A (first half vs second half chains).
    h1, h2 = np.array_split(np.arange(n_chains), 2)
    try:
        s1 = _assemble_and_solve(raw_S[h1].mean(axis=0), raw_K_centered[h1].mean(axis=0))
        s2 = _assemble_and_solve(raw_S[h2].mean(axis=0), raw_K_centered[h2].mean(axis=0))
        # Overlap in full S metric between half-1 and half-2 full48 subspaces:
        S_m = sol.get("S_full")
        if S_m is not None and sol["neural_rank"] > 0:
            c1 = np.vstack(
                (s1["full48_D_T"], s1["full48_D_Z"] + L_proj @ s1["full48_W"], s1["full48_W"])
            )
            c2 = np.vstack(
                (s2["full48_D_T"], s2["full48_D_Z"] + L_proj @ s2["full48_W"], s2["full48_W"])
            )
            g1 = np.linalg.eigh(0.5 * (c1.T @ S_m @ c1 + (c1.T @ S_m @ c1).T))
            g2 = np.linalg.eigh(0.5 * (c2.T @ S_m @ c2 + (c2.T @ S_m @ c2).T))
            u1 = c1 @ (g1[1] / np.sqrt(np.maximum(g1[0], 1e-14))[None, :])
            u2 = c2 @ (g2[1] / np.sqrt(np.maximum(g2[0], 1e-14))[None, :])
            sv_all = np.linalg.svd(u1.T @ S_m @ u2, compute_uv=False)
            half_min_cos2 = float(np.min(sv_all**2))
            half_exc_cos2 = float(
                np.min(np.linalg.svd(u1[:, 1:].T @ S_m @ u2[:, 1:], compute_uv=False) ** 2)
            )
        else:
            half_min_cos2 = 1.0
            half_exc_cos2 = 1.0
    except Exception:
        half_min_cos2 = float("nan")
        half_exc_cos2 = float("nan")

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
        "status": "ok",
        "mode": "exact_block_balanced",
        "neural_rank": sol["neural_rank"],
        "anchor_factor": sol["anchor_factor"],
        "cond_full48": sol["cond_full48"],
        "full48_energies_Eh": sol["full48_energies_Eh"].tolist(),
        "full48_guard_Eh": sol.get("full48_guard_Eh"),
        "sds9_energies_Eh": sol["sds9_energies_Eh"].tolist(),
        "sds9_guard_Eh": sol.get("sds9_guard_Eh"),
        "half_split_min_cos2": half_min_cos2,
        "half_split_exc_cos2": half_exc_cos2,
        "sparse_coupling_s": t_sp,
        "deploy_state_full48": st_48,
        "deploy_state_sds9": st_9,
        "seconds": perf_counter() - t0,
    }
