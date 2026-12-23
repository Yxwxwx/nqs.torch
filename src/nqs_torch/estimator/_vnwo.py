"""Core deploy-state evaluation and full-expansion Ritz solver for vNWO (Phase V).

Implements Sections 2.1, 3.2, and 4 (M0) of the Phase V specification:
  - ``VNWODeployState`` supporting arbitrary linear combinations
    ``X = T D_T + Z D_Z + F W`` with ``mask_core=True`` (for ``NT``, ``N+``, ``I+``, ``V``)
    or ``mask_core=False`` (for bare unmasked ``N``), as well as pure ``T`` and ``B``.
  - ``evaluate_vnwo_state``, ``evaluate_vnwo_action``, ``evaluate_vnwo_action_pair``
    preserving exact ``HT D_T + HZ D_Z + HF W`` and column ``log_scales``.
  - ``solve_full_vnwo_ritz_from_moments``: standalone full-only (48-dim) Ritz solver
    decoupled from ``sds9``, with scale-invariant correlation-matrix rank truncation
    on ``S_RR``, explicit ``missing_guard`` reporting, physical external mass,
    wave-operator ``Omega = X A^{-1} U^H`` diagnostics, and optional co-moment
    embedding checks for bare ``F`` and ``[T, F]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator._nwo import NWOReference, _evaluate_model_amplitudes
from nqs_torch.estimator._nwo_phase1 import NWOAnalyticAnchor, QProjectedFamily
from nqs_torch.local_energy import AnchorActionCache, apply_operator, apply_operator_pair


class _RawFamilyAdapter:
    """Adapter exposing raw unmasked ``amplitude(x, log_scale=...)`` for bare N evaluation."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def amplitude(self, x: torch.Tensor, *, log_scale: torch.Tensor | None = None) -> torch.Tensor:
        ls = 0.0 if log_scale is None else log_scale
        return _evaluate_model_amplitudes(self.model, x, ls)


@dataclass
class VNWODeployState:
    """Self-contained deployed multi-state representation for vNWO and all M0/M3/M5 baselines.

    Represents ``X = T D_T + Z D_Z + F W`` (where ``F`` is core-masked when ``mask_core=True``
    and raw unmasked when ``mask_core=False``). Any absent block may be ``None`` or zero.
    """

    n_roots: int
    D_T: torch.Tensor | None = None  # [p, m]
    D_Z: torch.Tensor | None = None  # [m_z, m]
    W: torch.Tensor | None = None  # [k, m]
    log_scales: torch.Tensor | None = None  # [k]
    model: torch.nn.Module | None = None
    mask_core: bool = True
    label: str = "V"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_network(self) -> bool:
        return self.model is not None and self.W is not None and bool((self.W != 0).any().item())

    def to(self, device: torch.device) -> VNWODeployState:
        return VNWODeployState(
            n_roots=self.n_roots,
            D_T=self.D_T.to(device) if self.D_T is not None else None,
            D_Z=self.D_Z.to(device) if self.D_Z is not None else None,
            W=self.W.to(device) if self.W is not None else None,
            log_scales=self.log_scales.to(device) if self.log_scales is not None else None,
            model=self.model.to(device) if self.model is not None else None,
            mask_core=self.mask_core,
            label=self.label,
            metadata=dict(self.metadata),
        )


def _state_dtype(state: VNWODeployState) -> torch.dtype:
    for t in (state.D_T, state.D_Z, state.W):
        if t is not None and t.is_complex():
            return torch.complex128
    return torch.float64


@torch.no_grad()
def evaluate_vnwo_state(
    state: VNWODeployState,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    x: torch.Tensor,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Evaluate physical columns ``X(x)`` of shape ``[B, m]``."""
    dev = x.device
    dtype = _state_dtype(state)
    out = torch.zeros((len(x), state.n_roots), dtype=dtype, device=dev)
    if state.D_T is not None and bool((state.D_T != 0).any().item()):
        t_vals = ref.lookup_T(x).to(device=dev, dtype=dtype)
        out = out + t_vals @ state.D_T.to(device=dev, dtype=dtype)
    if state.D_Z is not None and anchor is not None and bool((state.D_Z != 0).any().item()):
        z_vals = anchor.lookup(ref.space, x).to(device=dev, dtype=dtype)
        out = out + z_vals @ state.D_Z.to(device=dev, dtype=dtype)
    if state.has_network:
        assert state.model is not None and state.W is not None
        ls = (
            state.log_scales.to(device=dev, dtype=torch.float64)[None, :]
            if state.log_scales is not None
            else None
        )
        fam = (
            QProjectedFamily(state.model, ref)
            if state.mask_core
            else _RawFamilyAdapter(state.model)
        )
        parts = []
        for xb in x.split(chunk_size):
            fb = fam.amplitude(xb, log_scale=ls)
            fb = fb.to(dtype) if dtype.is_complex else fb.real.to(torch.float64)
            parts.append(fb)
        f_vals = torch.cat(parts, dim=0)
        out = out + f_vals @ state.W.to(device=dev, dtype=dtype)
    return out


@torch.no_grad()
def evaluate_vnwo_action(
    state: VNWODeployState,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    anchor_cache: AnchorActionCache | None,
    x: torch.Tensor,
    *,
    method: str = "exact",
    threshold: float = 0.0,
    draws: int = 0,
    generator: torch.Generator | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(X(x), HX(x))`` using exact ``HT, HZ`` and ``apply_operator`` on ``F``."""
    dev = x.device
    dtype = _state_dtype(state)
    X = evaluate_vnwo_state(state, ref, anchor, x, chunk_size=chunk_size)
    HX = torch.zeros_like(X)

    if state.D_T is not None and bool((state.D_T != 0).any().item()):
        ht = ref.lookup_HT(x).to(device=dev, dtype=dtype)
        HX = HX + ht @ state.D_T.to(device=dev, dtype=dtype)

    if state.D_Z is not None and anchor is not None and bool((state.D_Z != 0).any().item()):
        cache = (
            anchor_cache
            if anchor_cache is not None
            else AnchorActionCache.from_anchor(ref, anchor, device=dev)
        )
        hz, _ = cache.evaluate(H, anchor.keys, anchor.values, x, chunk_size=min(256, chunk_size))
        hz = hz.to(device=dev, dtype=dtype)
        HX = HX + hz @ state.D_Z.to(device=dev, dtype=dtype)

    if state.has_network:
        assert state.model is not None and state.W is not None
        ls = (
            state.log_scales.to(device=dev, dtype=torch.float64)[None, :]
            if state.log_scales is not None
            else None
        )
        fam = QProjectedFamily(state.model, ref) if state.mask_core else state.model
        hf = apply_operator(
            H,
            fam,
            x,
            log_scale=ls,
            method=method,
            threshold=threshold,
            n_draws=draws,
            generator=generator,
            chunk_size=chunk_size,
        )
        hf = hf.to(dtype) if dtype.is_complex else hf.real.to(torch.float64)
        HX = HX + hf @ state.W.to(device=dev, dtype=dtype)

    return X, HX


@torch.no_grad()
def evaluate_vnwo_action_pair(
    state: VNWODeployState,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor | None,
    anchor_cache: AnchorActionCache | None,
    x: torch.Tensor,
    *,
    method: str = "exact",
    threshold: float = 0.0,
    draws: int = 0,
    generator_a: torch.Generator | None = None,
    generator_b: torch.Generator | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(X, HX_a, HX_b)`` with shared deterministic parts and independent weak replicas."""
    dev = x.device
    dtype = _state_dtype(state)
    X = evaluate_vnwo_state(state, ref, anchor, x, chunk_size=chunk_size)
    HX_det = torch.zeros_like(X)

    if state.D_T is not None and bool((state.D_T != 0).any().item()):
        ht = ref.lookup_HT(x).to(device=dev, dtype=dtype)
        HX_det = HX_det + ht @ state.D_T.to(device=dev, dtype=dtype)

    if state.D_Z is not None and anchor is not None and bool((state.D_Z != 0).any().item()):
        cache = (
            anchor_cache
            if anchor_cache is not None
            else AnchorActionCache.from_anchor(ref, anchor, device=dev)
        )
        hz, _ = cache.evaluate(H, anchor.keys, anchor.values, x, chunk_size=min(256, chunk_size))
        hz = hz.to(device=dev, dtype=dtype)
        HX_det = HX_det + hz @ state.D_Z.to(device=dev, dtype=dtype)

    if not state.has_network:
        return X, HX_det.clone(), HX_det.clone()

    assert state.model is not None and state.W is not None
    ls = (
        state.log_scales.to(device=dev, dtype=torch.float64)[None, :]
        if state.log_scales is not None
        else None
    )
    fam = QProjectedFamily(state.model, ref) if state.mask_core else state.model
    W_t = state.W.to(device=dev, dtype=dtype)
    if method == "exact" or threshold <= 0.0:
        hf = apply_operator(
            H,
            fam,
            x,
            log_scale=ls,
            method="exact",
            chunk_size=chunk_size,
        )
        hf = hf.to(dtype) if dtype.is_complex else hf.real.to(torch.float64)
        hx_full = HX_det + hf @ W_t
        return X, hx_full, hx_full.clone()

    hf_a, hf_b = apply_operator_pair(
        H,
        fam,
        x,
        log_scale=ls,
        method=method,
        threshold=threshold,
        n_draws=draws,
        generator=generator_a,
        generator2=generator_b,
        chunk_size=chunk_size,
    )
    hf_a = hf_a.to(dtype) if dtype.is_complex else hf_a.real.to(torch.float64)
    hf_b = hf_b.to(dtype) if dtype.is_complex else hf_b.real.to(torch.float64)
    return X, HX_det + hf_a @ W_t, HX_det + hf_b @ W_t


def _exact_b0_ritz_np(blocks: dict[str, np.ndarray], m: int) -> dict[str, Any]:
    """Exact Ritz solution on ``B_0 = [T, Z]`` supporting float64 and complex128."""
    A_blk = blocks["A"]
    S_ZZ = blocks["S_ZZ"]
    K_ZZ = blocks["K_ZZ"]
    K_TZ = blocks["K_TZ"]
    p = A_blk.shape[0]
    m_z = S_ZZ.shape[0]
    dtype = np.result_type(A_blk, S_ZZ, K_ZZ, K_TZ)

    S_B0 = np.eye(p + m_z, dtype=dtype)
    S_B0[p:, p:] = 0.5 * (S_ZZ + S_ZZ.conj().T)
    K_B0 = np.zeros((p + m_z, p + m_z), dtype=dtype)
    K_B0[:p, :p] = 0.5 * (A_blk + A_blk.conj().T)
    K_B0[:p, p:] = K_TZ
    K_B0[p:, :p] = K_TZ.conj().T
    K_B0[p:, p:] = 0.5 * (K_ZZ + K_ZZ.conj().T)

    ev_s, vec_s = np.linalg.eigh(S_B0)
    if float(ev_s[0]) <= 1e-12 * float(ev_s[-1]):
        raise ValueError("B0 Gram is singular")
    w_s = vec_s / np.sqrt(ev_s)[None, :]
    kw = w_s.conj().T @ K_B0 @ w_s
    e_b0, r_b0 = np.linalg.eigh(0.5 * (kw + kw.conj().T))
    C0 = w_s @ r_b0[:, :m]
    guard = float(e_b0[m]) if len(e_b0) > m else float("nan")
    return {
        "S_B0": S_B0,
        "K_B0": K_B0,
        "C0": C0,
        "D_T": C0[:p, :],
        "D_Z": C0[p:, :],
        "energies_Eh": e_b0[:m],
        "guard_Eh": guard,
    }


def _solve_subspace_gen_eigh(
    S: np.ndarray,
    K: np.ndarray,
    m: int,
    *,
    rank_relative_eig: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Scale-invariant generalized Hermitian eigenproblem ``K C = S C E``."""
    S_h = 0.5 * (S + S.conj().T)
    K_h = 0.5 * (K + K.conj().T)
    diag = np.real(np.diag(S_h))
    active = diag > 1e-30
    if int(active.sum()) < m:
        raise ValueError(f"subspace has fewer active columns ({int(active.sum())}) than m={m}")
    idx = np.nonzero(active)[0]
    inv_sqrt_d = 1.0 / np.sqrt(diag[idx])
    S_sub = S_h[np.ix_(idx, idx)]
    C_corr = S_sub * np.outer(inv_sqrt_d, inv_sqrt_d)
    C_corr = 0.5 * (C_corr + C_corr.conj().T)
    ev, vec = np.linalg.eigh(C_corr)
    keep = ev > (rank_relative_eig * max(float(ev[-1]), 1e-30))
    if int(keep.sum()) < m:
        raise ValueError(f"subspace rank {int(keep.sum())} < m={m}")
    # Map correlation eigenvectors back to original coordinates:
    W_sub = (vec[:, keep] / np.sqrt(ev[keep])[None, :]) * inv_sqrt_d[:, None]
    W_full = np.zeros((S.shape[0], int(keep.sum())), dtype=S_h.dtype)
    W_full[idx, :] = W_sub
    kw = W_full.conj().T @ K_h @ W_full
    e_val, r_vec = np.linalg.eigh(0.5 * (kw + kw.conj().T))
    C = W_full @ r_vec[:, :m]
    guard = float(e_val[m]) if len(e_val) > m else float("nan")
    cond = float(ev[keep][-1] / max(float(ev[keep][0]), 1e-30))
    return e_val[:m], C, guard, cond


def solve_full_vnwo_ritz_from_moments(
    blocks: dict[str, np.ndarray],
    S_ZF: np.ndarray,
    K_TF: np.ndarray,
    L_Z: np.ndarray,
    s_mean: np.ndarray,
    k_c_mean: np.ndarray,
    center_Eh: float,
    *,
    n_roots: int | None = None,
    rank_relative_eig: float = 1e-10,
    min_boundary_gap_Eh: float = 1e-7,
    U_TF: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full-only ``[T, Z^0, R]`` Ritz solver decoupled from ``sds9`` (Phase V Sec 3.2).

    Fixes the Repair II baseline details:
      1. Diagonally equilibrates active ``R`` columns and checks correlation-matrix
         eigenvalues against ``rank_relative_eig`` so column rescaling by ``1e-4, 1, 1e4``
         leaves retained rank, energies, physical subspace, external mass, and forces invariant.
      2. Reports negative correlation eigenvalues beyond rounding tolerance.
      3. Decoupled from ``sds9`` so ``sds9`` failures never veto full-expansion Ritz.
      4. Explicitly labels ``missing_guard`` when no guard root exists.
      5. Computes wave-operator ``Omega = X A^{-1} U^H`` diagnostic (``sigma_min(A)``)
         and optional co-moment embeddings for bare ``F`` and ``[T, F]``.
    """
    A_blk = blocks["A"]
    S_ZZ = blocks["S_ZZ"]
    K_ZZ = blocks["K_ZZ"]
    K_TZ = blocks["K_TZ"]
    p = A_blk.shape[0]
    m_z = S_ZZ.shape[0]
    m = int(n_roots) if n_roots is not None else m_z
    k_net = S_ZF.shape[1]
    b0 = _exact_b0_ritz_np(blocks, m)

    anc_fac = float(
        np.mean(np.real(np.diag(s_mean[:m_z, :m_z])) / np.maximum(np.real(np.diag(S_ZZ)), 1e-30))
    )
    if not np.isfinite(anc_fac) or anc_fac <= 1e-14:
        raise ValueError("unresolved anchor normalizer")
    g_ext = s_mean / anc_fac
    h_c_ext = k_c_mean / anc_fac

    dtype = np.result_type(A_blk, S_ZZ, S_ZF, g_ext, h_c_ext)
    n_tot = p + m_z + k_net
    S_full = np.eye(n_tot, dtype=dtype)
    S_full[p : p + m_z, p : p + m_z] = 0.5 * (S_ZZ + S_ZZ.conj().T)
    S_rr = 0.5 * (g_ext[m_z:, m_z:] + g_ext[m_z:, m_z:].conj().T)
    S_full[p + m_z :, p + m_z :] = S_rr

    K_full = np.zeros((n_tot, n_tot), dtype=dtype)
    K_full[:p, :p] = 0.5 * (A_blk + A_blk.conj().T)
    K_full[:p, p : p + m_z] = K_TZ
    K_full[p : p + m_z, :p] = K_TZ.conj().T
    K_tr = K_TF - K_TZ @ L_Z
    K_full[:p, p + m_z :] = K_tr
    K_full[p + m_z :, :p] = K_tr.conj().T
    K_full[p : p + m_z, p : p + m_z] = 0.5 * (K_ZZ + K_ZZ.conj().T)
    # Exact S_{RZ} == 0 => R^H H Z = R^H (H - c) Z = h_c_ext[m_z:, :m_z] (zero add-back!)
    K_rz = h_c_ext[m_z:, :m_z]
    K_full[p + m_z :, p : p + m_z] = K_rz
    K_full[p : p + m_z, p + m_z :] = K_rz.conj().T
    K_full[p + m_z :, p + m_z :] = (
        0.5 * (h_c_ext[m_z:, m_z:] + h_c_ext[m_z:, m_z:].conj().T) + center_Eh * S_rr
    )

    if not (np.isfinite(S_full).all() and np.isfinite(K_full).all()):
        raise ValueError("non-finite assembled moments")

    # Scale-invariant correlation-matrix rank check on S_rr!
    r_diag = np.real(np.diag(S_rr))
    active_mask = r_diag > 1e-30
    r_active_idx = np.nonzero(active_mask)[0]

    if len(r_active_idx) == 0:
        c0_orth = np.vstack((b0["D_T"], b0["D_Z"], np.zeros((k_net, m), dtype=dtype)))
        return {
            "status": "ok",
            "reason": "zero_neural_fallback",
            "neural_rank": 0,
            "negative_corr_eig": 0.0,
            "energies_Eh": b0["energies_Eh"],
            "guard_Eh": b0["guard_Eh"],
            "guard_gap_mEh": float(1000.0 * (b0["guard_Eh"] - b0["energies_Eh"][m - 1]))
            if np.isfinite(b0["guard_Eh"])
            else float("nan"),
            "D_T": b0["D_T"],
            "D_Z": b0["D_Z"],
            "W": np.zeros((k_net, m), dtype=dtype),
            "C_orth": c0_orth,
            "anchor_factor": anc_fac,
            "cond_full": 1.0,
            "cond_corr_R": 1.0,
            "external_mass_per_root": [0.0] * m,
            "external_mass_total": 0.0,
            "external_mass_exc_mean": 0.0,
            "wave_op_sigma_min_A": 1.0,
            "S_full": S_full,
            "K_full": K_full,
        }

    inv_sqrt_r = 1.0 / np.sqrt(r_diag[r_active_idx])
    S_rr_act = S_rr[np.ix_(r_active_idx, r_active_idx)]
    C_rr = S_rr_act * np.outer(inv_sqrt_r, inv_sqrt_r)
    C_rr = 0.5 * (C_rr + C_rr.conj().T)
    ev_c, vec_c = np.linalg.eigh(C_rr)
    min_neg_eig = float(min(ev_c[0], 0.0))
    if min_neg_eig < -1e-6:
        raise ValueError(f"S_rr correlation matrix has negative eigenvalue {min_neg_eig:.3e}")
    keep_c = ev_c > (rank_relative_eig * max(float(ev_c[-1]), 1e-30))
    r_eff = int(keep_c.sum())
    if r_eff == 0:
        raise ValueError("S_rr correlation matrix lost all rank")

    # Map correlation eigenvectors back to raw R coordinates (orthonormal under S_rr!):
    Q_r = np.zeros((k_net, r_eff), dtype=dtype)
    Q_r[r_active_idx, :] = (vec_c[:, keep_c] / np.sqrt(ev_c[keep_c])[None, :]) * inv_sqrt_r[:, None]
    cond_corr_r = float(ev_c[keep_c][-1] / max(float(ev_c[keep_c][0]), 1e-30))

    # Build orthonormalized full basis P_act = diag(I_p, W_ZZ, Q_r)
    ev_zz, vec_zz = np.linalg.eigh(0.5 * (S_ZZ + S_ZZ.conj().T))
    if float(ev_zz[0]) <= 1e-12 * float(ev_zz[-1]):
        raise ValueError("S_ZZ is singular")
    W_zz = vec_zz / np.sqrt(ev_zz)[None, :]

    P_act = np.zeros((n_tot, p + m_z + r_eff), dtype=dtype)
    P_act[:p, :p] = np.eye(p, dtype=dtype)
    P_act[p : p + m_z, p : p + m_z] = W_zz
    P_act[p + m_z :, p + m_z :] = Q_r

    S_a = P_act.conj().T @ S_full @ P_act
    S_a = 0.5 * (S_a + S_a.conj().T)
    K_a = P_act.conj().T @ K_full @ P_act
    K_a = 0.5 * (K_a + K_a.conj().T)

    ev_s, vec_s = np.linalg.eigh(S_a)
    if float(ev_s[0]) <= 1e-12 * float(ev_s[-1]):
        raise ValueError(f"rank loss in full S_a: {ev_s[0] / ev_s[-1]:.2e}")
    w_s = vec_s / np.sqrt(ev_s)[None, :]
    kw = w_s.conj().T @ K_a @ w_s
    e_full, r_full = np.linalg.eigh(0.5 * (kw + kw.conj().T))
    c_orth = P_act @ (w_s @ r_full[:, :m])

    D_T = c_orth[:p, :]
    W = c_orth[p + m_z :, :]
    D_Z = c_orth[p : p + m_z, :] - L_Z @ W

    if len(e_full) > m:
        guard = float(e_full[m])
        guard_gap_Eh = guard - float(e_full[m - 1])
        status = "ok" if guard_gap_Eh > min_boundary_gap_Eh else "unresolved"
        reason = "ok" if status == "ok" else f"boundary_gap={guard_gap_Eh:.3e}"
    else:
        guard = float("nan")
        guard_gap_Eh = float("nan")
        status = "missing_guard"
        reason = "missing_guard"

    # Physical external mass Tr(W^H S_RR W) and per-root external mass (scale-invariant!).
    ext_gram = W.conj().T @ S_rr @ W
    ext_per_root = np.maximum(np.real(np.diag(ext_gram)), 0.0)
    ext_total = float(ext_per_root.sum())
    ext_exc_mean = float(ext_per_root[1:].mean()) if m > 1 else float(ext_per_root[0])

    # Wave operator diagnostic: A = U^H X where U spans P_0 X.
    # Since S_0 = block_diag(I_p, S_ZZ), ||P_0 X||_gram = C_B0^H S_0 C_B0.
    C_B0 = c_orth[: p + m_z, :]
    P0_gram = C_B0.conj().T @ b0["S_B0"] @ C_B0
    P0_gram = 0.5 * (P0_gram + P0_gram.conj().T)
    ev_p0 = np.linalg.eigvalsh(P0_gram)
    sigma_min_A = float(np.sqrt(max(float(ev_p0[0]), 0.0)))

    out: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "neural_rank": r_eff,
        "negative_corr_eig": min_neg_eig,
        "energies_Eh": e_full[:m],
        "guard_Eh": guard,
        "guard_gap_mEh": float(1000.0 * guard_gap_Eh)
        if np.isfinite(guard_gap_Eh)
        else float("nan"),
        "D_T": D_T,
        "D_Z": D_Z,
        "W": W,
        "C_orth": c_orth,
        "anchor_factor": anc_fac,
        "cond_full": float(ev_s[-1] / max(float(ev_s[0]), 1e-30)),
        "cond_corr_R": cond_corr_r,
        "external_mass_per_root": ext_per_root.tolist(),
        "external_mass_total": ext_total,
        "external_mass_exc_mean": ext_exc_mean,
        "wave_op_sigma_min_A": sigma_min_A,
        "S_full": S_full,
        "K_full": K_full,
    }

    # Optional co-moment algebraic embeddings for bare F and [T, F] (Sec 4 M0.3).
    if U_TF is not None:
        U_mat = np.asarray(U_TF, dtype=dtype)
        # F = T U + Z L_Z + R  => embedding M_F = [U; L_Z; I_k]
        M_F = np.vstack((U_mat, L_Z.astype(dtype), np.eye(k_net, dtype=dtype)))
        S_F = M_F.conj().T @ S_full @ M_F
        K_F = M_F.conj().T @ K_full @ M_F
        try:
            e_F, c_F, g_F, cond_F = _solve_subspace_gen_eigh(
                S_F, K_F, m, rank_relative_eig=rank_relative_eig
            )
            out["comoment_F"] = {
                "status": "missing_guard" if not np.isfinite(g_F) else "ok",
                "energies_Eh": e_F.tolist(),
                "guard_Eh": g_F,
                "cond": cond_F,
                "W_bare": c_F,
            }
        except ValueError as exc:
            out["comoment_F"] = {"status": "unresolved", "reason": str(exc)}

        # [T, F] => embedding M_TF = [[I_p, U], [0, L_Z], [0, I_k]]
        M_TF = np.zeros((n_tot, p + k_net), dtype=dtype)
        M_TF[:p, :p] = np.eye(p, dtype=dtype)
        M_TF[:, p:] = M_F
        S_TF = M_TF.conj().T @ S_full @ M_TF
        K_TF_sub = M_TF.conj().T @ K_full @ M_TF
        try:
            e_TF, c_TF, g_TF, cond_TF = _solve_subspace_gen_eigh(
                S_TF, K_TF_sub, m, rank_relative_eig=rank_relative_eig
            )
            # Express in [T, F_c]: since F = T U + F_c, T c_T + F c_F = T (c_T + U c_F) + F_c c_F
            out["comoment_TF"] = {
                "status": "ok"
                if (np.isfinite(g_TF) and (g_TF - e_TF[m - 1]) > min_boundary_gap_Eh)
                else "unresolved",
                "energies_Eh": e_TF.tolist(),
                "guard_Eh": g_TF,
                "cond": cond_TF,
                "D_T": c_TF[:p, :] + U_mat @ c_TF[p:, :],
                "W": c_TF[p:, :],
            }
        except ValueError as exc:
            out["comoment_TF"] = {"status": "unresolved", "reason": str(exc)}

    return out
