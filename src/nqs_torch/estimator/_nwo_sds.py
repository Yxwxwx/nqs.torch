"""Phase 3 split-column NWO algebra and SDS-inspired internal back-substitution.

Pure small-moment linear algebra (no training-driver dependency). Supports both real
``float64`` and complex ``complex128`` inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as scipy_linalg
from scipy.optimize import linear_sum_assignment


def _to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _adj(x: np.ndarray) -> np.ndarray:
    return x.conj().T


def _herm(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x + _adj(x))


@dataclass(frozen=True)
class NWOSplitBasisMap:
    """Frozen basis map L: reduced coordinates -> raw [T, Z^0, F] coordinates."""

    status: str
    reason: str
    mode: str
    L: np.ndarray | None  # [p + 2m, r_total]
    p: int
    m: int
    r_z0: int
    r_f: int
    r_ext: int
    r_sec: int
    total_dim: int
    prelim_energies_Eh: list[float] | None
    min_secondary_gap_Eh: float | None
    secondary_singular_values: list[float] | None
    external_whitening_cond: float | None


def solve_anchor_galerkin(
    S_zz: Any,
    K_zz: Any,
    Z0_dag_B: Any,
    U: Any,
    sigma: Any,
    *,
    rank_tol: float = 1e-10,
    min_curv_tol: float = 1e-10,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Solve per-root anchor Galerkin equations (Z0^H (H - sigma_i) Z0) a_i = -Z0^H B U_i.

    Uses whitened Hermitian eigendecomposition (never explicit matrix inversion).
    Returns ``(a_mat [m, m], diagnostics)`` where ``a_mat`` is ``None`` if rank loss
    or nonpositive curvature occurs.
    """
    szz = _to_np(S_zz)
    kzz = _to_np(K_zz)
    z0b = _to_np(Z0_dag_B)
    u_mat = _to_np(U)
    sig = np.asarray(_to_np(sigma), dtype=np.float64).reshape(-1)
    m = len(sig)
    if szz.shape != (m, m) or kzz.shape != (m, m):
        raise ValueError(f"Expected ({m}, {m}) anchor blocks, got {szz.shape} and {kzz.shape}")
    if z0b.shape[0] != m or u_mat.shape != (z0b.shape[1], m):
        raise ValueError(f"Incompatible Z0^H B {z0b.shape} and U {u_mat.shape}")

    anti_s = float(np.max(np.abs(szz - _adj(szz))))
    anti_k = float(np.max(np.abs(kzz - _adj(kzz))))
    s_sym = _herm(szz)
    k_sym = _herm(kzz)
    if not (np.isfinite(s_sym).all() and np.isfinite(k_sym).all() and np.isfinite(sig).all()):
        return None, {"status": "unresolved", "reason": "nonfinite_anchor_moments"}

    diag = np.real(np.diag(s_sym))
    if np.any(diag <= 0.0):
        return None, {"status": "unresolved", "reason": "nonpositive_anchor_diag"}
    d_inv = 1.0 / np.sqrt(diag)
    s_norm = _herm(s_sym * d_inv[:, None] * d_inv[None, :])
    ev_s, vec_s = scipy_linalg.eigh(s_norm)
    if ev_s[0] <= rank_tol * max(float(ev_s[-1]), 1e-30):
        return None, {
            "status": "unresolved",
            "reason": f"anchor_gram_rank_loss:{ev_s[0] / max(float(ev_s[-1]), 1e-30):.3e}",
            "anti_hermitian_S": anti_s,
            "anti_hermitian_K": anti_k,
        }
    u_white = d_inv[:, None] * vec_s / np.sqrt(ev_s)[None, :]
    k_white = _herm(_adj(u_white) @ k_sym @ u_white)
    ev_k, vec_k = scipy_linalg.eigh(k_white)

    rhs_all = -(z0b @ u_mat)  # [m, m]
    dtype = np.result_type(s_sym, k_sym, rhs_all)
    a_out = np.empty((m, m), dtype=dtype)
    min_curvs: list[float] = []
    for i in range(m):
        curv = ev_k - float(sig[i])
        c_min = float(np.min(curv))
        min_curvs.append(c_min)
        if not np.isfinite(c_min) or c_min <= float(min_curv_tol):
            return None, {
                "status": "unresolved",
                "reason": f"anchor_nonpositive_curvature_root_{i}:{c_min:.3e}",
                "min_whitened_curvatures_Eh": min_curvs,
                "anti_hermitian_S": anti_s,
                "anti_hermitian_K": anti_k,
            }
        # L_i = (u_white^-H) (vec_k diag(curv) vec_k^H) (u_white^-1)
        # => L_i^-1 rhs = u_white vec_k diag(1/curv) vec_k^H u_white^H rhs
        proj = _adj(vec_k) @ (_adj(u_white) @ rhs_all[:, i])
        a_out[:, i] = u_white @ (vec_k @ (proj / curv))

    return a_out, {
        "status": "ok",
        "reason": "ok",
        "min_whitened_curvatures_Eh": min_curvs,
        "min_curvature_Eh": float(min(min_curvs)),
        "anchor_gram_cond": float(ev_s[-1] / ev_s[0]),
        "anti_hermitian_S": anti_s,
        "anti_hermitian_K": anti_k,
    }


def build_protected_external_transform(
    S_dd: Any,
    *,
    m: int,
    rank_tol: float = 1e-10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Orthonormalize [Z^0, F] in S_dd while strictly protecting Z^0 before Schur-selecting F.

    Returns ``(R [2m, r_ext], info)`` such that ``R^H S_dd R = I_{r_ext}``.
    Even if ``F = 0`` or ``F = Z^0 @ M``, all independent ``Z^0`` directions are preserved.
    """
    s_raw = _herm(_to_np(S_dd))
    if s_raw.shape != (2 * m, 2 * m) or not np.isfinite(s_raw).all():
        raise ValueError(f"Expected finite ({2 * m}, {2 * m}) S_dd, got {s_raw.shape}")

    s_zz = _herm(s_raw[:m, :m])
    s_zf = s_raw[:m, m:]
    s_ff = _herm(s_raw[m:, m:])
    dtype = s_raw.dtype

    # Step 1: Retain independent Z^0 directions (diagonal-normalized).
    dz = np.real(np.diag(s_zz))
    keep_z_cols = dz > 0.0
    if not np.any(keep_z_cols):
        r_z = np.zeros((m, 0), dtype=dtype)
        z_cond = None
    else:
        idx_z = np.nonzero(keep_z_cols)[0]
        s_zz_sub = s_zz[np.ix_(idx_z, idx_z)]
        d_inv_z = 1.0 / np.sqrt(dz[idx_z])
        s_zz_norm = _herm(s_zz_sub * d_inv_z[:, None] * d_inv_z[None, :])
        ev_z, vec_z = scipy_linalg.eigh(s_zz_norm)
        top_z = max(float(ev_z[-1]), 1e-30)
        sel_z = ev_z > rank_tol * top_z
        r_z = np.zeros((m, int(np.sum(sel_z))), dtype=dtype)
        if np.any(sel_z):
            r_z[idx_z, :] = d_inv_z[:, None] * vec_z[:, sel_z] / np.sqrt(ev_z[sel_z])[None, :]
            z_cond = float(ev_z[sel_z][-1] / ev_z[sel_z][0])
        else:
            z_cond = None

    n_z = r_z.shape[1]

    # Step 2: Schur complement of F relative to retained orthonormal Z^0_ret = Z^0 @ r_z.
    # Let F_perp = F - Z^0_ret @ (Z^0_ret^H F) = [Z^0, F] @ [-r_z @ C_zf; I_m],
    # where C_zf = r_z^H S_zf. Then S_perp = S_ff - C_zf^H C_zf.
    if n_z > 0:
        c_zf = _adj(r_z) @ s_zf  # [n_z, m]
        s_perp = _herm(s_ff - _adj(c_zf) @ c_zf)
    else:
        c_zf = np.zeros((0, m), dtype=dtype)
        s_perp = s_ff

    # Scale threshold against original F norm (or Z^0 norm if F is tiny) so duplicate F drops cleanly.
    f_diag = np.real(np.diag(s_ff))
    f_scale = float(np.max(f_diag)) if len(f_diag) else 0.0
    z_scale = float(np.max(dz)) if len(dz) else 0.0
    dp = np.real(np.diag(s_perp))
    keep_f_cols = (f_diag > 0.0) & (dp > rank_tol * max(f_scale, 1e-30))
    if f_scale <= rank_tol * max(z_scale, 1.0) or not np.any(keep_f_cols):
        r_f_block = np.zeros((2 * m, 0), dtype=dtype)
        f_cond = None
    else:
        idx_f = np.nonzero(keep_f_cols)[0]
        # Normalize by original F diagonal (not Schur diagonal!) so near-collinear columns stay small.
        d_inv_f = 1.0 / np.sqrt(f_diag[idx_f])
        s_perp_norm = _herm(s_perp[np.ix_(idx_f, idx_f)] * d_inv_f[:, None] * d_inv_f[None, :])
        ev_f, vec_f = scipy_linalg.eigh(s_perp_norm)
        sel_f = ev_f > rank_tol * max(1.0, float(ev_f[-1]))
        n_f = int(np.sum(sel_f))
        if n_f == 0:
            r_f_block = np.zeros((2 * m, 0), dtype=dtype)
            f_cond = None
        else:
            t_f = np.zeros((m, n_f), dtype=dtype)
            t_f[idx_f, :] = d_inv_f[:, None] * vec_f[:, sel_f] / np.sqrt(ev_f[sel_f])[None, :]
            top_block = -r_z @ (c_zf @ t_f) if n_z > 0 else np.zeros((m, n_f), dtype=dtype)
            r_f_block = np.vstack((top_block, t_f))
            f_cond = float(ev_f[sel_f][-1] / ev_f[sel_f][0])

    r_z_block = np.vstack((r_z, np.zeros((m, n_z), dtype=dtype)))
    r_ext = np.hstack((r_z_block, r_f_block))
    # Final check of external whitening condition.
    if r_ext.shape[1] > 0:
        gram_check = _herm(_adj(r_ext) @ s_raw @ r_ext)
        ev_c = scipy_linalg.eigvalsh(gram_check)
        ext_cond = float(ev_c[-1] / max(ev_c[0], 1e-30))
    else:
        ext_cond = None

    return r_ext, {
        "r_z0": int(n_z),
        "r_f": int(r_f_block.shape[1]),
        "r_ext": int(r_ext.shape[1]),
        "z_cond": z_cond,
        "f_cond": f_cond,
        "ext_cond": ext_cond,
    }


def _orthonormalize_block(S_block: np.ndarray, rank_tol: float) -> tuple[np.ndarray, float | None]:
    s_sym = _herm(S_block)
    diag = np.real(np.diag(s_sym))
    keep = diag > 0.0
    if not np.any(keep):
        return np.zeros((S_block.shape[0], 0), dtype=S_block.dtype), None
    idx = np.nonzero(keep)[0]
    d_inv = 1.0 / np.sqrt(diag[idx])
    s_norm = _herm(s_sym[np.ix_(idx, idx)] * d_inv[:, None] * d_inv[None, :])
    ev, vec = scipy_linalg.eigh(s_norm)
    top = max(float(ev[-1]), 1e-30)
    sel = ev > rank_tol * top
    out = np.zeros((S_block.shape[0], int(np.sum(sel))), dtype=S_block.dtype)
    if np.any(sel):
        out[idx, :] = d_inv[:, None] * vec[:, sel] / np.sqrt(ev[sel])[None, :]
        cond = float(ev[sel][-1] / ev[sel][0])
    else:
        cond = None
    return out, cond


def build_sds_basis_map(
    S_m: Any,
    K_m: Any,
    A_evals: Any,
    A_evecs: Any,
    *,
    m: int,
    mode: str = "sds",
    rank_tol: float = 1e-10,
    secondary_min_gap: float = 1e-6,
    secondary_sv_rtol: float = 1e-10,
    secondary_sv_atol: float = 1e-12,
    energy_drift_guard: float = 0.0,
) -> NWOSplitBasisMap:
    """Build basis map L: reduced -> raw [T, Z^0, F] from independent M-panel moments.

    Supported modes:
      - ``"anchor"``: ``[T, Z^0]``
      - ``"rigid"``: ``[T, Z^0 + F]``
      - ``"full"``: ``[T, Z^0, F]`` (Full-P NWO)
      - ``"preliminary"``: ``[Phi, Z^0, F]`` (9-dim preliminary space for Fe)
      - ``"sds"``: ``[Phi, Z^0, F, Theta]`` (12-dim SDS-NWO via one-shot internal back-sub)
    """
    s_raw = _to_np(S_m)
    k_raw = _to_np(K_m)
    eps = np.asarray(_to_np(A_evals), dtype=np.float64).reshape(-1)
    u_all = _to_np(A_evecs)
    p = len(eps)
    expected = p + 2 * m
    if s_raw.shape != (expected, expected) or k_raw.shape != (expected, expected):
        raise ValueError(f"Expected ({expected}, {expected}) M moments, got {s_raw.shape}")
    if u_all.shape != (p, p):
        raise ValueError(f"Expected ({p}, {p}) A_evecs, got {u_all.shape}")
    if mode not in ("anchor", "rigid", "full", "preliminary", "sds"):
        raise ValueError(f"Unknown split basis mode: {mode!r}")

    dtype = np.result_type(s_raw, k_raw, u_all)
    eye_p = np.eye(p, dtype=dtype)

    if mode == "anchor":
        r_z, cond = _orthonormalize_block(s_raw[p : p + m, p : p + m], rank_tol)
        r_ext = np.vstack((r_z, np.zeros((m, r_z.shape[1]), dtype=dtype)))
        L = scipy_linalg.block_diag(eye_p, r_ext)
        return NWOSplitBasisMap(
            status="ok",
            reason="ok",
            mode=mode,
            L=L,
            p=p,
            m=m,
            r_z0=r_z.shape[1],
            r_f=0,
            r_ext=r_z.shape[1],
            r_sec=0,
            total_dim=L.shape[1],
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=cond,
        )

    if mode == "rigid":
        comb = np.vstack((np.eye(m, dtype=dtype), np.eye(m, dtype=dtype)))
        s_rig = _adj(comb) @ s_raw[p:, p:] @ comb
        r_rig, cond = _orthonormalize_block(s_rig, rank_tol)
        r_ext = comb @ r_rig
        L = scipy_linalg.block_diag(eye_p, r_ext)
        return NWOSplitBasisMap(
            status="ok",
            reason="ok",
            mode=mode,
            L=L,
            p=p,
            m=m,
            r_z0=r_rig.shape[1],
            r_f=0,
            r_ext=r_rig.shape[1],
            r_sec=0,
            total_dim=L.shape[1],
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=cond,
        )

    # Protected external basis R for full / preliminary / sds.
    r_ext, ext_info = build_protected_external_transform(s_raw[p:, p:], m=m, rank_tol=rank_tol)

    if mode == "full":
        L = scipy_linalg.block_diag(eye_p, r_ext)
        return NWOSplitBasisMap(
            status="ok",
            reason="ok",
            mode=mode,
            L=L,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=L.shape[1],
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=ext_info["ext_cond"],
        )

    u_0 = u_all[:, :m].astype(dtype, copy=False)
    u_s = u_all[:, m:].astype(dtype, copy=False)
    eps_s = eps[m:]
    L_prelim = scipy_linalg.block_diag(u_0, r_ext)

    if mode == "preliminary":
        return NWOSplitBasisMap(
            status="ok",
            reason="ok",
            mode=mode,
            L=L_prelim,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=L_prelim.shape[1],
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=ext_info["ext_cond"],
        )

    # Mode == "sds": solve preliminary Hermitian generalized Ritz on [Phi, D'].
    s_pre = _herm(_adj(L_prelim) @ s_raw @ L_prelim)
    k_pre = _herm(_adj(L_prelim) @ k_raw @ L_prelim)
    if not (np.isfinite(s_pre).all() and np.isfinite(k_pre).all()):
        return NWOSplitBasisMap(
            status="sds_unresolved",
            reason="nonfinite_prelim_moments",
            mode=mode,
            L=None,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=0,
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=ext_info["ext_cond"],
        )

    ev_sp, vec_sp = scipy_linalg.eigh(s_pre)
    if ev_sp[0] <= rank_tol * max(float(ev_sp[-1]), 1e-30):
        return NWOSplitBasisMap(
            status="sds_unresolved",
            reason="prelim_gram_rank_loss",
            mode=mode,
            L=None,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=0,
            prelim_energies_Eh=None,
            min_secondary_gap_Eh=None,
            secondary_singular_values=None,
            external_whitening_cond=ext_info["ext_cond"],
        )

    u_w = vec_sp / np.sqrt(ev_sp)[None, :]
    h_w = _herm(_adj(u_w) @ k_pre @ u_w)
    e_pre, rot_pre = scipy_linalg.eigh(h_w)
    e_tilde = e_pre[:m]
    c_pre = u_w @ rot_pre[:, :m]  # [m + r_ext, m]
    d_tilde_raw = r_ext @ c_pre[m:, :]  # [2m, m] in raw [Z^0, F] coordinates

    if len(eps_s) == 0:
        return NWOSplitBasisMap(
            status="ok",
            reason="no_secondary_internal_space",
            mode=mode,
            L=L_prelim,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=L_prelim.shape[1],
            prelim_energies_Eh=[float(v) for v in e_tilde.tolist()],
            min_secondary_gap_Eh=None,
            secondary_singular_values=[],
            external_whitening_cond=ext_info["ext_cond"],
        )

    den_sec = eps_s[:, None] - e_tilde[None, :]  # [p - m, m]
    min_gap = float(np.min(den_sec))
    gap_floor = max(float(secondary_min_gap), float(energy_drift_guard))
    if not np.isfinite(min_gap) or min_gap <= gap_floor:
        return NWOSplitBasisMap(
            status="sds_unresolved",
            reason=f"unsafe_secondary_gap:{min_gap:.3e}<={gap_floor:.3e}",
            mode=mode,
            L=None,
            p=p,
            m=m,
            r_z0=ext_info["r_z0"],
            r_f=ext_info["r_f"],
            r_ext=ext_info["r_ext"],
            r_sec=0,
            total_dim=0,
            prelim_energies_Eh=[float(v) for v in e_tilde.tolist()],
            min_secondary_gap_Eh=min_gap,
            secondary_singular_values=None,
            external_whitening_cond=ext_info["ext_cond"],
        )

    # K_{sD} = U_s^H (T^H H D) = U_s^H K_m[:p, p:]
    k_sd = _adj(u_s) @ k_raw[:p, p:]  # [p - m, 2m]
    t_tilde = -(k_sd @ d_tilde_raw) / den_sec  # [p - m, m]

    u_t, sv_t, _ = scipy_linalg.svd(t_tilde, full_matrices=False)
    sv_top = float(sv_t[0]) if len(sv_t) else 0.0
    keep_sec = (sv_t > float(secondary_sv_rtol) * max(sv_top, 1e-30)) & (
        sv_t > float(secondary_sv_atol)
    )
    q_theta = u_t[:, keep_sec]  # [p - m, r_sec]
    r_sec = q_theta.shape[1]

    # Assemble L_SDS = [[U_0, 0, U_s Q_theta], [0, R, 0]] of shape [p + 2m, m + r_ext + r_sec].
    top_row = np.hstack((u_0, np.zeros((p, r_ext.shape[1]), dtype=dtype), u_s @ q_theta))
    bot_row = np.hstack(
        (
            np.zeros((2 * m, m), dtype=dtype),
            r_ext,
            np.zeros((2 * m, r_sec), dtype=dtype),
        )
    )
    L_sds = np.vstack((top_row, bot_row))
    return NWOSplitBasisMap(
        status="ok",
        reason="ok",
        mode=mode,
        L=L_sds,
        p=p,
        m=m,
        r_z0=ext_info["r_z0"],
        r_f=ext_info["r_f"],
        r_ext=ext_info["r_ext"],
        r_sec=int(r_sec),
        total_dim=int(L_sds.shape[1]),
        prelim_energies_Eh=[float(v) for v in e_tilde.tolist()],
        min_secondary_gap_Eh=min_gap,
        secondary_singular_values=[float(v) for v in sv_t.tolist()],
        external_whitening_cond=ext_info["ext_cond"],
    )


def subspace_overlap_cos2(
    C1: Any,
    C2: Any,
    S_metric: Any,
    *,
    rank_tol: float = 1e-12,
) -> float:
    """Minimum principal angle cos^2 between span(C1) and span(C2) in metric S_metric."""
    c1 = _to_np(C1)
    c2 = _to_np(C2)
    sv = _herm(_to_np(S_metric))

    def _orth(c: np.ndarray) -> np.ndarray:
        g = _herm(_adj(c) @ sv @ c)
        ev, vec = scipy_linalg.eigh(g)
        if ev[0] <= rank_tol * max(float(ev[-1]), 1e-30):
            raise ValueError(f"Metric Gram rank loss in subspace_overlap_cos2: min={ev[0]:.3e}")
        return c @ (vec / np.sqrt(ev)[None, :])

    q1 = _orth(c1)
    q2 = _orth(c2)
    cross = _adj(q1) @ sv @ q2
    svals = scipy_linalg.svdvals(cross)
    return float(np.min(np.clip(svals, 0.0, 1.0)) ** 2)


def track_roots_by_u(
    old_U: Any,
    new_U: Any,
    new_energies: Any,
    *,
    min_overlap: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Match refreshed states to previous U columns via maximum-weight normalized overlap.

    Returns ``(perm, signs, U_aligned, energies_aligned, min_abs_overlap, ok)``.
    """
    u_old = _to_np(old_U)
    u_new = _to_np(new_U)
    e_new = np.asarray(_to_np(new_energies), dtype=np.float64).reshape(-1)
    m = u_old.shape[1]
    n_old = np.linalg.norm(u_old, axis=0)
    n_new = np.linalg.norm(u_new, axis=0)
    if np.any(n_old <= 1e-14) or np.any(n_new <= 1e-14):
        return np.arange(m), np.ones(m), u_new, e_new, 0.0, False
    ov = _adj(u_old / n_old[None, :]) @ (u_new / n_new[None, :])
    _, perm = linear_sum_assignment(-(np.abs(ov) ** 2))
    diag_ov = ov[np.arange(m), perm]
    abs_ov = np.abs(diag_ov)
    min_ov = float(np.min(abs_ov))
    if np.iscomplexobj(u_new):
        phases = np.where(abs_ov > 1e-14, diag_ov.conj() / np.maximum(abs_ov, 1e-30), 1.0)
    else:
        phases = np.where(np.real(diag_ov) < 0.0, -1.0, 1.0)
    u_aligned = u_new[:, perm] * phases[None, :]
    e_aligned = e_new[perm]
    return perm, phases, u_aligned, e_aligned, min_ov, bool(min_ov >= float(min_overlap))


def check_projected_curvature(
    S_dd: Any,
    K_dd: Any,
    sigma: Any,
    *,
    rank_tol: float = 1e-10,
    min_curv_tol: float = 1e-9,
) -> dict[str, Any]:
    """Check whitened curvature of (K_dd - sigma_i S_dd) on external directions [Z^0, F]."""
    s_sym = _herm(_to_np(S_dd))
    k_sym = _herm(_to_np(K_dd))
    sig = np.asarray(_to_np(sigma), dtype=np.float64).reshape(-1)
    r_mat, cond = _orthonormalize_block(s_sym, rank_tol)
    if r_mat.shape[1] == 0:
        return {
            "positive": False,
            "reason": "zero_external_rank",
            "min_eig_Eh": None,
            "max_sigma_Eh": float(np.max(sig)),
            "margin_Eh": None,
        }
    k_white = _herm(_adj(r_mat) @ k_sym @ r_mat)
    min_eig = float(scipy_linalg.eigvalsh(k_white)[0])
    max_sig = float(np.max(sig))
    margin = min_eig - max_sig
    return {
        "positive": bool(np.isfinite(margin) and margin > float(min_curv_tol)),
        "reason": "ok" if (np.isfinite(margin) and margin > float(min_curv_tol)) else "nonpositive",
        "min_eig_Eh": min_eig,
        "max_sigma_Eh": max_sig,
        "margin_Eh": margin,
        "external_rank": int(r_mat.shape[1]),
        "gram_cond": cond,
    }


def decompose_p_residual(
    A: Any,
    B_dag_Y: Any,
    U: Any,
    energies: Any,
    *,
    A_evecs: Any,
    m: int,
    Q_theta: Any | None = None,
    state_norms: Any | None = None,
) -> dict[str, list[float]]:
    """Decompose P-space residual T^H r = A U + B^H Y - U E into primary, Theta, and omitted P_s."""
    a_m = _to_np(A)
    by = _to_np(B_dag_Y)
    u_m = _to_np(U)
    e_v = np.asarray(_to_np(energies), dtype=np.float64).reshape(-1)
    u_all = _to_np(A_evecs)
    u_0 = u_all[:, :m]
    u_s = u_all[:, m:]
    p_res = a_m @ u_m + by - u_m * e_v[None, :]  # [p, m]
    norms = (
        np.ones(m, dtype=np.float64)
        if state_norms is None
        else np.maximum(np.asarray(_to_np(state_norms), dtype=np.float64).reshape(-1), 1e-30)
    )

    c_primary = _adj(u_0) @ p_res
    c_sec_all = _adj(u_s) @ p_res
    if Q_theta is not None and _to_np(Q_theta).shape[1] > 0:
        qt = _to_np(Q_theta)
        c_theta = _adj(qt) @ c_sec_all
        c_omitted = c_sec_all - qt @ c_theta
    else:
        c_theta = np.zeros((0, m), dtype=p_res.dtype)
        c_omitted = c_sec_all

    return {
        "total_P_mEh": [float(1e3 * v) for v in (np.linalg.norm(p_res, axis=0) / norms).tolist()],
        "primary_Phi_mEh": [
            float(1e3 * v) for v in (np.linalg.norm(c_primary, axis=0) / norms).tolist()
        ],
        "secondary_Theta_mEh": [
            float(1e3 * v) for v in (np.linalg.norm(c_theta, axis=0) / norms).tolist()
        ],
        "omitted_Ps_mEh": [
            float(1e3 * v) for v in (np.linalg.norm(c_omitted, axis=0) / norms).tolist()
        ],
    }


def apply_anchor_orthogonal_control(
    S_groups: Any,
    K_groups: Any,
    *,
    S_zz: Any,
    K_zz: Any,
    S_zf: Any,
    K_td: Any,
    p: int,
    energy_center: float,
    rank_tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply exact anchor-orthogonal moment replacement R = F - Z0 L on [T, Z0, F] group moments.

    Preserves the empirical ``R^H R`` Gram block, sets ``Z0^H R = 0`` exactly, inserts exact
    ``(S_zz, K_zz - c S_zz)`` and exact ``K_td``, and transforms back to ``[T, Z0, F]``.
    Never clamps negative Gram eigenvalues to zero; reports explicit rank and condition numbers.
    """
    sg = np.array(_to_np(S_groups), copy=True)
    kg = np.array(_to_np(K_groups), copy=True)
    szz = _herm(_to_np(S_zz))
    kzz = _herm(_to_np(K_zz))
    szf = _to_np(S_zf)
    ktd = _to_np(K_td)
    m = szz.shape[0]
    if sg.ndim != 3 or kg.ndim != 3 or sg.shape != kg.shape:
        raise ValueError("S_groups and K_groups must have matching shape [G, p+2m, p+2m]")
    dim = sg.shape[1]
    if dim != p + 2 * m:
        raise ValueError(f"Expected moment dim {p + 2 * m}, got {dim}")

    ev_zz = scipy_linalg.eigvalsh(szz)
    if ev_zz[0] <= rank_tol * max(float(ev_zz[-1]), 1e-30):
        raise ValueError(f"Anchor Gram S_zz is rank-deficient (min_eig={ev_zz[0]:.3e})")
    cond_zz = float(ev_zz[-1] / ev_zz[0])

    proj = scipy_linalg.solve(szz, szf, assume_a="pos")
    rot = np.eye(dim, dtype=sg.dtype)
    rot[p : p + m, p + m :] = -proj
    inv = np.eye(dim, dtype=sg.dtype)
    inv[p : p + m, p + m :] = proj

    s_rot = np.einsum("ij,gjk,kl->gil", _adj(rot), sg, rot)
    k_rot = np.einsum("ij,gjk,kl->gil", _adj(rot), kg, rot)
    h_rot = k_rot - float(energy_center) * s_rot

    z_sl = slice(p, p + m)
    f_sl = slice(p + m, None)
    s_rot[:, z_sl, z_sl] = szz
    s_rot[:, z_sl, f_sl] = 0.0
    s_rot[:, f_sl, z_sl] = 0.0
    h_rot[:, z_sl, z_sl] = kzz - float(energy_center) * szz
    ktd_rot = ktd @ rot[p:, p:]
    h_rot[:, :p, p:] = ktd_rot
    h_rot[:, p:, :p] = _adj(ktd_rot)
    k_rot = h_rot + float(energy_center) * s_rot

    s_out = np.einsum("ij,gjk,kl->gil", _adj(inv), s_rot, inv)
    k_out = np.einsum("ij,gjk,kl->gil", _adj(inv), k_rot, inv)

    ext_s = _herm(s_out[:, p:, p:].mean(axis=0))
    ev_ext = scipy_linalg.eigvalsh(ext_s)
    max_ev = max(float(ev_ext[-1]), 1e-30)
    ext_rank = int(np.sum(ev_ext > rank_tol * max_ev))
    ext_cond = float(ev_ext[-1] / ev_ext[0]) if ev_ext[0] > 0.0 else None
    diag = {
        "anchor_gram_cond": cond_zz,
        "external_rank": ext_rank,
        "external_full_rank": bool(ext_rank == 2 * m),
        "external_min_eig": float(ev_ext[0]),
        "external_gram_cond": ext_cond,
    }
    return s_out, k_out, diag
