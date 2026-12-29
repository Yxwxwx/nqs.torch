"""Unified post-processing Model-Space Refinement (MSR) for single- and multi-state NQS.

Supports:
  - Single-state ground-state refinement ``[T, f]`` (MCState, FullSumState, or nn.Module)
  - Multi-state refinement ``[T, F]`` and optional explicit-anchor ``[T, Z0, F]``
    (MultiState, StateCollection, SharedBackboneStates, or multi-column nn.Module)
  - Strict A (fit) / V (paired selection) / B (independent report) isolation with
    automatic fallback to the frozen bare-head baseline when no statistically resolvable
    improvement is demonstrated.
  - Zero side-effects on caller training state, parameters, optimizer, chains, or RNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np
import torch
from scipy.stats import t as student_t
from torch import nn

from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.models._refinement import (
    RefinedWavefunction,
    _lookup_sorted_keys,
    _module_digest,
    evaluate_raw_columns,
    freeze_wavefunction_module,
)
from nqs_torch.models.multistate import _same_space

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _refinement_input,
)
from ._refinement_moments import _assemble_exact_moments, _assemble_mc_moments_a
from ._refinement_panel import _evaluate_candidates_on_panel
from ._sparse_basis import SparseBasis

RefinementStatus = Literal["accepted", "no_gain", "unresolved", "invalid"]


def _solve_balanced_subspace_ritz(
    S: np.ndarray,
    K_c: np.ndarray,
    c_shift: float,
    n_roots: int,
    *,
    bare_indices: Sequence[int] = (),
    rank_tol: float = 1e-10,
) -> dict[str, Any]:
    """Column-balanced, Hermitianized generalized Ritz preserving the bare-head subspace first.

    Returns dict with ``status``, ``energies_Eh``, ``coeffs`` ([dim, n_roots]), ``effective_rank``,
    ``cond_raw``, ``cond_balanced``, ``anti_herm_S``, ``anti_herm_K``, ``bare_recon_err``.
    """
    dim = S.shape[0]
    if dim < n_roots or not (np.isfinite(S).all() and np.isfinite(K_c).all()):
        return {"status": "invalid", "reason": "nonfinite_or_insufficient_dim"}

    anti_S = float(np.max(np.abs(S - S.conj().T)))
    anti_K = float(np.max(np.abs(K_c - K_c.conj().T)))
    S_h = 0.5 * (S + S.conj().T)
    K_h = 0.5 * (K_c + K_c.conj().T)

    diag_s = np.real(np.diag(S_h))
    if np.any(diag_s < -1e-12 * max(float(np.max(np.abs(diag_s))), 1.0)):
        return {
            "status": "invalid",
            "reason": "negative_overlap_diagonal",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Drop exact-zero columns cleanly while checking bare columns remain active
    active = np.flatnonzero(diag_s > 0.0)
    if len(active) < n_roots:
        return {
            "status": "unresolved",
            "reason": "insufficient_nonzero_columns",
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Prioritize bare_indices first so redundant added columns are pruned before bare columns
    bare_set = [i for i in bare_indices if i in active]
    added_set = [i for i in active if i not in bare_set]
    order = np.array(bare_set + added_set, dtype=np.int64)

    S_sub = S_h[np.ix_(order, order)]
    K_sub = K_h[np.ix_(order, order)]
    d_sub = np.real(np.diag(S_sub))
    inv_sqrt = 1.0 / np.sqrt(d_sub)
    S_bal = (inv_sqrt[:, None] * S_sub) * inv_sqrt[None, :]
    S_bal = 0.5 * (S_bal + S_bal.conj().T)

    ev_raw = np.linalg.eigvalsh(S_sub)
    cond_raw = float(ev_raw[-1] / ev_raw[0]) if ev_raw[0] > 0 else float("inf")
    ev_bal, U_bal = np.linalg.eigh(S_bal)
    cond_bal = float(ev_bal[-1] / ev_bal[0]) if ev_bal[0] > 0 else float("inf")

    if ev_bal[0] < -1e-6 * max(float(ev_bal[-1]), 1.0):
        return {
            "status": "unresolved",
            "reason": f"negative_overlap_eigenvalue:{ev_bal[0]:.3e}",
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Build whitening transform prioritizing bare columns first via Gram-Schmidt/Cholesky in S_bal
    # First check bare block rank
    n_bare = len(bare_set)
    if n_bare > 0:
        ev_b, U_b = np.linalg.eigh(S_bal[:n_bare, :n_bare])
        keep_b = ev_b > rank_tol * max(float(ev_b[-1]), 1e-300)
        if int(np.sum(keep_b)) < min(n_bare, n_roots):
            return {
                "status": "unresolved",
                "reason": "bare_subspace_rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_b = U_b[:, keep_b] / np.sqrt(ev_b[keep_b])[None, :]  # [n_bare, r_b]
        r_b = W_b.shape[1]
        if len(added_set) > 0:
            # Project added columns orthogonal to retained bare subspace in S_bal
            S_ba = S_bal[:n_bare, n_bare:]
            S_aa = S_bal[n_bare:, n_bare:]
            P_ba = W_b.conj().T @ S_ba  # [r_b, n_add]
            S_perp = S_aa - P_ba.conj().T @ P_ba
            S_perp = 0.5 * (S_perp + S_perp.conj().T)
            ev_p, U_p = np.linalg.eigh(S_perp)
            keep_p = ev_p > rank_tol * max(float(ev_bal[-1]), 1e-300)
            r_p = int(np.sum(keep_p))
            if r_p > 0:
                W_p = U_p[:, keep_p] / np.sqrt(ev_p[keep_p])[None, :]
                W_bal = np.zeros((len(order), r_b + r_p), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
                W_bal[:n_bare, r_b:] = -(W_b @ (P_ba @ W_p))
                W_bal[n_bare:, r_b:] = W_p
            else:
                W_bal = np.zeros((len(order), r_b), dtype=S_bal.dtype)
                W_bal[:n_bare, :r_b] = W_b
        else:
            W_bal = W_b
    else:
        keep = ev_bal > rank_tol * max(float(ev_bal[-1]), 1e-300)
        if int(np.sum(keep)) < n_roots:
            return {
                "status": "unresolved",
                "reason": "rank_deficient",
                "cond_raw": cond_raw,
                "cond_balanced": cond_bal,
                "anti_herm_S": anti_S,
                "anti_herm_K": anti_K,
            }
        W_bal = U_bal[:, keep] / np.sqrt(ev_bal[keep])[None, :]

    eff_rank = int(W_bal.shape[1])
    if eff_rank < n_roots:
        return {
            "status": "unresolved",
            "reason": f"effective_rank_{eff_rank}_lt_{n_roots}",
            "effective_rank": eff_rank,
            "cond_raw": cond_raw,
            "cond_balanced": cond_bal,
            "anti_herm_S": anti_S,
            "anti_herm_K": anti_K,
        }

    # Map back to unbalanced active coordinates: W = diag(1/sqrt(d_sub)) @ W_bal
    W = inv_sqrt[:, None] * W_bal
    K_w = W.conj().T @ K_sub @ W
    K_w = 0.5 * (K_w + K_w.conj().T)
    evals, evecs = np.linalg.eigh(K_w)
    C_sub = W @ evecs[:, :n_roots]

    # Canonicalize phase of each root column
    for r in range(n_roots):
        v = C_sub[:, r]
        idx = int(np.argmax(np.abs(v)))
        if abs(v[idx]) > 0.0:
            if np.iscomplexobj(C_sub):
                C_sub[:, r] = v * np.conj(v[idx] / abs(v[idx]))
            elif v[idx] < 0:
                C_sub[:, r] = -v

    C_full = np.zeros((dim, n_roots), dtype=C_sub.dtype)
    C_full[order, :] = C_sub

    # Verify bare-subspace reconstruction error in the retained metric W_bal
    bare_recon_err = 0.0
    if n_bare > 0:
        # Projection of bare unit vectors onto retained W_bal in S_bal
        B_eye = np.eye(len(order), n_bare, dtype=S_bal.dtype)
        proj = W_bal @ (W_bal.conj().T @ (S_bal @ B_eye))
        diff = B_eye - proj
        bare_recon_err = float(
            np.sqrt(max(0.0, float(np.real(np.trace(diff.conj().T @ S_bal @ diff)))))
            / max(np.sqrt(float(n_bare)), 1.0)
        )

    return {
        "status": "ok",
        "energies_Eh": (c_shift + evals[:n_roots]).astype(np.float64),
        "coeffs": C_full,
        "effective_rank": eff_rank,
        "cond_raw": cond_raw,
        "cond_balanced": cond_bal,
        "anti_herm_S": anti_S,
        "anti_herm_K": anti_K,
        "bare_recon_err": bare_recon_err,
        "truncation_dropped": int(len(order) - eff_rank),
    }


@dataclass
class ModelSpaceRefinementResult:
    """Complete result of one :class:`ModelSpaceRefinement.solve` invocation."""

    state: RefinedWavefunction
    original_state: RefinedWavefunction
    candidate_states: dict[str, RefinedWavefunction]
    selected: str
    status: RefinementStatus
    reason: str
    a_fits: dict[str, dict[str, Any]]
    v_selection: dict[str, Any]
    b_audit: dict[str, Any]
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        return self.state.save(path)


class ModelSpaceRefinement:
    """Unified optional post-processing model-space refinement for single- and multi-state NQS."""

    def __init__(
        self,
        H: Any,
        *,
        reference: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        method: ActionMethod = "semistochastic",
        threshold: float = 1e-3,
        n_draws: int = 1000,
        chunk_size: int = 1024,
        n_centers_a: int = 1024,
        n_centers_v: int = 1024,
        n_centers_b: int = 2048,
        v_groups: int = 16,
        b_groups: int = 16,
        n_chains: int = 64,
        n_discard: int = 128,
        thin: int = 2,
        alpha: float = 0.80,
        rank_tol: float = 1e-10,
        gs_drift_tol_mEh: float = 0.0,
        family_alpha: float = 0.05,
        exact_tol_Eh: float = 1e-12,
        compute_residual: bool = False,
        compute_spin: bool = False,
        max_group_mass: float = 0.50,
        max_rhat: float = 1.25,
        min_ess: float = 16.0,
    ) -> None:
        self.H = H
        self.space = H.space
        self.reference = reference
        self.method: ActionMethod = method
        self.threshold = float(threshold)
        self.n_draws = int(n_draws)
        self.chunk_size = int(chunk_size)
        self.n_centers_a = int(n_centers_a)
        self.n_centers_v = int(n_centers_v)
        self.n_centers_b = int(n_centers_b)
        self.v_groups = int(v_groups)
        self.b_groups = int(b_groups)
        self.n_chains = int(n_chains)
        self.n_discard = int(n_discard)
        self.thin = int(thin)
        self.alpha = float(alpha)
        self.rank_tol = float(rank_tol)
        self.gs_drift_tol_mEh = float(gs_drift_tol_mEh)
        self.family_alpha = float(family_alpha)
        self.exact_tol_Eh = float(exact_tol_Eh)
        self.compute_residual = bool(compute_residual)
        self.compute_spin = bool(compute_spin)
        self.max_group_mass = float(max_group_mass)
        self.max_rhat = float(max_rhat)
        self.min_ess = float(min_ess)

        # Lazily cached exact H_DD block for SparseBasis reference (never builds global HT)
        self._ref_hdd_cache: tuple[str, torch.Tensor, float] | None = None

    @torch.no_grad()
    def _build_ref_hdd(self, ref: SparseBasis, device: torch.device) -> tuple[torch.Tensor, float]:
        """Build exact ``H_DD`` on the small support of ``ref`` and compute ``e_B = min eig(T^H H T)``."""
        dig = f"{ref.digest()}|{device}"
        if self._ref_hdd_cache is not None and self._ref_hdd_cache[0] == dig:
            return self._ref_hdd_cache[1], self._ref_hdd_cache[2]
        rb = ref.to(device)
        nc = rb.n_rows
        dtype = rb.dtype
        H_DD = torch.zeros((nc, nc), dtype=dtype, device=device)
        if nc > 0:
            conn = self.H.connections(rb.rows)
            h_cplx = conn.diagonal.is_complex() or (
                len(conn.values) > 0 and conn.values.is_complex()
            )
            if h_cplx and not dtype.is_complex:
                dtype = torch.complex128
                H_DD = H_DD.to(dtype)
            H_DD.diagonal().copy_(conn.diagonal.to(dtype))
            if len(conn.values) > 0:
                dk = self.space.index.rank(conn.states)
                found, pos = _lookup_sorted_keys(rb.keys, dk)
                if bool(found.any()):
                    bra = torch.arange(nc, device=device, dtype=torch.int64).repeat_interleave(
                        conn.row_offsets.diff(), output_size=len(conn.values)
                    )
                    H_DD.index_put_(
                        (bra[found], pos[found]), conn.values[found].to(dtype), accumulate=True
                    )
            H_DD = 0.5 * (H_DD + H_DD.mH)
            rb_vals = rb.values.to(dtype)
            A = rb_vals.mH @ H_DD @ rb_vals
            A = 0.5 * (A + A.mH)
            S_t = rb_vals.mH @ rb_vals
            S_t = 0.5 * (S_t + S_t.mH)
            ev_s, U_s = torch.linalg.eigh(S_t)
            keep = ev_s > 1e-12 * ev_s[-1].clamp_min(1e-300)
            W = U_s[:, keep] / ev_s[keep].sqrt()[None, :]
            Aw = W.mH @ A @ W
            e_B = float(torch.linalg.eigvalsh(0.5 * (Aw + Aw.mH))[0].item())
        else:
            e_B = 0.0
        self._ref_hdd_cache = (dig, H_DD, e_B)
        return H_DD, e_B

    def _build_candidate_wf(
        self,
        *,
        n_roots: int,
        coeffs: np.ndarray,
        slices: dict[str, slice],
        ref_sparse: SparseBasis | None,
        anc_sparse: SparseBasis | None,
        frozen_net: nn.Module,
        net_log_scales: torch.Tensor,
        extra_mods: Sequence[nn.Module] = (),
        extra_log_scales: torch.Tensor | None = None,
        extra_slice_keys: Sequence[str] = ("extra",),
        device: torch.device,
        label: str,
        metadata: dict[str, Any],
    ) -> RefinedWavefunction:
        c_dtype = torch.complex128 if np.iscomplexobj(coeffs) else torch.float64
        c_t = torch.tensor(coeffs, dtype=c_dtype, device=device)

        def _sl(key: str) -> torch.Tensor | None:
            s = slices.get(key)
            if s is None or s.start == s.stop:
                return None
            return c_t[s, :]

        coef_ext: torch.Tensor | None = None
        if extra_mods:
            parts = [p for k in extra_slice_keys if (p := _sl(k)) is not None]
            coef_ext = torch.cat(parts, dim=0) if parts else None

        return RefinedWavefunction(
            self.space,
            n_roots=n_roots,
            ref_rows=ref_sparse.rows.to(device) if ref_sparse is not None else None,
            ref_keys=ref_sparse.keys.to(device) if ref_sparse is not None else None,
            ref_values=ref_sparse.values.to(device) if ref_sparse is not None else None,
            coef_ref=_sl("ref") if ref_sparse is not None else None,
            anchor_rows=anc_sparse.rows.to(device) if anc_sparse is not None else None,
            anchor_keys=anc_sparse.keys.to(device) if anc_sparse is not None else None,
            anchor_values=anc_sparse.values.to(device) if anc_sparse is not None else None,
            coef_anchor=_sl("anchor") if anc_sparse is not None else None,
            network=frozen_net,
            coef_network=_sl("net"),
            network_log_scales=net_log_scales.to(device),
            extra_modules=extra_mods,
            coef_extra=coef_ext,
            extra_log_scales=extra_log_scales.to(device) if extra_log_scales is not None else None,
            chunk_size=self.chunk_size,
            label=label,
            metadata=metadata,
            already_frozen=True,
        )

    @torch.no_grad()
    def solve(
        self,
        state: Any,
        *,
        anchors: SparseBasis | nn.Module | Sequence[nn.Module] | None = None,
        n_roots: int | None = None,
        seed: int = 0,
        exact: bool | None = None,
    ) -> ModelSpaceRefinementResult:
        """Refine a frozen variational state using the configured model space and optional anchors."""
        t_total0 = perf_counter()
        raw_mod, device, is_fullsum = _refinement_input(state, self.space)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        n_net_cols = int(getattr(raw_mod, "n_states", 1))
        m = n_net_cols if n_roots is None else int(n_roots)
        if m < 1 or m > n_net_cols:
            raise ValueError(f"n_roots={m} must be in [1, {n_net_cols}] for supplied state")

        # 1. Immediately freeze a single deep-copied snapshot (zero side-effects on caller!)
        frozen_net = freeze_wavefunction_module(raw_mod)
        net_log_scales = torch.zeros(n_net_cols, dtype=torch.float64, device=device)

        # Normalize reference and anchors into SparseBasis or separate extra nn.Module lists
        ref_sparse: SparseBasis | None = None
        anc_sparse: SparseBasis | None = None
        extra_ref_mods: list[nn.Module] = []
        extra_anc_mods: list[nn.Module] = []
        if isinstance(self.reference, SparseBasis):
            if not _same_space(self.space, self.reference.space):
                raise ValueError("reference SparseBasis Space does not match Hamiltonian Space")
            ref_sparse = self.reference.to(device)
        elif isinstance(self.reference, nn.Module):
            extra_ref_mods.append(freeze_wavefunction_module(self.reference))
        elif self.reference is not None:
            for item in self.reference:
                if not isinstance(item, nn.Module):
                    raise TypeError("reference sequence must contain nn.Module instances")
                extra_ref_mods.append(freeze_wavefunction_module(item))

        if isinstance(anchors, SparseBasis):
            if not _same_space(self.space, anchors.space):
                raise ValueError("anchors SparseBasis Space does not match Hamiltonian Space")
            anc_sparse = anchors.to(device)
        elif isinstance(anchors, nn.Module):
            extra_anc_mods.append(freeze_wavefunction_module(anchors))
        elif anchors is not None:
            for item in anchors:
                if not isinstance(item, nn.Module):
                    raise TypeError("anchors sequence must contain nn.Module instances")
                extra_anc_mods.append(freeze_wavefunction_module(item))

        extra_ref_log_scales = (
            torch.zeros(
                sum(int(getattr(em, "n_states", 1)) for em in extra_ref_mods),
                dtype=torch.float64,
                device=device,
            )
            if extra_ref_mods
            else None
        )
        extra_anc_log_scales = (
            torch.zeros(
                sum(int(getattr(em, "n_states", 1)) for em in extra_anc_mods),
                dtype=torch.float64,
                device=device,
            )
            if extra_anc_mods
            else None
        )

        # Center shift c_shift from T's exact H_DD (or 0.0 if no sparse T)
        t_build0 = perf_counter()
        if ref_sparse is not None and ref_sparse.n_rows > 0:
            _, c_shift = self._build_ref_hdd(ref_sparse, device)
        else:
            c_shift = 0.0
        t_build_s = perf_counter() - t_build0

        use_exact = is_fullsum if exact is None else bool(exact)
        if use_exact and int(self.space.index.dimension) > 100000:
            raise RuntimeError(
                f"exact mode forbidden on large Hilbert space dim={int(self.space.index.dimension)}"
            )

        # 2. Panel A: assemble joint moments ONCE and extract nested subblocks
        t_a0 = perf_counter()
        prior_ref_row: torch.Tensor | None = None
        if not use_exact and ref_sparse is not None and ref_sparse.n_rows > 0:
            # Center the defensive excitation ladder on the highest-amplitude core determinant
            f_core = evaluate_raw_columns(
                frozen_net, ref_sparse.rows, net_log_scales, chunk_size=self.chunk_size
            )
            core_sq = f_core.abs().square().mean(dim=1)
            best_i = int(torch.argmax(core_sq).item()) if bool((core_sq > 0).any()) else 0
            prior_ref_row = ref_sparse.rows[best_i]
        prior = (
            None
            if use_exact
            else _DefensiveFermionPrior(
                self.space,
                core_rows=ref_sparse.rows if ref_sparse is not None else None,
                core_keys=ref_sparse.keys if ref_sparse is not None else None,
                ref_row=prior_ref_row,
                device=device,
            )
        )
        if use_exact:
            S_all, K_all, slices = _assemble_exact_moments(
                self,
                ref_sparse=ref_sparse,
                anc_sparse=anc_sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=extra_ref_mods,
                extra_log_scales=extra_ref_log_scales,
                extra_anc_mods=extra_anc_mods,
                extra_anc_log_scales=extra_anc_log_scales,
                c_shift=c_shift,
                device=device,
            )
            a_diag: dict[str, Any] = {"mode": "exact", "dim": int(self.space.index.dimension)}
        else:
            assert prior is not None
            S_all, K_all, slices, a_diag = _assemble_mc_moments_a(
                self,
                ref_sparse=ref_sparse,
                anc_sparse=anc_sparse,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=extra_ref_mods,
                extra_log_scales=extra_ref_log_scales,
                extra_anc_mods=extra_anc_mods,
                extra_anc_log_scales=extra_anc_log_scales,
                prior=prior,
                c_shift=c_shift,
                seed=seed,
                device=device,
            )
        t_a_s = perf_counter() - t_a0

        # Define nested candidate index subsets (strictly separating reference vs anchor modules!)
        net_idx = list(range(slices["net"].start, slices["net"].stop))
        ref_idx = list(range(slices["ref"].start, slices["ref"].stop)) if "ref" in slices else []
        ext_ref_idx = (
            list(range(slices["extra"].start, slices["extra"].stop)) if "extra" in slices else []
        )
        anc_idx = (
            list(range(slices["anchor"].start, slices["anchor"].stop)) if "anchor" in slices else []
        )
        ext_anc_idx = (
            list(range(slices["extra_anchor"].start, slices["extra_anchor"].stop))
            if "extra_anchor" in slices
            else []
        )

        subspaces: list[tuple[str, list[int]]] = [("bare", net_idx)]
        if ref_idx or ext_ref_idx:
            subspaces.append(("reference", ref_idx + ext_ref_idx + net_idx))
        if anc_idx or ext_anc_idx:
            subspaces.append(
                ("reference_anchor", ref_idx + anc_idx + ext_ref_idx + ext_anc_idx + net_idx)
            )

        a_fits: dict[str, dict[str, Any]] = {}
        candidates: dict[str, RefinedWavefunction] = {}
        dim_all = S_all.shape[0]
        outer_unestimated = bool(a_diag.get("outer_unestimated", False))

        for name, idxs in subspaces:
            if outer_unestimated:
                a_fits[name] = {"status": "unresolved", "reason": "outer_space_unestimated"}
                continue
            idx_arr = np.array(idxs, dtype=np.int64)
            bare_pos = [idxs.index(bi) for bi in net_idx]
            fit = _solve_balanced_subspace_ritz(
                S_all[np.ix_(idx_arr, idx_arr)],
                K_all[np.ix_(idx_arr, idx_arr)],
                c_shift,
                m,
                bare_indices=bare_pos,
                rank_tol=self.rank_tol,
            )
            a_fits[name] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in fit.items()
                if k != "coeffs"
            }
            if fit["status"] == "ok":
                c_embed = np.zeros((dim_all, m), dtype=fit["coeffs"].dtype)
                c_embed[idx_arr, :] = fit["coeffs"]
                if name == "bare":
                    cand_extras: list[nn.Module] = []
                    cand_ext_ls: torch.Tensor | None = None
                    cand_ext_keys: tuple[str, ...] = ()
                elif name == "reference":
                    cand_extras = list(extra_ref_mods)
                    cand_ext_ls = extra_ref_log_scales
                    cand_ext_keys = ("extra",) if extra_ref_mods else ()
                else:
                    cand_extras = list(extra_ref_mods) + list(extra_anc_mods)
                    ls_parts = [
                        t for t in (extra_ref_log_scales, extra_anc_log_scales) if t is not None
                    ]
                    cand_ext_ls = torch.cat(ls_parts, dim=0) if ls_parts else None
                    cand_ext_keys = tuple(
                        k
                        for k, ml in (("extra", extra_ref_mods), ("extra_anchor", extra_anc_mods))
                        if ml
                    )
                candidates[name] = self._build_candidate_wf(
                    n_roots=m,
                    coeffs=c_embed,
                    slices=slices,
                    ref_sparse=ref_sparse if name != "bare" else None,
                    anc_sparse=anc_sparse if name == "reference_anchor" else None,
                    frozen_net=frozen_net,
                    net_log_scales=net_log_scales,
                    extra_mods=cand_extras,
                    extra_log_scales=cand_ext_ls,
                    extra_slice_keys=cand_ext_keys,
                    device=device,
                    label=name,
                    metadata={
                        "seed": seed,
                        "c_shift": c_shift,
                        "a_energies_Eh": fit["energies_Eh"].tolist(),
                    },
                )

        # Construct fallback original_state (exact bare-head Ritz if ok, else raw identity heads)
        if "bare" in candidates:
            orig_wf = candidates["bare"]
        else:
            id_c = np.zeros((dim_all, m), dtype=np.float64)
            for r in range(m):
                id_c[net_idx[r], r] = 1.0
            orig_wf = self._build_candidate_wf(
                n_roots=m,
                coeffs=id_c,
                slices=slices,
                ref_sparse=None,
                anc_sparse=None,
                frozen_net=frozen_net,
                net_log_scales=net_log_scales,
                extra_mods=(),
                extra_log_scales=None,
                device=device,
                label="bare_identity",
                metadata={"seed": seed},
            )
            candidates["bare"] = orig_wf

        # 3. Panel V (selection) & Panel B (independent final report)
        selected = "bare"
        status: RefinementStatus = "no_gain"
        reason = (
            "no_refinement_basis_provided"
            if len(subspaces) == 1
            else "no_statistically_resolvable_gain"
        )
        v_sel: dict[str, Any] = {}
        b_aud: dict[str, Any] = {}

        if use_exact:
            # Exact deterministic selection by numerical tolerance (no fake MC SE)
            v_sel = {"mode": "exact", "candidates": {k: a_fits[k] for k in a_fits}}
            b_aud = {"mode": "exact", "candidates": {k: a_fits[k] for k in a_fits}}
            e_bare = (
                np.asarray(a_fits["bare"]["energies_Eh"])
                if a_fits["bare"]["status"] == "ok"
                else None
            )
            if e_bare is None:
                status, reason = "invalid", "bare_subspace_invalid"
            elif "reference" in candidates:
                e_ref = np.asarray(a_fits["reference"]["energies_Eh"])
                j_bare = float(e_bare[0]) if m == 1 else float(e_bare[1:].mean())
                j_ref = float(e_ref[0]) if m == 1 else float(e_ref[1:].mean())
                gs_drift_ref = 1000.0 * float(e_ref[0] - e_bare[0])
                if (
                    j_bare - j_ref
                ) > self.exact_tol_Eh and gs_drift_ref <= self.gs_drift_tol_mEh + 1e-9:
                    selected = "reference"
                    status = "accepted"
                    reason = "exact_variational_improvement"
                if "reference_anchor" in candidates:
                    e_anc = np.asarray(a_fits["reference_anchor"]["energies_Eh"])
                    j_anc = float(e_anc[0]) if m == 1 else float(e_anc[1:].mean())
                    j_cur = j_ref if selected == "reference" else j_bare
                    gs_drift_anc = 1000.0 * float(e_anc[0] - e_bare[0])
                    if (
                        j_cur - j_anc
                    ) > self.exact_tol_Eh and gs_drift_anc <= self.gs_drift_tol_mEh + 1e-9:
                        selected = "reference_anchor"
                        status = "accepted"
                        reason = "exact_variational_improvement_with_anchor"
        else:
            assert prior is not None
            if len(candidates) == 1:
                status = "unresolved" if len(subspaces) > 1 else "no_gain"
                reason = (
                    "all_refinement_candidates_unresolved_on_A"
                    if len(subspaces) > 1
                    else "bare_only"
                )
            else:
                v_sel = _evaluate_candidates_on_panel(
                    self,
                    candidates,
                    prior,
                    c_shift=c_shift,
                    n_centers=self.n_centers_v,
                    n_groups=self.v_groups,
                    seed=_derive_seed(seed, "V_panel"),
                    panel_role="V",
                    device=device,
                    compute_residual=False,
                    compute_spin=self.compute_spin,
                )
                # Family-wise one-sided Bonferroni critical value across all planned tests on V
                n_tests = 1 + (2 if "reference_anchor" in candidates else 0)
                t_crit = float(
                    student_t.ppf(
                        1.0 - self.family_alpha / float(n_tests), max(self.v_groups - 1, 1)
                    )
                )
                v_sel["bonferroni_tests"] = n_tests
                v_sel["t_crit"] = t_crit

                def _passes_pair(a: str, b: str) -> tuple[bool, str]:
                    p = v_sel["paired"].get(f"{a}_minus_{b}", {})
                    if p.get("status") != "ok":
                        return False, "unresolved"
                    lcb = p["gain_mEh"] - t_crit * p["se_gain_mEh"]
                    gs_ub = p["gs_drift_mEh"] + t_crit * p["gs_drift_se_mEh"]
                    if not (np.isfinite(lcb) and np.isfinite(gs_ub)):
                        return False, "nonfinite"
                    if lcb <= 0.0:
                        return False, f"no_gain(lcb={lcb:+.3f})"
                    if m > 1 and gs_ub > self.gs_drift_tol_mEh:
                        return False, f"gs_drift_exceeded(ub={gs_ub:+.3f}>{self.gs_drift_tol_mEh})"
                    return True, f"accepted(lcb={lcb:+.3f})"

                if "reference" in candidates:
                    ok_r, msg_r = _passes_pair("bare", "reference")
                    if ok_r:
                        selected = "reference"
                        status = "accepted"
                        reason = f"reference_{msg_r}"
                    else:
                        status = "unresolved" if msg_r == "unresolved" else "no_gain"
                        reason = f"reference_{msg_r}"

                if "reference_anchor" in candidates:
                    ok_ab, msg_ab = _passes_pair("bare", "reference_anchor")
                    if "reference" in candidates:
                        ok_ar, msg_ar = _passes_pair("reference", "reference_anchor")
                        if ok_ab and ok_ar:
                            selected = "reference_anchor"
                            status = "accepted"
                            reason = f"reference_anchor_beats_both({msg_ab};{msg_ar})"
                        elif (
                            selected == "bare"
                            and ok_ab
                            and v_sel["candidates"].get("reference", {}).get("status") != "ok"
                        ):
                            # Per Section 6.4: if NT itself is unresolved, anchor increment is unresolved
                            status = "unresolved"
                            reason = "reference_unresolved_anchor_increment_unresolved"
                    elif ok_ab:
                        selected = "reference_anchor"
                        status = "accepted"
                        reason = f"reference_anchor_{msg_ab}"

            # 4. Panel B: fresh independent final report (never re-selects or re-fits!)
            b_aud = _evaluate_candidates_on_panel(
                self,
                candidates,
                prior,
                c_shift=c_shift,
                n_centers=self.n_centers_b,
                n_groups=self.b_groups,
                seed=_derive_seed(seed, "B_panel"),
                panel_role="B",
                device=device,
                compute_residual=self.compute_residual,
                compute_spin=self.compute_spin,
            )
            if b_aud["candidates"].get(selected, {}).get("status") != "ok":
                selected = "bare"
                status = "unresolved"
                reason = "b_audit_failed_fallback_to_bare"

        peak_alloc = (
            int(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_resv = (
            int(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )

        return ModelSpaceRefinementResult(
            state=candidates[selected],
            original_state=orig_wf,
            candidate_states=candidates,
            selected=selected,
            status=status,
            reason=reason,
            a_fits={"diagnostics": a_diag, "subspaces": a_fits},
            v_selection=v_sel,
            b_audit=b_aud,
            costs={
                "t_build_s": t_build_s,
                "a_fit_s": t_a_s,
                "v_select_s": float(v_sel.get("seconds", 0.0)),
                "b_audit_s": float(b_aud.get("seconds", 0.0)),
                "total_s": perf_counter() - t_total0,
                "peak_gpu_alloc_MiB": peak_alloc,
                "peak_gpu_reserved_MiB": peak_resv,
            },
            metadata={
                "seed": int(seed),
                "n_roots": m,
                "n_network_heads": n_net_cols,
                "exact": use_exact,
                "c_shift_Eh": c_shift,
                "input_model_digest": _module_digest(frozen_net),
                "selected_deploy_digest": candidates[selected].deploy_digest(),
                "original_deploy_digest": orig_wf.deploy_digest(),
            },
        )
