"""One-step Lanczos fitting, independent selection and final evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import t as student_t
from torch import nn

from nqs_torch.hilbert import Space
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.models._deployment import _module_digest
from nqs_torch.models.multistate import freeze_wavefunction_module

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _refinement_input,
    _RefinementInput,
    _RefinementOperator,
    _sync,
)
from ._lanczos_panel import _evaluate_moments_on_panel
from ._lanczos_state import LanczosWavefunction, _eval_single_amp, _hamiltonian_fingerprint
from ._projected_energy import projected_energy_diagnostic

LanczosStatus = Literal[
    "accepted",
    "no_gain",
    "unresolved",
    "invalid",
    "estimate_only",
]


def _solve_lanczos_2x2(
    moments: np.ndarray,
    c_shift: float,
    *,
    rank_tol: float = 1e-10,
) -> dict[str, Any]:
    """Solve the 2x2 shifted Lanczos pencil ``K_c u = lambda S u`` for ``m = [m0, m1, m2, m3]``.

    Never invents a second direction via ridge when the state is an exact eigenstate (rank_one),
    and never clamps negative Gram eigenvalues to report success.
    """
    m = np.asarray(moments, dtype=np.float64).reshape(4)
    if not np.isfinite(m).all():
        return {"status": "unresolved", "reason": "nonfinite_moments"}
    m0, m1, m2, m3 = float(m[0]), float(m[1]), float(m[2]), float(m[3])
    if m0 <= 0.0:
        return {"status": "unresolved", "reason": "nonpositive_m0"}
    e_bare = c_shift + m1 / m0
    if m2 < -1e-12 * max(m0, abs(m1), 1.0):
        return {"status": "unresolved", "reason": "negative_m2", "bare_energy_Eh": e_bare}

    S = np.array([[m0, m1], [m1, m2]], dtype=np.float64)
    K_c = np.array([[m1, m2], [m2, m3]], dtype=np.float64)

    schur = m2 - (m1 * m1) / m0
    scale_ref = max(abs(m2), abs(m0), 1e-300)
    if schur < -1e-8 * scale_ref:
        return {
            "status": "unresolved",
            "reason": f"indefinite_gram(schur={schur:.3e})",
            "bare_energy_Eh": e_bare,
            "schur": schur,
        }
    if schur <= rank_tol * scale_ref or m2 <= rank_tol * max(m0, 1e-300):
        u_bare = np.array([1.0 / np.sqrt(m0), 0.0], dtype=np.float64)
        return {
            "status": "rank_one",
            "reason": "exact_eigenstate_or_rank_one",
            "bare_energy_Eh": e_bare,
            "energy_Eh": e_bare,
            "gain_Eh": 0.0,
            "coeffs": u_bare,
            "effective_rank": 1,
            "cond_raw": float("inf"),
            "cond_balanced": float("inf"),
            "schur": max(schur, 0.0),
        }

    # Column-balanced Gram conditioning
    d = np.array([m0, m2], dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(d)
    S_bal = (inv_sqrt[:, None] * S) * inv_sqrt[None, :]
    S_bal = 0.5 * (S_bal + S_bal.T)
    ev_raw = np.linalg.eigvalsh(S)
    cond_raw = float(ev_raw[-1] / ev_raw[0]) if ev_raw[0] > 0 else float("inf")
    ev_bal, U_bal = np.linalg.eigh(S_bal)
    if ev_bal[0] <= rank_tol * ev_bal[-1]:
        u_bare = np.array([1.0 / np.sqrt(m0), 0.0], dtype=np.float64)
        return {
            "status": "rank_one",
            "reason": "balanced_rank_one",
            "bare_energy_Eh": e_bare,
            "energy_Eh": e_bare,
            "gain_Eh": 0.0,
            "coeffs": u_bare,
            "effective_rank": 1,
            "cond_raw": cond_raw,
            "cond_balanced": float(ev_bal[-1] / max(ev_bal[0], 1e-300)),
            "schur": schur,
        }
    cond_bal = float(ev_bal[-1] / ev_bal[0])

    # Symmetric whitening in balanced coordinates, mapped back to physical [f, r] coordinates
    W_bal = U_bal / np.sqrt(ev_bal)[None, :]
    W_phys = inv_sqrt[:, None] * W_bal
    K_w = W_phys.T @ K_c @ W_phys
    K_w = 0.5 * (K_w + K_w.T)
    evals, evecs = np.linalg.eigh(K_w)
    u = W_phys @ evecs[:, 0]
    # Canonical global sign: leading largest-magnitude component positive
    idx_max = int(np.argmax(np.abs(u)))
    if u[idx_max] < 0:
        u = -u
    e_cand = float(c_shift + evals[0])
    return {
        "status": "ok",
        "reason": "rank_two_ok",
        "bare_energy_Eh": e_bare,
        "energy_Eh": e_cand,
        "gain_Eh": float(e_bare - e_cand),
        "coeffs": u.astype(np.float64),
        "effective_rank": 2,
        "cond_raw": cond_raw,
        "cond_balanced": cond_bal,
        "schur": schur,
    }


@dataclass
class OneStepLanczosResult:
    """Complete result of one :class:`OneStepLanczos.solve` invocation."""

    state: LanczosWavefunction
    original_state: LanczosWavefunction
    candidate_state: LanczosWavefunction | None
    selected: str
    status: LanczosStatus
    reason: str
    coeffs: NDArray[np.float64]
    center_c: float
    bare_energy_Eh: float
    candidate_energy_Eh: float
    a_fit: dict[str, Any]
    v_selection: dict[str, Any]
    b_audit: dict[str, Any]
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def audit(self) -> dict[str, Any]:
        return self.b_audit

    def save(self, path: str | Path) -> Path:
        return self.state.save(path)


class OneStepLanczos:
    """Optional post-processing one-step Lanczos refinement for a frozen single ground state."""

    def __init__(
        self,
        H: _RefinementOperator,
        *,
        method: Literal["exact", "semistochastic"] = "exact",
        threshold: float = 1e-3,
        n_draws: int = 1000,
        outer_draws: int = 2,
        outer_threshold: float = float("inf"),
        deploy_mode: Literal["deterministic", "estimate_only"] = "deterministic",
        chunk_size: int = 1024,
        n_centers_a: int = 1024,
        n_centers_v: int = 2048,
        n_centers_b: int = 2048,
        v_groups: int = 16,
        b_groups: int = 16,
        n_chains: int = 16,
        n_discard: int = 128,
        thin: int = 4,
        alpha: float = 0.80,
        rank_tol: float = 1e-10,
        family_alpha: float = 0.05,
        exact_tol_Eh: float = 1e-12,
        max_group_mass: float = 0.25,
        max_rhat: float = 1.15,
        min_bulk_ess: float = 64.0,
        min_tail_ess: float = 32.0,
        center_c: float | None = None,
    ) -> None:
        if method not in ("exact", "semistochastic"):
            raise ValueError(
                f"OneStepLanczos method must be 'exact' or 'semistochastic', got {method!r} "
                "(note: method='direct' is a sampling provider, not exact row action)"
            )
        if deploy_mode not in ("deterministic", "estimate_only"):
            raise ValueError(
                f"deploy_mode must be 'deterministic' or 'estimate_only', got {deploy_mode!r}"
            )
        if outer_draws < 1:
            raise ValueError("outer_draws must be >= 1")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1) to guarantee full support, got {alpha}")

        self.H = H
        self.space: Space = H.space
        self.method = method
        self.threshold: float = float(threshold)
        self.n_draws: int = int(n_draws)
        self.outer_draws: int = int(outer_draws)
        self.outer_threshold: float = float(outer_threshold)
        self.deploy_mode = deploy_mode
        self.chunk_size: int = int(chunk_size)
        self.n_centers_a: int = int(n_centers_a)
        self.n_centers_v: int = int(n_centers_v)
        self.n_centers_b: int = int(n_centers_b)
        self.v_groups: int = int(v_groups)
        self.b_groups: int = int(b_groups)
        self.n_chains: int = int(n_chains)
        self.n_discard: int = int(n_discard)
        self.thin: int = int(thin)
        self.alpha: float = float(alpha)
        self.rank_tol: float = float(rank_tol)
        self.family_alpha: float = float(family_alpha)
        self.exact_tol_Eh: float = float(exact_tol_Eh)
        self.max_group_mass: float = float(max_group_mass)
        self.max_rhat: float = float(max_rhat)
        self.min_bulk_ess: float = float(min_bulk_ess)
        self.min_tail_ess: float = float(min_tail_ess)
        self.center_c = center_c

    @torch.no_grad()
    def _row_moments_exact(
        self,
        frozen_f: nn.Module,
        x: torch.Tensor,
        c_shift: float,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Compute exact per-row 4-moment contributions ``[B, 4]`` without building global H^2.

        Deduplicates one-hop neighbors per chunk so each unique neighbor evaluates exact ``r(y)`` once.
        """
        dev = x.device
        n = len(x)
        out = torch.zeros((n, 4), dtype=torch.float64, device=dev)
        stats = {"row_actions": 0, "total_neighbors": 0, "unique_neighbors": 0}
        if n == 0:
            return out, stats

        for start in range(0, n, self.chunk_size):
            xb = x[start : start + self.chunk_size]
            nb = len(xb)
            fx = _eval_single_amp(frozen_f, xb)
            hfx = apply_operator(self.H, frozen_f, xb, method="exact", chunk_size=self.chunk_size)
            if hfx.ndim == 2 and hfx.shape[1] == 1:
                hfx = hfx[:, 0]
            stats["row_actions"] += nb
            tdtype = torch.promote_types(fx.dtype, hfx.dtype)
            fx_t = fx.to(tdtype)
            rx = hfx.to(tdtype) - c_shift * fx_t

            conn = self.H.connections(xb)
            diag_a = conn.diagonal.to(tdtype) - c_shift
            ar_x = diag_a * rx
            if len(conn.values) > 0:
                stats["total_neighbors"] += len(conn.values)
                bra = torch.arange(nb, device=dev, dtype=torch.int64).repeat_interleave(
                    conn.row_offsets.diff(), output_size=len(conn.values)
                )
                uniq_y, inv_y = torch.unique(conn.states, dim=0, return_inverse=True)
                stats["unique_neighbors"] += len(uniq_y)
                fy = _eval_single_amp(frozen_f, uniq_y)
                hfy = apply_operator(
                    self.H, frozen_f, uniq_y, method="exact", chunk_size=self.chunk_size
                )
                if hfy.ndim == 2 and hfy.shape[1] == 1:
                    hfy = hfy[:, 0]
                stats["row_actions"] += len(uniq_y)
                ydt = torch.promote_types(tdtype, torch.promote_types(fy.dtype, hfy.dtype))
                if ydt != tdtype:
                    tdtype = ydt
                    fx_t = fx_t.to(tdtype)
                    rx = rx.to(tdtype)
                    ar_x = ar_x.to(tdtype)
                ry_uniq = hfy.to(tdtype) - c_shift * fy.to(tdtype)
                edge_contrib = conn.values.to(tdtype) * ry_uniq[inv_y]
                ar_x.index_add_(0, bra, edge_contrib)

            out[start : start + nb, 0] = (fx_t.conj() * fx_t).real.to(torch.float64)
            out[start : start + nb, 1] = (fx_t.conj() * rx).real.to(torch.float64)
            out[start : start + nb, 2] = (rx.conj() * rx).real.to(torch.float64)
            out[start : start + nb, 3] = (rx.conj() * ar_x).real.to(torch.float64)

        return out, stats

    @torch.no_grad()
    def _row_moments_semistochastic(
        self,
        frozen_f: nn.Module,
        x: torch.Tensor,
        c_shift: float,
        *,
        gen_pair: torch.Generator,
        gen_outer: torch.Generator,
        gen_endpoint: torch.Generator,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Conditionally independent 4-moment estimator (§5.2) with signed ``v2`` and independent outer edges.

        - Center pair ``(a_x, b_x)`` from ``apply_operator_pair`` (conditionally independent replicas).
        - Outer edges sampled from ``H.connections(x)`` proportional to ``|H_{xy}|`` (with optional
          deterministic strong outer edges ``|H_{xy}| >= outer_threshold``).
        - Endpoint actions ``t_y`` evaluated with a strictly independent ``gen_endpoint`` stream.
        """
        dev = x.device
        n = len(x)
        out = torch.zeros((n, 4), dtype=torch.float64, device=dev)
        stats = {
            "center_pair_calls": 0,
            "det_outer_edges": 0,
            "rand_outer_edges": 0,
            "endpoint_evals": 0,
        }
        if n == 0:
            return out, stats

        for start in range(0, n, self.chunk_size):
            xb = x[start : start + self.chunk_size]
            nb = len(xb)
            fx = _eval_single_amp(frozen_f, xb)
            if self.threshold <= 0.0:
                hf = apply_operator(
                    self.H, frozen_f, xb, method="exact", chunk_size=self.chunk_size
                )
                if hf.ndim == 2 and hf.shape[1] == 1:
                    hf = hf[:, 0]
                ha, hb = hf, hf
            else:
                ha, hb = apply_operator_pair(
                    self.H,
                    frozen_f,
                    xb,
                    method="semistochastic",
                    threshold=self.threshold,
                    n_draws=self.n_draws,
                    generator=gen_pair,
                    chunk_size=self.chunk_size,
                )
                if ha.ndim == 2 and ha.shape[1] == 1:
                    ha = ha[:, 0]
                if hb.ndim == 2 and hb.shape[1] == 1:
                    hb = hb[:, 0]
            stats["center_pair_calls"] += nb

            tdtype = torch.promote_types(fx.dtype, torch.promote_types(ha.dtype, hb.dtype))
            fx_t = fx.to(tdtype)
            ax = ha.to(tdtype) - c_shift * fx_t
            bx = hb.to(tdtype) - c_shift * fx_t
            rbar = 0.5 * (ax + bx)

            v0 = (fx_t.conj() * fx_t).real.to(torch.float64)
            v1 = (fx_t.conj() * rbar).real.to(torch.float64)
            v2 = (ax.conj() * bx).real.to(torch.float64)

            conn = self.H.connections(xb)
            dx = conn.diagonal.real.to(torch.float64) - c_shift
            zx = torch.zeros(nb, dtype=tdtype, device=dev)

            if len(conn.values) > 0:
                offs = conn.row_offsets.detach().cpu().tolist()
                sel_bra: list[int] = []
                sel_edge_idx: list[int] = []
                sel_weight: list[complex | float] = []
                vals_all = conn.values
                if vals_all.is_complex() and not tdtype.is_complex:
                    tdtype = torch.complex128
                    fx_t = fx_t.to(tdtype)
                    rbar = rbar.to(tdtype)
                    zx = zx.to(tdtype)
                abs_all = vals_all.abs().to(torch.float64)
                l_draws = self.outer_draws

                for r_i in range(nb):
                    s0, s1 = int(offs[r_i]), int(offs[r_i + 1])
                    if s1 <= s0:
                        continue
                    v_row = vals_all[s0:s1]
                    a_row = abs_all[s0:s1]
                    strong = a_row >= self.outer_threshold
                    if bool(strong.any()):
                        s_idx = torch.nonzero(strong, as_tuple=False).reshape(-1).tolist()
                        for j in s_idx:
                            sel_bra.append(r_i)
                            sel_edge_idx.append(s0 + j)
                            sel_weight.append(v_row[j].item())
                        stats["det_outer_edges"] += len(s_idx)
                    weak = (~strong) & (a_row > 0.0)
                    if bool(weak.any()):
                        w_idx = torch.nonzero(weak, as_tuple=False).reshape(-1)
                        a_w = a_row[w_idx]
                        w_sum = float(a_w.sum().item())
                        if w_sum > 0.0:
                            probs = a_w / w_sum
                            draws = torch.multinomial(
                                probs, num_samples=l_draws, replacement=True, generator=gen_outer
                            )
                            stats["rand_outer_edges"] += l_draws
                            for d_j in draws.tolist():
                                orig_j = int(w_idx[d_j].item())
                                p_j = float(probs[d_j].item())
                                # Each draw carries H_{xy} / (L * p(y|x)); never compress two draws to share noise!
                                sel_bra.append(r_i)
                                sel_edge_idx.append(s0 + orig_j)
                                sel_weight.append(v_row[orig_j].item() / (float(l_draws) * p_j))

                if sel_bra:
                    bra_t = torch.tensor(sel_bra, dtype=torch.int64, device=dev)
                    eidx_t = torch.tensor(sel_edge_idx, dtype=torch.int64, device=dev)
                    wt_t = torch.tensor(sel_weight, dtype=tdtype, device=dev)
                    ep_states = conn.states[eidx_t]
                    stats["endpoint_evals"] += len(ep_states)
                    f_ep = _eval_single_amp(frozen_f, ep_states)
                    if self.threshold <= 0.0:
                        hf_ep = apply_operator(
                            self.H, frozen_f, ep_states, method="exact", chunk_size=self.chunk_size
                        )
                    else:
                        hf_ep = apply_operator(
                            self.H,
                            frozen_f,
                            ep_states,
                            method="semistochastic",
                            threshold=self.threshold,
                            n_draws=self.n_draws,
                            generator=gen_endpoint,
                            chunk_size=self.chunk_size,
                        )
                    if hf_ep.ndim == 2 and hf_ep.shape[1] == 1:
                        hf_ep = hf_ep[:, 0]
                    t_ep = hf_ep.to(tdtype) - c_shift * f_ep.to(tdtype)
                    zx.index_add_(0, bra_t, wt_t * t_ep)

            v3 = dx * v2 + (rbar.conj() * zx).real.to(torch.float64)
            out[start : start + nb, 0] = v0
            out[start : start + nb, 1] = v1
            out[start : start + nb, 2] = v2
            out[start : start + nb, 3] = v3

        return out, stats

    @torch.no_grad()
    def solve(
        self,
        state: _RefinementInput,
        *,
        seed: int = 0,
        exact: bool | None = None,
    ) -> OneStepLanczosResult:
        """Fit, select, and independently audit one-step Lanczos on a frozen single ground state."""
        t_total0 = perf_counter()
        raw_mod, device, is_fullsum = _refinement_input(state, self.space, single=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        frozen_f = freeze_wavefunction_module(raw_mod)
        h_fp = _hamiltonian_fingerprint(self.H, self.space)
        use_exact = is_fullsum if exact is None else bool(exact)
        if use_exact and int(self.space.index.dimension) > 100000:
            raise RuntimeError(
                f"exact mode forbidden on large Hilbert space dim={int(self.space.index.dimension)}"
            )

        t_pilot0 = perf_counter()
        prior = (
            None
            if use_exact
            else _DefensiveFermionPrior(
                self.space, core_rows=None, core_keys=None, ref_row=None, device=device
            )
        )

        # 1. Exact FullSum path vs MC path
        if use_exact:
            dim = int(self.space.index.dimension)
            all_x = self.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=device))
            fx = _eval_single_amp(frozen_f, all_x)
            hfx = apply_operator(
                self.H, frozen_f, all_x, method="exact", chunk_size=self.chunk_size
            )
            if hfx.ndim == 2 and hfx.shape[1] == 1:
                hfx = hfx[:, 0]
            tdtype = torch.promote_types(fx.dtype, hfx.dtype)
            fx_t, hfx_t = fx.to(tdtype), hfx.to(tdtype)
            m0_ex = float((fx_t.conj() * fx_t).real.sum().item())
            if m0_ex <= 0.0 or not np.isfinite(m0_ex):
                raise ValueError("input wavefunction has zero or non-finite norm")
            c_shift = (
                float(self.center_c)
                if self.center_c is not None
                else float((fx_t.conj() * hfx_t).real.sum().item() / m0_ex)
            )
            t_pilot_s = perf_counter() - t_pilot0

            t_a0 = perf_counter()
            row_m, op_st = self._row_moments_exact(frozen_f, all_x, c_shift)
            m_tot = row_m.sum(dim=0).detach().cpu().numpy()
            fit = _solve_lanczos_2x2(m_tot, c_shift, rank_tol=self.rank_tol)
            t_a_s = perf_counter() - t_a0

            orig_wf = LanczosWavefunction(
                self.H,
                frozen_f,
                coeffs=[1.0, 0.0],
                center_c=c_shift,
                chunk_size=self.chunk_size,
                label="bare",
                metadata={"seed": seed},
                already_frozen=True,
                h_fingerprint=h_fp,
            )
            cand_wf: LanczosWavefunction | None = None
            selected = "bare"
            status: LanczosStatus = "no_gain"
            reason = str(fit.get("reason", "no_gain"))
            if fit["status"] == "ok":
                cand_wf = LanczosWavefunction(
                    self.H,
                    frozen_f,
                    coeffs=fit["coeffs"],
                    center_c=c_shift,
                    chunk_size=self.chunk_size,
                    label="lanczos",
                    metadata={"seed": seed, "a_energy_Eh": fit["energy_Eh"]},
                    already_frozen=True,
                    h_fingerprint=h_fp,
                )
                if fit["gain_Eh"] > self.exact_tol_Eh:
                    selected = "lanczos"
                    status = "accepted"
                    reason = "exact_variational_improvement"
            elif fit["status"] == "rank_one":
                status = "no_gain"
                reason = str(fit["reason"])
            else:
                status = "unresolved"
                reason = str(fit["reason"])

            a_fit = {
                "mode": "exact",
                "moments": m_tot.tolist(),
                "fit": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()
                },
                "op_stats": op_st,
            }
            v_sel = {
                "mode": "exact",
                "status": "ok",
                "gain_mEh": 1000.0 * float(fit.get("gain_Eh", 0.0)),
            }
            b_aud = {
                "mode": "exact",
                "status": "ok",
                "bare_energy_Eh": float(fit["bare_energy_Eh"]),
                "candidate_energy_Eh": float(fit.get("energy_Eh", fit["bare_energy_Eh"])),
                "gain_mEh": 1000.0 * float(fit.get("gain_Eh", 0.0)),
            }
            ret_state = cand_wf if (selected == "lanczos" and cand_wf is not None) else orig_wf
            coeffs_out = fit["coeffs"] if selected == "lanczos" else np.array([1.0, 0.0])
            bare_e = float(fit["bare_energy_Eh"])
            cand_e = float(fit.get("energy_Eh", bare_e))
            t_v_s = t_b_s = 0.0
        else:
            assert prior is not None
            # Independent pilot: calibrate tau = E_pi[|f|^2 / pi] and center_c
            gen_pil = _make_gen(device, _derive_seed(seed, "lanczos_pilot"))
            x_pil = prior.sample(min(512, max(128, self.n_centers_a // 2)), gen_pil)
            pi_pil = prior.prob(x_pil).clamp_min(1e-300)
            f_pil = _eval_single_amp(frozen_f, x_pil)
            sq_pil = f_pil.abs().square().to(torch.float64)
            tau = float((sq_pil / pi_pil).mean().item())
            tau = tau if (tau > 0.0 and np.isfinite(tau)) else 1.0
            if self.center_c is not None:
                c_shift = float(self.center_c)
            else:
                if self.method == "exact":
                    hf_pil = apply_operator(
                        self.H, frozen_f, x_pil, method="exact", chunk_size=self.chunk_size
                    )
                else:
                    hf_pil = apply_operator(
                        self.H,
                        frozen_f,
                        x_pil,
                        method="semistochastic",
                        threshold=self.threshold,
                        n_draws=self.n_draws,
                        generator=_make_gen(device, _derive_seed(seed, "lanczos_pilot_h")),
                        chunk_size=self.chunk_size,
                    )
                if hf_pil.ndim == 2 and hf_pil.shape[1] == 1:
                    hf_pil = hf_pil[:, 0]
                w_p = 1.0 / pi_pil
                num_p = float((w_p * (f_pil.conj() * hf_pil).real.to(torch.float64)).sum().item())
                den_p = float((w_p * sq_pil).sum().item())
                c_shift = (num_p / den_p) if (den_p > 0.0 and np.isfinite(num_p / den_p)) else 0.0
            t_pilot_s = perf_counter() - t_pilot0

            # Panel A: fit 4 moments & 2x2 pencil (with leave-one-group-out Schur check!)
            t_a0 = perf_counter()
            a_panel = _evaluate_moments_on_panel(
                self,
                frozen_f,
                prior,
                c_shift=c_shift,
                tau=tau,
                n_centers=self.n_centers_a,
                n_groups=max(4, min(self.v_groups, 8)),
                seed=_derive_seed(seed, "lanczos_A"),
                panel_role="A",
                device=device,
                u_cand=None,
            )
            m_a = np.asarray(a_panel["total_moments"], dtype=np.float64)
            g_a = np.asarray(a_panel["group_moments"], dtype=np.float64)
            loo_a = m_a[None, :] - g_a
            loo_schur = loo_a[:, 2] - (loo_a[:, 1] ** 2) / np.maximum(loo_a[:, 0], 1e-300)
            fit = _solve_lanczos_2x2(m_a, c_shift, rank_tol=self.rank_tol)
            if fit["status"] == "ok" and not bool(np.all(loo_schur > 0.0)):
                fit = {
                    "status": "unresolved",
                    "reason": "nonpositive_loo_schur_on_A",
                    "bare_energy_Eh": fit["bare_energy_Eh"],
                    "loo_schur_min": float(np.min(loo_schur)),
                }
            t_a_s = perf_counter() - t_a0
            a_fit = {
                "mode": f"mc_{self.method}",
                "tau": tau,
                "panel": a_panel,
                "fit": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()
                },
            }

            orig_wf = LanczosWavefunction(
                self.H,
                frozen_f,
                coeffs=[1.0, 0.0],
                center_c=c_shift,
                chunk_size=self.chunk_size,
                label="bare",
                metadata={"seed": seed},
                already_frozen=True,
                h_fingerprint=h_fp,
            )
            cand_wf = None
            u_cand: np.ndarray | None = None
            if fit["status"] == "ok":
                u_cand = fit["coeffs"]
                assert u_cand is not None
                if self.deploy_mode == "deterministic":
                    cand_wf = LanczosWavefunction(
                        self.H,
                        frozen_f,
                        coeffs=u_cand,
                        center_c=c_shift,
                        chunk_size=self.chunk_size,
                        label="lanczos",
                        metadata={"seed": seed, "a_energy_Eh": fit["energy_Eh"]},
                        already_frozen=True,
                        h_fingerprint=h_fp,
                    )

            selected = "bare"
            status = "no_gain"
            reason = str(fit.get("reason", "no_gain"))
            v_sel: dict[str, Any] = {}
            b_aud: dict[str, Any] = {}
            t_v_s = 0.0
            t_b_s = 0.0

            if u_cand is None:
                status = "no_gain" if fit["status"] == "rank_one" else "unresolved"
                b_aud = _evaluate_moments_on_panel(
                    self,
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_b,
                    n_groups=self.b_groups,
                    seed=_derive_seed(seed, "lanczos_B"),
                    panel_role="B",
                    device=device,
                    u_cand=None,
                )
                t_b_s = float(b_aud["seconds"])
            else:
                # Panel V: paired selection only
                v_sel = _evaluate_moments_on_panel(
                    self,
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_v,
                    n_groups=self.v_groups,
                    seed=_derive_seed(seed, "lanczos_V"),
                    panel_role="V",
                    device=device,
                    u_cand=u_cand,
                )
                t_v_s = float(v_sel["seconds"])
                t_crit = float(student_t.ppf(1.0 - self.family_alpha, max(self.v_groups - 1, 1)))
                v_sel["t_crit"] = t_crit
                vp = v_sel.get("paired", {})
                if v_sel.get("status") != "ok" or vp.get("status") != "ok":
                    status = "unresolved"
                    reason = f"v_quality_failed:{','.join(v_sel.get('quality_issues', []))}"
                else:
                    lcb = float(vp["gain_mEh"] - t_crit * vp["se_gain_mEh"])
                    v_sel["lcb_mEh"] = lcb
                    if np.isfinite(lcb) and lcb > 0.0:
                        if self.deploy_mode == "estimate_only":
                            selected = "bare"
                            status = "estimate_only"
                            reason = f"estimate_only_accepted_on_V(lcb={lcb:+.3f})"
                        else:
                            selected = "lanczos"
                            status = "accepted"
                            reason = f"lanczos_accepted(lcb={lcb:+.3f})"
                    else:
                        status = "no_gain"
                        reason = f"lanczos_no_gain(lcb={lcb:+.3f})"

                # Panel B: independent final report (never re-selects!)
                b_aud = _evaluate_moments_on_panel(
                    self,
                    frozen_f,
                    prior,
                    c_shift=c_shift,
                    tau=tau,
                    n_centers=self.n_centers_b,
                    n_groups=self.b_groups,
                    seed=_derive_seed(seed, "lanczos_B"),
                    panel_role="B",
                    device=device,
                    u_cand=u_cand,
                )
                t_b_s = float(b_aud["seconds"])
                if b_aud.get("status") != "ok":
                    selected = "bare"
                    status = "unresolved"
                    reason = f"b_audit_failed_fallback_to_bare:{','.join(b_aud.get('quality_issues', []))}"

            ret_state = cand_wf if (selected == "lanczos" and cand_wf is not None) else orig_wf
            coeffs_out = (
                u_cand if (selected == "lanczos" and u_cand is not None) else np.array([1.0, 0.0])
            )
            bare_e = float(
                b_aud.get("bare", {}).get("energy_Eh", fit.get("bare_energy_Eh", float("nan")))
            )
            cand_e = float(
                b_aud.get("candidate", {}).get("energy_Eh", fit.get("energy_Eh", bare_e))
            )

        _sync(device)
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

        return OneStepLanczosResult(
            state=ret_state,
            original_state=orig_wf,
            candidate_state=cand_wf,
            selected=selected,
            status=status,
            reason=reason,
            coeffs=np.asarray(coeffs_out, dtype=np.float64),
            center_c=c_shift,
            bare_energy_Eh=bare_e,
            candidate_energy_Eh=cand_e,
            a_fit=a_fit,
            v_selection=v_sel,
            b_audit=b_aud,
            costs={
                "pilot_s": t_pilot_s,
                "a_fit_s": t_a_s,
                "v_select_s": t_v_s,
                "b_audit_s": t_b_s,
                "total_s": perf_counter() - t_total0,
                "peak_gpu_alloc_MiB": peak_alloc,
                "peak_gpu_reserved_MiB": peak_resv,
            },
            metadata={
                "seed": int(seed),
                "method": self.method,
                "deploy_mode": self.deploy_mode,
                "exact": use_exact,
                "h_fingerprint": h_fp,
                "input_model_digest": _module_digest(frozen_f),
                "selected_deploy_digest": ret_state.deploy_digest(),
            },
        )


__all__ = [
    "LanczosStatus",
    "LanczosWavefunction",
    "OneStepLanczos",
    "OneStepLanczosResult",
    "projected_energy_diagnostic",
]
