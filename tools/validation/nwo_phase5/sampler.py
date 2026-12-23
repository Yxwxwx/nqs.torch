"""Full-support mixture MH sampler, pilot scale calibration, and full-only A selector for vNWO.

Implements Sections 3.1, 3.2, and 3.3 of the Phase V specification:
  - Always-on independent stratified full-support pilot (default 2,048 rows) to calibrate
    active ``R`` column scales (fixing the Repair II limitation where small-support columns
    could be underestimated).
  - Exact sparse ``S_ZF``, ``K_TF``, ``U_TF = T^H F`` (for co-moment attribution) and
    ``L_Z = S_ZZ^{-1} S_ZF`` in a single pass over ``anchor.keys`` and ``ref.ht_keys``.
  - Column-balanced A-panel sampling and full-only 48-dim Ritz selection decoupled from ``sds9``.
  - Resumable full-support mixture MH sampler (``VNWOMixtureSampler``) supporting:
      * ``G0``: 0.60 q_X + 0.30 q_R + 0.09 q_Z + 0.01 u
      * ``G1``: 0.40 q_X + 0.15 q_R + 0.44 q_a + 0.01 u (exact row-wise ``r_0(x)`` or ``G1_table``)
      * ``bare_F``: 0.99 q_F + 0.01 u (for optional M2 cold-start warm-up)
    with positive uniform floor INSIDE the target ``h(x)`` and cached proposal table
    (never rescanning 850k rows per micro-step).
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch

from nqs_torch.estimator import (
    NWOAnalyticAnchor,
    NWOReference,
    QProjectedFamily,
    VNWODeployState,
    draw_fixed_quota_full_support_panel,
    evaluate_vnwo_state,
    solve_full_vnwo_ritz_from_moments,
)
from nqs_torch.estimator._nwo import _evaluate_model_amplitudes
from nqs_torch.local_energy import AnchorActionCache, apply_operator
from tools.validation.nwo_phase0.common import stream_seed
from tools.validation.nwo_phase3_repair.born_audit import Independence, chains, local_move
from tools.validation.nwo_phase4_repair.selector import exact_b0_ritz


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@torch.no_grad()
def compute_exact_sparse_couplings_and_pilot_scales(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    *,
    pilot_seed_tag: dict[str, Any],
    pilot_outer: int = 2048,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Compute exact ``S_ZF``, ``K_TF``, ``U_TF = T^H F``, ``L_Z``, and full-support pilot scales.

    Always runs an independent stratified full-support pilot (``pilot_outer`` rows) for
    active ``R`` columns so tail-heavy columns are never underestimated by ``supp(Z)`` alone.
    """
    dev = ref.device
    _sync_cuda(dev)
    t0 = perf_counter()
    p = ref.p
    m_z = anchor.n_roots
    S_ZZ = np.asarray(blocks["S_ZZ"], dtype=np.float64)
    z_scales = np.sqrt(np.maximum(np.diag(S_ZZ), 1e-30))
    k_net = int(len(log_scales))

    if model is None:
        return {
            "S_ZF": np.zeros((m_z, k_net), dtype=np.float64),
            "K_TF": np.zeros((p, k_net), dtype=np.float64),
            "U_TF": np.zeros((p, k_net), dtype=np.float64),
            "L_Z": np.zeros((m_z, k_net), dtype=np.float64),
            "z_scales": z_scales,
            "r_scales": np.ones(k_net, dtype=np.float64),
            "d_scales": np.concatenate((z_scales, np.ones(k_net, dtype=np.float64))),
            "r_support_norms": np.zeros(k_net, dtype=np.float64),
            "r_pilot_norms": np.zeros(k_net, dtype=np.float64),
            "sparse_s": perf_counter() - t0,
            "pilot_s": 0.0,
            "n_scanned_rows": 0,
        }

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(dev, dtype=torch.float64)
    anc_keys = anchor.keys.cpu()
    anc_vals = anchor.values.to(dev, dtype=torch.float64)

    # Core projection U_TF = T^H F_raw (only 252 rows on Fe20 -> negligible cost!)
    core_rows = ref.space.index.unrank(ref.core_keys.cpu()).to(dev)
    f_core_raw = _evaluate_model_amplitudes(model, core_rows, ls[None, :]).real.to(torch.float64)
    U_TF = (ref.lookup_T(core_rows).to(dev, dtype=torch.float64).T @ f_core_raw).cpu().numpy()

    # Pass 1: S_ZF and F_anc^T F_anc on supp(Z)
    s_zf = torch.zeros((m_z, k_net), dtype=torch.float64, device=dev)
    f_anc_gram = torch.zeros((k_net, k_net), dtype=torch.float64, device=dev)
    for start in range(0, len(anc_keys), chunk_size):
        sl = slice(start, min(start + chunk_size, len(anc_keys)))
        rows = ref.space.index.unrank(anc_keys[sl]).to(dev)
        f_blk = q_fam.amplitude(rows, log_scale=ls[None, :]).real.to(torch.float64)
        s_zf.add_(anc_vals[sl].T @ f_blk)
        f_anc_gram.add_(f_blk.T @ f_blk)

    # Pass 2: Exact K_TF = (HT)^H F_c on ref.ht_keys
    k_tf = torch.zeros((p, k_net), dtype=torch.float64, device=dev)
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
    r_sup_gram = 0.5 * ((F_gram_np - S_ZF_np.T @ L_Z) + (F_gram_np - S_ZF_np.T @ L_Z).T)
    r_sup_norms = np.sqrt(np.maximum(np.diag(r_sup_gram), 0.0))

    # Always run independent stratified full-support pilot (Sec 3.2) for R column scales.
    _sync_cuda(dev)
    tp0 = perf_counter()
    tag = {**pilot_seed_tag, "role": "vnwo_scale_pilot"}
    gen_p = torch.Generator(device="cpu").manual_seed(stream_seed(tag))
    x_p, w_p = draw_fixed_quota_full_support_panel(
        ref, anchor, int(pilot_outer), gen_p, dev, anchor_fraction=0.50
    )
    z_p = anchor.lookup(ref.space, x_p).to(torch.float64)
    f_p = q_fam.amplitude(x_p, log_scale=ls[None, :]).real.to(torch.float64)
    L_t = torch.tensor(L_Z, dtype=torch.float64, device=dev)
    r_p = f_p - z_p @ L_t
    pilot_norms = torch.sqrt((w_p[:, None] * r_p.square()).sum(dim=0)).cpu().numpy()
    _sync_cuda(dev)
    t_pilot = perf_counter() - tp0

    # Combine support norm (exact lower bound on ||R_j||) and full-support pilot estimate.
    rel_floor = 1e-4 * max(float(np.median(z_scales)), 1e-12)
    r_scales = np.maximum(np.maximum(r_sup_norms, pilot_norms), rel_floor)
    d_scales = np.concatenate((z_scales, r_scales))

    return {
        "S_ZF": S_ZF_np,
        "K_TF": K_TF_np,
        "U_TF": U_TF,
        "L_Z": L_Z,
        "z_scales": z_scales,
        "r_scales": r_scales,
        "d_scales": d_scales,
        "r_support_norms": r_sup_norms,
        "r_pilot_norms": pilot_norms,
        "sparse_s": t_sparse,
        "pilot_s": t_pilot,
        "n_scanned_rows": int(len(anc_keys) + len(ht_keys) + len(core_rows)),
    }


@torch.no_grad()
def select_vnwo_full(
    model: torch.nn.Module | None,
    log_scales: torch.Tensor,
    H: Any,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    anchor_cache: AnchorActionCache,
    blocks: dict[str, np.ndarray],
    *,
    seed_tag: dict[str, Any],
    device: torch.device,
    n_roots: int = 3,
    n_chains: int = 16,
    samples_per_chain: int = 128,
    burn_in: int = 48,
    thin: int = 4,
    pilot_outer: int = 2048,
    action_method: str = "semistochastic",
    threshold: float = 0.02,
    weak_draws: int = 128,
    rank_relative_eig: float = 1e-10,
    chunk_size: int = 1024,
    cached_proposal: Independence | None = None,
    include_comoment: bool = False,
) -> dict[str, Any]:
    """Run full-only 48-dim vNWO Ritz selection on an independent A panel (Sec 3.2)."""
    _sync_cuda(device)
    t_all0 = perf_counter()
    b0 = exact_b0_ritz(blocks, n_roots)
    center_Eh = float(np.mean(b0["energies_Eh"]))
    m_z = anchor.n_roots
    k_net = int(len(log_scales))

    couplings = compute_exact_sparse_couplings_and_pilot_scales(
        model,
        log_scales,
        ref,
        anchor,
        blocks,
        pilot_seed_tag=seed_tag,
        pilot_outer=pilot_outer,
        chunk_size=max(chunk_size, 2048),
    )

    if model is None:
        return {
            "status": "ok",
            "reason": "exact_b0_zero_network",
            "neural_rank": 0,
            "energies_Eh": b0["energies_Eh"].tolist(),
            "guard_Eh": float(b0["guard_Eh"]),
            "guard_gap_mEh": float(1000.0 * (b0["guard_Eh"] - b0["energies_Eh"][-1])),
            "D_T": b0["D_T"],
            "D_Z": b0["D_Z"],
            "W": np.zeros((k_net, n_roots), dtype=np.float64),
            "C_orth": np.vstack((b0["D_T"], b0["D_Z"], np.zeros((k_net, n_roots)))),
            "L_Z": couplings["L_Z"],
            "U_TF": couplings["U_TF"],
            "S_ZF": couplings["S_ZF"],
            "K_TF": couplings["K_TF"],
            "S_full": None,
            "K_full": None,
            "external_mass_per_root": [0.0] * n_roots,
            "external_mass_total": 0.0,
            "external_mass_exc_mean": 0.0,
            "wave_op_sigma_min_A": 1.0,
            "r_scales": couplings["r_scales"].tolist(),
            "r_support_norms": couplings["r_support_norms"].tolist(),
            "r_pilot_norms": couplings["r_pilot_norms"].tolist(),
            "timing": {
                "total_s": perf_counter() - t_all0,
                "sparse_s": 0.0,
                "pilot_s": 0.0,
                "mh_s": 0.0,
                "action_s": 0.0,
            },
        }

    q_fam = QProjectedFamily(model, ref)
    ls = log_scales.to(device, dtype=torch.float64)
    L_t = torch.tensor(couplings["L_Z"], dtype=torch.float64, device=device)
    d_scales_t = torch.tensor(couplings["d_scales"], dtype=torch.float64, device=device)
    inv_scales_t = 1.0 / d_scales_t.clamp_min(1e-30)
    floor_amp = float(np.sqrt(1e-4 / float(ref.space.index.dimension)))

    def _d_cols(x: torch.Tensor) -> torch.Tensor:
        z_v = anchor.lookup(ref.space, x).to(torch.float64)
        f_v = q_fam.amplitude(x, log_scale=ls[None, :]).real.to(torch.float64)
        r_v = f_v - z_v @ L_t
        return torch.cat((z_v, r_v), dim=1)

    def _guide_amp(x: torch.Tensor) -> torch.Tensor:
        d_v = _d_cols(x) * inv_scales_t[None, :]
        fl = torch.full((len(x), 1), floor_amp, dtype=torch.float64, device=x.device)
        return torch.cat((d_v, fl), dim=1)

    _sync_cuda(device)
    tm0 = perf_counter()
    # Reuse cheap model-independent Independence(ref, anchor) proposal (no 850k scan!).
    prop = cached_proposal if cached_proposal is not None else Independence(ref, anchor)
    gen_mh = torch.Generator(device=device).manual_seed(stream_seed({**seed_tag, "role": "A_mh"}))
    rows_c, moved, attempts = chains(
        _guide_amp,
        prop,
        count=n_chains,
        burn=burn_in,
        samples=samples_per_chain,
        thin=thin,
        generator=gen_mh,
    )
    _sync_cuda(device)
    t_mh = perf_counter() - tm0

    ta0 = perf_counter()
    n_ext = m_z + k_net
    s_groups = np.zeros((n_chains, n_ext, n_ext), dtype=np.float64)
    k_c_groups = np.zeros((n_chains, n_ext, n_ext), dtype=np.float64)
    n_unique_total = 0

    for ci in range(n_chains):
        xc = rows_c[ci]
        # Merge duplicate rows within chain to avoid redundant Hamiltonian actions!
        xu, counts = torch.unique(xc, dim=0, return_counts=True)
        n_unique_total += int(len(xu))
        z_v = anchor.lookup(ref.space, xu).to(torch.float64)
        f_v = q_fam.amplitude(xu, log_scale=ls[None, :]).real.to(torch.float64)
        r_v = f_v - z_v @ L_t
        d_v = torch.cat((z_v, r_v), dim=1)

        hz, _ = anchor_cache.evaluate(
            H, anchor.keys, anchor.values, xu, chunk_size=min(256, chunk_size)
        )
        hz = hz.to(torch.float64)
        gen_act = torch.Generator(device=device).manual_seed(
            stream_seed({**seed_tag, "role": "A_act", "chain": ci})
        )
        hf = apply_operator(
            H,
            q_fam,
            xu,
            log_scale=ls[None, :],
            method=action_method,
            threshold=threshold,
            n_draws=weak_draws,
            generator=gen_act,
            chunk_size=chunk_size,
        ).real.to(torch.float64)
        hr = hf - hz @ L_t
        hd_c = torch.cat((hz, hr), dim=1) - center_Eh * d_v

        g_h = ((d_v * inv_scales_t[None, :]).square().sum(dim=-1) + floor_amp**2).clamp_min(1e-300)
        w = counts.to(torch.float64) / (float(len(xc)) * g_h)
        s_groups[ci] = (d_v.T @ (w[:, None] * d_v)).cpu().numpy()
        k_c_groups[ci] = (d_v.T @ (w[:, None] * hd_c)).cpu().numpy()

    _sync_cuda(device)
    t_act = perf_counter() - ta0

    s_mean = s_groups.mean(axis=0)
    k_c_mean = k_c_groups.mean(axis=0)

    try:
        sol = solve_full_vnwo_ritz_from_moments(
            blocks,
            couplings["S_ZF"],
            couplings["K_TF"],
            couplings["L_Z"],
            s_mean,
            k_c_mean,
            center_Eh,
            n_roots=n_roots,
            rank_relative_eig=rank_relative_eig,
            U_TF=couplings["U_TF"] if include_comoment else None,
        )
    except ValueError as exc:
        sol = {
            "status": "unresolved",
            "reason": str(exc),
            "neural_rank": 0,
            "energies_Eh": np.full(n_roots, np.nan),
            "guard_Eh": float("nan"),
            "guard_gap_mEh": float("nan"),
            "D_T": b0["D_T"],
            "D_Z": b0["D_Z"],
            "W": np.zeros((k_net, n_roots), dtype=np.float64),
            "C_orth": None,
            "S_full": None,
            "K_full": None,
            "external_mass_per_root": [0.0] * n_roots,
            "external_mass_total": 0.0,
            "external_mass_exc_mean": 0.0,
            "wave_op_sigma_min_A": float("nan"),
        }

    # Check anti-Hermitian defect of raw exterior K_c before symmetrization
    asym = float(np.max(np.abs(k_c_mean - k_c_mean.T)))
    sol["L_Z"] = couplings["L_Z"]
    sol["U_TF"] = couplings["U_TF"]
    sol["S_ZF"] = couplings["S_ZF"]
    sol["K_TF"] = couplings["K_TF"]
    sol["r_scales"] = couplings["r_scales"].tolist()
    sol["r_support_norms"] = couplings["r_support_norms"].tolist()
    sol["r_pilot_norms"] = couplings["r_pilot_norms"].tolist()
    sol["s_groups"] = s_groups
    sol["k_c_groups"] = k_c_groups
    sol["center_Eh"] = center_Eh
    sol["anti_hermitian_max_abs"] = asym
    sol["accept_local"] = float(moved[0].sum() / max(attempts[0] * n_chains, 1))
    sol["accept_global"] = float(moved[1].sum() / max(attempts[1] * n_chains, 1))
    sol["unique_ratio"] = float(n_unique_total / max(n_chains * samples_per_chain, 1))
    sol["timing"] = {
        "total_s": perf_counter() - t_all0,
        "sparse_s": couplings["sparse_s"],
        "pilot_s": couplings["pilot_s"],
        "mh_s": t_mh,
        "action_s": t_act,
    }
    if isinstance(sol.get("energies_Eh"), np.ndarray):
        sol["energies_Eh"] = sol["energies_Eh"].tolist()
    return sol


@dataclass
class VNWOGuideSpec:
    """Frozen guide definition for one macro-block of G sampling (Sec 3.3)."""

    kind: str  # "G0", "G1", "G1_table", or "bare_F"
    weights: dict[str, float]
    # Frozen linear whitening transforms & scales:
    x_whitening: torch.Tensor | None  # [m, m] so X_w = X @ x_whitening has unit norm per col
    r_transform: torch.Tensor | None  # [k, r_eff] mapping R -> orthonormal R_w
    z_inv_scales: torch.Tensor | None  # [m_z]
    L_Z: torch.Tensor | None  # [m_z, k]
    a_scale: float = 1.0  # frozen pilot estimate of sum_y a(y)
    # Optional exact anchor reference state for G1 row-wise residual r_0(x)
    b0_D_T: torch.Tensor | None = None
    b0_D_Z: torch.Tensor | None = None
    b0_energies: torch.Tensor | None = None
    # Optional frozen sparse table for G1_table
    g1_table_keys: torch.Tensor | None = None
    g1_table_vals: torch.Tensor | None = None
    uniform_floor_per_row: float = 0.0  # w_u / D_sector
    f_whitening: torch.Tensor | None = None  # for bare_F warm-up


class VNWOMixtureSampler:
    """Resumable full-support mixture MH sampler for vNWO G micro-steps (Sec 3.3).

    Maintains persistent chain positions and RNG state across micro-steps, with full
    ``state_dict()`` / ``load_state_dict()`` for bit-exact segmented resume.
    """

    def __init__(
        self,
        ref: NWOReference,
        anchor: NWOAnalyticAnchor,
        proposal: Independence,
        *,
        n_chains: int = 16,
        device: torch.device,
        seed: int,
    ) -> None:
        self.ref = ref
        self.anchor = anchor
        self.proposal = proposal
        self.n_chains = int(n_chains)
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.positions: torch.Tensor | None = None
        self.step_counter: int = 0
        self.guide_version: int = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "positions": self.positions.detach().cpu().clone()
            if self.positions is not None
            else None,
            "step_counter": self.step_counter,
            "guide_version": self.guide_version,
            "gen_state": self.gen.get_state().cpu().clone(),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        pos = st.get("positions")
        self.positions = (
            pos.to(device=self.device, dtype=torch.int64).clone() if pos is not None else None
        )
        self.step_counter = int(st.get("step_counter", 0))
        self.guide_version = int(st.get("guide_version", 0))
        self.gen.set_state(st["gen_state"].to(dtype=torch.uint8, device="cpu"))

    @torch.no_grad()
    def sample(
        self,
        target_density_fn: Any,
        *,
        samples_per_chain: int = 32,
        burn_in: int = 0,
        thin: int = 2,
        reinit: bool = False,
    ) -> dict[str, Any]:
        """Advance persistent MH chains under ``target_density_fn(x) -> h(x) > 0``.

        Returns unique configurations ``rows`` [n_u, L], merged weights ``w_j = n_j / h(x_j)``,
        counts, raw ``h(x_j)``, acceptance rates, and ESS/unique diagnostics.
        """
        if reinit or self.positions is None:
            x = self.proposal.draw(self.n_chains, self.gen)
            hx = target_density_fn(x).clamp_min(1e-300)
            logp = hx.log()
            for _ in range(32):
                if torch.isfinite(logp).all():
                    break
                bad = ~torch.isfinite(logp)
                x = torch.where(bad[:, None], self.proposal.draw(self.n_chains, self.gen), x)
                logp = target_density_fn(x).clamp_min(1e-300).log()
        else:
            x = self.positions
            logp = target_density_fn(x).clamp_min(1e-300).log()

        cycle = (0, 1, 2, 3, 1, 0, 2, 1, 3, 2)
        n_steps = int(burn_in) + int(samples_per_chain) * int(thin)
        n_global = (n_steps + 4) // 5 + 2
        pool = iter(self.proposal.draw(n_global * self.n_chains, self.gen).split(self.n_chains))

        states = []
        moved_loc = 0
        moved_glb = 0
        att_loc = 0
        att_glb = 0

        for step in range(n_steps):
            kind = cycle[(self.step_counter + step) % len(cycle)]
            if kind:
                y = local_move(x, kind, self.gen)
                hastings = 0.0
            else:
                y = next(pool)
                hastings = self.proposal.log_prob(x) - self.proposal.log_prob(y)
            logy = target_density_fn(y).clamp_min(1e-300).log()
            u = torch.rand(
                self.n_chains, device=self.device, dtype=torch.float64, generator=self.gen
            )
            switch = u.log() < (logy - logp + hastings)
            if step >= burn_in:
                did_move = int((switch & (y != x).any(dim=1)).sum().item())
                if kind:
                    moved_loc += did_move
                    att_loc += self.n_chains
                else:
                    moved_glb += did_move
                    att_glb += self.n_chains
            x = torch.where(switch[:, None], y, x)
            logp = torch.where(switch, logy, logp)
            if step >= burn_in and (step + 1 - burn_in) % thin == 0:
                states.append(x)

        self.positions = x
        self.step_counter += n_steps

        all_rows = torch.cat(states, dim=0)  # [n_chains * samples_per_chain, L]
        n_total = len(all_rows)
        uniq, counts = torch.unique(all_rows, dim=0, return_counts=True, sorted=True)
        h_vals = target_density_fn(uniq).clamp_min(1e-300)
        weights = counts.to(torch.float64) / (float(n_total) * h_vals)

        return {
            "rows": uniq,
            "counts": counts,
            "weights": weights,
            "h_vals": h_vals,
            "n_draws": n_total,
            "n_unique": len(uniq),
            "unique_ratio": float(len(uniq) / max(n_total, 1)),
            "accept_local": float(moved_loc / max(att_loc, 1)),
            "accept_global": float(moved_glb / max(att_glb, 1)),
        }


@torch.no_grad()
def build_vnwo_guide(
    state: VNWODeployState,
    ref: NWOReference,
    anchor: NWOAnalyticAnchor,
    blocks: dict[str, np.ndarray],
    a_result: dict[str, Any],
    *,
    kind: str = "G0",
    H: Any = None,
    anchor_cache: AnchorActionCache | None = None,
    pilot_seed_tag: dict[str, Any] | None = None,
    pilot_outer: int = 2048,
    chunk_size: int = 1024,
) -> tuple[VNWOGuideSpec, Any]:
    """Construct frozen guide target ``h(x) > 0`` for a macro-block (G0, G1, or bare_F)."""
    dev = ref.device
    dim = float(ref.space.index.dimension)
    m = state.n_roots

    if kind == "bare_F":
        assert state.model is not None
        ls = state.log_scales.to(dev, dtype=torch.float64) if state.log_scales is not None else None
        # Pilot Gram of bare F for whitening q_F
        tag = {**(pilot_seed_tag or {}), "role": "bare_F_guide_pilot"}
        gen_p = torch.Generator(device="cpu").manual_seed(stream_seed(tag))
        x_p, w_p = draw_fixed_quota_full_support_panel(
            ref, anchor, int(pilot_outer), gen_p, dev, anchor_fraction=0.50
        )
        f_p = _evaluate_model_amplitudes(
            state.model, x_p, ls[None, :] if ls is not None else 0.0
        ).real.to(torch.float64)
        gram_f = f_p.T @ (w_p[:, None] * f_p)
        gram_f = 0.5 * (gram_f + gram_f.T)
        ev, vec = torch.linalg.eigh(gram_f)
        keep = ev > 1e-10 * ev[-1].clamp_min(1e-30)
        f_wh = vec[:, keep] / ev[keep].sqrt()[None, :]
        r_f = max(int(keep.sum().item()), 1)
        u_floor = 0.01 / dim

        def _h_bare_f(x: torch.Tensor) -> torch.Tensor:
            fv = _evaluate_model_amplitudes(
                state.model, x, ls[None, :] if ls is not None else 0.0
            ).real.to(torch.float64)
            qf = (fv @ f_wh).square().sum(dim=-1) / float(r_f)
            return 0.99 * qf + u_floor

        spec = VNWOGuideSpec(
            kind="bare_F",
            weights={"F": 0.99, "uniform": 0.01},
            x_whitening=None,
            r_transform=None,
            z_inv_scales=None,
            L_Z=None,
            uniform_floor_per_row=u_floor,
            f_whitening=f_wh,
        )
        return spec, _h_bare_f

    # G0 or G1 from most recent A result
    S_ZZ = np.asarray(blocks["S_ZZ"], dtype=np.float64)
    z_inv = torch.tensor(
        1.0 / np.sqrt(np.maximum(np.diag(S_ZZ), 1e-30)), dtype=torch.float64, device=dev
    )
    L_Z = torch.tensor(a_result["L_Z"], dtype=torch.float64, device=dev)
    m_z = anchor.n_roots

    # Extract R whitening transform from A's S_full
    S_full = a_result.get("S_full")
    p = ref.p
    r_transform: torch.Tensor | None = None
    if S_full is not None and a_result.get("neural_rank", 0) > 0:
        S_rr = np.asarray(S_full[p + m_z :, p + m_z :], dtype=np.float64)
        S_rr = 0.5 * (S_rr + S_rr.T)
        diag_r = np.diag(S_rr)
        act = diag_r > 1e-30
        if bool(act.any()):
            idx = np.nonzero(act)[0]
            inv_sr = 1.0 / np.sqrt(diag_r[idx])
            C_rr = S_rr[np.ix_(idx, idx)] * np.outer(inv_sr, inv_sr)
            ev_r, vec_r = np.linalg.eigh(0.5 * (C_rr + C_rr.T))
            keep = ev_r > 1e-10 * max(float(ev_r[-1]), 1e-30)
            if bool(keep.any()):
                qr_np = np.zeros((S_rr.shape[0], int(keep.sum())), dtype=np.float64)
                qr_np[idx, :] = (vec_r[:, keep] / np.sqrt(ev_r[keep])[None, :]) * inv_sr[:, None]
                r_transform = torch.tensor(qr_np, dtype=torch.float64, device=dev)

    # X is already S-orthonormal from A (C^T S C = I_m), so x_whitening = I_m
    x_wh = torch.eye(m, dtype=torch.float64, device=dev)
    q_fam = QProjectedFamily(state.model, ref) if state.model is not None else None
    ls = state.log_scales.to(dev, dtype=torch.float64) if state.log_scales is not None else None

    if kind == "G0" or r_transform is None:
        w_dict = {
            "X": 0.60,
            "R": 0.30 if r_transform is not None else 0.0,
            "Z": 0.09 if r_transform is not None else 0.39,
            "uniform": 0.01,
        }
        u_floor = w_dict["uniform"] / dim
        r_rank = float(r_transform.shape[1]) if r_transform is not None else 1.0

        def _h_g0(x: torch.Tensor) -> torch.Tensor:
            xv = evaluate_vnwo_state(state, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
            qx = (xv @ x_wh).square().sum(dim=-1) / float(m)
            zv = anchor.lookup(ref.space, x).to(torch.float64)
            qz = (zv * z_inv[None, :]).square().mean(dim=-1)
            val = w_dict["X"] * qx + w_dict["Z"] * qz + u_floor
            if r_transform is not None and q_fam is not None:
                fv = q_fam.amplitude(x, log_scale=ls[None, :] if ls is not None else None).real.to(
                    torch.float64
                )
                rv = fv - zv @ L_Z
                qr = (rv @ r_transform).square().sum(dim=-1) / r_rank
                val = val + w_dict["R"] * qr
            return val

        spec = VNWOGuideSpec(
            kind="G0",
            weights=w_dict,
            x_whitening=x_wh,
            r_transform=r_transform,
            z_inv_scales=z_inv,
            L_Z=L_Z,
            uniform_floor_per_row=u_floor,
        )
        return spec, _h_g0

    # G1: 0.40 q_X + 0.15 q_R + 0.44 q_a + 0.01 u
    # where a(x) = sqrt(q_R(x)) * ||r_0(x)||_2, r_0 = H X_0 - X_0 E^0.
    assert H is not None and anchor_cache is not None
    b0 = exact_b0_ritz(blocks, m)
    b0_dt = torch.tensor(b0["D_T"], dtype=torch.float64, device=dev)
    b0_dz = torch.tensor(b0["D_Z"], dtype=torch.float64, device=dev)
    b0_e = torch.tensor(b0["energies_Eh"], dtype=torch.float64, device=dev)
    r_rank = float(r_transform.shape[1])

    def _raw_a(x: torch.Tensor) -> torch.Tensor:
        zv = anchor.lookup(ref.space, x).to(torch.float64)
        fv = q_fam.amplitude(x, log_scale=ls[None, :] if ls is not None else None).real.to(
            torch.float64
        )
        rv = fv - zv @ L_Z
        qr = (rv @ r_transform).square().sum(dim=-1) / r_rank
        tv = ref.lookup_T(x).to(torch.float64)
        x0 = tv @ b0_dt + zv @ b0_dz
        ht = ref.lookup_HT(x).to(torch.float64)
        hz, _ = anchor_cache.evaluate(
            H, anchor.keys, anchor.values, x, chunk_size=min(256, chunk_size)
        )
        hz = hz.to(torch.float64)
        hx0 = ht @ b0_dt + hz @ b0_dz
        r0_norm = (hx0 - x0 * b0_e[None, :]).norm(dim=-1)
        return torch.sqrt(qr.clamp_min(0.0)) * r0_norm

    # Pilot estimate of sum_y a(y)
    tag = {**(pilot_seed_tag or {}), "role": "G1_a_pilot"}
    gen_p = torch.Generator(device="cpu").manual_seed(stream_seed(tag))
    x_p, w_p = draw_fixed_quota_full_support_panel(
        ref, anchor, int(pilot_outer), gen_p, dev, anchor_fraction=0.60
    )
    a_p = _raw_a(x_p)
    a_sum = float((w_p * a_p).sum().item())
    if not np.isfinite(a_sum) or a_sum <= 1e-14:
        # Fallback to G0 per Sec 3.3 when a is identically zero
        return build_vnwo_guide(
            state, ref, anchor, blocks, a_result, kind="G0", chunk_size=chunk_size
        )

    w_dict = {"X": 0.40, "R": 0.15, "a": 0.44, "uniform": 0.01}
    u_floor = w_dict["uniform"] / dim

    if kind == "G1_table":
        # Frozen sparse table on pilot-discovered keys (explicitly 0 outside table, positive floor intact)
        keys_p = ref.space.index.rank(x_p)
        keys_sorted, order = keys_p.sort()
        vals_sorted = (a_p[order] / a_sum).contiguous()

        def _h_g1_table(x: torch.Tensor) -> torch.Tensor:
            xv = evaluate_vnwo_state(state, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
            qx = (xv @ x_wh).square().sum(dim=-1) / float(m)
            zv = anchor.lookup(ref.space, x).to(torch.float64)
            fv = q_fam.amplitude(x, log_scale=ls[None, :] if ls is not None else None).real.to(
                torch.float64
            )
            rv = fv - zv @ L_Z
            qr = (rv @ r_transform).square().sum(dim=-1) / r_rank
            ids = ref.space.index.rank(x)
            pos = torch.searchsorted(keys_sorted, ids).clamp_max(len(keys_sorted) - 1)
            qa = torch.where(keys_sorted[pos] == ids, vals_sorted[pos], 0.0)
            return w_dict["X"] * qx + w_dict["R"] * qr + w_dict["a"] * qa + u_floor

        spec = VNWOGuideSpec(
            kind="G1_table",
            weights=w_dict,
            x_whitening=x_wh,
            r_transform=r_transform,
            z_inv_scales=z_inv,
            L_Z=L_Z,
            a_scale=a_sum,
            g1_table_keys=keys_sorted,
            g1_table_vals=vals_sorted,
            uniform_floor_per_row=u_floor,
        )
        return spec, _h_g1_table

    # Exact row-wise G1
    def _h_g1(x: torch.Tensor) -> torch.Tensor:
        xv = evaluate_vnwo_state(state, ref, anchor, x, chunk_size=chunk_size).to(torch.float64)
        qx = (xv @ x_wh).square().sum(dim=-1) / float(m)
        zv = anchor.lookup(ref.space, x).to(torch.float64)
        fv = q_fam.amplitude(x, log_scale=ls[None, :] if ls is not None else None).real.to(
            torch.float64
        )
        rv = fv - zv @ L_Z
        qr = (rv @ r_transform).square().sum(dim=-1) / r_rank
        qa = _raw_a(x) / a_sum
        return w_dict["X"] * qx + w_dict["R"] * qr + w_dict["a"] * qa + u_floor

    spec = VNWOGuideSpec(
        kind="G1",
        weights=w_dict,
        x_whitening=x_wh,
        r_transform=r_transform,
        z_inv_scales=z_inv,
        L_Z=L_Z,
        a_scale=a_sum,
        b0_D_T=b0_dt,
        b0_D_Z=b0_dz,
        b0_energies=b0_e,
        uniform_floor_per_row=u_floor,
    )
    return spec, _h_g1
