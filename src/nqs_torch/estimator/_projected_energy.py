"""Sector-weight and projected energy estimates for frozen states."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from nqs_torch.local_energy import apply_operator

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _sample_defensive_mh,
)
from ._lanczos_state import _eval_single_amp


@torch.no_grad()
def projected_energy_diagnostic(
    H: Any,
    projected: nn.Module,
    *,
    commuting: bool = False,
    exact: bool = True,
    n_centers: int = 2048,
    n_groups: int = 16,
    n_chains: int = 16,
    n_discard: int = 128,
    thin: int = 4,
    alpha: float = 0.80,
    seed: int = 0,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Optional §6.2 energy & sector-weight diagnostic for :class:`SymmetryProjected`.

    Always computes sector weight ``w_chi = <Pf|Pf>/<f|f>`` and physical energy ``E_chi``.
    Uses the single-action shortcut ``<Pf|Hf>/<Pf|Pf>`` ONLY when ``commuting=True`` is
    explicitly declared by the caller, and cross-checks against ``<Pf|f>``.
    Returns ``status="zero_sector_weight"`` when ``<Pf|Pf> == 0``.
    """
    space = H.space
    dev = torch.device("cpu")
    for t in (*projected.parameters(), *projected.buffers()):
        dev = t.device
        break
    base_mod = getattr(projected, "model", None)

    if exact:
        dim = int(space.index.dimension)
        if dim > 100000:
            raise RuntimeError(f"exact projected_energy_diagnostic forbidden on dim={dim}")
        all_x = space.index.unrank(torch.arange(dim, dtype=torch.int64, device=dev))
        pf = _eval_single_amp(projected, all_x)
        pf_norm2 = float((pf.conj() * pf).real.sum().item())
        f_norm2 = (
            float((_eval_single_amp(base_mod, all_x).abs().square()).sum().item())
            if base_mod is not None
            else float("nan")
        )
        w_chi = pf_norm2 / f_norm2 if (np.isfinite(f_norm2) and f_norm2 > 0.0) else float("nan")
        if pf_norm2 <= 1e-24 * max(f_norm2, 1.0):
            return {
                "status": "zero_sector_weight",
                "w_chi": 0.0,
                "energy_Eh": float("nan"),
                "commuting_shortcut": bool(commuting),
            }
        if commuting and base_mod is not None:
            hf = apply_operator(H, base_mod, all_x, method="exact", chunk_size=chunk_size)
            if hf.ndim == 2 and hf.shape[1] == 1:
                hf = hf[:, 0]
            num = torch.vdot(
                pf.to(torch.promote_types(pf.dtype, hf.dtype)),
                hf.to(torch.promote_types(pf.dtype, hf.dtype)),
            )
            f_v = _eval_single_amp(base_mod, all_x)
            cross_den = torch.vdot(
                pf.to(torch.promote_types(pf.dtype, f_v.dtype)),
                f_v.to(torch.promote_types(pf.dtype, f_v.dtype)),
            )
            return {
                "status": "ok",
                "w_chi": w_chi,
                "energy_Eh": float(num.real.item() / pf_norm2),
                "imag_energy_Eh": float(num.imag.item() / pf_norm2) if num.is_complex() else 0.0,
                "cross_den_diff": float(
                    abs(cross_den.real.item() - pf_norm2) / max(pf_norm2, 1e-300)
                ),
                "commuting_shortcut": True,
            }
        h_pf = apply_operator(H, projected, all_x, method="exact", chunk_size=chunk_size)
        if h_pf.ndim == 2 and h_pf.shape[1] == 1:
            h_pf = h_pf[:, 0]
        tdt = torch.promote_types(pf.dtype, h_pf.dtype)
        num = torch.vdot(pf.to(tdt), h_pf.to(tdt))
        return {
            "status": "ok",
            "w_chi": w_chi,
            "energy_Eh": float(num.real.item() / pf_norm2),
            "imag_energy_Eh": float(num.imag.item() / pf_norm2) if num.is_complex() else 0.0,
            "commuting_shortcut": False,
        }

    # MC full-support defensive diagnostic (never uses bare Born alone!)
    prior = _DefensiveFermionPrior(space, core_rows=None, core_keys=None, ref_row=None, device=dev)
    per_group = max(16, n_centers // max(n_groups, 1))
    nc_g = min(max(2, n_chains), max(2, per_group // 4)) if per_group >= 8 else max(1, per_group)
    x_pil = prior.sample(
        min(512, max(128, per_group)), _make_gen(dev, _derive_seed(seed, "sym_pil"))
    )
    pi_pil = prior.prob(x_pil).clamp_min(1e-300)
    sq_p = _eval_single_amp(projected, x_pil).abs().square().to(torch.float64)
    tau_p = float((sq_p / pi_pil).mean().item())
    tau_p = tau_p if (tau_p > 0.0 and np.isfinite(tau_p)) else 1.0

    def _dens(xq: torch.Tensor) -> torch.Tensor:
        return _eval_single_amp(projected, xq).abs().square().to(torch.float64) / tau_p

    g_num, g_den, g_fden = np.zeros(n_groups), np.zeros(n_groups), np.zeros(n_groups)
    g_imag = np.zeros(n_groups)
    for g_idx in range(n_groups):
        ux, cnt, sv, _, _ = _sample_defensive_mh(
            prior,
            _dens,
            n_samples=per_group,
            n_chains=nc_g,
            n_discard=n_discard,
            thin=thin,
            alpha=alpha,
            gen=_make_gen(dev, _derive_seed(seed, "sym_mh", g_idx)),
        )
        w = cnt.to(torch.float64) / sv.clamp_min(1e-300)
        pf = _eval_single_amp(projected, ux)
        g_den[g_idx] = float((w * pf.abs().square().to(torch.float64)).sum().item())
        if base_mod is not None:
            fv = _eval_single_amp(base_mod, ux)
            g_fden[g_idx] = float((w * fv.abs().square().to(torch.float64)).sum().item())
        target_mod = base_mod if (commuting and base_mod is not None) else projected
        h_v = apply_operator(H, target_mod, ux, method="exact", chunk_size=chunk_size)
        if h_v.ndim == 2 and h_v.shape[1] == 1:
            h_v = h_v[:, 0]
        tdt = torch.promote_types(pf.dtype, h_v.dtype)
        prod = pf.to(tdt).conj() * h_v.to(tdt)
        g_num[g_idx] = float((w * prod.real.to(torch.float64)).sum().item())
        g_imag[g_idx] = float((w * prod.imag.to(torch.float64)).sum().item())

    tot_d = float(g_den.sum())
    tot_f = float(g_fden.sum())
    if tot_d <= 1e-24 * max(tot_f, 1.0):
        return {"status": "zero_sector_weight", "w_chi": 0.0, "energy_Eh": float("nan")}
    fac = (n_groups - 1.0) / float(n_groups)
    e_val = float(g_num.sum() / tot_d)
    jk = (g_num.sum() - g_num) / np.maximum(tot_d - g_den, 1e-300)
    se_mEh = float(1000.0 * np.sqrt(fac * np.sum((jk - jk.mean()) ** 2)))
    return {
        "status": "ok",
        "w_chi": float(tot_d / tot_f) if tot_f > 0 else float("nan"),
        "energy_Eh": e_val,
        "se_mEh": se_mEh,
        "imag_energy_Eh": float(g_imag.sum() / tot_d),
        "commuting_shortcut": bool(commuting),
    }
