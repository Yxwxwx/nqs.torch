"""Hamiltonian moments for fitting and evaluating frozen linear combinations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
from torch import nn

from nqs_torch.local_energy._action import ActionMethod, apply_operator
from nqs_torch.models._refinement import (
    RefinedWavefunction,
    _lookup_sorted_keys,
    evaluate_raw_columns,
)

from ._defensive import (
    _DefensiveFermionPrior,
    _derive_seed,
    _make_gen,
    _sample_defensive_mh,
)
from ._sparse_basis import SparseBasis, _evaluate_sparse_action, _reference_block

if TYPE_CHECKING:
    from ._refinement import ModelSpaceRefinement


def _sparse_terms(wf, H, x, chunk_size):
    """Keep the Hamiltonian dtype even when every basis coefficient is real."""
    for rows, keys, values, coef in (
        (wf.ref_rows, wf.ref_keys, wf.ref_values, wf.coef_ref),
        (wf.anchor_rows, wf.anchor_keys, wf.anchor_values, wf.coef_anchor),
    ):
        if rows is None or keys is None or values is None or coef is None:
            continue
        basis = SparseBasis(wf.space, rows.to(x.device), keys.to(x.device), values.to(x.device))
        yield _evaluate_sparse_action(
            H, basis, basis.values @ coef.to(x.device), x, chunk_size=min(512, chunk_size)
        )


def _network_terms(wf, H, x, *, method, threshold, n_draws, generator, chunk_size):
    """Apply H to the network and any additional columns using a single random stream."""

    def action(mod, scales):
        acts = apply_operator(
            H,
            mod,
            x,
            log_scale=0.0 if scales is None else scales.to(x.device),
            method=method,
            threshold=threshold,
            n_draws=n_draws,
            generator=generator,
            chunk_size=chunk_size,
        )
        return acts[:, None] if acts.ndim == 1 else acts

    if wf.has_network:
        yield action(wf.network, wf.network_log_scales), wf.coef_network
    if wf.has_extra:
        offset = 0
        columns = []
        for mod in wf.extra_modules:
            count = int(getattr(mod, "n_states", 1))
            scales = wf.extra_log_scales
            columns.append(action(mod, None if scales is None else scales[offset : offset + count]))
            offset += count
        yield torch.cat(columns, dim=1), wf.coef_extra


def _refined_actions(wf, H, x, *, method, threshold, n_draws, streams, chunk_size):
    X = wf.amplitude_matrix(x)
    exact = torch.zeros_like(X)
    if not len(x):
        return X, [exact.clone() for _ in streams]
    for term in _sparse_terms(wf, H, x, chunk_size):
        exact = exact + term

    estimates = []
    reuse = len(streams) > 1 and (method == "exact" or threshold == 0.0)
    for stream in streams:
        if reuse and estimates:
            estimates.append(estimates[0].clone())
            continue
        value = exact
        for action, coef in _network_terms(
            wf,
            H,
            x,
            method="exact" if reuse else method,
            threshold=threshold,
            n_draws=n_draws,
            generator=stream,
            chunk_size=chunk_size,
        ):
            dtype = torch.promote_types(value.dtype, torch.promote_types(action.dtype, coef.dtype))
            value = value + action.to(dtype) @ coef.to(device=x.device, dtype=dtype)
        estimates.append(value)
    return X, estimates


@torch.no_grad()
def _evaluate_refined_action(
    wf: RefinedWavefunction,
    H: Any,
    x: torch.Tensor,
    *,
    method: ActionMethod,
    threshold: float,
    n_draws: int,
    generator: torch.Generator | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(X(x), (HX)(x))`` of shape ``[B, n_roots]`` for a frozen :class:`RefinedWavefunction`."""
    values, (action,) = _refined_actions(
        wf,
        H,
        x,
        method=method,
        threshold=threshold,
        n_draws=n_draws,
        streams=(generator,),
        chunk_size=chunk_size,
    )
    return values, action


@torch.no_grad()
def _evaluate_refined_action_pair(
    wf: RefinedWavefunction,
    H: Any,
    x: torch.Tensor,
    *,
    method: ActionMethod,
    threshold: float,
    n_draws: int,
    gen_a: torch.Generator | None,
    gen_b: torch.Generator | None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(X, HX_a, HX_b)`` with shared deterministic terms and two independent weak replicas."""
    values, (first, second) = _refined_actions(
        wf,
        H,
        x,
        method=method,
        threshold=threshold,
        n_draws=n_draws,
        streams=(gen_a, gen_b),
        chunk_size=chunk_size,
    )
    return values, first, second


@torch.no_grad()
def _assemble_exact_moments(
    refiner: ModelSpaceRefinement,
    *,
    ref_sparse: SparseBasis | None,
    anc_sparse: SparseBasis | None,
    frozen_net: nn.Module,
    net_log_scales: torch.Tensor,
    extra_mods: Sequence[nn.Module] = (),
    extra_log_scales: torch.Tensor | None = None,
    extra_anc_mods: Sequence[nn.Module] = (),
    extra_anc_log_scales: torch.Tensor | None = None,
    c_shift: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, slice]]:
    """Small-space exact full-sector ``S = B^H B`` and ``K_c = B^H (H - cI) B``."""
    dim = int(refiner.space.index.dimension)
    rows = refiner.space.index.unrank(torch.arange(dim, dtype=torch.int64, device=device))

    b_parts: list[torch.Tensor] = []
    hb_parts: list[torch.Tensor] = []
    slices: dict[str, slice] = {}
    col = 0

    if ref_sparse is not None and ref_sparse.n_cols > 0:
        rb = ref_sparse.to(device)
        b_r, _ = rb.lookup(rows)
        hb_r = _evaluate_sparse_action(
            refiner.H, rb, rb.values, rows, chunk_size=min(512, refiner.chunk_size)
        )
        b_parts.append(b_r)
        hb_parts.append(hb_r)
        slices["ref"] = slice(col, col + rb.n_cols)
        col += rb.n_cols

    if anc_sparse is not None and anc_sparse.n_cols > 0:
        ab = anc_sparse.to(device)
        b_a, _ = ab.lookup(rows)
        hb_a = _evaluate_sparse_action(
            refiner.H, ab, ab.values, rows, chunk_size=min(512, refiner.chunk_size)
        )
        b_parts.append(b_a)
        hb_parts.append(hb_a)
        slices["anchor"] = slice(col, col + ab.n_cols)
        col += ab.n_cols

    for sl_key, m_list, ls_vec in (
        ("extra", extra_mods, extra_log_scales),
        ("extra_anchor", extra_anc_mods, extra_anc_log_scales),
    ):
        if m_list:
            ecols, hecols = [], []
            off = 0
            for m in m_list:
                km = int(getattr(m, "n_states", 1))
                ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                ecols.append(evaluate_raw_columns(m, rows, ls_m, chunk_size=refiner.chunk_size))
                hm = apply_operator(
                    refiner.H,
                    m,
                    rows,
                    log_scale=ls_m,
                    method="exact",
                    chunk_size=refiner.chunk_size,
                )
                hecols.append(hm.unsqueeze(1) if hm.ndim == 1 else hm)
                off += km
            b_e = torch.cat(ecols, dim=1)
            hb_e = torch.cat(hecols, dim=1)
            b_parts.append(b_e)
            hb_parts.append(hb_e)
            slices[sl_key] = slice(col, col + b_e.shape[1])
            col += b_e.shape[1]

    f_all = evaluate_raw_columns(frozen_net, rows, net_log_scales, chunk_size=refiner.chunk_size)
    hf_all = apply_operator(
        refiner.H,
        frozen_net,
        rows,
        log_scale=net_log_scales,
        method="exact",
        chunk_size=refiner.chunk_size,
    )
    if hf_all.ndim == 1:
        hf_all = hf_all.unsqueeze(1)
    b_parts.append(f_all)
    hb_parts.append(hf_all)
    slices["net"] = slice(col, col + f_all.shape[1])

    work_dtype = b_parts[0].dtype
    for t in (*b_parts[1:], *hb_parts):
        work_dtype = torch.promote_types(work_dtype, t.dtype)
    B = torch.cat([t.to(work_dtype) for t in b_parts], dim=1)
    HB = torch.cat([t.to(work_dtype) for t in hb_parts], dim=1)
    S = (B.mH @ B).detach().cpu().numpy()
    K_c = (B.mH @ (HB - c_shift * B)).detach().cpu().numpy()
    return S, K_c, slices


@torch.no_grad()
def _assemble_mc_moments_a(
    refiner: ModelSpaceRefinement,
    *,
    ref_sparse: SparseBasis | None,
    anc_sparse: SparseBasis | None,
    frozen_net: nn.Module,
    net_log_scales: torch.Tensor,
    extra_mods: Sequence[nn.Module] = (),
    extra_log_scales: torch.Tensor | None = None,
    extra_anc_mods: Sequence[nn.Module] = (),
    extra_anc_log_scales: torch.Tensor | None = None,
    prior: _DefensiveFermionPrior,
    h_dd: torch.Tensor | None = None,
    c_shift: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, slice], dict[str, Any]]:
    """Assemble joint MC moments ``(S, K_c)`` on panel A using exact DD + source-side DO + outer OO."""
    # Calibrate proposal scale tau = E_pi[|f|^2 / pi] ~ Z_f on an independent pilot
    # so that alpha * (|f|^2 / tau) and (1 - alpha) * pi remain balanced.
    gen_p = _make_gen(device, _derive_seed(seed, "a_pilot"))
    x_pil = prior.sample(min(512, max(128, refiner.n_centers_a // 2)), gen_p)
    pi_pil = prior.prob(x_pil).clamp_min(1e-300)
    f_pil = evaluate_raw_columns(frozen_net, x_pil, net_log_scales, chunk_size=refiner.chunk_size)
    sq_pil = (f_pil.abs().square().mean(dim=1)).to(torch.float64)
    tau = float((sq_pil / pi_pil).mean().item())
    tau = tau if (tau > 0.0 and np.isfinite(tau)) else 1.0

    # Check if normalized single-state autoregressive model -> direct exact mixture (rho = 1)
    is_ar = (
        not hasattr(frozen_net, "n_states")
        and callable(getattr(frozen_net, "conditional_log_probs", None))
        and bool((net_log_scales == 0).all().item())
    )
    gen_s = _make_gen(device, _derive_seed(seed, "a_sample"))
    if is_ar:
        from nqs_torch.sampler import AutoregressiveSampler

        n_mod = int(
            (torch.rand(refiner.n_centers_a, device=device, generator=gen_s) < refiner.alpha)
            .sum()
            .item()
        )
        parts = []
        if n_mod > 0:
            ar_b, _ = AutoregressiveSampler(refiner.space).sample(
                frozen_net, n_samples=n_mod, generator=gen_s
            )
            ax = (
                ar_b.configurations.repeat_interleave(ar_b.counts, dim=0)
                if ar_b.counts is not None
                else ar_b.configurations
            )
            parts.append(ax.to(device=device, dtype=torch.int64))
        if refiner.n_centers_a - n_mod > 0:
            parts.append(prior.sample(refiner.n_centers_a - n_mod, gen_s))
        raw = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        uniq_x, counts = torch.unique(raw, dim=0, return_counts=True)
        pi_val = prior.prob(uniq_x)
        f_u = evaluate_raw_columns(
            frozen_net, uniq_x, net_log_scales, chunk_size=refiner.chunk_size
        )
        s_val = (
            refiner.alpha * f_u.abs().square()[:, 0].to(torch.float64)
            + (1.0 - refiner.alpha) * pi_val
        )
        rho_hat = 1.0
    else:

        def _net_density(xq: torch.Tensor) -> torch.Tensor:
            fv = evaluate_raw_columns(frozen_net, xq, net_log_scales, chunk_size=refiner.chunk_size)
            return fv.abs().square().mean(dim=1).to(torch.float64) / tau

        uniq_x, counts, s_val, pi_val, rho_hat = _sample_defensive_mh(
            prior,
            _net_density,
            n_samples=refiner.n_centers_a,
            n_chains=refiner.n_chains,
            n_discard=refiner.n_discard,
            thin=refiner.thin,
            alpha=refiner.alpha,
            gen=gen_s,
        )

    n_tot = float(counts.sum().item())
    w_all = counts.to(torch.float64) / (n_tot * s_val.clamp_min(1e-300))

    # Partition columns: [ref?, anchor?, extra?, extra_anchor?, net]
    n_ref = ref_sparse.n_cols if ref_sparse is not None else 0
    n_anc = anc_sparse.n_cols if anc_sparse is not None else 0
    n_ext = sum(int(getattr(m, "n_states", 1)) for m in extra_mods)
    n_ext_anc = sum(int(getattr(m, "n_states", 1)) for m in extra_anc_mods)
    n_net = int(getattr(frozen_net, "n_states", 1))
    slices: dict[str, slice] = {}
    col = 0
    if n_ref > 0:
        slices["ref"] = slice(col, col + n_ref)
        col += n_ref
    if n_anc > 0:
        slices["anchor"] = slice(col, col + n_anc)
        col += n_anc
    if n_ext > 0:
        slices["extra"] = slice(col, col + n_ext)
        col += n_ext
    if n_ext_anc > 0:
        slices["extra_anchor"] = slice(col, col + n_ext_anc)
        col += n_ext_anc
    slices["net"] = slice(col, col + n_net)
    dim_tot = col + n_net

    # Identify core support D of reference T (exact DD + source-side DO)
    rb = ref_sparse.to(device) if ref_sparse is not None and ref_sparse.n_rows > 0 else None
    if rb is not None:
        x_keys = refiner.space.index.rank(uniq_x)
        in_core, _ = _lookup_sorted_keys(rb.keys, x_keys)
        o_mask = ~in_core
    else:
        o_mask = torch.ones(len(uniq_x), dtype=torch.bool, device=device)

    x_o = uniq_x[o_mask]
    w_o = w_all[o_mask]

    # Evaluate network on core D (if any) and outer O
    f_D = (
        evaluate_raw_columns(frozen_net, rb.rows, net_log_scales, chunk_size=refiner.chunk_size)
        if rb is not None
        else torch.empty((0, n_net), dtype=torch.float64, device=device)
    )
    f_O = (
        evaluate_raw_columns(frozen_net, x_o, net_log_scales, chunk_size=refiner.chunk_size)
        if len(x_o) > 0
        else torch.empty((0, n_net), dtype=f_D.dtype, device=device)
    )
    work_dtype = torch.promote_types(f_D.dtype, f_O.dtype)
    if rb is not None:
        work_dtype = torch.promote_types(work_dtype, rb.dtype)
    if anc_sparse is not None:
        work_dtype = torch.promote_types(work_dtype, anc_sparse.dtype)

    S = torch.zeros((dim_tot, dim_tot), dtype=work_dtype, device=device)
    K_c = torch.zeros((dim_tot, dim_tot), dtype=work_dtype, device=device)

    # 1. Exact DD block on core support of T (scaled by rho_hat)
    Y_D: torch.Tensor | None = None
    if rb is not None:
        if h_dd is None:
            h_dd, _ = _reference_block(refiner.H, rb)
        if h_dd.is_complex() and not work_dtype.is_complex:
            work_dtype = torch.complex128
            S = S.to(work_dtype)
            K_c = K_c.to(work_dtype)
        C_DD = h_dd.to(work_dtype) - c_shift * torch.eye(rb.n_rows, dtype=work_dtype, device=device)
        y_d_cols: list[torch.Tensor] = [rb.values.to(work_dtype)]
        if anc_sparse is not None and n_anc > 0:
            ab = anc_sparse.to(device)
            a_d, _ = ab.lookup(rb.rows)
            y_d_cols.append(a_d.to(work_dtype))
        for m_list, ls_vec in (
            (extra_mods, extra_log_scales),
            (extra_anc_mods, extra_anc_log_scales),
        ):
            if m_list:
                off = 0
                for m in m_list:
                    km = int(getattr(m, "n_states", 1))
                    ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                    em_d = evaluate_raw_columns(m, rb.rows, ls_m, chunk_size=refiner.chunk_size)
                    if em_d.is_complex() and not work_dtype.is_complex:
                        work_dtype = torch.complex128
                        S = S.to(work_dtype)
                        K_c = K_c.to(work_dtype)
                        C_DD = C_DD.to(work_dtype)
                        y_d_cols = [c.to(work_dtype) for c in y_d_cols]
                    y_d_cols.append(em_d.to(work_dtype))
                    off += km
        y_d_cols.append(f_D.to(work_dtype))
        Y_D = torch.cat(y_d_cols, dim=1)
        S = S + rho_hat * (Y_D.mH @ Y_D)
        K_c = K_c + rho_hat * (Y_D.mH @ C_DD @ Y_D)

        # Source-side DO cross-block: always computed when core D exists (never dropped if len(x_o)==0!)
        gen_do = _make_gen(device, _derive_seed(seed, "a_do"))
        d_mat = _estimate_source_do_matrix(
            refiner,
            rb=rb,
            anc_sparse=anc_sparse,
            frozen_net=frozen_net,
            net_log_scales=net_log_scales,
            extra_mods=list(extra_mods),
            extra_log_scales=extra_log_scales,
            extra_anc_mods=list(extra_anc_mods),
            extra_anc_log_scales=extra_anc_log_scales,
            slices=slices,
            dim_tot=dim_tot,
            work_dtype=work_dtype,
            generator=gen_do,
            device=device,
        )
        if d_mat.is_complex() and not work_dtype.is_complex:
            work_dtype = torch.complex128
            S = S.to(work_dtype)
            K_c = K_c.to(work_dtype)
            Y_D = Y_D.to(work_dtype)
        K_do = rho_hat * (Y_D.mH @ d_mat.to(work_dtype))
        K_c = K_c + K_do + K_do.mH

    # 2. Outer O rows: evaluate all columns B_O and (H - cI) B_O (subtracting H_{OD} B_D where needed)
    if len(x_o) > 0:
        gen_oo = _make_gen(device, _derive_seed(seed, "a_oo"))
        b_o_parts: list[torch.Tensor] = []
        hc_o_parts: list[torch.Tensor] = []
        if n_ref > 0:
            b_o_parts.append(torch.zeros((len(x_o), n_ref), dtype=work_dtype, device=device))
            assert rb is not None
            # Exact H_{OD} T_D on x_o
            hc_o_parts.append(
                _evaluate_sparse_action(
                    refiner.H, rb, rb.values, x_o, chunk_size=min(512, refiner.chunk_size)
                )
            )
        if anc_sparse is not None and n_anc > 0:
            ab = anc_sparse.to(device)
            a_o, _ = ab.lookup(x_o)
            ha_o = _evaluate_sparse_action(
                refiner.H, ab, ab.values, x_o, chunk_size=min(512, refiner.chunk_size)
            )
            b_o_parts.append(a_o)
            hc_o_parts.append(ha_o - c_shift * a_o.to(ha_o.dtype))
        for m_list, ls_vec in (
            (extra_mods, extra_log_scales),
            (extra_anc_mods, extra_anc_log_scales),
        ):
            if m_list:
                off = 0
                for m in m_list:
                    km = int(getattr(m, "n_states", 1))
                    ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                    eo = evaluate_raw_columns(m, x_o, ls_m, chunk_size=refiner.chunk_size)
                    heo = apply_operator(
                        refiner.H,
                        m,
                        x_o,
                        log_scale=ls_m,
                        method=refiner.method,
                        threshold=refiner.threshold,
                        n_draws=refiner.n_draws,
                        generator=gen_oo,
                        chunk_size=refiner.chunk_size,
                    )
                    if heo.ndim == 1:
                        heo = heo.unsqueeze(1)
                    b_o_parts.append(eo)
                    hc_o_parts.append(heo - c_shift * eo.to(heo.dtype))
                    off += km

        hf_o = apply_operator(
            refiner.H,
            frozen_net,
            x_o,
            log_scale=net_log_scales,
            method=refiner.method,
            threshold=refiner.threshold,
            n_draws=refiner.n_draws,
            generator=gen_oo,
            chunk_size=refiner.chunk_size,
        )
        if hf_o.ndim == 1:
            hf_o = hf_o.unsqueeze(1)
        b_o_parts.append(f_O)
        hc_o_parts.append(hf_o - c_shift * f_O.to(hf_o.dtype))

        for t in (*b_o_parts, *hc_o_parts):
            work_dtype = torch.promote_types(work_dtype, t.dtype)
        S = S.to(work_dtype)
        K_c = K_c.to(work_dtype)
        B_O = torch.cat([t.to(work_dtype) for t in b_o_parts], dim=1)
        HC_O = torch.cat([t.to(work_dtype) for t in hc_o_parts], dim=1)
        S = S + (B_O.mH * w_o.to(work_dtype)[None, :]) @ B_O
        if rb is not None:
            assert Y_D is not None
            # Subtract exact H_{OD} Y_D on x_o so C_OO_BO is strictly OO; DO was added via source-side K_do
            h_od_yd = _evaluate_sparse_action(
                refiner.H, rb, Y_D.to(work_dtype), x_o, chunk_size=min(512, refiner.chunk_size)
            ).to(work_dtype)
            C_OO_BO = HC_O - h_od_yd
            K_oo = (B_O.mH * w_o.to(work_dtype)[None, :]) @ C_OO_BO
            K_c = K_c + K_oo
        else:
            K_c = K_c + (B_O.mH * w_o.to(work_dtype)[None, :]) @ HC_O

    outer_exists = rb is not None and int(refiner.space.index.dimension) > rb.n_rows
    diag_info = {
        "n_unique": int(len(uniq_x)),
        "n_outer": int(len(x_o)),
        "outer_unestimated": bool(outer_exists and len(x_o) == 0),
        "rho_hat": float(rho_hat),
        "tau": float(tau),
        "normalized_ar": bool(is_ar),
    }
    return S.detach().cpu().numpy(), K_c.detach().cpu().numpy(), slices, diag_info


@torch.no_grad()
def _estimate_source_do_matrix(
    refiner: ModelSpaceRefinement,
    *,
    rb: SparseBasis,
    anc_sparse: SparseBasis | None,
    frozen_net: nn.Module,
    net_log_scales: torch.Tensor,
    extra_mods: list[nn.Module],
    extra_log_scales: torch.Tensor | None,
    extra_anc_mods: Sequence[nn.Module] = (),
    extra_anc_log_scales: torch.Tensor | None = None,
    slices: dict[str, slice],
    dim_tot: int,
    work_dtype: torch.dtype,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Unbiased source-side estimate of ``(H_{DO} B_O)`` of shape ``[Nc, dim_tot]``.

    Traverses the compact core ``rb.rows`` once, keeps all strong off-core edges
    deterministically, samples weak off-core edges proportional to ``|H_{ij}|`` with
    multiplicity compression, deduplicates all off-core destinations across the core,
    and evaluates each non-reference column once on the unique off-core support.
    """
    if anc_sparse is not None and anc_sparse.n_cols > 0:
        if "anchor" not in slices:
            raise KeyError("explicit anc_sparse supplied without 'anchor' slice registration")
        sl_a = slices["anchor"]
        if (sl_a.stop - sl_a.start) != anc_sparse.n_cols:
            raise ValueError(
                f"anchor slice width {sl_a.stop - sl_a.start} != anc_sparse.n_cols {anc_sparse.n_cols}"
            )

    nc = rb.n_rows
    d_mat = torch.zeros((nc, dim_tot), dtype=work_dtype, device=device)
    if nc == 0:
        return d_mat

    exact_edges = refiner.method == "exact" or refiner.threshold <= 0.0
    n_draws_do = max(1, min(int(refiner.n_draws), 256))
    row_chunk = min(128, max(1, refiner.chunk_size))

    bra_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []
    w_parts: list[torch.Tensor] = []

    for start in range(0, nc, row_chunk):
        end = min(nc, start + row_chunk)
        rows_b = rb.rows[start:end]
        conn = refiner.H.connections(rows_b)
        if len(conn.values) == 0:
            continue
        if conn.values.is_complex() and not work_dtype.is_complex:
            work_dtype = torch.complex128
            d_mat = d_mat.to(work_dtype)
            w_parts = [wp.to(work_dtype) for wp in w_parts]
        dk = refiner.space.index.rank(conn.states)
        in_core, _ = _lookup_sorted_keys(rb.keys, dk)
        off_mask = ~in_core
        if not bool(off_mask.any()):
            continue

        row_counts = conn.row_offsets.diff()
        bra_local = torch.arange(start, end, device=device, dtype=torch.int64).repeat_interleave(
            row_counts, output_size=len(conn.values)
        )
        off_bra = bra_local[off_mask]
        off_dst = conn.states[off_mask]
        off_val = conn.values[off_mask].to(work_dtype)

        if exact_edges:
            bra_parts.append(off_bra)
            dst_parts.append(off_dst)
            w_parts.append(off_val)
            continue

        abs_val = off_val.abs().to(torch.float64)
        strong_mask = abs_val >= float(refiner.threshold)
        if bool(strong_mask.any()):
            bra_parts.append(off_bra[strong_mask])
            dst_parts.append(off_dst[strong_mask])
            w_parts.append(off_val[strong_mask])

        weak_mask = (~strong_mask) & (abs_val > 0.0)
        if not bool(weak_mask.any()):
            continue

        w_bra = off_bra[weak_mask]
        w_dst = off_dst[weak_mask]
        w_val = off_val[weak_mask]
        w_abs = abs_val[weak_mask]
        uniq_r, r_counts = torch.unique_consecutive(w_bra, return_counts=True)
        pos = 0
        for r_id, cnt_t in zip(uniq_r.tolist(), r_counts.tolist()):
            cnt = int(cnt_t)
            sl = slice(pos, pos + cnt)
            pos += cnt
            if cnt <= n_draws_do:
                bra_parts.append(w_bra[sl])
                dst_parts.append(w_dst[sl])
                w_parts.append(w_val[sl])
            else:
                ab_r = w_abs[sl]
                w_sum = float(ab_r.sum().item())
                if w_sum <= 0.0:
                    continue
                probs = ab_r / w_sum
                draws = torch.multinomial(
                    probs, num_samples=n_draws_do, replacement=True, generator=generator
                )
                u_idx, u_cnt = torch.unique(draws, return_counts=True)
                sel_v = w_val[sl][u_idx]
                sel_a = ab_r[u_idx]
                # Unbiased Horvitz-Thompson weight: (c / n_draws) * W_sum * (H / |H|)
                scale = (u_cnt.to(torch.float64) * (w_sum / float(n_draws_do))) / sel_a.clamp_min(
                    1e-300
                )
                eff_w = sel_v * scale.to(work_dtype)
                bra_parts.append(
                    torch.full((len(u_idx),), int(r_id), dtype=torch.int64, device=device)
                )
                dst_parts.append(w_dst[sl][u_idx])
                w_parts.append(eff_w)

    if not bra_parts:
        return d_mat

    all_bra = torch.cat(bra_parts, dim=0)
    all_dst = torch.cat(dst_parts, dim=0)
    all_w = torch.cat(w_parts, dim=0)

    uniq_dst, inv = torch.unique(all_dst, dim=0, return_inverse=True)
    b_uniq = torch.zeros((len(uniq_dst), dim_tot), dtype=work_dtype, device=device)

    if anc_sparse is not None and anc_sparse.n_cols > 0:
        ab = anc_sparse.to(device)
        a_u, _ = ab.lookup(uniq_dst)
        b_uniq[:, slices["anchor"]] = a_u.to(work_dtype)

    for sl_key, m_list, ls_vec in (
        ("extra", extra_mods, extra_log_scales),
        ("extra_anchor", extra_anc_mods, extra_anc_log_scales),
    ):
        if m_list and sl_key in slices:
            off = 0
            e_parts: list[torch.Tensor] = []
            for m in m_list:
                km = int(getattr(m, "n_states", 1))
                ls_m = ls_vec[off : off + km].to(device) if ls_vec is not None else 0.0
                e_parts.append(
                    evaluate_raw_columns(m, uniq_dst, ls_m, chunk_size=refiner.chunk_size).to(
                        work_dtype
                    )
                )
                off += km
            b_uniq[:, slices[sl_key]] = torch.cat(e_parts, dim=1)

    f_u = evaluate_raw_columns(
        frozen_net, uniq_dst, net_log_scales, chunk_size=refiner.chunk_size
    ).to(work_dtype)
    b_uniq[:, slices["net"]] = f_u

    # Accumulate into d_mat in chunks to keep peak memory bounded
    edge_chunk = 32768
    n_edges = len(all_bra)
    for e0 in range(0, n_edges, edge_chunk):
        e1 = min(n_edges, e0 + edge_chunk)
        contrib = all_w[e0:e1, None] * b_uniq[inv[e0:e1]]
        d_mat.index_add_(0, all_bra[e0:e1], contrib)

    return d_mat
