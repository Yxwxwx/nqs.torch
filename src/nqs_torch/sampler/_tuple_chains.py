"""Determinant-tuple measures and rank-local Metropolis sweeps."""

from __future__ import annotations

from math import log
from operator import index
from typing import TYPE_CHECKING

import torch

from nqs_torch._dispatch import use_triton_born_step
from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
)
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    column_log_peaks,
    equilibrate_nes_tuples,
    fill_nes_amplitudes,
    recover_amplitude_rows,
    recover_nes_pivots,
    rescale_signed_logs,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.linalg import repeated_rows

from ._batches import TupleBatch, TupleSamplerState
from ._mixture import (
    _ARMixture,
    _can_sample_ar,
    _extract_components,
    _guide_identity,
    _resolve_guide,
)
from .rules import (
    _check_move,
    _propose_row,
    _sweep_rules,
)

if TYPE_CHECKING:
    from ._multistate import NESMetropolis


def _eval_family_rows_scaled(
    family, rows: torch.Tensor, col_scales: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate exp(-col_scales) * psi_a(rows) [N, K] in FP64/complex128 for MCMC updates."""
    n = len(rows)
    k = len(col_scales)
    if n == 0:
        return torch.empty((0, k), dtype=torch.complex128, device=rows.device)
    amp_fn = getattr(family, "amplitude", None)
    if not getattr(family, "amplitude_supports_matrix_scale", True):
        amp_fn = None
    scale = col_scales[None, :]
    chunks = []
    for start in range(0, n, chunk_size):
        sub = rows[start : start + chunk_size]
        if amp_fn is not None:
            val = amp_fn(sub, log_scale=scale)
        else:
            logs = family(sub)
            val = amplitude_from_logs(
                logs.to(torch.complex128 if logs.is_complex() else torch.float64),
                scale,
            )
        chunks.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = chunks[0].dtype
    for c in chunks[1:]:
        dt = torch.promote_types(dt, c.dtype)
    return torch.cat([c.to(dt) for c in chunks], dim=0)


def _det_log_abs_from_phi(phi, row_scales, family, x, col_scales, chunk_size) -> torch.Tensor:
    if len(phi) == 0:
        return torch.empty(0, dtype=torch.float64, device=phi.device)
    if phi.shape[-1] == 1:
        result = phi[:, 0, 0].abs().log().to(torch.float64)
        return result if row_scales is None else result + row_scales[:, 0]
    gauge = None
    if row_scales is not None:
        recovered = row_scales.ne(0).any(dim=1)
        phi, row_gauges, col_gauges = equilibrate_nes_tuples(phi, recovered)
        row_gauges = row_scales + row_gauges
        gauges = col_scales + row_gauges[:, :, None] + col_gauges[:, None, :]
        phi = fill_nes_amplitudes(family, x.flatten(0, 1), phi, gauges, recovered, chunk_size)
        gauge = (row_gauges + col_gauges).sum(dim=1)
    _, logabsdet = torch.linalg.slogdet(phi)
    result = logabsdet.masked_fill(repeated_rows(phi, signed=True), -torch.inf).to(torch.float64)
    if gauge is not None:
        result = result + gauge
    if x is not None:
        pivots = recover_nes_pivots(family, x, phi, col_scales, chunk_size, result.isneginf())
        if pivots is not None:
            indices, balanced, row, column = pivots
            corrected = torch.linalg.slogdet(balanced).logabsdet
            result[indices] = corrected + row.sum(dim=1) + column.sum(dim=1)
    return result


def _eval_tuple_phi(
    family, x_tuples: torch.Tensor, col_scales: torch.Tensor, chunk_size: int, logs=None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return tuple matrices and optional row gauges relative to the common column gauges."""
    b, k, length = x_tuples.shape
    flat = x_tuples.reshape(b * k, length)
    phi = (
        rescale_signed_logs(logs, col_scales)
        if logs is not None
        else _eval_family_rows_scaled(
            family, flat, col_scales, max(1, (chunk_size // max(1, k)) * k)
        )
    )
    phi, row_scales = recover_amplitude_rows(family, flat, phi, col_scales, chunk_size)
    return phi.reshape(b, k, k), None if row_scales is None else row_scales.reshape(b, k)


def _eval_det_log_abs(
    family, x_tuples: torch.Tensor, col_scales: torch.Tensor, chunk_size: int, logs=None
) -> torch.Tensor:
    """Evaluate log |det(exp(-col_scales) * Phi(X))| with a restored row gauge."""
    if len(x_tuples) == 0:
        return col_scales.new_empty(0)
    phi, row_scales = _eval_tuple_phi(family, x_tuples, col_scales, chunk_size, logs)
    return _det_log_abs_from_phi(phi, row_scales, family, x_tuples, col_scales, chunk_size)


def sample_tuples(
    sampler: NESMetropolis,
    space,
    family,
    *,
    n_tuples: int,
    generator: torch.Generator,
    state: TupleSamplerState | None = None,
    parallel: SampleParallel = SampleParallel(),
    chunk_size: int = 4096,
    _warmup_only_sweeps: int | None = None,
    _row_graph=None,
) -> tuple[TupleBatch, TupleSamplerState | None]:
    """Draw ``n_tuples`` rank-local tuples [B, K, L] with frozen log_measure."""
    n_tuples = index(n_tuples)
    if n_tuples < 0:
        raise ValueError("n_tuples must be nonnegative")
    k = int(getattr(family, "n_states", 1))
    n_sites = len(space.dims)
    device = generator.device
    guide = _resolve_guide(space, sampler.guide)
    gid = _guide_identity(guide)

    # Capability checks precede every collective so all ranks (including empty ones) agree.
    components = _extract_components(family)
    all_ar = len(components) == k and all(_can_sample_ar(c) for c in components)
    if sampler.mode == "ar_mh" and not all_ar:
        raise TypeError(
            "NESMetropolis(mode='ar_mh') requires all K components to support normalized AR sampling"
        )

    if n_tuples == 0:
        if parallel.group is not None:
            # Participate in coordinated local-peak + global scale/anchor + witness probe collectives
            def _empty_nes_col_peak():
                return torch.full((k,), -torch.inf, dtype=torch.float64, device=device)

            neg_inf_col = before_collective(_empty_nes_col_peak)
            global_col_peak = parallel.max_(neg_inf_col)
            if sampler.mode in ("guided", "ar_mh"):

                def _empty_nes_anchors():
                    return torch.tensor(-torch.inf, dtype=torch.float64, device=device)

                neg_inf_det = before_collective(_empty_nes_anchors)
                global_det_peak = parallel.max_(neg_inf_det)
                has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                    global_col_peak.isfinite().all().item()
                )
                if not has_witness:
                    probe_attempts = 0
                    while not has_witness and probe_attempts < sampler.anchor_probe_batches:
                        probe_attempts += 1
                        cand_col = before_collective(lambda: global_col_peak.clone())
                        global_col_peak = parallel.max_(cand_col)
                        cand_det = before_collective(_empty_nes_anchors)
                        global_det_peak = parallel.max_(cand_det)
                        has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                            global_col_peak.isfinite().all().item()
                        )
                    if not has_witness:
                        failed_cols = [
                            i for i, bad in enumerate((~global_col_peak.isfinite()).tolist()) if bad
                        ]
                        sampler.diagnostics = {
                            "mode": sampler.mode,
                            "n_tuples_local": 0,
                            "n_states": k,
                            "anchor_status": "anchor_not_found",
                            "anchor_probe_attempts": probe_attempts,
                            "anchor_probes_evaluated": 0,
                            "failed_columns": failed_cols,
                        }
                        raise NumericalValueError(
                            f"anchor_not_found: NESMetropolis could not find a nonzero determinant "
                            f"witness after {probe_attempts} bounded probe batch(es) "
                            f"(failed_columns={failed_cols}); bounded probe failure does not prove "
                            "global subspace rank deficiency"
                        )
            before_collective(lambda: None)
        empty_x = torch.empty((0, k, n_sites), dtype=torch.int64, device=device)
        empty_lm = torch.empty(0, dtype=torch.float64, device=device)
        sampler.diagnostics = {
            "mode": sampler.mode,
            "n_tuples_local": 0,
            "n_states": k,
            "active_chains_local": 0,
            "sweeps_discarded": 0,
            "sweeps_retained": 0,
            "row_proposals_local": 0,
            "row_changes_local": 0,
            "chains_moved_local": 0,
            "chains_changed_local": 0,
            "replica_slots_changed_local": 0,
            "retained_physical_rows_local": 0,
            "acceptance_rate": None,
        }
        return TupleBatch(empty_x, empty_lm, guide_identity=gid, n_draws_local=0), state

    def row_proposal():
        if all_ar and sampler.mode in ("ar_mh", "importance"):
            weights = torch.ones(k, dtype=torch.float64, device=device)
            return _ARMixture(
                space, components, weights, guide, max(sampler.guide_strength, 1e-3), chunk_size
            )
        return guide

    if sampler.mode == "importance":
        # Balance per-column log scales globally so |det Phi|^2 / q(X) ESS never overflows/underflows
        def _local_imp_col_peak():
            proposal = row_proposal()
            flat_rows_loc, flat_log_q_loc = proposal.sample(n_tuples * k, generator=generator)
            peak, _ = column_log_peaks(
                family, flat_rows_loc, chunk_size, "in NESMetropolis(importance)"
            )
            return flat_rows_loc, flat_log_q_loc, peak

        flat_rows, flat_log_q, local_col_peak = before_collective(_local_imp_col_peak)
        global_col_peak = parallel.max_(local_col_peak)

        def _finish_importance():
            x_tup = flat_rows.reshape(n_tuples, k, n_sites)
            log_q_tup = flat_log_q.reshape(n_tuples, k).sum(dim=1)
            col_scales = torch.where(
                global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
            )
            log_det = _eval_det_log_abs(family, x_tup, col_scales, chunk_size)
            log_iw = 2.0 * log_det - log_q_tup
            finite_iw = torch.isfinite(log_iw)
            if bool(finite_iw.any()):
                peak_iw = log_iw[finite_iw].max()
                iw = torch.where(finite_iw, (log_iw - peak_iw).exp(), torch.zeros_like(log_iw))
                iw_norm = iw / iw.sum().clamp_min(1e-300)
                ess = float((1.0 / iw_norm.square().sum()).item())
                max_iw = float(iw_norm.max().item())
            else:
                ess, max_iw = 0.0, 0.0
            sampler.diagnostics = {
                "mode": "importance",
                "n_tuples_local": n_tuples,
                "n_states": k,
                "n_physical_evals_local": n_tuples * k,
                "acceptance_rate": None,
                "proposal_is_ar_mixture": bool(all_ar),
                "importance_ess": ess,
                "importance_max_weight": max_iw,
                "guide_identity": gid,
            }
            return TupleBatch(
                configurations=x_tup,
                log_measure=log_q_tup,
                proposal_log_prob=log_q_tup,
                guide_identity=gid,
                n_draws_local=n_tuples,
            )

        return before_collective(_finish_importance), None

    return _run_chains(
        sampler,
        space,
        family,
        guide,
        row_proposal,
        state,
        n_tuples,
        generator,
        parallel,
        chunk_size,
        _warmup_only_sweeps,
        _row_graph,
    )


def _run_chains(
    sampler: NESMetropolis,
    space,
    family,
    guide,
    row_proposal,
    state,
    n_tuples,
    generator,
    parallel: SampleParallel,
    chunk_size,
    _warmup_only_sweeps,
    _row_graph,
):
    device = generator.device
    k = int(getattr(family, "n_states", 1))
    n_sites = len(space.dims)
    gid = _guide_identity(guide)
    # MCMC modes: 'guided', 'born', 'ar_mh'
    n_chains = sampler.n_chains

    # Freeze per-column log scales and determinant anchor across ranks
    def _local_nes_col_peak():
        proposal = row_proposal()
        if state is None or state.configurations.shape != (n_chains, k, n_sites):
            init_rows, _ = proposal.sample(n_chains * k, generator=generator)
            x_loc = init_rows.reshape(n_chains, k, n_sites)
            burn_loc = sampler.n_discard
        else:
            x_loc = state.configurations.to(device=device, dtype=torch.int64).clone()
            burn_loc = sampler.n_discard if state.needs_burn_in else sampler.n_rethermalize
        peak, logs = column_log_peaks(
            family,
            x_loc.flatten(0, 1),
            chunk_size,
            "in NESMetropolis peak probe",
            reuse=sampler.mode == "born",
        )
        if sampler.mode == "born":
            for attempt in range(65):
                scales = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))
                dead = ~_eval_det_log_abs(family, x_loc, scales, chunk_size, logs).isfinite()
                if not bool(dead.any()):
                    break
                if attempt == 64:
                    raise NumericalValueError(
                        "NESMetropolis(mode='born') could not initialize chains with nonzero determinant"
                    )
                fresh, _ = proposal.sample(n_chains * k, generator=generator)
                x_loc = torch.where(dead[:, None, None], fresh.reshape_as(x_loc), x_loc)
                # Retried tuples can introduce much larger values even if all old peaks were finite.
                peak, logs = column_log_peaks(
                    family,
                    x_loc.flatten(0, 1),
                    chunk_size,
                    "in NESMetropolis Born retry",
                    reuse=True,
                )
        return x_loc, burn_loc, peak, logs, proposal

    x, burn_in, local_col_peak, probe_logs, proposal = before_collective(_local_nes_col_peak)
    global_col_peak = parallel.max_(local_col_peak)
    col_scales = torch.where(
        global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
    )

    def _local_nes_anchor():
        init_det_log = _eval_det_log_abs(family, x, col_scales, chunk_size)
        if bool(torch.isnan(init_det_log).any()) or bool(torch.isposinf(init_det_log).any()):
            raise NumericalValueError(
                "nonfinite (NaN or +inf) log|det Phi| encountered in NESMetropolis anchor probe"
            )
        return init_det_log.max().clone()

    # Bounded witness recovery if initial probe tuples had no finite nonzero determinant
    # (or an all-zero column). Normal finite-witness paths skip this completely with zero
    # extra RNG consumption or collectives.
    anchor_probe_attempts = 0
    anchor_probes_evaluated = 0
    global_det_peak = None
    if sampler.mode != "born":
        global_det_peak = parallel.max_(before_collective(_local_nes_anchor))
        has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
            global_col_peak.isfinite().all().item()
        )
    else:
        has_witness = True
    if not has_witness:
        probe_n = (
            sampler.anchor_probe_size
            if sampler.anchor_probe_size is not None
            else max(64, n_chains)
        )
        while not has_witness and anchor_probe_attempts < sampler.anchor_probe_batches:
            anchor_probe_attempts += 1

            def _local_nes_witness_col_peak():
                prows, _ = guide.sample(probe_n * k, generator=generator)
                pcol, _ = column_log_peaks(
                    family, prows, chunk_size, "in NESMetropolis anchor witness probe"
                )
                return (
                    prows.reshape(probe_n, k, n_sites),
                    torch.maximum(global_col_peak, pcol).clone(),
                )

            probe_x, cand_col_peak = before_collective(_local_nes_witness_col_peak)
            global_col_peak = parallel.max_(cand_col_peak)
            col_scales = torch.where(
                global_col_peak.isfinite(), global_col_peak, torch.zeros_like(global_col_peak)
            )

            def _local_nes_witness_det_peak():
                if not bool(global_col_peak.isfinite().all().item()):
                    return torch.tensor(-torch.inf, dtype=torch.float64, device=device)
                pdet = _eval_det_log_abs(family, probe_x, col_scales, chunk_size)
                if bool(torch.isnan(pdet).any()) or bool(torch.isposinf(pdet).any()):
                    raise NumericalValueError(
                        "nonfinite (NaN or +inf) log|det Phi| encountered in NESMetropolis witness probe"
                    )
                fdet = torch.where(torch.isfinite(pdet), pdet, torch.full_like(pdet, -torch.inf))
                return fdet.max().clone()

            local_pdet = before_collective(_local_nes_witness_det_peak)
            global_det_peak = parallel.max_(local_pdet)
            anchor_probes_evaluated += probe_n
            has_witness = bool(torch.isfinite(global_det_peak).item()) and bool(
                global_col_peak.isfinite().all().item()
            )

        if not has_witness:
            failed_cols = [i for i, bad in enumerate((~global_col_peak.isfinite()).tolist()) if bad]
            sampler.diagnostics = {
                "mode": sampler.mode,
                "n_tuples_local": n_tuples,
                "n_states": k,
                "n_chains": n_chains,
                "guide_identity": gid,
                "guide_strength": sampler.guide_strength,
                "guide_anchor_mode": "normalized_guide",
                "anchor_status": "anchor_not_found",
                "anchor_probe_attempts": anchor_probe_attempts,
                "anchor_probes_evaluated": anchor_probes_evaluated,
                "failed_columns": failed_cols,
            }
            raise NumericalValueError(
                f"anchor_not_found: NESMetropolis could not find a nonzero determinant witness "
                f"after {anchor_probe_attempts} bounded probe batch(es) ({anchor_probes_evaluated} "
                f"local probe tuples, failed_columns={failed_cols}); bounded probe failure does "
                "not prove global subspace rank deficiency"
            )
    det_anchor = global_det_peak
    col_scale_sum = col_scales.sum()

    eps = sampler.guide_strength if sampler.mode != "born" else 0.0
    log_eps = log(eps) if eps > 0.0 else -float("inf")

    def log_u_from_det(dlog: torch.Tensor, lr_sum: torch.Tensor) -> torch.Tensor:
        log_det_sq = 2.0 * (dlog + col_scale_sum)
        if eps <= 0.0:
            return log_det_sq
        # r(X) = prod_i r(x_i) is already normalized (sum_X r(X) = 1), and Z_Omega >= K! |det_anchor|^2,
        # so using eps * |det_anchor|^2 * r(X) directly guarantees guide mass pi_g <= eps / (K! + eps)
        # without exploding by D^K on carried/peaked chains while preserving strict full support everywhere.
        assert det_anchor is not None
        log_guide_term = log_eps + 2.0 * (det_anchor + col_scale_sum) + lr_sum
        return torch.logaddexp(log_det_sq, log_guide_term)

    accepted_total = 0
    attempts_total = 0
    sweeps_done = 0
    rebalanced_total = 0
    changes = torch.zeros(n_chains, dtype=torch.int64, device=device)
    random_replica = sampler.replica_order == "random" and k > 1
    walker_ids = torch.arange(n_chains, device=device) if random_replica else slice(None)

    track_guide = sampler.mode != "born" or sampler.guide_jump_prob > 0.0

    def one_sweep(
        cur_x: torch.Tensor,
        cur_lu: torch.Tensor,
        phi_state: torch.Tensor,
        lr_rows: torch.Tensor,
        row_scales: torch.Tensor | None,
        *,
        capture=None,
    ):
        nonlocal accepted_total, attempts_total, sweeps_done, rebalanced_total
        # The graph captures one random-replica proposal. Bind all mutable
        # inputs to its staging buffers, including the shared column gauges.
        scales, moves, walkers = col_scales, changes, walker_ids
        tally = None
        if capture is not None:
            scales, tally = capture
            moves = tally[1]
            walkers = torch.arange(n_chains, device=device)
        for rule in _sweep_rules(sampler.rule, sampler.sweep_size):
            for replica in range(k):
                selected = (
                    torch.randint(k, (n_chains,), device=device, generator=generator)
                    if random_replica
                    else replica
                )
                rows = (walkers, selected)
                cur_row = cur_x[rows]
                if sampler.mode == "ar_mh":
                    prop_row, prop_lq = proposal.sample(n_chains, generator=generator)
                    cur_lq = proposal.log_probability(cur_row)
                    prop_row_lr = guide.log_probability(prop_row).to(torch.float64)
                    corr = cur_lq - prop_lq
                    legal = torch.ones(n_chains, dtype=torch.bool, device=device)
                else:
                    # Preserve the proposal stream even when guide jumps are disabled.
                    u_jump = torch.rand(1, dtype=torch.float64, device=device, generator=generator)
                    if sampler.guide_jump_prob and u_jump.item() < sampler.guide_jump_prob:
                        prop_row, prop_row_lr = guide.sample(n_chains, generator=generator)
                        prop_row_lr = prop_row_lr.to(torch.float64)
                        corr = lr_rows[rows] - prop_row_lr
                        legal = torch.ones(n_chains, dtype=torch.bool, device=device)
                    else:
                        prop_raw, corr = _propose_row(
                            rule,
                            space,
                            cur_row,
                            cur_x if sampler.mode == "born" else None,
                            generator=generator,
                        )
                        _check_move(cur_row, prop_raw, corr)
                        legal = space.contains(prop_raw)
                        prop_row = torch.where(legal[:, None], prop_raw, cur_row)
                        prop_row_lr = (
                            guide.log_probability(prop_row).to(torch.float64)
                            if track_guide
                            else None
                        )
                # Evaluate ONLY the single proposed replica row [n_chains, K]
                new_phi_row = (
                    _eval_family_rows_scaled(family, prop_row, scales, chunk_size)
                    if replay_rows is None
                    else replay_rows(prop_row)
                ).to(phi_state.dtype)
                if tally is not None and use_triton_born_step(cur_x):
                    from nqs_torch._kernels.triton.sampler.metropolis import (
                        advance_born,
                        prepare_born,
                    )

                    prop_phi, row_peak, prop_det_log = prepare_born(
                        phi_state, new_phi_row, selected
                    )
                    prop_lu = 2.0 * (prop_det_log + scales.sum())
                    u = torch.rand(
                        n_chains, dtype=torch.float64, device=device, generator=generator
                    )
                    # Only graph-owned inputs can be updated in place and discarded on retry.
                    advance_born(
                        cur_x,
                        cur_lu,
                        phi_state,
                        selected,
                        prop_row,
                        prop_lu,
                        prop_phi,
                        prop_det_log,
                        row_peak,
                        legal,
                        corr,
                        u,
                        tally,
                    )
                    return cur_x, cur_lu, phi_state, lr_rows, row_scales
                row_peak = new_phi_row.abs().amax(dim=1)
                row_finite = row_peak.isfinite()
                prop_phi = phi_state.clone()
                prop_phi[rows] = torch.where(row_finite[:, None], new_phi_row, 0)
                prop_scales = None
                if row_scales is not None:
                    prop_scales = row_scales.clone()
                    prop_scales[rows] = 0
                prop_lr_sum = (
                    lr_rows.sum(dim=1) - lr_rows[rows] + prop_row_lr
                    if prop_row_lr is not None
                    else cur_lu
                )
                prop_det_log = _det_log_abs_from_phi(
                    prop_phi, None, family, None, scales, chunk_size
                )
                prop_lu = (
                    log_u_from_det(prop_det_log, prop_lr_sum)
                    if capture is None
                    else 2.0 * (prop_det_log + scales.sum())
                )
                u = torch.rand(n_chains, dtype=torch.float64, device=device, generator=generator)
                log_u_rand = u.clamp_min(1e-300).log()

                def acceptance(log_measure):
                    log_acc = log_measure - cur_lu
                    if corr is not None:
                        log_acc = log_acc + corr.to(torch.float64)
                    return legal & log_measure.isfinite() & (log_u_rand < log_acc)

                accept = acceptance(prop_lu)
                lost_entry = prop_det_log.isneginf() & prop_phi.eq(0).flatten(1).any(dim=1)
                row_retry = ~row_finite | row_peak.eq(0) | prop_lu.isnan() | prop_lu.isposinf()
                new_range_risk = row_retry | lost_entry
                retry = new_range_risk
                if prop_scales is not None:
                    carried_scale = prop_scales.ne(0).any(dim=1)
                    row_retry |= carried_scale
                    retry = retry | carried_scale
                retry = legal & retry
                if tally is None:
                    accepted = int(
                        torch.where(retry, n_chains + 1, accept.to(torch.int64)).sum().item()
                    )
                else:
                    tally[0].add_(accept)
                    tally[2].add_(retry)
                    accepted = 0
                if accepted > n_chains:
                    # A lost column can require recovering an unchanged row.
                    indices = retry.nonzero().flatten()
                    retry_x = cur_x[indices]
                    retry_rows = (
                        (torch.arange(len(indices), device=device), selected[indices])
                        if isinstance(selected, torch.Tensor)
                        else (slice(None), selected)
                    )
                    retry_x[retry_rows] = prop_row[indices]
                    recover = row_retry[indices] | ~repeated_rows(retry_x)
                    indices, retry_x = indices[recover], retry_x[recover]
                    if len(indices):
                        retry_phi, offsets = _eval_tuple_phi(
                            family, retry_x, col_scales, chunk_size
                        )
                        prop_phi[indices] = retry_phi.to(prop_phi.dtype)
                        if prop_scales is None and offsets is not None:
                            prop_scales = phi_state.real.new_zeros(phi_state.shape[:2])
                        if prop_scales is not None:
                            prop_scales[indices] = 0 if offsets is None else offsets
                        retry_det_log = _det_log_abs_from_phi(
                            retry_phi, offsets, family, retry_x, col_scales, chunk_size
                        )
                        retry_lu = log_u_from_det(retry_det_log, prop_lr_sum[indices])
                        if bool((retry_lu.isnan() | retry_lu.isposinf()).any()):
                            raise NumericalValueError(
                                "NESMetropolis proposal has nonfinite log measure"
                            )
                        prop_lu[indices] = retry_lu
                    accept = acceptance(prop_lu)
                    accepted, newly_rebalanced = torch.stack(
                        (accept.sum(), new_range_risk[indices].sum())
                    ).tolist()
                    rebalanced_total += newly_rebalanced
                if accepted or capture is not None:
                    # Null excitations can be accepted with probability one.
                    # Count real moves without synchronizing after each proposal.
                    moves.add_(accept & (prop_row != cur_row).any(dim=1))
                    cur_x = cur_x.clone()
                    cur_x[rows] = torch.where(accept[:, None], prop_row, cur_row)
                    phi_state = torch.where(accept[:, None, None], prop_phi, phi_state)
                    if prop_row_lr is not None:
                        lr_rows = lr_rows.clone()
                        lr_rows[rows] = torch.where(accept, prop_row_lr, lr_rows[rows])
                    cur_lu = torch.where(accept, prop_lu, cur_lu)
                    if prop_scales is not None:
                        merged = (
                            prop_scales.masked_fill(~accept[:, None], 0)
                            if row_scales is None
                            else torch.where(accept[:, None], prop_scales, row_scales)
                        )
                        row_scales = merged if bool(merged.ne(0).any()) else None
                if capture is not None:
                    return cur_x, cur_lu, phi_state, lr_rows, row_scales
                accepted_total += accepted
                attempts_total += n_chains
        sweeps_done += 1
        return cur_x, cur_lu, phi_state, lr_rows, row_scales

    if _warmup_only_sweeps is not None:
        burn_in = _warmup_only_sweeps
    steps_needed = 0 if _warmup_only_sweeps is not None else (n_tuples + n_chains - 1) // n_chains

    replay_rows = None

    def _run_chains_nes():
        nonlocal replay_rows, accepted_total, attempts_total, changes, sweeps_done
        # All rank-local MCMC sweeps finish before one rendezvous; callers then communicate.
        # Cache each replica row so a proposal evaluates only the changed row.
        cx = x
        rows = cx.flatten(0, 1)
        cphi, row_scales = _eval_tuple_phi(family, cx, col_scales, chunk_size, probe_logs)
        clr = guide.log_probability(rows).to(torch.float64).reshape(n_chains, k)
        if bool(torch.isnan(clr).any()) or bool(torch.isposinf(clr).any()):
            raise NumericalValueError(
                "nonfinite (NaN or +inf) guide log-probability encountered in NESMetropolis"
            )
        dlog = _det_log_abs_from_phi(cphi, row_scales, family, cx, col_scales, chunk_size)
        clu = log_u_from_det(dlog, clr.sum(dim=1))
        if sampler.mode == "born" and not bool(torch.isfinite(clu).all()):
            raise NumericalValueError("NESMetropolis Born chains are nodal at the shared scale")
        trajectory = None
        if (
            _row_graph is not None
            and steps_needed == 1
            and random_replica
            and not track_guide
            and row_scales is None
            and sampler.sweep_size == 1
        ):
            trajectory = _row_graph.born_steps(
                family,
                space,
                sampler.rule,
                generator,
                cx,
                clu,
                cphi,
                col_scales,
                chunk_size,
                one_sweep,
                (burn_in + 1) * k,
            )
        if trajectory is not None:
            cx, clu, accepted_total, changes = trajectory
            sweeps_done = burn_in + 1
            attempts_total = sweeps_done * k * n_chains
        elif _row_graph is not None:
            replay_rows = _row_graph.bind(
                family, cx[:, 0], col_scales, chunk_size, _eval_family_rows_scaled
            )
        for _ in range(burn_in if trajectory is None else 0):
            cx, clu, cphi, clr, row_scales = one_sweep(cx, clu, cphi, clr, row_scales)
        chain_range = (
            torch.arange(n_chains, dtype=torch.int64, device=device) + parallel.rank * n_chains
        )

        xs, lus, cids, tids = [], [], [], []
        for t in range(steps_needed):
            if trajectory is None:
                cx, clu, cphi, clr, row_scales = one_sweep(cx, clu, cphi, clr, row_scales)
            xs.append(cx.clone())
            lus.append(clu.clone())
            cids.append(chain_range)
            tids.append(torch.full((n_chains,), t, dtype=torch.int64, device=device))
        anchor_mode = "born_unweighted" if sampler.mode == "born" else "normalized_guide"
        anchor_status = "not_applicable" if sampler.mode == "born" else "found"

        new_state = TupleSamplerState(
            configurations=cx.detach().clone(),
            sweeps=(state.sweeps if state is not None else 0) + sweeps_done,
            accepted=accepted_total,
            attempts=attempts_total,
            guide_identity=gid,
        )
        # A chain can make several accepted moves and end where it started.
        # Compare ordered slots after initialization, including any node retries.
        changed = (cx != x).any(dim=-1)
        moved, active, net_chains, net_slots = torch.stack(
            (changes.sum(), changes.count_nonzero(), changed.any(dim=1).sum(), changed.sum())
        ).tolist()
        sampler.diagnostics = {
            "mode": sampler.mode,
            "n_tuples_local": 0 if _warmup_only_sweeps is not None else n_tuples,
            "replica_order": sampler.replica_order,
            "n_states": k,
            "n_chains": n_chains,
            "active_chains_local": n_chains,
            "sweeps_discarded": burn_in,
            "sweeps_retained": steps_needed,
            "row_proposals_local": attempts_total,
            "trajectory_graph": trajectory is not None,
            "row_changes_local": moved,
            "chains_moved_local": active,
            "chains_changed_local": net_chains,
            "replica_slots_changed_local": net_slots,
            "retained_physical_rows_local": 0 if not steps_needed else n_tuples * k,
            "acceptance_rate": new_state.acceptance_rate,
            "guide_identity": gid,
            "guide_strength": eps,
            "guide_anchor_mode": anchor_mode,
            "anchor_status": anchor_status,
            "rebalanced_proposals": rebalanced_total,
            "anchor_witness_from_probe": bool(anchor_probe_attempts > 0),
            "anchor_probe_attempts": anchor_probe_attempts,
            "anchor_probes_evaluated": anchor_probes_evaluated,
            "det_anchor": None if det_anchor is None else float(det_anchor.item()),
            "col_scales": col_scales.detach().cpu().tolist(),
            "col_scale_sum": float(col_scale_sum.item()),
        }
        if _warmup_only_sweeps is not None:
            empty_x = torch.empty((0, k, n_sites), dtype=torch.int64, device=device)
            empty_lm = torch.empty(0, dtype=torch.float64, device=device)
            return TupleBatch(empty_x, empty_lm, guide_identity=gid, n_draws_local=0), new_state

        sampler.diagnostics["n_physical_evals_local"] = n_tuples * k
        all_x = torch.cat(xs, dim=0)[:n_tuples]
        all_lu = torch.cat(lus, dim=0)[:n_tuples]
        all_cid = torch.cat(cids, dim=0)[:n_tuples]
        all_tid = torch.cat(tids, dim=0)[:n_tuples]

        return (
            TupleBatch(
                configurations=all_x,
                log_measure=all_lu,
                chain_ids=all_cid,
                time_ids=all_tid,
                guide_identity=gid,
                n_draws_local=n_tuples,
            ),
            new_state,
        )

    return before_collective(_run_chains_nes)
