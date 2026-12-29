"""Independent and Markov draws from physical-state mixtures."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
)
from nqs_torch._wavefunction import _can_sample_ar
from nqs_torch.distributed import SampleParallel

from ._batches import MeasureBatch, MeasureSamplerState
from ._mixture import (
    _ARMixture,
    _eval_log_abs_components,
    _extract_components,
    _guide_identity,
    _guide_jump,
    _mixture_density,
    _resolve_guide,
)
from .rules import _check_move

if TYPE_CHECKING:
    from ._multistate import GuidedMixture


def sample_measure(
    sampler: GuidedMixture,
    space,
    target,
    *,
    n_samples: int,
    generator: torch.Generator,
    state: MeasureSamplerState | None = None,
    parallel: SampleParallel = SampleParallel(),
    chunk_size: int = 4096,
    _warmup_only_sweeps: int | None = None,
) -> tuple[MeasureBatch, MeasureSamplerState | None]:
    """Draw ``n_samples`` rank-local configurations with frozen log_measure."""
    n_samples = index(n_samples)
    if n_samples < 0:
        raise ValueError("n_samples must be nonnegative")
    chunk_size = index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    device = generator.device
    guide = _resolve_guide(space, sampler.guide)
    gid = _guide_identity(guide)
    components = _extract_components(target)
    m = len(components)
    fixed_scales = sampler.fixed_component_log_scales
    w_comp = sampler._weights(m, device)
    log_w = w_comp.log()

    all_ar = all(_can_sample_ar(c) for c in components)
    if sampler.mode == "ar_mixture" and not all_ar:
        raise TypeError(
            "GuidedMixture(mode='ar_mixture') requires all components to support normalized AR sampling"
        )
    effective_mode = (
        "ar_mixture"
        if (sampler.mode == "auto" and all_ar and fixed_scales is None)
        else ("metropolis" if sampler.mode == "auto" else sampler.mode)
    )

    if fixed_scales is not None:
        before_collective(sampler._bind_fixed_measure, target, components, guide)

    def empty_batch():
        sampler.diagnostics = {
            "mode": effective_mode,
            "n_samples_local": 0,
            "acceptance_rate": None,
        }
        return MeasureBatch._empty((len(space.dims),), device, gid), state

    if not n_samples and parallel.group is None:
        return empty_batch()

    def draw_independent():
        if not n_samples:
            return empty_batch()
        use_ar = effective_mode == "ar_mixture"
        proposal = (
            _ARMixture(space, components, w_comp, guide, sampler.guide_strength, chunk_size)
            if use_ar
            else guide
        )
        x, log_q = proposal.sample(n_samples, generator=generator)
        log_q = log_q.to(torch.float64)
        sampler.diagnostics = {
            "mode": effective_mode,
            "n_samples_local": n_samples,
            "acceptance_rate": 1.0 if use_ar else None,
            "guide_identity": gid,
        }
        return MeasureBatch(
            x, log_q, proposal_log_prob=log_q, guide_identity=gid, n_draws_local=n_samples
        ), None

    if effective_mode != "metropolis":
        return before_collective(draw_independent)

    # A rank with no rows contributes -inf to the same peak and probe reductions.
    n_chains = sampler.n_chains

    def _local_gm_peaks():
        if not n_samples:
            rows = torch.empty((0, len(space.dims)), dtype=torch.int64, device=device)
            return rows, 0, w_comp.new_full((m,), -torch.inf), w_comp.new_empty(0), None
        if state is None or state.configurations.shape != (n_chains, len(space.dims)):
            x_loc, _ = guide.sample(n_chains, generator=generator)
            burn_loc = sampler.n_discard
        else:
            x_loc = state.configurations.to(device=device, dtype=torch.int64).clone()
            burn_loc = 0
        probe_log_abs = _eval_log_abs_components(components, x_loc, chunk_size)
        if bool(torch.isnan(probe_log_abs).any()) or bool(torch.isposinf(probe_log_abs).any()):
            raise NumericalValueError(
                "nonfinite (NaN or +inf) log-amplitude encountered in GuidedMixture peak probe"
            )
        probe_log_r = guide.log_probability(x_loc).to(torch.float64)
        if bool(torch.isnan(probe_log_r).any()) or bool(torch.isposinf(probe_log_r).any()):
            raise NumericalValueError(
                "nonfinite (NaN or +inf) guide log-probability encountered in GuidedMixture"
            )
        return x_loc, burn_loc, probe_log_abs.amax(dim=0), probe_log_r, probe_log_abs

    x, burn_in, local_comp_peak, probe_log_r, probe_logs = before_collective(_local_gm_peaks)
    global_comp_peak = parallel.max_(local_comp_peak)

    # Bounded witness recovery if any component had no finite nonzero amplitude on initial probe.
    # Normal finite-witness paths skip this loop completely with zero extra RNG or collectives.
    anchor_probe_attempts = 0
    anchor_probes_evaluated = 0
    probe_n = (sampler.anchor_probe_size or max(64, n_chains)) if n_samples else 0
    while (
        bool((~global_comp_peak.isfinite()).any().item())
        and anchor_probe_attempts < sampler.anchor_probe_batches
    ):
        anchor_probe_attempts += 1

        def _local_gm_witness_probe():
            if not probe_n:
                return global_comp_peak.clone()
            px, _ = guide.sample(probe_n, generator=generator)
            pla = _eval_log_abs_components(components, px, chunk_size)
            if bool(torch.isnan(pla).any()) or bool(torch.isposinf(pla).any()):
                raise NumericalValueError(
                    "nonfinite (NaN or +inf) log-amplitude encountered in GuidedMixture witness probe"
                )
            return torch.maximum(global_comp_peak, pla.amax(dim=0))

        cand_peak = before_collective(_local_gm_witness_probe)
        global_comp_peak = parallel.max_(cand_peak)
        anchor_probes_evaluated += probe_n

    if bool((~global_comp_peak.isfinite()).any().item()):
        failed_comps = [i for i, bad in enumerate((~global_comp_peak.isfinite()).tolist()) if bad]
        sampler.diagnostics = {
            "mode": "metropolis",
            "n_samples_local": n_samples,
            "n_chains": n_chains,
            "guide_identity": gid,
            "guide_strength": sampler.guide_strength,
            "guide_anchor_mode": "normalized_guide",
            "anchor_status": "anchor_not_found",
            "anchor_probe_attempts": anchor_probe_attempts,
            "anchor_probes_evaluated": anchor_probes_evaluated,
            "failed_components": failed_comps,
        }
        raise NumericalValueError(
            f"anchor_not_found: GuidedMixture could not find a nonzero amplitude witness "
            f"for component(s) {failed_comps} after {anchor_probe_attempts} bounded probe batch(es) "
            f"({anchor_probes_evaluated} local probes); bounded probe failure does not prove "
            "identically zero wavefunctions"
        )
    comp_scales = (
        global_comp_peak
        if fixed_scales is None
        else torch.tensor(fixed_scales, dtype=torch.float64, device=device)
    )

    eps = sampler.guide_strength
    eval_log_u = _mixture_density(components, log_w, comp_scales, guide, eps, chunk_size)

    def _init_chains_gm(probe_logs):
        # Rank-local chain initialization (including node-avoiding retries) completes
        # before the rendezvous, so a local fault cannot strand other ranks.
        if not n_samples:
            return x, probe_log_r
        x_cur = x
        lu = eval_log_u(x_cur, probe_log_r, log_abs=probe_logs)
        if eps == 0.0:
            for _ in range(32):
                dead = ~torch.isfinite(lu)
                if not bool(dead.any()):
                    break
                fresh, fresh_r = guide.sample(n_chains, generator=generator)
                x_cur = torch.where(dead[:, None], fresh, x_cur)
                lu = torch.where(dead, eval_log_u(x_cur, fresh_r), lu)
            if not bool(torch.isfinite(lu).all()):
                raise NumericalValueError(
                    "GuidedMixture(guide_strength=0) could not initialize chains away from nodes"
                )
        return x_cur, lu

    x, log_u = before_collective(_init_chains_gm, probe_logs)
    del probe_logs
    if not n_samples:
        return before_collective(empty_batch)

    accepted_total = torch.zeros((), dtype=torch.int64, device=device)

    def one_sweep(cur_x: torch.Tensor, cur_lu: torch.Tensor):
        for _ in range(sampler.sweep_size):
            if _guide_jump(sampler.guide_jump_prob, generator):
                prop, prop_lr = guide.sample(n_chains, generator=generator)
                cur_lr = guide.log_probability(cur_x).to(torch.float64)
                prop_lu = eval_log_u(prop, prop_lr)
                log_acc = (prop_lu - cur_lu) + (cur_lr - prop_lr)
                legal = torch.isfinite(prop_lu)
            else:
                prop, corr = sampler.rule(space, cur_x, generator=generator)
                _check_move(cur_x, prop, corr)
                legal = space.contains(prop)
                cand = torch.where(legal[:, None], prop, cur_x)
                prop_lu = eval_log_u(cand)
                log_acc = prop_lu - cur_lu
                if corr is not None:
                    log_acc = log_acc + corr.to(torch.float64)
                prop = cand
                legal = legal & torch.isfinite(prop_lu)
            u = torch.rand(n_chains, dtype=torch.float64, device=device, generator=generator)
            accept = legal & (u.clamp_min(1e-300).log() < log_acc)
            cur_x = torch.where(accept[:, None], prop, cur_x)
            cur_lu = torch.where(accept, prop_lu, cur_lu)
            accepted_total.add_(accept.sum())
        return cur_x, cur_lu

    if _warmup_only_sweeps is not None:
        burn_in = _warmup_only_sweeps
    steps_needed = 0 if _warmup_only_sweeps is not None else (n_samples + n_chains - 1) // n_chains

    def _run_chains_gm():
        # All rank-local MCMC sweeps finish before one rendezvous; callers then communicate.
        cx, clu = x, log_u
        for _ in range(burn_in):
            cx, clu = one_sweep(cx, clu)
        xs, lus = [], []
        for _ in range(steps_needed):
            cx, clu = one_sweep(cx, clu)
            xs.append(cx.clone())
            lus.append(clu.clone())
        sweeps_done = burn_in + steps_needed
        new_state = MeasureSamplerState(
            configurations=cx.detach().clone(),
            sweeps=(state.sweeps if state is not None else 0) + sweeps_done,
            accepted=int(accepted_total.item()),
            attempts=sweeps_done * sampler.sweep_size * n_chains,
            guide_identity=gid,
        )
        sampler.diagnostics = {
            "mode": "metropolis",
            "n_samples_local": 0 if _warmup_only_sweeps is not None else n_samples,
            "n_chains": n_chains,
            "acceptance_rate": new_state.acceptance_rate,
            "guide_identity": gid,
            "guide_strength": eps,
            "guide_anchor_mode": "normalized_guide",
            "anchor_status": "found",
            "anchor_witness_from_probe": bool(anchor_probe_attempts > 0),
            "anchor_probe_attempts": anchor_probe_attempts,
            "anchor_probes_evaluated": anchor_probes_evaluated,
            "component_log_scales": comp_scales.tolist(),
            "fixed_component_log_scales": fixed_scales is not None,
        }
        if _warmup_only_sweeps is not None:
            sampler.diagnostics["sweeps_discarded"] = sweeps_done
            return MeasureBatch._empty((len(space.dims),), device, gid), new_state
        return MeasureBatch._from_sweeps(xs, lus, n_samples, parallel.rank, gid), new_state

    return before_collective(_run_chains_gm)
