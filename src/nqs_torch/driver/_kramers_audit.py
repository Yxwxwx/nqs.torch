"""Frozen paired measurements, with a fresh shape fit for every deletion."""

from __future__ import annotations

from math import isfinite
from operator import index
from typing import TYPE_CHECKING, cast

import torch

from nqs_torch._precision.failure import NumericalFailure, before_collective, coordination_scope
from nqs_torch.estimator import KramersAudit, KramersObservations
from nqs_torch.estimator._cross_state import _check_measurement
from nqs_torch.estimator._kramers import (
    _CLUSTER_SEED_TAG,
    cluster_bootstrap,
    paired_ritz,
    paired_statistics,
    refit_uncertainty,
    unresolved_pairs,
)
from nqs_torch.estimator._spectrum import _spectrum
from nqs_torch.models.multistate import freeze_wavefunction_module
from nqs_torch.objective import NES
from nqs_torch.objective._paired import (
    FitPool,
    PairedRows,
    auxiliary_pool,
    fit_directions,
    paired_marginal,
    paired_observations,
)
from nqs_torch.sampler import PositivePairMetropolis, QuaternionicMetropolis
from nqs_torch.sampler._pair_groups import extract_group
from nqs_torch.vqs import MultiState

if TYPE_CHECKING:
    from nqs_torch.local_energy._action import ActionMethod


@torch.no_grad()
def audit_pairs(
    H,
    source: MultiState,
    objective,
    *,
    seed: int,
    groups: int,
    sampling,
    shape_solver,
    fit_multiplier,
    batch_groups: bool,
    degeneracy_gap_tol: float,
    cluster_replicates: int,
    n_chains: int,
    n_discard: int,
    sweeps: int,
    action_method: ActionMethod | None,
    retain_observations: bool,
) -> KramersAudit:
    parallel, device = source.parallel, source.device
    method = source.action_method if action_method is None else action_method

    def options():
        policy = source.sampling if sampling is None else sampling
        if not isinstance(
            policy, (QuaternionicMetropolis, PositivePairMetropolis)
        ) or not isinstance(objective, NES):
            raise ValueError("audit_kramers requires a paired sampler and marginal NES")
        objective._check_paired(H, source)
        if (
            not isfinite(degeneracy_gap_tol)
            or degeneracy_gap_tol < 0
            or index(cluster_replicates) < 2
        ):
            raise ValueError(
                "require nonnegative finite cluster tolerance and at least two resamples"
            )
        if groups < 2 or n_discard < 0 or sweeps < 1 or n_chains < 1 or n_chains % parallel.size:
            raise ValueError(
                "need >=2 groups, positive sweeps, nonnegative burn-in and equal chain shards"
            )
        base = index(seed)
        end = base + 2 * parallel.size * groups
        if not 0 <= base < end <= (1 << 64):
            raise ValueError("invalid paired audit seed range")

        if isinstance(policy, PositivePairMetropolis):
            if shape_solver is not None or fit_multiplier is not None:
                raise ValueError("positive pairs exclude Tyler fitting")
            sampler = PositivePairMetropolis(
                row_offset=policy.row_offset,
                pilot=policy.pilot,
                n_chains=n_chains // parallel.size,
                n_discard=n_discard,
                row_jump=policy.row_jump,
            )
        else:
            sampler = QuaternionicMetropolis(
                beta=policy.measure.beta,
                row_floor=policy.measure.row_floor,
                n_chains=n_chains // parallel.size,
                n_discard=n_discard,
                row_jump=policy.row_jump,
                tuple_jump=policy.tuple_jump,
                cache_rows=policy.cache_rows,
                shape_solver=policy.shape_solver if shape_solver is None else shape_solver,
                fit_multiplier=policy.fit_multiplier if fit_multiplier is None else fit_multiplier,
            )

        # CPU MT19937 consumes only the low 32 seed bits. Check wrapped ranges too.
        modulus = 1 << (32 if device.type == "cpu" else 64)
        primary = source.sampler_rng.initial_seed()
        training = (
            primary,
            primary ^ getattr(source.sampling, "_extra_seed_tag", 0),
            source.estimator_rng.initial_seed(),
        )
        if any(
            ((s ^ tag) - base) % modulus < end - base
            for s in training
            for tag in (0, sampler._extra_seed_tag)
        ) or any((s ^ _CLUSTER_SEED_TAG) % modulus == base % modulus for s in training):
            raise ValueError("use a fresh seed range disjoint from the training RNG streams")
        return sampler

    with (
        coordination_scope(parallel, device),
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
    ):
        sampler = before_collective(options)
        _check_measurement(
            parallel,
            seed=seed,
            groups=groups,
            n_chains=n_chains,
            sweeps=sweeps,
            policy=sampler.checkpoint_config(),
            batch_groups=batch_groups,
            degeneracy_gap_tol=degeneracy_gap_tol,
            cluster_replicates=cluster_replicates,
            action=(method, source.action_threshold, source.action_draws),
            rank_tol=objective.rank_tol,
        )
        if batch_groups:
            sampler.n_chains *= groups
            sampler._group_seeds = tuple(
                seed + 2 * (i * parallel.size + parallel.rank) for i in range(groups)
            )
        model = before_collective(freeze_wavefunction_module, source.model)
        per_group = n_chains * sweeps
        state = MultiState(
            source.space,
            model=model,
            sampling=sampler,
            n_samples=groups * per_group if batch_groups else per_group,
            parallel=parallel,
            device=device,
            seed=seed,
            chunk_size=source.requested_chunk_size,
            memory=source.memory,
            execution=source.execution,
            action_method=method,
            action_threshold=source.action_threshold,
            action_draws=source.action_draws,
        )
        before_collective(objective._check_paired, H, state)
        plan = before_collective(
            state.prepare_memory_plan,
            H,
            objective=objective,
            atomic_step=False,
            n_samples=groups * per_group,
        )
        state.finalize_memory_plan(plan)
        if isinstance(sampler, PositivePairMetropolis):
            pilot_rng = torch.Generator(device=device).manual_seed(
                (seed + 2 * parallel.rank) ^ sampler._extra_seed_tag
            )
            with state.value_scope():
                sampler._audit_guide = sampler._guide(
                    state.space, state.model, pilot_rng, parallel, state.chunk_size
                )
            solver, multiplier = "none", 1
        else:
            solver, multiplier = sampler.shape_solver, sampler.fit_multiplier
        combined = state.draw_tuple_batch() if batch_groups else None
        history = []
        probabilities = []
        rates = []
        for i in range(groups):
            first = seed + 2 * (i * parallel.size + parallel.rank)
            state.sampler_rng.manual_seed(first)
            state.estimator_rng.manual_seed(first + 1)
            state.sampler_state = None
            batch = (
                state.draw_tuple_batch()
                if combined is None
                else extract_group(combined, i, groups, sweeps, parallel.rank)
            )
            extra = auxiliary_pool(state, batch)
            rows = before_collective(
                paired_observations,
                H,
                state,
                batch.configurations,
                batch.log_measure,
                mirror=objective.mirror_pairs,
                guide=batch.positive,
            )
            history.append(
                KramersObservations(
                    batch,
                    *rows,
                    None if extra is None else extra.phi,
                    None if extra is None else extra.mass,
                )
            )
            probabilities.append(batch.normalized_weights(parallel))
            if combined is None:
                rates.append(
                    [sampler.diagnostics["acceptance_rate"], sampler.diagnostics["move_rate"]]
                )

        def fit(ids, *, pooled=False):
            def concatenate():
                entries = [history[i] for i in ids]
                data = PairedRows(
                    torch.cat([g.phi for g in entries]),
                    torch.cat([g.action for g in entries]),
                    torch.cat([g.scale for g in entries]),
                    None if solver == "none" else torch.cat([g.log_t for g in entries]),
                )
                mass = torch.cat([probabilities[i] for i in ids]) / len(ids)
                x = (
                    torch.cat([g.batch.configurations for g in entries]).flatten(0, 1)
                    if pooled
                    else None
                )
                pool = None
                if multiplier > 1:
                    pool = FitPool(
                        torch.cat([g.fit_phi for g in entries]),
                        torch.cat([g.fit_mass for g in entries]) / len(ids),
                        torch.cat([g.batch.fit_batch.configurations for g in entries])
                        if pooled
                        else None,
                    )
                return data, mass, x, pool

            rows, mass, x, pool = before_collective(concatenate)
            shape = fit_directions(
                rows,
                mass,
                parallel,
                solver=solver,
                multiplier=multiplier,
                auxiliary=pool,
                diagnostics=pooled,
            )
            phi, action, _, info = paired_marginal(
                rows, mass, parallel, diagnostic_rows=x, fit=shape, pool=pool, multiplier=multiplier
            )
            S = parallel.sum_(phi.mH @ phi)
            F = parallel.sum_(phi.mH @ action)
            result, split, defects = before_collective(paired_ritz, S, F, objective.rank_tol)
            energies = result.energies.view(-1, 2).mean(1)
            info.update(defects)
            return _spectrum(energies), S, F, split, info, phi, action, result

        ids = list(range(groups))
        values, S, F, split, info, phi, action, result = fit(ids, pooled=True)
        energies = values[: source.n_states // 2]
        info.update(
            gram_eigenvalues=result.gram_eigenvalues.tolist(),
            method=method,
            groups=groups,
            n_chains=n_chains,
            n_discard=n_discard,
            sweeps=sweeps,
            measure=sampler.guide_identity,
            shape_solver=solver,
            fit_multiplier=multiplier,
            n_primary_tuples=groups * per_group,
            n_fit_tuples=cast(int, info.pop("n_fit_tuples_local")) * parallel.size,
            n_action_centers=groups
            * per_group
            * (source.n_states // 2 if objective.mirror_pairs else source.n_states),
            gram_rank=len(result.gram_eigenvalues),
        )
        if isinstance(sampler, PositivePairMetropolis):
            assert sampler._audit_guide is not None
            info.update(
                conditional_on_guide=True,
                log_tail=sampler._audit_guide.log_tail,
                pilot=sampler.checkpoint_config()["pilot"],
            )
        stats = paired_statistics(
            tuple(history), phi, action, result, parallel, n_chains, min(32, sweeps - 1)
        )
        del phi, action
        local_rates = (
            sampler.diagnostics["group_rates"] if batch_groups else S.real.new_tensor(rates)
        )
        rates = parallel.sum_(local_rates) / parallel.size
        info.update(batch_groups=batch_groups)
        info.update(acceptance=rates[:, 0].tolist(), motion=rates[:, 1].tolist())
        failures: dict[str, str] = {}
        singles: dict[str, str] = {}

        def refit(selection, i, errors):
            try:
                return fit(selection)[0]
            except (ValueError, NumericalFailure) as exc:
                errors[str(i)] = str(exc)
                return torch.full_like(values, torch.nan)

        deletions = torch.stack([refit(ids[:i] + ids[i + 1 :], i, failures) for i in ids])
        individual = [refit([i], i, singles) for i in ids]
        info.update(failed_deletions=failures, failed_groups=singles)
        if failures:
            bias = torch.full_like(values, torch.nan)
            covariance = values.new_full((len(values), len(values)), torch.nan)
        else:
            bias, covariance = refit_uncertainty(values, deletions)
        clusters = unresolved_pairs(energies, covariance, degeneracy_gap_tol)
        if clusters:
            info["cluster_bootstrap"] = cluster_bootstrap(
                groups, clusters, S, result.eigenvectors, fit, seed, cluster_replicates
            )
            # Keep the ordered spectrum for diagnostics. Withhold isolated-root errors.
            mask = torch.zeros_like(energies, dtype=torch.bool)
            for first, end in clusters:
                mask[first:end] = True
            hi, lo = torch.tril_indices(len(energies), len(energies), offset=-1, device=device)
            invalid = torch.cat((mask, mask[hi] | mask[lo]))
            covariance = covariance.masked_fill(invalid[:, None] | invalid[None], torch.nan)
            bias = bias.masked_fill(invalid, torch.nan)
        return KramersAudit(
            seed,
            energies,
            values,
            covariance,
            bias,
            deletions,
            torch.stack(individual),
            S,
            F,
            split,
            info,
            stats,
            tuple(history) if retain_observations else None,
        )
