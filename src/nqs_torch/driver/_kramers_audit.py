"""Frozen paired measurements, with a fresh shape fit for every deletion."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

import torch

from nqs_torch._precision.failure import NumericalFailure, before_collective, coordination_scope
from nqs_torch.estimator import KramersAudit, KramersObservations
from nqs_torch.estimator._cross_state import _check_measurement
from nqs_torch.estimator._kramers import paired_ritz, paired_statistics, refit_uncertainty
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
from nqs_torch.sampler import QuaternionicMetropolis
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
        if not isinstance(policy, QuaternionicMetropolis) or not isinstance(objective, NES):
            raise ValueError("audit_kramers requires QuaternionicMetropolis and marginal NES")
        objective._check_paired(H, source)
        if groups < 2 or n_discard < 0 or sweeps < 1 or n_chains < 1 or n_chains % parallel.size:
            raise ValueError(
                "need >=2 groups, positive sweeps, nonnegative burn-in and equal chain shards"
            )
        base = index(seed)
        end = base + 2 * parallel.size * groups
        if not 0 <= base < end <= (1 << 64) or any(
            base <= stream.initial_seed() < end
            for stream in (source.sampler_rng, source.estimator_rng)
        ):
            raise ValueError("use a fresh seed range disjoint from the training RNG streams")
        return QuaternionicMetropolis(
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
            action=(method, source.action_threshold, source.action_draws),
            rank_tol=objective.rank_tol,
        )
        model = before_collective(freeze_wavefunction_module, source.model)
        per_group = n_chains * sweeps
        state = MultiState(
            source.space,
            model=model,
            sampling=sampler,
            n_samples=per_group,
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
        plan = before_collective(
            state.prepare_memory_plan,
            H,
            objective=objective,
            atomic_step=False,
            n_samples=groups * per_group,
        )
        state.finalize_memory_plan(plan)
        history = []
        probabilities = []
        rates = []
        for i in range(groups):
            first = seed + 2 * (i * parallel.size + parallel.rank)
            state.sampler_rng.manual_seed(first)
            state.estimator_rng.manual_seed(first + 1)
            state.sampler_state = None
            batch = state.draw_tuple_batch()
            extra = auxiliary_pool(state, batch)
            rows = before_collective(
                paired_observations,
                H,
                state,
                batch.configurations,
                batch.log_measure,
                mirror=objective.mirror_pairs,
            )
            history.append(
                KramersObservations(batch, *rows, *(extra if extra is not None else (None, None)))
            )
            probabilities.append(batch.normalized_weights(parallel))
            rates.append([sampler.diagnostics["acceptance_rate"], sampler.diagnostics["move_rate"]])

        def fit(ids, *, pooled=False):
            def concatenate():
                entries = [history[i] for i in ids]
                data = PairedRows(
                    *(torch.cat([getattr(g, key) for g in entries]) for key in PairedRows._fields)
                )
                mass = torch.cat([probabilities[i] for i in ids]) / len(ids)
                x = (
                    torch.cat([g.batch.configurations for g in entries]).flatten(0, 1)
                    if pooled
                    else None
                )
                pool = None
                if sampler.fit_multiplier > 1:
                    pool = FitPool(
                        torch.cat([g.fit_phi for g in entries]),
                        torch.cat([g.fit_mass for g in entries]) / len(ids),
                    )
                return data, mass, x, pool

            rows, mass, x, pool = before_collective(concatenate)
            shape = fit_directions(
                rows,
                mass,
                parallel,
                solver=sampler.shape_solver,
                multiplier=sampler.fit_multiplier,
                auxiliary=pool,
                diagnostics=pooled,
            )
            phi, action, _, info = paired_marginal(
                rows, mass, parallel, diagnostic_rows=x, fit=shape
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
            measure=sampler.measure.identity,
            shape_solver=sampler.shape_solver,
            fit_multiplier=sampler.fit_multiplier,
            n_primary_tuples=groups * per_group,
            n_fit_tuples=groups * per_group * sampler.fit_multiplier,
            n_action_centers=groups
            * per_group
            * (source.n_states // 2 if objective.mirror_pairs else source.n_states),
            gram_rank=len(result.gram_eigenvalues),
        )
        stats = paired_statistics(
            tuple(history), phi, action, result, parallel, n_chains, min(32, sweeps - 1)
        )
        del phi, action
        rates = parallel.sum_(S.real.new_tensor(rates)) / parallel.size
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
