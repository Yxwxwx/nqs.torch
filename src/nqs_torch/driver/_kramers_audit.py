"""Frozen paired measurements, with a fresh shape fit for every deletion."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch.estimator import KramersAudit, KramersObservations
from nqs_torch.estimator._cross_state import _check_measurement
from nqs_torch.estimator._kramers import paired_ritz, paired_statistics, refit_uncertainty
from nqs_torch.estimator._spectrum import _spectrum
from nqs_torch.models.multistate import freeze_wavefunction_module
from nqs_torch.objective import NES
from nqs_torch.objective._paired import (
    PairedRows,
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
    n_chains: int,
    n_discard: int,
    sweeps: int,
    action_method: ActionMethod | None,
    retain_observations: bool,
) -> KramersAudit:
    parallel, device = source.parallel, source.device
    method = source.action_method if action_method is None else action_method

    def options():
        policy = source.sampling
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
            rows = before_collective(
                paired_observations,
                H,
                state,
                batch.configurations,
                batch.log_measure,
                mirror=objective.mirror_pairs,
            )
            history.append(KramersObservations(batch, *rows))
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
                return data, mass, x

            rows, mass, x = before_collective(concatenate)
            phi, action, _, info = paired_marginal(rows, mass, parallel, diagnostic_rows=x)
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
        )
        stats = paired_statistics(
            tuple(history), phi, action, result, parallel, n_chains, min(32, sweeps - 1)
        )
        del phi, action
        rates = parallel.sum_(S.real.new_tensor(rates)) / parallel.size
        info.update(acceptance=rates[:, 0].tolist(), motion=rates[:, 1].tolist())
        replicas, individual = [], []
        for i in ids:
            try:
                replicas.append(fit(ids[:i] + ids[i + 1 :])[0])
                individual.append(fit([i])[0])
            except (ValueError, RuntimeError) as exc:
                exc.add_note(f"paired measurement refit at group {i}")
                raise
        deletions = torch.stack(replicas)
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
