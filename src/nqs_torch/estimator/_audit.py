"""Frozen, independent physical measurements for single- and multi-state VMC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from operator import index
from secrets import randbits
from typing import TypedDict

import torch
from torch import nn

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.models.multistate import _same_space, freeze_wavefunction_module
from nqs_torch.sampler import ExactSum, GuidedMixture, MeasureBatch
from nqs_torch.stats import SamplingStats
from nqs_torch.stats._sampling import _sampling_panel

from ._cross_state import (
    SubspaceEstimate,
    _check_measurement,
    _PhysicalSampler,
    _wrap_states,
    estimate_subspace,
)
from ._jackknife import DEFAULT_DEGENERACY_GAP_TOL, _all_gather_small
from ._spectrum import RootTracking, _spectrum, _track_roots, _uncertainty

type _AuditSampling = ExactSum | _PhysicalSampler | MeasureBatch | None


class _AuditOptions(TypedDict, total=False):
    reference_states: nn.Module | Sequence[nn.Module] | None
    reference_energies: Sequence[float] | torch.Tensor | None
    tolerance: float | None
    confidence: float
    max_r_hat: float
    observables: Mapping[str, _ActionOperator] | None
    measure_spin: bool
    measure_one_rdm: bool
    spin_operator: _ActionOperator | None
    chunk_size: int
    action_method: ActionMethod
    action_threshold: float
    action_draws: int
    rank_tol: float
    require_full_rank: bool
    n_jackknife_blocks: int
    degeneracy_gap_tol: float
    execution: str
    retain_observations: bool


@dataclass(frozen=True)
class SpectrumAudit:
    """Physical roots, then gaps E_i - E_j in order i=1..K-1, j=0..i-1.

    `root_covariance` is K by K. `half_widths` cover roots and gaps jointly.
    `mixing` and `gap_mixing` describe per-root and paired gap influences.
    `max_chain_shift` and `influential_chain_ids` follow `values` and are
    available only for valid leave-one-chain-out spectra.
    `within_tolerance` is unavailable if the measurement is inconclusive
    or the caller supplied no reference and absolute tolerance.
    """

    estimate: SubspaceEstimate
    seed: int
    source: str
    values: torch.Tensor
    confidence: float
    root_covariance: torch.Tensor | None
    half_widths: torch.Tensor | None
    errors: torch.Tensor | None
    tolerance: float | None
    within_tolerance: bool | None
    mixing: tuple[SamplingStats, ...]
    tracking: RootTracking | None
    issues: tuple[str, ...]
    gap_mixing: tuple[SamplingStats, ...] = ()
    max_chain_shift: torch.Tensor | None = None
    influential_chain_ids: torch.Tensor | None = None

    @property
    def gaps(self) -> torch.Tensor:
        return self.values[self.estimate.effective_rank :]


def _mixing(result, parallel, max_r_hat, issues):
    rows = result.observations
    batch = rows.batch
    shift = owners = None
    # A chain split across workers cannot be diagnosed as two shorter chains.
    if result.sampling_diagnostics["blocking_scheme"] in (
        "chain_groups",
        "single_chain_time_blocks",
    ):
        if not len(batch.configurations):
            ids = []
        elif batch.time_ids is None:
            ids = None
        else:
            ids = batch.chain_ids.unique().tolist()
        partitions = _all_gather_small(ids, parallel)
        if any(part is None for part in partitions):
            issues.append("missing_chain_times")
            return (), None, None
        chains = [c for part in partitions for c in part]
        if len(chains) != len(set(chains)):
            issues.append("split_chain_history")
            return (), None, None

        replicas = result.jackknife_energies
        if (
            result.sampling_diagnostics["blocking_scheme"] == "chain_groups"
            and replicas is not None
        ):
            # _jackknife_ritz orders blocks by the original global chain labels.
            shifts = (_spectrum(replicas) - _spectrum(result.energies)).abs()
            shift, index = shifts.max(dim=0)
            owners = index.new_tensor(sorted(chains))[index]

    def influence():
        psi = rows.amplitudes @ result.eigenvectors
        residual = rows.actions @ result.eigenvectors - psi * result.energies
        return (psi.conj() * residual).real.unbind(1)

    stats = _sampling_panel(batch, before_collective(influence), parallel=parallel, pairwise=True)
    if stats[0].static_chains:
        issues.append("static_chains")
    if any(s.status in ("constant", "insufficient_history") for s in stats):
        issues.append("unresolved_mixing")
    if any(s.split_r_hat is not None and s.split_r_hat > max_r_hat for s in stats):
        issues.append("poor_mixing")
    return stats, shift, owners


def _reference(values, k, device):
    if values is None:
        return None
    if torch.as_tensor(values).is_complex():
        raise ValueError("reference energies must be real")
    roots = torch.as_tensor(values, device=device, dtype=torch.float64)
    if roots.shape != (k,) or not roots.isfinite().all() or (roots.diff() < 0).any():
        raise ValueError("provide one finite reference energy per root in ascending order")
    return _spectrum(roots)


@torch.no_grad()
def audit_subspace(
    H: _ActionOperator,
    *,
    states: nn.Module | Sequence[nn.Module],
    sampling: _AuditSampling = None,
    n_samples: int | None = None,
    seed: int | None = None,
    parallel: SampleParallel = SampleParallel(),
    reference_states: nn.Module | Sequence[nn.Module] | None = None,
    reference_energies: Sequence[float] | torch.Tensor | None = None,
    tolerance: float | None = None,
    confidence: float = 0.95,
    max_r_hat: float = 1.05,
    observables: Mapping[str, _ActionOperator] | None = None,
    measure_spin: bool = False,
    measure_one_rdm: bool = False,
    spin_operator: _ActionOperator | None = None,
    chunk_size: int = 4096,
    action_method: ActionMethod = "exact",
    action_threshold: float = 0.0,
    action_draws: int = 100,
    rank_tol: float = 1e-10,
    require_full_rank: bool = False,
    n_jackknife_blocks: int = 16,
    degeneracy_gap_tol: float = DEFAULT_DEGENERACY_GAP_TOL,
    execution: str = "auto",
    retain_observations: bool = False,
) -> SpectrumAudit:
    """Audit a copy of the current wavefunction on fresh physical rows.

    Defaults to a fresh GuidedMixture with 2048 global draws and a recorded
    random seed. ExactSum enumerates the physical space. A supplied MeasureBatch
    is explicitly labeled as provided and the caller owns its independence.
    Simultaneous intervals use block jackknife errors and Bonferroni Student
    critical values. They quantify measurement uncertainty at frozen parameters.
    Reference energies are used only after the physical Ritz solve.
    """
    exact = isinstance(sampling, ExactSum)
    supplied = isinstance(sampling, MeasureBatch)

    def validate(value):
        if not 0 < confidence < 1 or not isfinite(max_r_hat) or max_r_hat < 1:
            raise ValueError("require 0 < confidence < 1 and finite max_r_hat >= 1")
        if tolerance is not None and (
            reference_energies is None or not isfinite(tolerance) or tolerance < 0
        ):
            raise ValueError("a finite nonnegative tolerance requires reference energies")
        if n_samples is not None and (
            exact or supplied or isinstance(n_samples, bool) or index(n_samples) < 1
        ):
            raise ValueError("n_samples is a positive global count for a physical sampler only")
        return None if value is None else index(value) % (1 << 64)

    source = "exact" if exact else "provided" if supplied else "fresh"
    family, k = _wrap_states(states)
    device = model_device(family)
    devices = [device] if device.type == "cuda" else []

    def freeze(model):
        module, count = _wrap_states(model)
        if count != k or model_device(module) != device:
            raise ValueError("wavefunctions must have the same head count and device")
        space = getattr(H, "space", None)
        if (
            space is not None
            and getattr(module, "space", None) is not None
            and not _same_space(module.space, space)
        ):
            raise ValueError("wavefunctions and Hamiltonian must share the same space")
        return freeze_wavefunction_module(module)

    with coordination_scope(parallel, device), torch.random.fork_rng(devices=devices):
        seed = before_collective(validate, seed)
        ref = before_collective(_reference, reference_energies, k, device)
        _check_measurement(
            parallel,
            seed=seed,
            confidence=confidence,
            max_r_hat=max_r_hat,
            tolerance=tolerance,
            reference_energies=ref[:k].tolist()
            if ref is not None and parallel.group is not None
            else None,
            reference_states=reference_states is not None,
        )
        if seed is None:
            seed = parallel.broadcast_object(randbits(63) if parallel.rank == 0 else 0)
        frozen = before_collective(freeze, family)
        if sampling is None:
            sampler = GuidedMixture()
        elif isinstance(sampling, MeasureBatch):
            sampler = sampling
        elif type(sampling) is ExactSum:
            sampler = ExactSum(
                max_states=sampling.max_states, memory_budget_bytes=sampling.memory_budget_bytes
            )
        else:
            # Proposal tables are bound to the space used by estimate_subspace.
            space = getattr(H, "space", getattr(frozen, "space", None))
            sampler = before_collective(deepcopy, sampling, {id(space): space})

        def measure(model, policy, *, reference=False):
            return estimate_subspace(
                H,
                states=model,
                sampling=policy,
                parallel=parallel,
                n_samples=n_samples,
                seed=seed,
                chunk_size=chunk_size,
                action_method=action_method,
                action_threshold=action_threshold,
                action_draws=action_draws,
                rank_tol=rank_tol,
                require_full_rank=require_full_rank,
                execution=execution,
                retain_observations=True,
                n_jackknife_blocks=0 if reference else n_jackknife_blocks,
                degeneracy_gap_tol=degeneracy_gap_tol,
                observables=None if reference else observables,
                measure_spin=not reference and measure_spin,
                measure_one_rdm=not reference and measure_one_rdm,
                spin_operator=None if reference else spin_operator,
            )

        result = measure(frozen, sampler)
        issues: list[str] = []
        if result.rank_deficient:
            issues.append("rank_deficient")
        status = result.sampling_diagnostics["statistical_status"]
        if status not in ("exact_sum", "valid"):
            issues.append(status)
        stats, shift, owners = (
            _mixing(result, parallel, max_r_hat, issues) if status == "valid" else ((), None, None)
        )
        tracking = None
        if reference_states is not None and not result.rank_deficient:
            assert result.observations is not None
            other = before_collective(freeze, reference_states)
            previous = measure(
                other, sampler if exact else result.observations.batch, reference=True
            )
            if previous.rank_deficient:
                issues.append("reference_rank_deficient")
            else:
                tracking = _track_roots(previous, result, parallel)
        values = _spectrum(result.energies)
        errors = None if ref is None or result.rank_deficient else values - ref
        covariance, widths = _uncertainty(result, confidence)
        if (widths is not None and not widths.isfinite().all()) or (
            covariance is not None and not covariance.isfinite().all()
        ):
            issues.append("nonfinite_uncertainty")
        accepted = None
        if tolerance is not None and errors is not None and widths is not None and not issues:
            if (errors.abs() + widths <= tolerance).all():
                accepted = True
            elif (errors.abs() - widths > tolerance).any():
                accepted = False
        return SpectrumAudit(
            estimate=result if retain_observations else replace(result, observations=None),
            seed=seed,
            source=source,
            values=values,
            confidence=confidence,
            root_covariance=covariance,
            half_widths=widths,
            errors=errors,
            tolerance=tolerance,
            within_tolerance=accepted,
            mixing=stats[: result.effective_rank],
            gap_mixing=stats[result.effective_rank :],
            max_chain_shift=shift,
            influential_chain_ids=owners,
            tracking=tracking,
            issues=tuple(issues),
        )
