"""Cross-state matrix elements, transition observables and subspace estimates."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from operator import index
from typing import Any, Mapping, Protocol, Sequence

import torch

from nqs_torch._precision.failure import (
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import (
    amplitude_from_logs,
    global_amplitude_dtype,
    global_column_scales,
    log_scale_axes,
    model_device,
    rescale_signed_logs,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.hilbert import Space
from nqs_torch.local_energy._action import ActionMethod, apply_operator, apply_operator_pair
from nqs_torch.local_energy._values import _unique_state_rows
from nqs_torch.sampler import ExactSum, MeasureBatch

from ._density import OneBodyDensity, measure_density
from ._jackknife import (
    DEFAULT_DEGENERACY_GAP_TOL,
    _all_gather_small,
    _jackknife_error,
)
from ._ritz import GeneralizedRitzResult as GeneralizedRitzResult
from ._ritz import _equilibrate_ritz, _gram_column_norms, solve_generalized_ritz
from ._spin import SpinSquaredOperator
from ._subspace_statistics import subspace_statistics


class _PhysicalSampler(Protocol):
    """A frozen subspace estimate starts a fresh physical chain."""

    def sample_measure(
        self,
        space: Space,
        target: torch.nn.Module,
        /,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: None,
        parallel: SampleParallel,
        chunk_size: int,
    ) -> tuple[MeasureBatch, object]: ...


@dataclass(frozen=True)
class SubspaceObservations:
    """Rank-local rows in the same gauge and order as the measured Ritz pencil.

    For a positive-mass row, amplitudes and both actions include the common
    factor exp(-log_measure / 2 - log_scales). Zero-mass rows are zeroed.
    Weights include multiplicities and are unity for exact enumeration.
    """

    batch: MeasureBatch
    weights: torch.Tensor
    amplitudes: torch.Tensor
    actions: torch.Tensor
    independent_actions: torch.Tensor | None


@dataclass(frozen=True)
class SubspaceEstimate:
    """Frozen-parameter subspace S/H/O estimate, Ritz roots, transitions, and diagnostics."""

    energies: torch.Tensor
    eigenvectors: torch.Tensor
    overlap: torch.Tensor
    normalized_overlap: torch.Tensor
    hamiltonian: torch.Tensor
    gram_eigenvalues: torch.Tensor
    effective_rank: int
    rank_deficient: bool
    orthonormality_error: float
    anti_hermitian_S_norm: float
    anti_hermitian_H_norm: float
    physical_residual_norms: torch.Tensor | None = None
    variances: torch.Tensor | None = None
    spin_squared: torch.Tensor | None = None
    spin_variances: torch.Tensor | None = None
    observables: dict[str, torch.Tensor] = field(default_factory=dict)
    raw_observables: dict[str, torch.Tensor] = field(default_factory=dict)
    nes_direct_eigenvalues: torch.Tensor | None = None
    energy_errors: torch.Tensor | None = None
    gap_errors: torch.Tensor | None = None
    log_scales: torch.Tensor | None = None
    sampling_diagnostics: dict[str, Any] = field(default_factory=dict)
    jackknife_energies: torch.Tensor | None = None
    observations: SubspaceObservations | None = None
    one_rdm: OneBodyDensity | None = None

    @property
    def energy_sum_error(self) -> torch.Tensor | None:
        """Jackknife SE of the sum over roots, including correlations between roots."""
        if self.jackknife_energies is None:
            return None
        return _jackknife_error(self.jackknife_energies.sum(dim=-1))


def _check_measurement(parallel: SampleParallel, **settings) -> None:
    """Compare small global options before any rank chooses a reduction or a sampler."""
    if parallel.group is not None:
        for other in _all_gather_small(settings, parallel):
            for key, value in settings.items():
                if other[key] != value:
                    raise ValueError(f"measurement option {key} must match on all ranks")


def _wrap_states(states) -> tuple[Any, int]:
    """Accept a multi-state family or wrap a sequence in the public state container."""
    if callable(states) and (n_states := getattr(states, "n_states", None)) is not None:
        return states, int(n_states)
    if isinstance(states, torch.nn.Module):
        states = [states]
    if isinstance(states, Sequence) and not isinstance(states, (str, bytes)):
        if not states:
            raise ValueError("states sequence must be nonempty")

        from nqs_torch.models.multistate import StateCollection

        return StateCollection(states), len(states)
    raise TypeError("states must be a multi-state container or sequence of nn.Module states")


def _eval_family_amplitudes_frozen(
    family, x: torch.Tensor, log_scale: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Evaluate exp(-log_scale) * psi_a(x) [B, K] in FP64/complex128 with no_grad."""
    n = len(x)
    k = int(getattr(family, "n_states", 1))
    if n == 0:
        return torch.empty((0, k), dtype=torch.complex128, device=x.device)
    log_scale = log_scale_axes(log_scale, n, k, x.device)
    parts: list[torch.Tensor] = []
    amp_fn = getattr(family, "amplitude", None)
    for start in range(0, n, chunk_size):
        batch = x[start : start + chunk_size]
        sc = (
            log_scale[start : start + len(batch)]
            if log_scale.ndim and log_scale.shape[0] != 1
            else log_scale
        )
        if amp_fn is not None:
            val = amp_fn(batch, log_scale=sc)
        else:
            logs = family(batch)
            val = amplitude_from_logs(
                logs.to(torch.complex128 if logs.is_complex() else torch.float64), sc
            )
        parts.append(val.to(torch.complex128 if val.is_complex() else torch.float64))
    dt = parts[0].dtype
    for p in parts[1:]:
        dt = torch.promote_types(dt, p.dtype)
    return torch.cat([p.to(dt) for p in parts], dim=0)


def _frozen_rows(space, x, log_u, execution):
    """Reuse exact actions only for rows with the same frozen measure."""
    if len(x) < 2:
        return x, log_u, None
    dims = getattr(space, "dims", None)
    if dims is not None and (
        len(dims) != x.shape[1] or not ((x >= 0) & (x < x.new_tensor(dims))).all()
    ):
        raise ValueError("physical rows contain invalid local state IDs")
    unique, inverse = _unique_state_rows(x, dims, execution)
    if len(unique) == len(x):
        return x, log_u, None
    scales = log_u.new_full((len(unique),), -torch.inf)
    scales.scatter_reduce_(0, inverse, log_u, reduce="amax")
    if not torch.equal(scales[inverse], log_u):
        return x, log_u, None
    return unique, scales, inverse


def _sample_rows(sampling, space, device, family, n_samples, seed, parallel, chunk_size):
    if getattr(sampling, "is_exact_sum", False):
        x = before_collective(sampling.configurations, space, device=device, parallel=parallel)
        batch = MeasureBatch(x, torch.zeros(len(x), device=device, dtype=torch.float64))
        return batch, {
            "mode": "exact_sum",
            "n_states_local": len(x),
            "dimension": space.index.dimension,
        }
    if hasattr(sampling, "configurations") and hasattr(sampling, "log_measure"):
        batch = sampling
        info: dict[str, Any] = {"mode": "measure_batch"}
    elif hasattr(sampling, "sample_measure"):
        total = 2048 if n_samples is None else index(n_samples)
        _, local = parallel.partition(total)
        generator = torch.Generator(device=device).manual_seed(
            (seed + 2 * parallel.rank) % (1 << 64)
        )
        batch, _ = sampling.sample_measure(
            space,
            family,
            n_samples=local,
            generator=generator,
            state=None,
            parallel=parallel,
            chunk_size=chunk_size,
        )
        info = dict(getattr(sampling, "diagnostics", {}))
        info.setdefault("mode", "guided_mixture")
    else:
        raise TypeError("sampling must be ExactSum, a physical sampler, or a MeasureBatch")

    def prepare():
        if batch.configurations.ndim != 2:
            raise ValueError("estimate_subspace requires physical rows [B, L]")
        return batch.to(device) if isinstance(batch, MeasureBatch) else batch

    result = before_collective(prepare)
    info["n_rows_local"] = len(result.configurations)
    return result, info


def _residual_variances(psi, actions, coeff, energies, weights, parallel, other=None):
    """Use independent actions for the conjugate pair when edges are sampled."""
    center = psi * energies
    left = actions @ coeff - center
    if other is None:
        products = left.abs().square()
    else:
        right = other @ coeff - center
        products = (left.conj() * right).real
    return parallel.sum_((weights[:, None] * products).sum(dim=0))


@torch.no_grad()
def estimate_subspace(
    H: _ActionOperator,
    *,
    states: torch.nn.Module | Sequence[torch.nn.Module],
    sampling: ExactSum | _PhysicalSampler | MeasureBatch,
    observables: Mapping[str, _ActionOperator] | None = None,
    spin_operator: _ActionOperator | None = None,
    measure_spin: bool = False,
    measure_one_rdm: bool = False,
    n_samples: int | None = None,
    seed: int = 0,
    parallel: SampleParallel = SampleParallel(),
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
) -> SubspaceEstimate:
    """Independently estimate physical S/H/O matrices and Ritz eigenstates on frozen states.

    Works identically for ``ExactSum`` (physical D x K enumeration, never D^K) and
    common-measure Monte Carlo samplers (``GuidedMixture`` or pre-drawn ``MeasureBatch``).
    All matrices S, H, O share the exact same frozen column scales and measure ``u(x)``,
    so the unknown normalizing factor ``Z_u`` cancels identically in Ritz roots and
    transformed transition matrix elements ``C^H O C``.

    ``measure_one_rdm=True`` evaluates all spin-diagonal one-body transitions
    in the Ritz basis on the same rows, with exact single-particle hops.

    A valid block jackknife retains the ordered leave-one-block-out Ritz spectra in
    ``jackknife_energies[block, root]``. For paired changes use the same frozen
    ``MeasureBatch`` and the same block partition in both evaluations.
    Set ``retain_observations`` to keep the rank-local inputs for independent
    analysis. A supplied batch may share its storage with the returned data.
    Set ``measure_one_rdm`` to evaluate all spin-conserving one-body density
    and transition matrices on these same rows, in the physical Ritz basis.
    """
    family, k = _wrap_states(states)
    device = model_device(family)

    def prepare():
        space = getattr(H, "space", getattr(family, "space", None))
        if space is None:
            raise ValueError("Hamiltonian or states must expose a Hilbert Space")
        size = index(chunk_size)
        if size < 1:
            raise ValueError("chunk_size must be positive")
        if not isinstance(measure_one_rdm, bool):
            raise TypeError("measure_one_rdm must be a bool")
        if measure_one_rdm and space.fermion_layout[0] != 2:
            raise ValueError("one-body densities require a spatial-orbital SZ space")
        names = tuple(observables or ())
        if not all(isinstance(name, str) for name in names):
            raise TypeError("observable names must be strings")
        return space, size, names if parallel.group is None else tuple(sorted(names))

    is_exact = getattr(sampling, "is_exact_sum", False)
    scope = (
        nullcontext()
        if coordinated() or parallel.group is None
        else coordination_scope(parallel, device)
    )
    with scope:
        space, chunk_size, names = before_collective(prepare)
        _check_measurement(
            parallel,
            heads=k,
            sampling=type(sampling).__qualname__,
            exact=is_exact,
            samples=n_samples,
            seed=seed,
            action=(action_method, action_threshold, action_draws),
            ritz=(rank_tol, require_full_rank),
            statistics=(n_jackknife_blocks, degeneracy_gap_tol),
            spin=(measure_spin, spin_operator is not None),
            observables=names,
            one_rdm=measure_one_rdm,
        )
        stochastic = action_method != "exact" and action_threshold > 0
        est_gen = torch.Generator(device=device).manual_seed(
            (seed + 1000003 + 2 * parallel.rank) % (1 << 64)
        )
        batch, sampling_diag = _sample_rows(
            sampling, space, device, family, n_samples, seed, parallel, chunk_size
        )
        x = batch.configurations.to(device)
        weights = (
            torch.ones(len(x), dtype=torch.float64, device=device)
            if is_exact
            else batch.normalized_weights(parallel).to(device)
        )

        def physical_rows():
            # Keep the statistical observations, but exclude zero mass before any scale probes.
            measure = batch.log_measure.to(device=device, dtype=torch.float64)
            active = None
            rows = x
            if (
                getattr(batch, "weights", None) is not None
                or getattr(batch, "counts", None) is not None
            ):
                active = (weights > 0).nonzero().flatten()
                rows, measure = x[active], measure[active]
            if not bool(torch.isfinite(measure).all()):
                raise ValueError("positive-weight observations require a finite log measure")
            inverse = None
            if not is_exact and not stochastic and execution == "auto":
                rows, measure, inverse = _frozen_rows(space, rows, measure, execution)
            return rows, measure, inverse, active

        rows, measure, inverse, active = before_collective(physical_rows)

        def restore(value):
            if inverse is not None:
                value = value[inverse]
            if active is not None:
                return value.new_zeros((len(x), k)).index_copy_(0, active, value)
            return value

        row_shift = 0.5 * measure
        col_scales, logs = global_column_scales(
            family, rows, chunk_size, parallel, row_shift=None if is_exact else row_shift
        )
        total_scale = row_shift[:, None] + col_scales[None, :]

        def local_amplitude_and_action():
            f = (
                _eval_family_amplitudes_frozen(family, rows, total_scale, chunk_size)
                if logs is None
                else rescale_signed_logs(logs, total_scale)
            )
            if action_method != "exact" and action_threshold > 0:
                h, h_pair = apply_operator_pair(
                    H,
                    family,
                    rows,
                    log_scale=total_scale,
                    chunk_size=chunk_size,
                    execution=execution,
                    threshold=action_threshold,
                    n_draws=action_draws,
                    generator=est_gen,
                    method=action_method,
                )
            else:
                h = apply_operator(
                    H,
                    family,
                    rows,
                    log_scale=total_scale,
                    chunk_size=chunk_size,
                    execution=execution,
                    method=action_method,
                    threshold=action_threshold,
                    n_draws=action_draws,
                )
                h_pair = None
            return restore(f), restore(h), None if h_pair is None else restore(h_pair)

        f, h, h_pair = before_collective(local_amplitude_and_action)
        mat_dtype = global_amplitude_dtype(parallel, f, h, h_pair)
        f_c, h_c = f.to(mat_dtype), h.to(mat_dtype)
        wf = weights[:, None] * f_c
        S = parallel.sum_(wf.mH @ f_c)
        H_sub = parallel.sum_(wf.mH @ h_c)
        norm_S = _equilibrate_ritz(S, _gram_column_norms(S))

        ritz = solve_generalized_ritz(
            S,
            H_sub,
            rank_tol=rank_tol,
            require_full_rank=require_full_rank,
            compute_nes_direct=True,
        )

        C = ritz.eigenvectors.to(mat_dtype)
        psi = f_c @ C
        variances = _residual_variances(
            psi,
            h_c,
            C,
            ritz.energies,
            weights,
            parallel,
            None if h_pair is None else h_pair.to(mat_dtype),
        )

        def observable(op, *, variance=False):
            action = before_collective(
                apply_operator,
                op,
                family,
                rows,
                log_scale=total_scale,
                chunk_size=chunk_size,
                execution=execution,
                method="exact",
            )
            dtype = global_amplitude_dtype(parallel, wf, action)
            values = restore(action).to(dtype)
            matrix = parallel.sum_(wf.to(dtype).mH @ values)
            coeff = C.to(dtype)
            projected = coeff.mH @ matrix @ coeff
            residual = None
            if variance:
                residual = _residual_variances(
                    psi, values, coeff, projected.diagonal().real, weights, parallel
                )
            return matrix, projected, residual

        spin_sq = spin_var = None
        if measure_spin or spin_operator is not None:
            op = spin_operator if spin_operator is not None else SpinSquaredOperator(space)
            _, projected, spin_var = observable(op, variance=True)
            spin_sq = projected.diagonal().real

        ritz_obs = {}
        raw_obs = {}
        if observables:
            for name in names:
                raw_obs[name], ritz_obs[name], _ = observable(observables[name])

        density = None
        if measure_one_rdm:

            def neighbor(y, row):
                if type(sampling) is ExactSum and parallel.size == 1:
                    return psi[space.index.rank(y)]
                values = _eval_family_amplitudes_frozen(family, y, total_scale[row], chunk_size)
                return values.to(mat_dtype) @ C

            density = measure_density(
                space,
                rows,
                weights,
                psi,
                active,
                inverse,
                neighbor,
                chunk_size,
                execution,
                parallel,
            )

        jk = subspace_statistics(
            sampling_diag,
            batch,
            weights,
            f_c,
            h_c,
            psi,
            ritz,
            variances,
            parallel=parallel,
            rank_tol=rank_tol,
            n_jackknife_blocks=n_jackknife_blocks,
            degeneracy_gap_tol=degeneracy_gap_tol,
            is_exact=is_exact,
            stochastic=stochastic,
            inverse=inverse if active is None else None,
        )

        return SubspaceEstimate(
            energies=ritz.energies,
            eigenvectors=C,
            overlap=S,
            normalized_overlap=norm_S,
            hamiltonian=H_sub,
            gram_eigenvalues=ritz.gram_eigenvalues,
            effective_rank=ritz.effective_rank,
            rank_deficient=ritz.rank_deficient,
            orthonormality_error=ritz.orthonormality_error,
            anti_hermitian_S_norm=ritz.anti_hermitian_S_norm,
            anti_hermitian_H_norm=ritz.anti_hermitian_H_norm,
            physical_residual_norms=variances.clamp_min(0).sqrt(),
            variances=variances,
            spin_squared=spin_sq,
            spin_variances=spin_var,
            observables=ritz_obs,
            raw_observables=raw_obs,
            one_rdm=density,
            nes_direct_eigenvalues=ritz.nes_direct_eigenvalues,
            energy_errors=jk.energy_errors,
            gap_errors=jk.gap_errors,
            jackknife_energies=jk.energies,
            log_scales=col_scales,
            sampling_diagnostics=sampling_diag,
            observations=(
                SubspaceObservations(batch, weights, f_c, h_c, h_pair)
                if retain_observations
                else None
            ),
        )
