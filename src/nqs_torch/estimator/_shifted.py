"""Physical moments of a single shifted state. No optimization or eigensolve."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import SimpleNamespace

import torch

from nqs_torch._precision.failure import NumericalValueError, before_collective, coordination_scope
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.local_energy._linear import LinearRows
from nqs_torch.sampler._multistate import GuidedMixture, MeasureBatch, NESMetropolis

from ._cross_state import (
    _estimate_mcmc_tau_int,
    _jackknife_error,
    _largest_equal_blocks,
    _physical_support,
)


def validate_shift(omega, eta):
    for value in (omega, eta):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError("omega and eta must be finite real numbers")
    if eta < 0:
        raise ValueError("eta must be nonnegative")


def _validate_state(state):
    if state.n_states != 1 or state.action_method != "exact":
        raise ValueError("ShiftedTarget requires one state and action_method='exact'")
    return _physical_layout(state)


def _physical_layout(state):
    if state._fixed_tuple_batch is not None or isinstance(state.sampling, NESMetropolis):
        raise TypeError("ShiftedTarget requires physical samples, not NES tuples")
    if state._fixed_measure_batch is None and isinstance(state.sampling, GuidedMixture):
        if state.sampling.mode != "importance" and state.sampling.guide_strength <= 0:
            raise ValueError("ShiftedTarget requires a positive full-support guide")
    for m in state.model.modules():
        if m.training and isinstance(
            m, (torch.nn.modules.dropout._DropoutNd, torch.nn.modules.batchnorm._BatchNorm)
        ):
            raise ValueError("ShiftedTarget requires deterministic evaluation, call model.eval()")
    return RealParameterLayout(state.model)


def _validate_batch(state, batch):
    if not isinstance(batch, MeasureBatch):
        raise TypeError("expected a physical MeasureBatch")
    if (
        batch.configurations.device != torch.empty(0, device=state.device).device
        or not batch.log_measure.isfinite().all()
    ):
        raise ValueError("the physical batch must be on the model device with finite log_measure")
    if batch.counts is not None and (
        batch.counts.is_floating_point()
        or batch.counts.is_complex()
        or batch.counts.dtype == torch.bool
    ):
        raise ValueError("draw counts must be integers")
    if (
        state._memory_plan is not None
        and len(batch.configurations) > state._memory_plan["physical_eval_rows_local"]
    ):
        raise MemoryError("physical sampler returned more rows than planned")
    if state._fixed_measure_batch is not None:
        state.space.check(batch.configurations, execution=state.execution)


def _coverage(rows, weights, batch, exact, state):
    parallel = state.parallel

    def active_rows():
        active = rows.log_w.isfinite()
        return rows.x[active].flatten()

    active = before_collective(active_rows)
    width = rows.x.shape[1]
    if exact or parallel.group is None:
        distinct = sum(parallel.row_counts(len(active) // width, rows.device))
    else:
        counts = parallel.row_counts(len(active), rows.device)

        def check_gather_budget():
            plan = state._memory_plan
            if plan is not None:
                # Empty or short ranks still receive the padded global support.
                extra = max(0, max(counts) - width * plan["physical_eval_rows_local"])
                if 32 * extra * parallel.size > plan["workspace_bytes"]:
                    raise MemoryError("uneven physical support exceeds the local gather budget")

        before_collective(check_gather_budget)
        union = parallel.gather_vector(active, counts).view(-1, width)
        distinct = before_collective(lambda: len(torch.unique(union, dim=0)))
    if distinct < 2 and not exact and rows.singleton is False:
        raise NumericalValueError(
            "a single positive-weight physical center cannot resolve the shifted residual"
        )
    repeats = torch.ones_like(weights) if batch.counts is None else batch.counts
    draws = parallel.sum_(repeats.sum().to(torch.int64))
    return distinct, int(draws)


def _moments(f, a, eta, parallel):
    mass, cross = parallel.sum_(torch.stack(((f.conj() * f).sum(), (f.conj() * a).sum())))
    mass = mass.real
    if not (mass.isfinite() and mass > 0):
        raise NumericalValueError("zero or nonfinite physical norm Z")
    z = cross / mass
    error = a - z * f
    v = parallel.sum_(error.abs().square().sum()) / mass
    d = z.abs().square() + v + eta * eta
    denominator = mass * d
    if not (
        denominator.isfinite() and denominator > 0 and d.isfinite() and (z.real / d).isfinite()
    ):
        raise NumericalValueError("invalid shifted denominator D (pole or numerical range failure)")
    imag = z.imag if z.is_complex() else z.new_zeros(())
    return mass, z, error, v, d, imag


@dataclass
class ShiftedRows:
    operator: LinearRows
    layout: RealParameterLayout
    revision: tuple
    batch: MeasureBatch
    scale: torch.Tensor
    f: torch.Tensor
    a: torch.Tensor
    mass: torch.Tensor
    z: torch.Tensor
    error: torch.Tensor
    v: torch.Tensor
    d: torch.Tensor
    imag: torch.Tensor
    diagnostics: dict

    def verify(self):
        self.layout.verify()
        if self.layout.version_signature() != self.revision:
            raise RuntimeError("model parameters or buffers changed during shifted evaluation")


@torch.no_grad()
def shifted_rows(h, state, omega, eta):
    parallel = state.parallel
    layout = before_collective(_validate_state, state)
    revision = layout.version_signature()
    components = [state.model.state_view(0)]
    if state._fixed_measure_batch is not None or getattr(state.sampling, "is_exact_sum", False):
        batch, exact = before_collective(state.draw_physical_batch, components)
        mode = "exact_sum" if exact else "fixed"
    else:
        batch, exact = state.draw_physical_batch(components)
        mode = getattr(state.sampling, "diagnostics", {}).get("mode", "custom")
    before_collective(_validate_batch, state, batch)
    weights = batch.normalized_weights(parallel)
    rows = before_collective(
        LinearRows, h, state, batch.configurations, weights, batch.log_measure.double(), omega
    )
    distinct, draws = _coverage(rows, weights, batch, exact, state)
    local, info, kets = before_collective(rows.forward)
    scale, width, complex_flag = parallel.max_(info.clone()).unbind()
    if not scale.isfinite() or not width.isfinite():
        raise NumericalValueError("nonfinite rows or no representable physical support")
    # Ranks can have different local log scales and empty ranks have no dtype witness.
    local_peak = info[0]
    f, a = (
        local.to(torch.complex128 if complex_flag else torch.float64) * (local_peak - scale).exp()
    )
    mass, z, error, v, d, imag = _moments(f, a, eta, parallel)
    variance = v + imag.square()
    repeats = torch.ones_like(weights) if batch.counts is None else batch.counts.clamp_min(1)
    shares = torch.stack(
        (f.abs().square() / mass, (a.abs().square() + (eta * f).abs().square()) / (mass * d))
    )
    ess = parallel.sum_((shares.square() / repeats).sum(1)).reciprocal()
    maximum = parallel.max_((shares / repeats).amax(1) if len(weights) else weights.new_zeros(2))
    physical_ess, action_ess = ess.tolist()
    physical_max, action_max = maximum.tolist()
    diagnostics = dict(
        route="shifted",
        omega=omega,
        eta=eta,
        is_exact_sum=exact,
        sampling_mode=mode,
        n_samples_global=draws,
        n_distinct_physical_rows_global=distinct,
        ket_rows_local=kets,
        physical_ess=physical_ess,
        action_ess=action_ess,
        physical_max_share=physical_max,
        action_max_share=action_max,
        low_ess=not exact and min(physical_ess, action_ess) < max(2, 0.01 * draws),
        d=float(d),
        variance_phys=float(variance),
        imag_z=float(imag),
        action_rms=float((z.abs().square() + v).sqrt()),
        residual_sq_over_D=float(v / d / d),
        near_pole=bool(d.sqrt() <= torch.finfo(torch.float64).eps ** 0.5 * width),
        root_status="unverified",
    )
    result = ShiftedRows(
        rows, layout, revision, batch, scale, f, a, mass, z, error, v, d, imag, diagnostics
    )
    before_collective(result.verify)
    return result


def _spectral_window(spectrum, omega, eta, target_index) -> dict:
    if spectrum is None:
        if target_index is not None:
            raise ValueError("a root index requires a reference spectrum in the active sector")
        return {}
    energies = torch.as_tensor(spectrum, dtype=torch.float64, device="cpu").detach()
    if (
        energies.ndim != 1
        or not len(energies)
        or not energies.isfinite().all()
        or (energies.diff() < 0).any()
    ):
        raise ValueError("expected a sorted, finite spectrum")
    delta = omega - energies
    if not eta and (delta == 0).any():
        raise ValueError("omega is a pole in the supplied spectrum")
    if not (delta < 0).any():
        raise ValueError("no level above omega in the supplied spectrum")
    transformed = delta / (delta.square() + eta * eta)
    if not transformed.isfinite().all():
        raise ValueError("spectral transformation is outside the numerical range")
    indices = torch.where(torch.isclose(transformed, transformed.min(), atol=0, rtol=1e-12))[0]
    cluster = energies[indices]
    tie = bool((cluster != cluster[0]).any())
    if target_index is not None and (tie or target_index not in indices.tolist()):
        raise ValueError("the shifted minimum does not isolate the requested level")
    return dict(
        selected_indices=indices.tolist(),
        selected_energy=float(cluster[0]) if not tie else None,
        window_status="transformed_tie"
        if tie
        else "physical_cluster"
        if len(cluster) > 1
        else "isolated",
    )


def _statistics(data, parallel, omega, eta, max_blocks) -> tuple[str, dict[str, float] | None]:
    batch, info = data.batch, data.diagnostics
    mode = info["sampling_mode"]
    if mode == "exact_sum":
        return "exact_sum", None
    counts = parallel.row_counts(len(data.f), data.f.device)
    size = sum(counts)
    offset = sum(counts[: parallel.rank])
    ids = torch.arange(len(data.f), device=data.f.device) + offset
    if mode in ("importance", "ar_mixture"):
        blocks = _largest_equal_blocks(size, max_blocks)
        if not blocks:
            return "insufficient_iid_blocks", None
        labels = ids // (size // blocks)
    else:

        def local_chains():
            chain, time = batch.chain_ids, batch.time_ids
            if not len(data.f):
                return ids, 0, 0, 0, 0, 0.0
            if chain is None or time is None or batch.counts is not None:
                return ids, 0, -1, 0, 0, 0.0
            _, labels, lengths = torch.unique(chain, return_inverse=True, return_counts=True)
            if len(torch.unique(torch.stack((chain, time), 1), dim=0)) != len(chain):
                return ids, 0, -1, 0, 0, 0.0
            motion = _physical_support(batch.configurations, torch.ones_like(data.f.real), chain)
            series = (data.f.conj() * data.error).real
            tau = max(
                _estimate_mcmc_tau_int(s, chain, time) or 1.0
                for s in (series, data.error.abs().square(), data.f.abs().square())
            )
            return (
                labels,
                len(lengths),
                int(lengths.min()),
                int(lengths.max()),
                motion["n_static_chains_local"],
                tau,
            )

        labels, n, short, long, static, tau = before_collective(local_chains)
        total = parallel.row_counts(n, data.f.device)
        stats = data.f.real.new_tensor([-short if len(data.f) else -torch.inf, long, tau])
        neg_short, longest, tau = parallel.max_(stats).tolist()
        frozen = int(parallel.sum_(ids.new_tensor(static)))
        if neg_short > 0:
            return "missing_chain_metadata", None
        info.update(n_chains=sum(total), n_static_chains=frozen, tau_int=tau)
        if frozen == sum(total):
            return "static_chains", None
        if -neg_short != longest or longest <= tau or longest < 4:
            return "insufficient_chain_length", None
        # Delete whole independent chains of equal length, never individual MCMC rows.
        chains = sum(total)
        blocks = next((b for b in range(min(chains, max_blocks), 1, -1) if chains % b == 0), None)
        if not blocks:
            return "insufficient_chain_blocks", None
        labels = (labels + sum(total[: parallel.rank])) // (chains // blocks)
    info["jackknife_blocks"] = blocks
    replicas = []
    try:
        for i in range(blocks):
            keep = labels != i
            _, z, _, v, d, imag = _moments(data.f[keep], data.a[keep], eta, parallel)
            replicas.append(torch.stack((omega - z.real, -imag, v + imag.square(), z.real / d, d)))
    except NumericalValueError:
        return "invalid_replica", None
    errors = _jackknife_error(torch.stack(replicas))
    if not errors.isfinite().all():
        return "nonfinite_errors", None
    return "valid", dict(
        zip(
            ("physical_energy", "energy_imag", "variance_phys", "loss", "d"),
            errors.tolist(),
            strict=True,
        )
    )


@dataclass(frozen=True)
class ShiftedEstimate:
    """Frozen physical observables and statistical status, independent of optimizer state."""

    physical_energy: float
    energy_imag: float
    variance_phys: float
    loss: float
    d: float
    statistical_status: str
    standard_errors: dict[str, float] | None
    root_status: str
    diagnostics: dict


@torch.no_grad()
def estimate_shifted_target(
    H,
    state,
    *,
    omega: float,
    eta: float = 0.0,
    seed: int = 1000003,
    spectrum=None,
    target_index: int | None = None,
    n_jackknife_blocks: int = 16,
):
    """Re-evaluate the frozen state with a private sampler stream or an explicit fixed batch.

    Optional sorted energies must cover the active symmetry and spin sector.
    A spectral window identifies the intended level, not the optimized state.
    """
    validate_shift(omega, eta)
    window = _spectral_window(spectrum, omega, eta, target_index)
    frozen = copy(state)
    frozen.sampling = copy(state.sampling)
    frozen.sampler_state = None
    frozen.sampler_rng = torch.Generator(device=state.device).manual_seed(
        (seed + 2 * state.parallel.rank) % (1 << 64)
    )
    with coordination_scope(state.parallel, state.device):
        frozen.plan_memory(
            H, objective=SimpleNamespace(residual_channels=1 + int(eta > 0)), atomic_step=False
        )
        data = shifted_rows(H, frozen, float(omega), float(eta))
        status, errors = _statistics(data, state.parallel, omega, eta, n_jackknife_blocks)
        before_collective(data.verify)
    info = data.diagnostics
    energy = float(omega - data.z.real)
    info.update(
        window,
        seed=seed,
        sector=dict(zip(state.space.axes, state.space.target, strict=True)),
        execution=state.execution,
        fixed_batch=state._fixed_measure_batch is not None,
        boundary_chi=[m.boundary_chi for m in state.model.modules() if hasattr(m, "boundary_chi")],
    )
    if window and spectrum is not None:
        info["root_status"] = "window_only"
        if window["selected_energy"] is None:
            info["root_status"] = "ambiguous"
        elif status == "exact_sum":
            # A bound conditional on completeness of the supplied spectrum.
            others = [
                float(e) for j, e in enumerate(spectrum) if j not in window["selected_indices"]
            ]
            target = window["selected_energy"]
            gap = min((abs(e - target) for e in others), default=float("inf"))
            # Evaluate ||(H-E_t) psi||² / gap². Using the distance from E
            # to a wrong level can spuriously certify a zero-variance wrong root.
            bound = (
                (info["variance_phys"] + (energy - target) ** 2) / gap**2 if gap else float("inf")
            )
            info["infidelity_upper_bound"] = min(1.0, bound)
            info["root_status"] = "consistent" if bound <= 1e-3 else "unresolved"
    return ShiftedEstimate(
        energy,
        -float(data.imag),
        info["variance_phys"],
        float(data.z.real / data.d),
        float(data.d),
        status,
        errors,
        info["root_status"],
        info,
    )
