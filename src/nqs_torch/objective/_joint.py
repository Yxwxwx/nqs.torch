"""Jointly optimize all columns with normalized pair-overlap penalties."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict, replace
from math import isfinite, log
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import torch

from nqs_torch._precision.failure import (
    NumericalValueError,
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import (
    global_amplitude_dtype,
    global_column_scales,
    rescale_signed_logs,
    scaled_family,
)
from nqs_torch.estimator import solve_generalized_ritz
from nqs_torch.gradient._amplitude import RealParameterLayout, realify_residual
from nqs_torch.hamiltonian._providers import _ActionOperator
from nqs_torch.linalg import _ordered_eigensystem
from nqs_torch.local_energy import apply_operator
from nqs_torch.memory import _inference_workspace
from nqs_torch.sampler import GuidedMixture

from ._joint_controls import AdaptiveAlpha, _Moments
from ._normalized_tangent import model_derivatives, normalized_tangent
from ._protocols import ObjectiveEvaluation, _rank_tolerance

if TYPE_CHECKING:
    from nqs_torch.vqs import MultiState


class _Envelope(torch.nn.Module):
    """A single component keeps relative column norms intact during peak balancing."""

    def __init__(self, family, mixing, column=None):
        super().__init__()
        self.family = family
        self.mixing = mixing
        self.column = column
        self.saw_node = None

    def forward(self, x):
        logs = self.family(x)
        if self.mixing is not None:
            peak = logs.real.amax(1, keepdim=True)
            peak = torch.where(peak.isfinite(), peak, 0)
            values = (logs - peak).exp()
            dtype = torch.promote_types(values.dtype, self.mixing.dtype)
            logs = (
                values.to(dtype) @ self.mixing.to(device=x.device, dtype=dtype)
            ).abs().log() + peak
        if self.column is not None:
            node = torch.isneginf(logs.real).any()
            self.saw_node = node if self.saw_node is None else self.saw_node | node
            return logs[:, self.column].real
        return 0.5 * torch.logsumexp(2 * logs.real, dim=1)


def _draw(state, independent, mix):
    policy = state.sampling
    if isinstance(policy, GuidedMixture) and policy.fixed_component_log_scales is not None:
        raise ValueError("JointPenalty needs a live measure without fixed component scales")
    if not independent:
        batch, _ = state.draw_physical_batch(_Envelope(state.model, mix))
        return (
            batch,
            batch.configurations,
            batch.normalized_weights(state.parallel)[:, None],
            batch.log_measure,
        )
    if (
        not isinstance(policy, GuidedMixture)
        or policy.mode not in ("auto", "metropolis")
        or policy.guide_strength != 0
    ):
        raise ValueError(
            "independent chains require GuidedMixture with guide_strength=0 and Metropolis sampling"
        )
    if state._fixed_measure_batch is not None:
        raise ValueError("a common fixed batch cannot represent independent chains")
    k = state.n_states
    old = state.sampler_state
    chains = []
    batches = []
    _, local = state.parallel.partition(state.n_samples)
    saw_node = torch.zeros((), device=state.device, dtype=torch.int32)
    for i in range(k):
        chain = None
        if old is not None and len(old.configurations) == k * policy.n_chains:
            chain = replace(old, configurations=old.configurations.chunk(k)[i])
        component = _Envelope(state.model, mix, i)
        batch, new = policy.sample_measure(
            state.space,
            component,
            n_samples=local,
            generator=state.sampler_rng,
            state=chain,
            parallel=state.parallel,
            chunk_size=state.chunk_size,
        )
        if component.saw_node is not None:
            saw_node |= component.saw_node.to(torch.int32)
        batches.append(batch)
        if new is not None:
            chains.append(new)
    if state.parallel.max_(saw_node):
        warnings.warn(
            "independent Born probe found a head node, resampling a common measure with guide_strength=1e-3",
            RuntimeWarning,
            stacklevel=3,
        )
        # Discard the independent proposals without changing the caller's sampling policy.
        guided = copy(policy)
        guided.guide_strength = 1e-3
        batch, _ = guided.sample_measure(
            state.space,
            _Envelope(state.model, mix),
            n_samples=local,
            generator=state.sampler_rng,
            parallel=state.parallel,
            chunk_size=state.chunk_size,
        )
        policy.diagnostics = dict(guided.diagnostics, node_fallback=True)
        return (
            batch,
            batch.configurations,
            batch.normalized_weights(state.parallel)[:, None],
            batch.log_measure,
        )
    if chains:
        state.sampler_state = replace(
            chains[0],
            configurations=torch.cat([s.configurations for s in chains]),
            attempts=sum(s.attempts for s in chains),
            accepted=sum(s.accepted for s in chains),
        )
    x = torch.cat([b.configurations for b in batches])
    weights = torch.block_diag(*(b.normalized_weights(state.parallel)[:, None] for b in batches))
    return batches, x, weights, torch.cat([b.log_measure for b in batches])


def _control_config(value):
    if isinstance(value, AdaptiveAlpha):
        return asdict(value)
    if callable(value):
        config = getattr(value, "checkpoint_config", None)
        if not callable(config):
            raise ValueError(
                "a pure JointPenalty schedule must provide checkpoint_config() with JSON-compatible parameters for restart"
            )
        return {
            "schedule": f"{value.__module__}.{getattr(value, '__qualname__', type(value).__qualname__)}",
            "config": config(),
        }
    return torch.as_tensor(value, dtype=torch.float64).tolist()


def _projected_basis(gram, projected, rank_tol, *, independent=False):
    """Diagonalize the finite-sample projected action without Hermitian averaging."""
    lengths = gram.diagonal().real.sqrt()
    overlap = gram / lengths[:, None] / lengths
    action = projected / lengths[:, None] / lengths
    spectrum = (
        torch.linalg.svdvals(overlap).flip(0)
        if independent
        else torch.linalg.eigvalsh((overlap + overlap.mH) * 0.5)
    )
    if not bool((spectrum[0] > rank_tol * spectrum[-1]) & action.isfinite().all()):
        raise NumericalValueError("unresolved projected overlap or action")
    roots, vectors, condition, residual = _ordered_eigensystem(torch.linalg.solve(overlap, action))
    if not bool(condition.isfinite() & (condition * rank_tol < 1) & residual.isfinite()):
        raise NumericalValueError("unresolved projected eigenvectors")
    return (
        vectors / lengths[:, None],
        roots.real,
        {
            (
                "overlap_singular_values" if independent else "normalized_gram_eigenvalues"
            ): spectrum.tolist(),
            "ritz_residual": float(residual),
            "projected_eigenvector_condition": float(condition),
            "projected_energies_imag": roots.imag.tolist(),
        },
    )


def _ritz(gram, projected, rank_tol):
    try:
        result = solve_generalized_ritz(
            gram, projected, rank_tol=rank_tol, require_full_rank=True, compute_nes_direct=False
        )
    except ValueError as exc:
        raise NumericalValueError(f"joint Ritz solve failed: {exc}") from exc
    c = result.eigenvectors
    a = (projected + projected.mH) * 0.5
    lhs, rhs = a @ c, (gram @ c) * result.energies
    residual = (lhs - rhs).norm() / (lhs.norm() + rhs.norm()).clamp_min(1.0)
    if not bool(residual.isfinite()) or not isfinite(result.orthonormality_error):
        raise NumericalValueError("nonfinite joint Ritz residual")
    return (
        c,
        result.energies,
        {
            "gram_eigenvalues": result.gram_eigenvalues.tolist(),
            "ritz_residual": float(residual),
            "ritz_orthogonality_error": result.orthonormality_error,
            "anti_hermitian_H_norm": result.anti_hermitian_H_norm,
        },
    )


def _independent_basis(packed, norms, rank_tol, mode):
    """Cross moments with one independent scale per sampling density.

    The first two blocks contain <F_i* F_j> and <F_i* B_j> on chain i.
    Independent chains have no common absolute normalization. Use the squared
    ratios from a single anchor for the subspace trace, or the pair estimates
    from the opposite chain for an unsymmetrized projected mixing step.
    """
    k = len(norms)
    ratio = packed[:k] / norms[:, None]
    norm_ratio = packed[2 * k : 3 * k].real / norms[:, None]
    if not bool((norm_ratio.isfinite() & (norm_ratio > 0)).all()):
        raise NumericalValueError("independent-chain norm ratios are unresolved")
    if mode == "projected":
        factors = norm_ratio.T.sqrt()
        # Estimate <B_i|F_j> via the local energy on the i-th chain.
        action = packed[3 * k : 4 * k] / norms[:, None] * factors
        vectors, roots, info = _projected_basis(ratio * factors, action, rank_tol, independent=True)
        correction = None
    else:
        anchor = norm_ratio[0].rsqrt()
        factors = anchor[None, :] / anchor[:, None]
        overlap = ratio * factors
        action = packed[k : 2 * k] / norms[:, None] * factors
        overlap = (overlap + overlap.mH) * 0.5
        action = (action + action.mH) * 0.5
        vectors, roots, info = _ritz(overlap, action, rank_tol)
        inv = vectors @ vectors.mH
        correction = (factors.T * inv, factors.T * (inv @ action @ inv))
    info["scaled_norm_ratios"] = norm_ratio.tolist()
    return factors[0, :, None] * vectors, roots, info, correction


def _compose_basis(basis, scales, mix, dtype, policy):
    """Check the candidate in the unscaled current basis before composing it."""
    info: dict[str, bool | float | str] = {"mixing_applied": True}
    if not dtype.is_complex and basis.is_complex():
        # The reference column fixes the common scale in the raw coefficients.
        peak = (basis.imag.abs().log() + (scales[0] - scales)[:, None]).amax()
        info["mixing_max_abs_imag"] = float(peak.exp())
        if peak > log(1e-8):
            if policy == "raise":
                raise NumericalValueError(
                    "real wavefunctions cannot mix complex projected eigenvectors"
                )
            warnings.warn(
                "keeping the current basis because projected eigenvectors are complex",
                RuntimeWarning,
                stacklevel=3,
            )
            info.update(mixing_applied=False, mixing_skip_reason="complex_projected_eigenvectors")
            if mix is None:
                mix = torch.eye(len(basis), dtype=dtype, device=basis.device)
            return mix.cpu(), info
        basis = basis.real
    candidate = basis * (scales.min() - scales).exp()[:, None]
    if mix is not None:
        candidate = mix.to(dtype) @ candidate
    if not bool(candidate.isfinite().all() & (candidate.abs().amax(0) > 0).all()):
        raise NumericalValueError("unresolved composed mixing basis")
    return candidate.cpu(), info


type _Penalty = float | torch.Tensor | Sequence[Sequence[float]]


class _JointState(TypedDict):
    step: int
    ema: _Moments | None
    mix: torch.Tensor | None


class JointPenalty:
    """Train all heads with a common physical measure or independent Born chains.

    The n_samples budget is per head for independent sampling. Scalar or symmetric
    matrix alpha and scalar beta can be pure callables of the committed step.
    spin_operator supplies the complete S² action, including any sector constant.
    One-sided overlap gradients act only on the higher-index head in each pair.
    """

    physical_columns = True
    energy_weights: tuple[float, ...] | None
    subspace_hermitian: bool
    rank_tol: float
    _state: _JointState
    _pending: _JointState | None

    def __init__(
        self,
        *,
        energy_weights: Sequence[float] | torch.Tensor | None = None,
        alpha: _Penalty | AdaptiveAlpha | Callable[[int], _Penalty] = 1.0,
        beta: float | Callable[[int], float] = 0.0,
        spin_operator: _ActionOperator | None = None,
        sides: Literal["one", "both"] = "both",
        sampling: Literal["common", "independent"] = "common",
        energy_mode: Literal["diagonal", "subspace"] = "diagonal",
        mixing: Literal["ritz", "projected"] | None = None,
        subspace_hermitian: bool = False,
        complex_mixing: Literal["raise", "keep"] = "raise",
        rank_tol: float = 1e-12,
    ):
        if sides not in ("one", "both") or sampling not in ("common", "independent"):
            raise ValueError(
                "expected sides='one' or 'both' and sampling='common' or 'independent'"
            )
        if energy_mode not in ("diagonal", "subspace") or mixing not in (None, "ritz", "projected"):
            raise ValueError("invalid joint energy mode or mixing")
        if complex_mixing not in ("raise", "keep") or (
            complex_mixing == "keep" and mixing != "projected"
        ):
            raise ValueError("complex_mixing='keep' requires projected mixing")
        if subspace_hermitian and energy_mode != "subspace":
            raise ValueError("subspace_hermitian requires subspace energy")
        if mixing == "projected" and energy_mode == "subspace":
            raise ValueError("subspace energy uses Hermitian Ritz roots for mixing")
        self.energy_weights = None if energy_weights is None else tuple(map(float, energy_weights))
        if self.energy_weights is not None:
            if not all(isfinite(w) and w > 0 for w in self.energy_weights):
                raise ValueError("energy weights must be finite and positive")
            if energy_mode == "subspace" and any(w != 1 for w in self.energy_weights):
                raise ValueError("subspace energy requires unit weights")
        self.sides = sides
        self.sampling = sampling
        self.alpha = alpha
        self.beta = beta
        self.spin_operator = spin_operator
        self.energy_mode = energy_mode
        self.mixing = mixing
        self.complex_mixing = complex_mixing
        self.subspace_hermitian = bool(
            subspace_hermitian or (sampling == "independent" and energy_mode == "subspace")
        )
        self.rank_tol = _rank_tolerance(rank_tol)
        self._state = {"step": 0, "ema": None, "mix": None}
        self._pending = None

    def checkpoint_config(self) -> dict[str, object]:
        return dict(
            energy_weights=None if self.energy_weights is None else list(self.energy_weights),
            alpha=_control_config(self.alpha),
            beta=_control_config(self.beta),
            sides=self.sides,
            sampling=self.sampling,
            spin=self.spin_operator is not None,
            energy_mode=self.energy_mode,
            mixing=self.mixing,
            rank_tol=self.rank_tol,
            **({"complex_mixing": self.complex_mixing} if self.complex_mixing != "raise" else {}),
            **({"subspace_hermitian": True} if self.subspace_hermitian else {}),
        )

    def state_dict(self) -> _JointState:
        return self._state.copy()

    def validate_state_dict(
        self, state: object, *, n_states: int | None = None, iteration: int | None = None
    ) -> None:
        if (
            not isinstance(state, dict)
            or set(state) != {"step", "ema", "mix"}
            or type(state["step"]) is not int
            or (iteration is not None and state["step"] != iteration)
            or state["step"] < 0
        ):
            raise ValueError("invalid JointPenalty state")
        if (state["mix"] is not None) != (state["step"] > 0 and self.mixing is not None):
            raise ValueError("inconsistent Ritz mixing state")
        if (state["ema"] is not None) != (
            state["step"] > 0 and isinstance(self.alpha, AdaptiveAlpha)
        ):
            raise ValueError("inconsistent AdaptiveAlpha state")
        if self.energy_weights is not None:
            if n_states is not None and len(self.energy_weights) != n_states:
                raise ValueError("invalid JointPenalty weight count")
            n_states = len(self.energy_weights)
        mix = state["mix"]
        if mix is not None:
            if (
                not isinstance(mix, torch.Tensor)
                or mix.layout != torch.strided
                or mix.is_meta
                or not (mix.is_floating_point() or mix.is_complex())
                or mix.ndim != 2
                or len(mix) < 2
                or mix.shape[0] != mix.shape[1]
                or (n_states is not None and len(mix) != n_states)
                or not mix.isfinite().all()
            ):
                raise ValueError("invalid Ritz mixing matrix")
            n_states = len(mix)
        ema = state["ema"]
        if ema is not None:
            if (
                not isinstance(ema, (tuple, list))
                or len(ema) != 3
                or not all(
                    isinstance(t, torch.Tensor)
                    and t.layout == torch.strided
                    and not t.is_meta
                    and t.is_floating_point()
                    for t in ema
                )
            ):
                raise ValueError("invalid AdaptiveAlpha state")
            energy, std, alpha = ema
            if (
                energy.ndim != 1
                or len(energy) < 2
                or (n_states is not None and len(energy) != n_states)
                or std.shape != energy.shape
                or alpha.shape != (len(std), len(std))
                or (std < 0).any()
                or not torch.equal(alpha, alpha.T)
                or alpha.diagonal().any()
                or (alpha < 0).any()
                or not all(t.isfinite().all() for t in ema)
            ):
                raise ValueError("invalid AdaptiveAlpha state")

    def load_state_dict(self, state: object) -> None:
        self.validate_state_dict(state)
        self._state = cast(_JointState, state).copy()
        self._pending = None

    def commit(self) -> None:
        """Adopt this evaluation's detached controllers and basis after direction validation."""
        if self._pending is None:
            raise RuntimeError("no pending JointPenalty evaluation")
        self._state = self._pending
        self._pending = None

    @property
    def mixing_matrix(self) -> torch.Tensor | None:
        return self._state["mix"]

    def evaluate(
        self,
        H: _ActionOperator,
        state: MultiState,
        *,
        need_tangent: bool = False,
        diagnostics: bool = True,
    ) -> ObjectiveEvaluation:
        self._pending = None
        scope = (
            coordination_scope(state.parallel, state.device)
            if state.parallel.group is not None and not coordinated()
            else nullcontext()
        )
        with scope:
            return self._evaluate(H, state, need_tangent, diagnostics)

    def _evaluate(self, H, state, need_tangent, diagnostics):
        k = state.n_states
        if k < 2 or (self.energy_weights is not None and len(self.energy_weights) != k):
            raise ValueError("JointPenalty requires at least two states and one weight per head")
        step = self._state["step"]
        beta = float(self.beta(step) if callable(self.beta) else self.beta)
        if not isfinite(beta) or beta < 0 or (beta and self.spin_operator is None):
            raise ValueError(
                "beta must be finite and nonnegative and needs spin_operator if positive"
            )
        independent = self.sampling == "independent" and not getattr(
            state.sampling, "is_exact_sum", False
        )
        parallel = state.parallel
        mix = self.mixing_matrix
        chunk = state.chunk_size
        with torch.no_grad(), state.value_scope():
            batch, x, weights, log_u = _draw(state, independent, mix)
            fallback = independent and not isinstance(batch, list)
            independent = independent and not fallback
            scales, probe_logs = global_column_scales(state.model, x, chunk, parallel)
            if mix is not None:
                scales = scales.max().expand_as(scales)
                mix = mix.to(x.device)

            def transform(raw):
                if mix is None:
                    return raw
                dtype = torch.promote_types(raw.dtype, mix.dtype)
                return raw.to(dtype) @ mix.to(dtype)

            def amplitude(model, rows):
                return transform(scaled_family(model, rows, scales))

            def local():
                if probe_logs is not None:
                    f = transform(rescale_signed_logs(probe_logs, scales))
                elif len(x):
                    f = torch.cat([amplitude(state.model, rows) for rows in x.split(chunk)])
                else:
                    f = scales.new_empty((0, k))

                def action(op, method):
                    with _inference_workspace(getattr(state, "_neighbor_workspace", None)):
                        return transform(
                            apply_operator(
                                op,
                                state.model,
                                x,
                                log_scale=scales[None, :],
                                chunk_size=chunk,
                                execution=state.execution,
                                method=method,
                                threshold=state.action_threshold,
                                n_draws=state.action_draws,
                                generator=state.estimator_rng,
                            )
                        )

                h = action(H, state.action_method)
                spin = (
                    action(self.spin_operator, "exact")
                    if self.spin_operator is not None
                    else torch.zeros_like(h)
                )
                if independent and bool((f == 0).any()):
                    raise NumericalValueError(
                        "independent Born support contains a head node; use a common guided measure"
                    )
                return f, h, spin

            raw = before_collective(local)
            dtype = global_amplitude_dtype(parallel, *raw)
            complex_output = dtype.is_complex
            f, h, spin = [t.to(dtype) if len(x) else t.new_empty((0, k), dtype=dtype) for t in raw]
            active = weights > 0
            log_mass = weights.log() - log_u[:, None]
            local_max = (
                log_mass.masked_fill(~active, -torch.inf).amax(0)
                if len(x)
                else scales.new_full((weights.shape[1],), -torch.inf)
            )
            peak = parallel.max_(local_max)
            mass = torch.where(active, ((log_mass - peak) * 0.5).exp(), 0.0)
            # One collective for all pair moments, including the optional spin diagonal.
            weighted = (mass.square() * f).mH
            moments = [weighted @ f, weighted @ h]
            if independent and (self.energy_mode == "subspace" or self.mixing):
                moments.append((mass.square().T @ f.abs().square()).to(dtype))
                if self.mixing == "projected":
                    moments.append((mass.square() * h).mH @ f)
            if self.spin_operator is not None:
                moments.append((weighted.T * spin).sum(0, keepdim=True))
            packed = parallel.sum_(torch.cat(moments))
            gram, projected = packed[:k], packed[k : 2 * k]
            norms = gram.diagonal().real
            if not bool((norms.isfinite() & (norms > 0)).all()):
                raise NumericalValueError("invalid joint state norm")
            scale = mass / norms.sqrt()
            unit = scale * f
            ratio = gram / norms[:, None]
            overlap = (ratio * ratio.T).real
            energies = projected.diagonal() / norms
            spin_values = (
                packed[-1] / norms if self.spin_operator is not None else norms.new_zeros(k)
            )
            ew = (
                norms.new_ones(k)
                if self.energy_weights is None
                else norms.new_tensor(self.energy_weights)
            )
            ema = None
            alpha = self.alpha(step) if callable(self.alpha) else self.alpha
            if isinstance(alpha, AdaptiveAlpha):
                local_energy = torch.where(f != 0, h / f, 0).real
                variance = parallel.sum_(
                    (unit.abs().square() * (local_energy - energies.real).square()).sum(0)
                )
                ema = alpha.update(energies.real, variance.sqrt(), self._state["ema"])
                alpha = ema[-1]
            alpha = torch.as_tensor(alpha, device=x.device, dtype=torch.float64)
            if alpha.ndim == 0:
                alpha = alpha.expand(k, k).clone().fill_diagonal_(0)
            if (
                alpha.shape != (k, k)
                or not torch.equal(alpha, alpha.T)
                or alpha.diagonal().any()
                or not bool((alpha.isfinite() & (alpha >= 0)).all())
            ):
                raise ValueError("alpha must be a nonnegative symmetric matrix with zero diagonal")
            pairs = alpha.triu(1)
            penalty = (pairs * overlap).sum()
            couplings = pairs if self.sides == "one" else alpha
            source = scale * (f @ (couplings * ratio) + beta * spin)
            energy = ew @ energies.real
            roots = None
            ritz_info = {}
            next_mix = None
            if self.energy_mode == "subspace" or self.mixing:
                if independent:
                    basis, roots, ritz_info, correction = before_collective(
                        _independent_basis, packed, norms, self.rank_tol, self.mixing
                    )
                    if self.energy_mode == "subspace":
                        energy = roots.sum()
                        assert correction is not None
                        left, right = correction
                        source += scale * (h @ left - f @ right)
                else:
                    lengths = norms.sqrt()
                    solve_basis = _projected_basis if self.mixing == "projected" else _ritz
                    vectors, roots, ritz_info = before_collective(
                        solve_basis, gram, projected, self.rank_tol
                    )
                    basis = vectors * lengths[0]
                    if self.energy_mode == "subspace":
                        energy = roots.sum()
                        inv = vectors @ vectors.mH
                        matrix = (
                            (projected + projected.mH) * 0.5
                            if self.subspace_hermitian
                            else projected
                        )
                        source += mass * ((h - f @ (inv @ matrix)) @ inv) * lengths
                if self.mixing:

                    def propose():
                        if parallel.rank == 0:
                            return _compose_basis(basis, scales, mix, dtype, self.complex_mixing)
                        return None

                    proposal, decision = parallel.broadcast_object(before_collective(propose))
                    next_mix = proposal.to(x.device)
                    ritz_info.update(decision)
            if self.energy_mode == "diagonal":
                source += scale * h * ew
            loss = energy + penalty + beta * spin_values.real.sum()
            if parallel.max_((~(loss.isfinite() & source.isfinite().all())).int()):
                raise NumericalValueError("nonfinite joint objective or residual")
            drift = parallel.sum_((unit.conj() * source).sum(0))
            target = 2 * (source - unit * drift)
            layout = RealParameterLayout(state.model)
            tangent = normalized_tangent(
                layout, parallel, unit, scale, chunk, model_derivatives(layout, x, chunk, amplitude)
            )
            info = dict(ritz_info) if self.mixing else {}
            if diagnostics:
                probs = unit.abs().square()
                info = {
                    **ritz_info,
                    "mode": "joint",
                    "sides": self.sides,
                    "sampling": "independent" if independent else "common",
                    "node_fallback": fallback,
                    "energies": energies.real.tolist(),
                    "energy_order": energies.real.argsort(stable=True).tolist(),
                    "energy_imag": energies.imag.tolist() if complex_output else [0.0] * k,
                    "normalization_drift_imag": drift.imag.tolist()
                    if complex_output
                    else [0.0] * k,
                    "ratio_real": ratio.real.tolist(),
                    "ratio_imag": ratio.imag.tolist() if complex_output else None,
                    "overlaps": overlap.tolist(),
                    "penalty": float(penalty),
                    "alpha": alpha.tolist(),
                    "beta": beta,
                    "spin_squared": spin_values.real.tolist()
                    if self.spin_operator is not None
                    else None,
                    "ess": parallel.sum_(probs.square().sum(0)).reciprocal().tolist(),
                    "max_weight": parallel.max_(
                        probs.amax(0) if len(x) else norms.new_zeros(k)
                    ).tolist(),
                    "ritz_energies": None if roots is None else roots.tolist(),
                }
        force = tangent.adjoint(target)
        self._pending = {"step": step + 1, "mix": next_mix, "ema": ema}
        return ObjectiveEvaluation(
            loss,
            energy,
            (ew * energies.imag).sum() if complex_output else energy.new_zeros(()),
            force,
            tangent.layout,
            tangent if need_tangent else None,
            realify_residual(target) if need_tangent else None,
            batch,
            info,
            tangent.layout.version_signature(),
        )
