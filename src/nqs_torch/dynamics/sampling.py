"""Monte Carlo stage sampling policies: fresh resampling and step-local reweighting."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Any, Literal

import torch

from nqs_torch._wavefunction import wavefunction_logs
from nqs_torch.sampler import (
    AutoregressiveSampler,
    ExactSampler,
    MetropolisSampler,
    SampleBatch,
    Sampler,
)
from nqs_torch.vqs._mc_state import MCState, _Estimator

from ._protocols import LowESSError, TDVPContractError


def _equilibrate_metropolis(state: MCState, sweeps: int) -> None:
    """Advance existing Metropolis chains by `sweeps` sweeps at current parameters.

    Coordinates participation across ranks so empty ranks (where ``sampler_state`` is
    None) still enter any collective inside ``MetropolisSampler.sample`` (e.g. tempered
    Born weight normalization) in lockstep with active ranks.
    """
    sampler = state.sampler
    if sweeps <= 0 or not isinstance(sampler, MetropolisSampler):
        return
    device = state.sampler_rng.device
    has_chains = state.sampler_state is not None
    any_active = bool(
        state.parallel.max_(torch.tensor(int(has_chains), dtype=torch.int32, device=device)).item()
    )
    if not any_active:
        return
    n_burn = sweeps * sampler.n_chains if has_chains else 0
    _, new_state = state._sample_stream(
        generator=state.sampler_rng,
        state=state.sampler_state,
        n_samples=n_burn,
        update_diagnostics=False,
    )
    state.sampler_state = new_state


@dataclass(frozen=True)
class ResampleEachStage:
    """Default stage policy: draw fresh samples at each RK stage's bound parameters."""

    stage_discard: int = 0
    reset_chains_every: int | None = None

    def __post_init__(self) -> None:
        if index(self.stage_discard) < 0:
            raise ValueError("stage_discard must be nonnegative")
        if self.reset_chains_every is not None and index(self.reset_chains_every) < 1:
            raise ValueError("reset_chains_every must be positive or None")

    def stage_samples[M: torch.nn.Module, S: Sampler[Any] | None](
        self,
        state: MCState[M, S],
        *,
        context: dict[str, Any],
        estimator: _Estimator | None = None,
    ) -> tuple[SampleBatch, dict[str, Any]]:
        stage_index = context.get("stage_index", 0)
        step_index = context.get("step_index", 0)
        if (
            stage_index == 0
            and self.reset_chains_every is not None
            and step_index > 0
            and step_index % self.reset_chains_every == 0
        ):
            state.reset(chains=True)
        if self.stage_discard > 0 and isinstance(state.sampler, MetropolisSampler):
            _equilibrate_metropolis(state, self.stage_discard)
        samples = state._sample_for_estimate(estimator)
        return samples, {"reweighted": False, "ess_fraction": 1.0}

    def manifest(self) -> dict[str, Any]:
        return {
            "policy": "resample_each_stage",
            "stage_discard": self.stage_discard,
            "reset_chains_every": self.reset_chains_every,
        }


def _validate_anchor_semantics(sampler, samples: SampleBatch, parallel) -> None:
    """Reject custom batches whose per-occurrence weight / count semantics are undeclared."""
    known = isinstance(sampler, (ExactSampler, AutoregressiveSampler, MetropolisSampler)) or bool(
        getattr(sampler, "declares_raw_weight_semantics", False)
    )
    local_bad = int((not known) and (samples.weights is not None))
    global_bad = int(
        parallel.max_(
            torch.tensor(local_bad, dtype=torch.int32, device=samples.configurations.device)
        ).item()
    )
    if global_bad:
        raise TDVPContractError(
            "ReweightWithinStep requires explicit per-occurrence base weight semantics; "
            "custom samplers returning weights must set declares_raw_weight_semantics=True"
        )


def _importance_ess(
    counts: torch.Tensor, weights: torch.Tensor, parallel
) -> tuple[float, float, float]:
    """Compute global ESS_w = (sum c a)^2 / (sum c a^2) and N = sum c."""
    c = counts.to(torch.float64)
    a = weights.to(torch.float64)
    n_local = c.sum()
    s1_local = (c * a).sum()
    s2_local = (c * a.square()).sum()
    n_global, s1, s2 = parallel.sum_(torch.stack((n_local, s1_local, s2_local))).tolist()
    if not (isfinite(s1) and isfinite(s2) and s1 > 0.0 and s2 > 0.0 and n_global > 0.0):
        return 0.0, 0.0, float(n_global)
    ess = (s1 * s1) / s2
    return float(ess), float(ess / n_global), float(n_global)


@dataclass(frozen=True)
class ReweightWithinStep:
    """Reuse step-local anchor draws across RK stages via global importance reweighting."""

    min_ess_fraction: float = 0.8
    on_low_ess: Literal["error", "resample_step"] = "error"
    max_resample_retries: int = 1

    def __post_init__(self) -> None:
        if not (isfinite(self.min_ess_fraction) and 0.0 < self.min_ess_fraction <= 1.0):
            raise ValueError("min_ess_fraction must be in (0, 1]")
        if self.on_low_ess not in ("error", "resample_step"):
            raise ValueError("on_low_ess must be 'error' or 'resample_step'")
        if index(self.max_resample_retries) < 0:
            raise ValueError("max_resample_retries must be nonnegative")

    def stage_samples[M: torch.nn.Module, S: Sampler[Any] | None](
        self,
        state: MCState[M, S],
        *,
        context: dict[str, Any],
        estimator: _Estimator | None = None,
    ) -> tuple[SampleBatch, dict[str, Any]]:
        stage_index = context.get("stage_index", 0)
        parallel = state.parallel
        store = context.setdefault("attempt_state", {})

        if stage_index == 0 or "anchor" not in store:
            anchor = state._sample_for_estimate(estimator)
            _validate_anchor_semantics(state.sampler, anchor, parallel)
            x0 = anchor.configurations
            if anchor.log_psi is not None:
                log_psi0 = anchor.log_psi.detach().to(
                    torch.complex128 if anchor.log_psi.is_complex() else torch.float64
                )
            else:
                with torch.no_grad():
                    log_psi0 = wavefunction_logs(state.model, x0, state.chunk_size)
            counts = (
                anchor.counts
                if anchor.counts is not None
                else torch.ones(len(x0), dtype=torch.int64, device=x0.device)
            )
            base_weights = (
                anchor.weights.detach().to(torch.float64)
                if anchor.weights is not None
                else torch.ones(len(x0), dtype=torch.float64, device=x0.device)
            )
            ess, ess_frac, n_global = _importance_ess(counts, base_weights, parallel)
            store["anchor"] = {
                "samples": anchor,
                "x": x0,
                "log_psi0": log_psi0,
                "counts": counts,
                "base_weights": base_weights,
                "n_global": n_global,
            }
            if ess_frac < self.min_ess_fraction:
                raise LowESSError(
                    f"anchor importance ESS fraction {ess_frac:.4f} < {self.min_ess_fraction:.4f}",
                    ess_fraction=ess_frac,
                    threshold=self.min_ess_fraction,
                )
            return anchor, {
                "reweighted": True,
                "ess": ess,
                "ess_fraction": ess_frac,
                "n_global": n_global,
            }

        anchor_data = store["anchor"]
        anchor: SampleBatch = anchor_data["samples"]
        x0: torch.Tensor = anchor_data["x"]
        log_psi0: torch.Tensor = anchor_data["log_psi0"]
        counts: torch.Tensor = anchor_data["counts"]
        base_weights: torch.Tensor = anchor_data["base_weights"]

        with torch.no_grad():
            log_psi_i = wavefunction_logs(state.model, x0, state.chunk_size)

        log_r = 2.0 * (log_psi_i.real - log_psi0.real)
        local_invalid = (log_r.isnan() | log_r.isposinf()).any()
        local_peak = (
            log_r.max()
            if len(log_r)
            else torch.tensor(-torch.inf, dtype=torch.float64, device=x0.device)
        )
        peak, invalid = parallel.max_(
            torch.stack((local_peak.to(torch.float64), local_invalid.to(torch.float64)))
        )
        if bool(invalid.item()) or not torch.isfinite(peak):
            raise LowESSError(
                f"stage {stage_index} importance log ratios became nonfinite",
                ess_fraction=0.0,
                threshold=self.min_ess_fraction,
            )
        r_scaled = (log_r - peak).exp()
        a_i = base_weights * r_scaled
        ess, ess_frac, n_global = _importance_ess(counts, a_i, parallel)
        if ess_frac < self.min_ess_fraction:
            raise LowESSError(
                f"stage {stage_index} importance ESS fraction {ess_frac:.4f} < {self.min_ess_fraction:.4f}",
                ess_fraction=ess_frac,
                threshold=self.min_ess_fraction,
            )
        reweighted = SampleBatch(
            x0,
            weights=a_i,
            counts=anchor.counts,
            chain_ids=anchor.chain_ids,
            time_ids=anchor.time_ids,
            log_psi=log_psi_i,
        )
        return reweighted, {
            "reweighted": True,
            "ess": ess,
            "ess_fraction": ess_frac,
            "n_global": n_global,
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "policy": "reweight_within_step",
            "min_ess_fraction": self.min_ess_fraction,
            "on_low_ess": self.on_low_ess,
            "max_resample_retries": self.max_resample_retries,
        }


__all__ = ["ResampleEachStage", "ReweightWithinStep"]
