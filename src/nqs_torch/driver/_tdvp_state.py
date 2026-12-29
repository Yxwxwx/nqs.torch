"""Transactional TDVP state, including retry-safe sampling streams."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable

import torch

from nqs_torch.dynamics._protocols import ParameterSnapshot, TDVPContractError
from nqs_torch.sampler import SamplerState
from nqs_torch.vqs._mc_state import MCState

if TYPE_CHECKING:
    from ._tdvp import TDVP


def _sampler_restore(state) -> Callable[[], Any]:
    """The same snapshot can be restored on several rejected stages."""
    if state is None:
        return lambda: None
    if isinstance(state, SamplerState):
        saved = replace(state, configurations=state.configurations.detach().clone())
        return lambda: replace(saved, configurations=saved.configurations.clone())
    if isinstance(state, (dict, list)):
        contents = deepcopy(state)
        return lambda: deepcopy(contents)
    if callable(getattr(state, "copy", None)):
        snapshot = state.copy()
        return (
            snapshot.copy
            if callable(getattr(snapshot, "copy", None))
            else lambda: deepcopy(snapshot)
        )
    if callable(getattr(state, "get_state", None)) and callable(getattr(state, "set_state", None)):
        payload = deepcopy(state.get_state())

        def restore():
            state.set_state(deepcopy(payload))
            return state

        return restore
    raise TDVPContractError(
        f"custom sampler state {type(state).__name__!r} must implement copy() "
        "or get_state()/set_state() for transactional TDVP rollback"
    )


@dataclass(frozen=True)
class _SampleStream:
    sampler_rng: torch.Tensor
    estimator_rng: torch.Tensor
    restore_chain: Callable[[], Any]

    @classmethod
    def capture(cls, sampler_rng, estimator_rng, state):
        return cls(sampler_rng.get_state(), estimator_rng.get_state(), _sampler_restore(state))

    def restore(self, sampler_rng, estimator_rng):
        sampler_rng.set_state(self.sampler_rng)
        estimator_rng.set_state(self.estimator_rng)
        return self.restore_chain()


@dataclass(frozen=True)
class _FSALRecord:
    """Validated deterministic FullSum FSAL endpoint cache for RK23/RK45."""

    time: float
    segment_index: int
    operator_sig: tuple[Callable[[], Any], Any]
    active_versions: tuple[int, ...]
    nonactive_sig: tuple[tuple[int, int], ...]
    buffer_sig: tuple[tuple[int, int], ...]
    payload: tuple[Any, ...]


@dataclass(frozen=True)
class _DriverSnapshot:
    params: ParameterSnapshot
    time: float
    step_index: int
    dt: float
    segment_index: int
    total_rhs_evals: int
    total_rejected_steps: int
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None
    production: _SampleStream | None
    measurement: _SampleStream
    validation: _SampleStream
    prev_velocity: torch.Tensor | None
    fsal_cache: _FSALRecord | None

    @classmethod
    def capture(cls, driver: TDVP):
        state = driver.state
        return cls(
            params=driver.layout.snapshot(),
            time=driver.time,
            step_index=driver.step_index,
            dt=driver.dt,
            segment_index=driver.segment_index,
            total_rhs_evals=driver.total_rhs_evals,
            total_rejected_steps=driver.total_rejected_steps,
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(driver.device)
            if driver.device.type == "cuda"
            else None,
            production=_SampleStream.capture(
                state.sampler_rng, state.estimator_rng, state.sampler_state
            )
            if isinstance(state, MCState)
            else None,
            measurement=_SampleStream.capture(
                driver.measurement_rng,
                driver.measurement_estimator_rng,
                driver.measurement_sampler_state,
            ),
            validation=_SampleStream.capture(
                driver.validation_rng,
                driver.validation_estimator_rng,
                driver.validation_sampler_state,
            ),
            prev_velocity=None if driver._prev_velocity is None else driver._prev_velocity.clone(),
            fsal_cache=driver._fsal_cache,
        )

    def restore(self, driver: TDVP) -> None:
        driver.layout.restore(self.params)
        driver.time = self.time
        driver.step_index = self.step_index
        driver.dt = self.dt
        driver.segment_index = self.segment_index
        driver.total_rhs_evals = self.total_rhs_evals
        driver.total_rejected_steps = self.total_rejected_steps
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state(self.cuda_rng, driver.device)
        state = driver.state
        if isinstance(state, MCState):
            assert self.production is not None
            state.sampler_state = self.production.restore(state.sampler_rng, state.estimator_rng)
            state.reset(chains=False)
        else:
            state.reset(operator=False)
        driver.measurement_sampler_state = self.measurement.restore(
            driver.measurement_rng, driver.measurement_estimator_rng
        )
        driver.validation_sampler_state = self.validation.restore(
            driver.validation_rng, driver.validation_estimator_rng
        )
        driver._prev_velocity = None if self.prev_velocity is None else self.prev_velocity.clone()
        driver._fsal_cache = self.fsal_cache
