"""Rank-local random streams and chains, and shared driver-specific payloads."""

from copy import deepcopy
from dataclasses import fields, replace
from typing import Any

import torch

from nqs_torch.hilbert import Space
from nqs_torch.sampler import MeasureSamplerState, SamplerState, TupleSamplerState

from . import _hdf5
from ._fingerprint import (
    _DYNAMICS_FORMAT,
    _EXCITED_FORMAT,
    _excited_identity,
    _identity,
    _tdvp_identity,
)


def _local_state(vmc, device):
    result: dict[str, Any] = {"cpu_rng": torch.get_rng_state()}
    if device.type == "cuda":
        result["device_rng"] = torch.cuda.get_rng_state(device)
    state = vmc.state
    if hasattr(state, "sampler_rng"):
        sampler = state.sampler_state
        if sampler is not None and not isinstance(sampler, SamplerState):
            raise TypeError("checkpointable samplers must return SamplerState")
        result.update(
            chains=None
            if sampler is None
            else {field.name: getattr(sampler, field.name) for field in fields(sampler)},
            sampler_rng=state.sampler_rng.get_state(),
            estimator_rng=state.estimator_rng.get_state(),
        )
        if hasattr(state, "precision_report"):
            result["precision"] = state.precision_report()
    return result


def _serialize_sampler_state(sampler_state):
    if sampler_state is None:
        return None
    if isinstance(sampler_state, SamplerState):
        return {
            "kind": "SamplerState",
            "fields": {f.name: getattr(sampler_state, f.name) for f in fields(sampler_state)},
        }
    if isinstance(sampler_state, (MeasureSamplerState, TupleSamplerState)):
        return sampler_state.get_state()
    if hasattr(sampler_state, "get_state") and callable(sampler_state.get_state):
        return {"kind": "custom", "state": sampler_state.get_state()}
    raise TypeError(
        "checkpointable samplers must return SamplerState or implement get_state()/set_state()"
    )


def _chain_state(cls, data, device, space, n_states=None):
    if not isinstance(data, dict):
        raise ValueError("invalid checkpoint chain fields")
    try:
        chain = cls(**data)
    except TypeError as exc:
        raise ValueError("invalid checkpoint chain fields") from exc
    counts = chain.sweeps, chain.accepted, chain.attempts
    if any(type(v) is not int or v < 0 for v in counts) or chain.accepted > chain.attempts:
        raise ValueError("invalid checkpoint chain counters")
    x = chain.configurations
    tuples = cls is TupleSamplerState
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.int64
        or x.ndim != (3 if tuples else 2)
        or (tuples and n_states is not None and x.shape[1] != n_states)
    ):
        raise ValueError("invalid checkpoint chain configurations")
    if isinstance(space, Space):
        space.check(x.flatten(0, 1) if tuples else x)
    if x.device != device:
        chain = replace(chain, configurations=x.to(device))
    return chain


def _deserialize_sampler_state(payload, existing, device, space, rollback, *, n_states=None):
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("invalid checkpoint sampler state")
    kind = payload.get("kind")
    if kind == "SamplerState":
        return _chain_state(SamplerState, payload.get("fields"), device, space)
    if kind in ("MeasureSamplerState", "TupleSamplerState"):
        cls = MeasureSamplerState if kind == "MeasureSamplerState" else TupleSamplerState
        data = payload.copy()
        del data["kind"]
        if cls is TupleSamplerState and "auxiliary" in data:
            extra = data["auxiliary"]
            if (
                not isinstance(extra, dict)
                or extra.get("kind") != "TupleSamplerState"
                or "auxiliary" in extra
                or "extra_rng" in extra
            ):
                raise ValueError("invalid auxiliary Kramers chains")
            data["auxiliary"] = _chain_state(
                cls, {k: v for k, v in extra.items() if k != "kind"}, device, space, n_states
            )
        if cls is TupleSamplerState and "extra_rng" in data:
            if (
                not isinstance(data["extra_rng"], torch.Tensor)
                or data["extra_rng"].dtype != torch.uint8
            ):
                raise ValueError("invalid paired checkpoint RNG state")
            rng = data["extra_rng"].cpu()
            try:
                torch.Generator(device=device).set_state(rng)
            except RuntimeError as exc:
                raise ValueError("invalid paired checkpoint RNG state") from exc
            data["extra_rng"] = rng
        return _chain_state(cls, data, device, space, n_states)
    if kind == "custom":
        if existing is None or not hasattr(existing, "set_state"):
            raise ValueError(
                "restoring custom sampler state requires an initialized state with set_state()"
            )
        # A custom setter can mutate its receiver before a peer rejects its own shard.
        if hasattr(existing, "get_state"):
            rollback.callback(existing.set_state, deepcopy(existing.get_state()))
        else:
            existing = deepcopy(existing)
        existing.set_state(payload["state"])
        return existing
    raise ValueError(f"unknown checkpoint sampler state kind: {kind!r}")


def _tdvp_local_state(tdvp, device):
    result: dict[str, Any] = {
        "device": str(device),
        "cpu_rng": torch.get_rng_state(),
        "measurement_rng": tdvp.measurement_rng.get_state(),
        "measurement_estimator_rng": tdvp.measurement_estimator_rng.get_state(),
        "validation_rng": tdvp.validation_rng.get_state(),
        "validation_estimator_rng": tdvp.validation_estimator_rng.get_state(),
        "measurement_chains": _serialize_sampler_state(tdvp.measurement_sampler_state),
        "validation_chains": _serialize_sampler_state(tdvp.validation_sampler_state),
    }
    if device.type == "cuda":
        result["device_rng"] = torch.cuda.get_rng_state(device)
    state = tdvp.state
    if hasattr(state, "sampler_rng"):
        result.update(
            chains=_serialize_sampler_state(state.sampler_state),
            sampler_rng=state.sampler_rng.get_state(),
            estimator_rng=state.estimator_rng.get_state(),
        )
        if hasattr(state, "precision_report"):
            result["precision"] = state.precision_report()
    return result


def _excited_local_state(driver, device):
    state = driver.state
    result: dict[str, Any] = {
        "device": str(device),
        "cpu_rng": torch.get_rng_state(),
        "sampler_rng": state.sampler_rng.get_state(),
        "estimator_rng": state.estimator_rng.get_state(),
        "chains": _serialize_sampler_state(state.sampler_state),
    }
    if device.type == "cuda":
        result["device_rng"] = torch.cuda.get_rng_state(device)
    return result


def snapshot(driver, kind: str, device, fingerprint):
    """Validate local invariants inside the collective failure boundary."""
    if kind == _DYNAMICS_FORMAT:
        driver.layout.verify(driver.state.model)
        return (
            _tdvp_identity(driver, fingerprint),
            _tdvp_local_state(driver, device),
            driver.step_index,
        )
    if kind == _EXCITED_FORMAT:
        if getattr(driver, "uncontinuable", False):
            raise RuntimeError(
                "cannot save checkpoint from an uncontinuable ExcitedVMC driver after rollback failure"
            )
        for ref in getattr(driver.objective, "references", ()):
            if hasattr(ref, "verify_immutable"):
                ref.verify_immutable()
        return (
            _excited_identity(driver, fingerprint),
            _excited_local_state(driver, device),
            driver.iteration,
        )
    return _identity(driver, fingerprint), _local_state(driver, device), driver.iteration


def _solver_metadata(solver):
    if solver is None:
        return None
    return {
        "type": type(solver).__name__,
        **{
            k: v
            for k, v in getattr(solver, "__dict__", {}).items()
            if v is None or type(v) in (str, bool, int, float)
        },
    }


def _write_dynamics(file, tdvp, fingerprint):
    file.attrs.update(
        time=tdvp.time,
        dt=tdvp.dt,
        segment_index=tdvp.segment_index,
        propagation=tdvp.propagation,
    )
    dynamics_payload = {
        "time": tdvp.time,
        "step_index": tdvp.step_index,
        "dt": tdvp.dt,
        "segment_index": tdvp.segment_index,
        "total_rhs_evals": tdvp.total_rhs_evals,
        "total_rejected_steps": tdvp.total_rejected_steps,
        "propagation": tdvp.propagation,
        "principle": "projective_mclachlan",
        "active_layout": tdvp.layout.metadata(),
        "integrator": tdvp.integrator.manifest(),
        "operator": tdvp.operator_schedule.manifest(),
        "sampling": None if tdvp.sampling is None else tdvp.sampling.manifest(),
        "solver": _solver_metadata(tdvp.solver),
        "user_fingerprint": fingerprint,
    }
    _hdf5.write(file, "dynamics", dynamics_payload)


def _write_excited(file, driver, fingerprint):
    refs = tuple(getattr(driver.objective, "references", ()))
    sched = getattr(driver.objective, "beta_schedule", None)
    sampling = driver.state.sampling
    sampling_meta = {
        "type": type(sampling).__name__,
        "mode": getattr(sampling, "mode", "exact"),
        "guide_strength": getattr(sampling, "guide_strength", None),
        "n_samples": int(driver.state.n_samples),
        "n_chains": getattr(sampling, "n_chains", None),
        "sweep_size": getattr(sampling, "sweep_size", None),
        "n_discard": getattr(sampling, "n_discard", None),
        "n_rethermalize": getattr(sampling, "n_rethermalize", 0),
        "replica_order": getattr(sampling, "replica_order", None),
        "fixed_component_log_scales": getattr(sampling, "fixed_component_log_scales", None),
        "anchor_probe_batches": getattr(sampling, "anchor_probe_batches", None),
        "anchor_probe_size": getattr(sampling, "anchor_probe_size", None),
    }
    if hasattr(sampling, "checkpoint_config"):
        sampling_meta["config"] = sampling.checkpoint_config()
    excited_payload = {
        "iteration": int(driver.iteration),
        "next_iteration": int(driver.iteration),
        "objective": {
            "type": type(driver.objective).__name__,
            "mode": getattr(driver.objective, "mode", None),
            "energy_reduction": getattr(driver.objective, "energy_reduction", None),
            "rank_tol": getattr(driver.objective, "rank_tol", None),
            "coalesce_tuples": getattr(driver.objective, "coalesce_tuples", None),
            "betas": list(getattr(driver.objective, "_beta_tuple", ())),
            **(
                driver.objective.checkpoint_config()
                if hasattr(driver.objective, "checkpoint_config")
                else {}
            ),
        },
        "objective_state": driver.objective.state_dict()
        if hasattr(driver.objective, "checkpoint_config")
        and hasattr(driver.objective, "state_dict")
        else None,
        "beta_schedule": None if sched is None else sched.state_dict(),
        "preconditioner": _solver_metadata(driver.preconditioner),
        "sampling": sampling_meta,
        "parameter_sharing": (
            driver.state.model.parameter_sharing_map()
            if hasattr(driver.state.model, "parameter_sharing_map")
            else {}
        ),
        "root_history": list(getattr(driver, "root_history", ())),
        "transaction": {
            "atomic_step": bool(getattr(driver, "atomic_step", True)),
            "max_retries": int(getattr(driver, "max_retries", 0)),
        },
        "user_fingerprint": fingerprint,
    }
    ref_payloads = [
        {
            "state_dict": ref.state_dict(),
            "fingerprint": getattr(ref, "fingerprint", None),
            "log_scale_offset": float(getattr(ref, "log_scale_offset", 0.0)),
            "source_metadata": dict(getattr(ref, "source_metadata", {})),
        }
        for ref in refs
    ]
    _hdf5.write(file, "excited", excited_payload)
    _hdf5.write(file, "references", ref_payloads)


def write_shared(file, driver, kind: str, fingerprint):
    _hdf5.write(file, "model", driver.state.model.state_dict())
    if kind == _DYNAMICS_FORMAT:
        _write_dynamics(file, driver, fingerprint)
        return
    _hdf5.write(file, "optimizer", driver.optimizer.state_dict())
    if kind == _EXCITED_FORMAT:
        _write_excited(file, driver, fingerprint)
