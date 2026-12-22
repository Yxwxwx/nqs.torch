"""Transactional checkpoint generations with per-rank RNG and chain data."""

import json
import os
from dataclasses import fields
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, SupportsInt, cast
from uuid import uuid4

import h5py
import torch

from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import (
    MeasureSamplerState,
    SamplerState,
    TupleSamplerState,
)

from . import _hdf5

__all__ = [
    "load_checkpoint",
    "load_checkpoint_metadata",
    "load_model_state",
    "load_tuple_configurations",
    "save_checkpoint",
]

_FORMAT = "nqs-torch-vmc"
_VERSION = 2
_DYNAMICS_FORMAT = "nqs-torch-tdvp"
_DYNAMICS_VERSION = 2
_EXCITED_FORMAT = "nqs-torch-excited"
_EXCITED_VERSION = 2


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _module_identities(model) -> dict[str, Any]:
    """Collect explicit semantic architecture identities declared by submodules (e.g. MLPPhase)."""
    identities: dict[str, Any] = {}
    if not isinstance(model, torch.nn.Module):
        return identities
    for mod_name, mod in model.named_modules():
        fn = getattr(mod, "checkpoint_identity", None)
        if callable(fn):
            identities[mod_name] = fn()
    return identities


def _identity(vmc, fingerprint):
    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and training inputs")
    model = vmc.state.model
    optimizer = vmc.optimizer

    def name(obj):
        return f"{type(obj).__module__}.{type(obj).__qualname__}"

    identity = {
        "inputs": fingerprint,
        "model": name(model),
        "model_state": [
            (key, tuple(value.shape), str(value.dtype))
            if isinstance(value, torch.Tensor)
            else (key, name(value))
            for key, value in model.state_dict().items()
        ],
        "optimizer": name(optimizer),
        "state": name(vmc.state),
    }
    scale = getattr(getattr(vmc, "preconditioner", None), "phase_scale", 1.0)
    if scale != 1.0:
        identity["phase_scale"] = float(scale)
    mod_ids = _module_identities(model)
    if mod_ids:
        identity["module_identities"] = mod_ids
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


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


def _check_collective(error, parallel, device):
    if parallel.group is None:
        if error is not None:
            raise error
        return
    failed = parallel.sum_(torch.tensor(int(error is not None), device=device))
    if failed.item():
        raise RuntimeError("checkpoint failed on one or more ranks") from error


def _checkpoint_file(path):
    if path.is_dir() or (
        not path.is_file() and path.suffix.lower() not in (".chk", ".h5", ".hdf5")
    ):
        return path / "checkpoint.chk"
    return path


def _is_tdvp(driver) -> bool:
    return (
        hasattr(driver, "integrator")
        and hasattr(driver, "layout")
        and not hasattr(driver, "optimizer")
    )


def _is_excited(driver) -> bool:
    return (
        hasattr(driver, "objective")
        and hasattr(driver, "state")
        and hasattr(driver, "optimizer")
        and hasattr(driver.state, "freeze")
    )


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


def _deserialize_sampler_state(payload, existing, device):
    if payload is None:
        return None
    kind = payload.get("kind")
    if kind == "SamplerState":
        data = dict(payload["fields"])
        data["configurations"] = data["configurations"].to(device)
        return SamplerState(**data)
    if kind in ("MeasureSamplerState", "TupleSamplerState"):
        cls = MeasureSamplerState if kind == "MeasureSamplerState" else TupleSamplerState
        return cls(
            configurations=payload["configurations"].to(device=device, dtype=torch.int64).clone(),
            sweeps=int(payload["sweeps"]),
            accepted=int(payload["accepted"]),
            attempts=int(payload["attempts"]),
            guide_identity=payload.get("guide_identity"),
            needs_burn_in=bool(payload.get("needs_burn_in", False)),
        )
    if kind == "custom":
        if existing is None or not hasattr(existing, "set_state"):
            raise ValueError(
                "restoring custom sampler state requires an initialized state with set_state()"
            )
        existing.set_state(payload["state"])
        return existing
    raise ValueError(f"unknown checkpoint sampler state kind: {kind!r}")


def _tdvp_identity(tdvp, fingerprint, *, version=_DYNAMICS_VERSION):
    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and dynamics inputs")
    model = tdvp.state.model

    def name(obj):
        return f"{type(obj).__module__}.{type(obj).__qualname__}"

    identity = {
        "driver": "TDVP",
        "inputs": fingerprint,
        "model": name(model),
        "model_state": [
            (key, tuple(value.shape), str(value.dtype))
            if isinstance(value, torch.Tensor)
            else (key, name(value))
            for key, value in model.state_dict().items()
        ],
        "state": name(tdvp.state),
        "propagation": tdvp.propagation,
        "tableau": tdvp.integrator.tableau.name,
        "adaptive": tdvp.integrator.adaptive,
        "active_layout": tdvp.layout.metadata()["active_entries"],
    }
    if version >= 2:
        mod_ids = _module_identities(model)
        if mod_ids:
            identity["module_identities"] = mod_ids
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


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


def _save_tdvp_checkpoint(tdvp, path, *, fingerprint):
    parallel = getattr(tdvp.state, "parallel", SampleParallel())
    device = model_device(tdvp.state.model)
    work = None
    target = None
    error = None
    try:
        if parallel.rank == 0:
            target = _checkpoint_file(Path(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            work = TemporaryDirectory(prefix=".checkpoint-", dir=target.parent)
    except Exception as exc:
        error = exc
    try:
        _check_collective(error, parallel, device)
        directory_name = parallel.broadcast_object(work.name if work is not None else None)
        assert directory_name is not None
        directory = Path(directory_name)
        output = directory / "checkpoint.chk"
        identity = local = None
        try:
            tdvp.layout.verify(tdvp.state.model)
            identity = _tdvp_identity(tdvp, fingerprint)
            local = _tdvp_local_state(tdvp, device)
            if parallel.size > 1:
                with h5py.File(directory / f"rank-{parallel.rank}.h5", "w") as shard:
                    shard.attrs["identity"] = identity
                    shard.attrs["step_index"] = tdvp.step_index
                    _hdf5.write(shard, "local", local)
        except Exception as exc:
            error = exc
        _check_collective(error, parallel, device)
        if parallel.rank == 0:
            try:
                assert target is not None and identity is not None and local is not None
                with h5py.File(output, "w") as file:
                    file.attrs.update(
                        format=_DYNAMICS_FORMAT,
                        version=_DYNAMICS_VERSION,
                        identity=identity,
                        generation=uuid4().hex,
                        world_size=parallel.size,
                        step_index=tdvp.step_index,
                        time=tdvp.time,
                        dt=tdvp.dt,
                        segment_index=tdvp.segment_index,
                        propagation=tdvp.propagation,
                    )
                    _hdf5.write(file, "model", tdvp.state.model.state_dict())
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
                        "solver": {
                            "type": type(tdvp.solver).__name__,
                            **{
                                k: v
                                for k, v in getattr(tdvp.solver, "__dict__", {}).items()
                                if v is None or type(v) in (str, bool, int, float)
                            },
                        },
                        "user_fingerprint": fingerprint,
                    }
                    _hdf5.write(file, "dynamics", dynamics_payload)
                    ranks = file.create_group("ranks")
                    if parallel.size == 1:
                        _hdf5.write(ranks, "0", local)
                    else:
                        for rank in range(parallel.size):
                            with h5py.File(directory / f"rank-{rank}.h5", "r") as shard:
                                if shard.attrs["identity"] != identity:
                                    raise ValueError("checkpoint fingerprints differ across ranks")
                                if shard.attrs["step_index"] != tdvp.step_index:
                                    raise ValueError("checkpoint step indices differ across ranks")
                                shard.copy("local", ranks, name=str(rank))
                    file.attrs["complete"] = True
                with output.open("rb") as stream:
                    os.fsync(stream.fileno())
                output.replace(target)
            except Exception as exc:
                error = exc
        _check_collective(error, parallel, device)
    finally:
        if work is not None:
            work.cleanup()


def _load_tdvp_checkpoint(tdvp, path, *, fingerprint):
    from nqs_torch.dynamics._protocols import ActiveParameterLayout

    path = Path(path)
    parallel = getattr(tdvp.state, "parallel", SampleParallel())
    device = model_device(tdvp.state.model)
    metadata = None
    error = None
    if parallel.rank == 0:
        try:
            target = _checkpoint_file(path)
            with h5py.File(target, "r") as file:
                metadata = (str(target), _dynamics_metadata(file))
        except Exception as exc:
            error = exc
    _check_collective(error, parallel, device)
    published = parallel.broadcast_object(metadata)
    assert published is not None
    target, expected = published
    shared = local = None
    try:
        version = int(cast(SupportsInt, expected["version"]))
        identity = _tdvp_identity(tdvp, fingerprint, version=version)
        if expected["world_size"] != parallel.size or expected["identity"] != identity:
            raise ValueError("dynamics checkpoint fingerprint or world size does not match")
        with h5py.File(target, "r") as file:
            if _dynamics_metadata(file) != expected:
                raise ValueError("checkpoint changed while opening it across ranks")
            shared = {
                "model": _hdf5.read_model(file["model"], device),
                "dynamics": _hdf5.read(file["dynamics"]),
            }
            ranks = file["ranks"]
            if not isinstance(ranks, h5py.Group):
                raise ValueError("checkpoint ranks must be an HDF5 group")
            local = _hdf5.read(ranks[str(parallel.rank)])
        if not isinstance(local, dict):
            raise ValueError("checkpoint rank state must be a mapping")
        has_device_rng = "device_rng" in local
        if (device.type == "cuda") != has_device_rng:
            raise ValueError("dynamics checkpoint device type must match for restart")
        # Validate active layout before mutating model state
        saved_layout = shared["dynamics"]["active_layout"]
        saved_entries = [(e[0], tuple(e[1]), e[2]) for e in saved_layout["active_entries"]]
        if tuple(saved_entries) != tdvp.layout.entries:
            raise ValueError("dynamics checkpoint active parameter layout does not match driver")
    except Exception as exc:
        error = exc
    _check_collective(error, parallel, device)
    assert shared is not None and isinstance(local, dict)

    dyn = shared["dynamics"]
    tdvp.state.model.load_state_dict(shared["model"])
    ActiveParameterLayout.restore_active_set(tdvp.state.model, dyn["active_layout"])
    tdvp.layout = ActiveParameterLayout(tdvp.state.model)
    tdvp.time = float(dyn["time"])
    tdvp.step_index = int(dyn["step_index"])
    tdvp.dt = float(dyn["dt"])
    tdvp.segment_index = int(dyn["segment_index"])
    tdvp.total_rhs_evals = int(dyn["total_rhs_evals"])
    tdvp.total_rejected_steps = int(dyn["total_rejected_steps"])
    if hasattr(tdvp, "_invalidate_runtime_caches"):
        tdvp._invalidate_runtime_caches()

    torch.set_rng_state(local["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["device_rng"], device)
    tdvp.measurement_rng.set_state(local["measurement_rng"])
    tdvp.measurement_estimator_rng.set_state(local["measurement_estimator_rng"])
    tdvp.validation_rng.set_state(local["validation_rng"])
    tdvp.validation_estimator_rng.set_state(local["validation_estimator_rng"])
    tdvp.measurement_sampler_state = _deserialize_sampler_state(
        local.get("measurement_chains"), tdvp.measurement_sampler_state, device
    )
    tdvp.validation_sampler_state = _deserialize_sampler_state(
        local.get("validation_chains"), tdvp.validation_sampler_state, device
    )
    if hasattr(tdvp.state, "sampler_rng"):
        tdvp.state.sampler_rng.set_state(local["sampler_rng"])
        tdvp.state.estimator_rng.set_state(local["estimator_rng"])
        tdvp.state.sampler_state = _deserialize_sampler_state(
            local.get("chains"), tdvp.state.sampler_state, device
        )
        tdvp.state.reset(chains=False)
    else:
        tdvp.state.reset(operator=True)


def _objective_metadata(driver):
    metadata = getattr(driver.objective, "checkpoint_metadata", None)
    if metadata is None:
        return {}
    result = metadata()
    if result.get("action_method", driver.state.action_method) != driver.state.action_method:
        raise ValueError("checkpoint objective and action method disagree")
    return result


def _excited_identity(driver, fingerprint, *, legacy_block=False):
    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and excited-state inputs")
    model = driver.state.model
    refs = tuple(getattr(driver.objective, "references", ()))

    def name(obj):
        return f"{type(obj).__module__}.{type(obj).__qualname__}"

    def schema(mod):
        return [
            (key, tuple(value.shape), str(value.dtype))
            if isinstance(value, torch.Tensor)
            else (key, name(value))
            for key, value in mod.state_dict().items()
        ]

    sharing = model.parameter_sharing_map() if hasattr(model, "parameter_sharing_map") else {}
    sampling = driver.state.sampling
    guide_obj = getattr(sampling, "guide", None)
    guide_id = None if guide_obj is None else name(guide_obj)
    comp_w = getattr(sampling, "component_weights", None)
    comp_w_val = None if comp_w is None else [float(w) for w in comp_w]
    prec = getattr(driver, "preconditioner", None)
    prec_id = (
        None
        if prec is None
        else {
            "type": name(prec),
            "diag_shift": getattr(prec, "diag_shift", None),
            "solver": getattr(prec, "solver", None),
            "gram_storage": getattr(prec, "gram_storage", None),
        }
    )
    if prec is not None and prec_id is not None and hasattr(prec, "checkpoint_metadata"):
        prec_id["metadata"] = prec.checkpoint_metadata()
    sched = getattr(driver.objective, "beta_schedule", None)
    fixed_betas = (
        None
        if sched is not None
        else (
            list(getattr(driver.objective, "_beta_tuple", ()))
            if hasattr(driver.objective, "_beta_tuple")
            else None
        )
    )
    identity = {
        "driver": "ExcitedVMC",
        "inputs": fingerprint,
        "model": name(model),
        "model_state": schema(model),
        "parameter_sharing": sharing,
        "optimizer": name(driver.optimizer),
        "preconditioner": prec_id,
        "state": name(driver.state),
        "sampling": name(sampling),
        "sampling_mode": getattr(sampling, "mode", "exact"),
        "sampling_guide": guide_id,
        "sampling_guide_strength": getattr(sampling, "guide_strength", None),
        "sampling_component_weights": comp_w_val,
        "sampling_n_chains": getattr(sampling, "n_chains", None),
        "objective": name(driver.objective),
        "objective_mode": getattr(driver.objective, "mode", None),
        "objective_fixed_betas": fixed_betas,
        "objective_has_beta_schedule": sched is not None,
        "energy_reduction": getattr(driver.objective, "energy_reduction", None),
        "n_references": len(refs),
        "reference_schemas": [schema(r) for r in refs],
        "reference_fingerprints": [getattr(r, "fingerprint", None) for r in refs],
        "reference_log_scale_offsets": [float(getattr(r, "log_scale_offset", 0.0)) for r in refs],
    }
    metadata = _objective_metadata(driver)
    if metadata:
        identity["objective_metadata"] = dict(metadata)
        if legacy_block:
            identity["objective_metadata"].pop("force_estimator", None)
        identity["fixed_measure"] = driver.state._fixed_measure_batch is not None
        identity["execution"] = driver.state.execution
        identity["model_types"] = [name(module) for module in model.modules()]
        identity["sweep"] = [
            getattr(sampling, key, None) for key in ("sweep_size", "n_discard", "guide_jump_prob")
        ]
        identity["proposal"] = name(getattr(sampling, "rule", None))
        identity["solver_options"] = [
            getattr(prec, key, None)
            for key in ("max_steps", "tolerance", "preconditioner", "verify_blocked_residual")
        ]
    mod_ids = _module_identities(model)
    if mod_ids:
        identity["module_identities"] = mod_ids
    anchor_batches = getattr(sampling, "anchor_probe_batches", None)
    if anchor_batches is not None and int(anchor_batches) != 8:
        identity["sampling_anchor_probe_batches"] = int(anchor_batches)
    anchor_size = getattr(sampling, "anchor_probe_size", None)
    if anchor_size is not None:
        identity["sampling_anchor_probe_size"] = int(anchor_size)
    n_rethermalize = getattr(sampling, "n_rethermalize", 0)
    if n_rethermalize:
        identity["sampling_n_rethermalize"] = int(n_rethermalize)
    replica_order = getattr(sampling, "replica_order", "cyclic")
    if replica_order != "cyclic":
        identity["sampling_replica_order"] = replica_order
    if getattr(driver.objective, "coalesce_tuples", False):
        identity["objective_coalesce_tuples"] = True
    fixed_scales = getattr(sampling, "fixed_component_log_scales", None)
    if fixed_scales is not None:
        identity["sampling_fixed_component_log_scales"] = list(fixed_scales)
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _measure_digest(batch):
    """Check the supplied local replay input without archiving a potentially large batch."""
    digest = sha256()
    for key, value in vars(batch).items():
        if isinstance(value, torch.Tensor):
            digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}".encode())
            digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _excited_local_state(driver, device):
    state = driver.state
    result: dict[str, Any] = {
        "device": str(device),
        "cpu_rng": torch.get_rng_state(),
        "sampler_rng": state.sampler_rng.get_state(),
        "estimator_rng": state.estimator_rng.get_state(),
        "chains": _serialize_sampler_state(state.sampler_state),
    }
    if _objective_metadata(driver) and state._fixed_measure_batch is not None:
        result["fixed_measure_digest"] = _measure_digest(state._fixed_measure_batch)
    if device.type == "cuda":
        result["device_rng"] = torch.cuda.get_rng_state(device)
    return result


def _excited_metadata(file):
    attrs = file.attrs
    if (
        attrs.get("format") != _EXCITED_FORMAT
        or attrs.get("version") not in (1, _EXCITED_VERSION)
        or not attrs.get("complete")
    ):
        raise ValueError("incomplete or unsupported excited-state HDF5 checkpoint")
    return {key: attrs[key] for key in ("generation", "identity", "world_size", "version")}


def _save_excited_checkpoint(driver, path, *, fingerprint):
    started = perf_counter()
    if getattr(driver, "uncontinuable", False):
        raise RuntimeError(
            "cannot save checkpoint from an uncontinuable ExcitedVMC driver after rollback failure"
        )
    parallel = getattr(driver.state, "parallel", SampleParallel())
    device = driver.state.device
    work = None
    target = None
    error = None
    try:
        if parallel.rank == 0:
            target = _checkpoint_file(Path(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            work = TemporaryDirectory(prefix=".checkpoint-", dir=target.parent)
    except Exception as exc:
        error = exc
    try:
        _check_collective(error, parallel, device)
        directory_name = parallel.broadcast_object(work.name if work is not None else None)
        assert directory_name is not None
        directory = Path(directory_name)
        output = directory / "checkpoint.chk"
        identity = local = None
        try:
            for ref in getattr(driver.objective, "references", ()):
                if hasattr(ref, "verify_immutable"):
                    ref.verify_immutable()
            identity = _excited_identity(driver, fingerprint)
            local = _excited_local_state(driver, device)
            if parallel.size > 1:
                with h5py.File(directory / f"rank-{parallel.rank}.h5", "w") as shard:
                    shard.attrs["identity"] = identity
                    shard.attrs["iteration"] = driver.iteration
                    _hdf5.write(shard, "local", local)
        except Exception as exc:
            error = exc
        _check_collective(error, parallel, device)
        if parallel.rank == 0:
            try:
                assert target is not None and identity is not None and local is not None
                refs = tuple(getattr(driver.objective, "references", ()))
                sched = getattr(driver.objective, "beta_schedule", None)
                precond = driver.preconditioner
                solver_meta = (
                    None
                    if precond is None
                    else {
                        "type": type(precond).__name__,
                        **{
                            k: v
                            for k, v in getattr(precond, "__dict__", {}).items()
                            if v is None or type(v) in (str, bool, int, float)
                        },
                    }
                )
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
                    "fixed_component_log_scales": getattr(
                        sampling, "fixed_component_log_scales", None
                    ),
                    "anchor_probe_batches": getattr(sampling, "anchor_probe_batches", None),
                    "anchor_probe_size": getattr(sampling, "anchor_probe_size", None),
                }
                excited_payload = {
                    "iteration": int(driver.iteration),
                    "next_iteration": int(driver.iteration),
                    "objective": {
                        **_objective_metadata(driver),
                        "type": type(driver.objective).__name__,
                        "mode": getattr(driver.objective, "mode", None),
                        "energy_reduction": getattr(driver.objective, "energy_reduction", None),
                        "rank_tol": getattr(driver.objective, "rank_tol", None),
                        "coalesce_tuples": getattr(driver.objective, "coalesce_tuples", None),
                        "betas": list(getattr(driver.objective, "_beta_tuple", ())),
                    },
                    "beta_schedule": None if sched is None else sched.state_dict(),
                    "preconditioner": solver_meta,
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
                if (progress := getattr(driver, "_ipi_progress", None)) is not None:
                    excited_payload["transport"] = progress
                ref_payloads = [
                    {
                        "state_dict": ref.state_dict(),
                        "fingerprint": getattr(ref, "fingerprint", None),
                        "log_scale_offset": float(getattr(ref, "log_scale_offset", 0.0)),
                        "source_metadata": dict(getattr(ref, "source_metadata", {})),
                    }
                    for ref in refs
                ]
                with h5py.File(output, "w") as file:
                    file.attrs.update(
                        format=_EXCITED_FORMAT,
                        version=_EXCITED_VERSION,
                        identity=identity,
                        generation=uuid4().hex,
                        world_size=parallel.size,
                        iteration=driver.iteration,
                    )
                    _hdf5.write(file, "model", driver.state.model.state_dict())
                    _hdf5.write(file, "optimizer", driver.optimizer.state_dict())
                    _hdf5.write(file, "excited", excited_payload)
                    _hdf5.write(file, "references", ref_payloads)
                    ranks = file.create_group("ranks")
                    if parallel.size == 1:
                        _hdf5.write(ranks, "0", local)
                    else:
                        for rank in range(parallel.size):
                            with h5py.File(directory / f"rank-{rank}.h5", "r") as shard:
                                if shard.attrs["identity"] != identity:
                                    raise ValueError("checkpoint fingerprints differ across ranks")
                                if shard.attrs["iteration"] != driver.iteration:
                                    raise ValueError("checkpoint iterations differ across ranks")
                                shard.copy("local", ranks, name=str(rank))
                    if progress is not None:
                        # Flush the payload through the filesystem before recording its cost.
                        # HDF5 flush alone misses delayed writes on a congested scratch disk.
                        file.flush()
                        with output.open("rb") as stream:
                            os.fsync(stream.fileno())
                        file.attrs["transport_save_seconds"] = perf_counter() - started
                    file.attrs["complete"] = True
                with output.open("rb") as stream:
                    os.fsync(stream.fileno())
                output.replace(target)
            except Exception as exc:
                error = exc
        _check_collective(error, parallel, device)
    finally:
        if work is not None:
            work.cleanup()


def _load_excited_checkpoint(driver, path, *, fingerprint):
    path = Path(path)
    parallel = getattr(driver.state, "parallel", SampleParallel())
    device = driver.state.device
    metadata = None
    error = None
    if parallel.rank == 0:
        try:
            target = _checkpoint_file(path)
            with h5py.File(target, "r") as file:
                metadata = (str(target), _excited_metadata(file))
        except Exception as exc:
            error = exc
    _check_collective(error, parallel, device)
    published = parallel.broadcast_object(metadata)
    assert published is not None
    target, expected = published
    shared = local = local_plan = fixed = None
    saved_n_samples: int | None = None
    try:
        matches = expected["identity"] == _excited_identity(driver, fingerprint)
        meta = _objective_metadata(driver)
        old_block = (
            meta.get("loss") == "block_trace_sum_v1"
            and meta.get("force_estimator") == "frozen_two_channel"
        )
        if not matches and old_block:
            matches = expected["identity"] == _excited_identity(
                driver, fingerprint, legacy_block=True
            )
        if expected["world_size"] != parallel.size or not matches:
            raise ValueError("excited-state checkpoint fingerprint or world size does not match")
        with h5py.File(target, "r") as file:
            if _excited_metadata(file) != expected:
                raise ValueError("checkpoint changed while opening it across ranks")
            shared = {
                "model": _hdf5.read_model(file["model"], device),
                "optimizer": _hdf5.read(file["optimizer"]),
                "excited": _hdf5.read(file["excited"]),
                "references": _hdf5.read(file["references"]),
            }
            if "transport" in shared["excited"]:
                progress = shared["excited"]["transport"]
                duration = float(file.attrs.get("transport_save_seconds", 0.0))
                progress["elapsed"] += duration
                progress["costs"]["saving"] += duration
                progress["save_bound"] = max(progress["save_bound"], duration)
            ranks = file["ranks"]
            if not isinstance(ranks, h5py.Group):
                raise ValueError("checkpoint ranks must be an HDF5 group")
            local = _hdf5.read(ranks[str(parallel.rank)])
        if not isinstance(local, dict):
            raise ValueError("checkpoint rank state must be a mapping")
        fixed = driver.state._fixed_measure_batch if _objective_metadata(driver) else None
        if fixed is not None and local.get("fixed_measure_digest") != _measure_digest(fixed):
            raise ValueError("checkpoint fixed measure does not match this rank's physical batch")
        old_chain = local.get("chains")
        if (
            expected["version"] == 1
            and isinstance(old_chain, dict)
            and old_chain.get("kind") == "TupleSamplerState"
        ):
            raise ValueError(
                "NES v1 chains used the old amplitude scaling contract; "
                "restore weights with load_model_state and warm up new chains"
            )
        has_device_rng = "device_rng" in local
        if (device.type == "cuda") != has_device_rng:
            raise ValueError("excited-state checkpoint device type must match for restart")
        refs = tuple(getattr(driver.objective, "references", ()))
        if len(refs) != len(shared["references"]):
            raise ValueError("checkpoint reference count does not match objective")
        exc_meta = shared["excited"]
        if old_block:
            exc_meta["objective"].setdefault("force_estimator", "frozen_two_channel")
        for key, value in meta.items():
            if exc_meta["objective"].get(key) != value:
                raise ValueError(f"excited-state checkpoint objective mismatch for {key}")
        saved_tx = exc_meta.get("transaction")
        if isinstance(saved_tx, dict) and "atomic_step" in saved_tx:
            if bool(saved_tx["atomic_step"]) != bool(getattr(driver, "atomic_step", True)):
                raise ValueError(
                    "excited-state checkpoint atomic_step mode does not match current driver"
                )
        for ref, ref_saved in zip(refs, shared["references"], strict=True):
            if hasattr(ref, "fingerprint") and ref_saved.get("fingerprint") != ref.fingerprint:
                raise ValueError("checkpoint frozen reference fingerprint mismatch")
        saved_sampling = exc_meta.get("sampling")
        if isinstance(saved_sampling, dict) and saved_sampling.get("n_samples") is not None:
            saved_n_samples = int(saved_sampling["n_samples"])
            if saved_n_samples < 1:
                raise ValueError(
                    f"excited-state checkpoint has invalid n_samples={saved_n_samples}"
                )
            if (
                "anchor_probe_batches" in saved_sampling
                and saved_sampling["anchor_probe_batches"] is not None
                and hasattr(driver.state.sampling, "anchor_probe_batches")
                and int(saved_sampling["anchor_probe_batches"])
                != int(driver.state.sampling.anchor_probe_batches)
            ):
                raise ValueError("excited-state checkpoint anchor_probe_batches does not match")
            if (
                "anchor_probe_size" in saved_sampling
                and hasattr(driver.state.sampling, "anchor_probe_size")
                and saved_sampling["anchor_probe_size"] != driver.state.sampling.anchor_probe_size
            ):
                raise ValueError("excited-state checkpoint anchor_probe_size does not match")
        saved_groups = shared["optimizer"].get("param_groups", ())
        live_groups = driver.optimizer.param_groups
        if len(saved_groups) != len(live_groups) or any(
            len(saved["params"]) != len(live["params"])
            for saved, live in zip(saved_groups, live_groups, strict=True)
        ):
            raise ValueError("excited-state checkpoint optimizer parameter groups do not match")

        # Atomic preflight memory check for restored n_samples BEFORE mutating any live state.
        if (
            saved_n_samples is not None
            and getattr(driver.state, "memory", None) is not None
            and hasattr(driver.state, "prepare_memory_plan")
            and hasattr(driver, "H")
        ):
            local_plan = driver.state.prepare_memory_plan(
                driver.H,
                references=refs,
                optimizer=driver.optimizer,
                need_tangent=driver.preconditioner is not None,
                atomic_step=bool(getattr(driver, "atomic_step", True)),
                preconditioner=driver.preconditioner,
                objective=driver.objective,
                n_samples=saved_n_samples,
            )
    except Exception as exc:
        error = exc
    _check_collective(error, parallel, device)
    assert shared is not None and isinstance(local, dict)

    if saved_n_samples is not None:
        driver.state.n_samples = saved_n_samples
    if local_plan is not None and hasattr(driver.state, "finalize_memory_plan"):
        driver.state.finalize_memory_plan(local_plan)
    driver.state.model.load_state_dict(shared["model"])
    driver.optimizer.load_state_dict(shared["optimizer"])
    exc_meta = shared["excited"]
    driver.iteration = int(exc_meta["iteration"])
    driver.root_history = list(exc_meta.get("root_history", ()))
    driver._ipi_progress = exc_meta.get("transport")
    sched = getattr(driver.objective, "beta_schedule", None)
    if sched is not None and exc_meta.get("beta_schedule") is not None:
        sched.load_state_dict(exc_meta["beta_schedule"])

    torch.set_rng_state(local["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["device_rng"], device)
    driver.state.sampler_rng.set_state(local["sampler_rng"])
    driver.state.estimator_rng.set_state(local["estimator_rng"])
    driver.state.sampler_state = _deserialize_sampler_state(
        local.get("chains"), driver.state.sampler_state, device
    )
    driver.state.reset(chains=False)
    if fixed is not None:
        driver.state.set_fixed_batch(fixed)
    if hasattr(driver, "_uncontinuable"):
        driver._uncontinuable = False
        driver._uncontinuable_reason = None


def save_checkpoint(vmc, path, *, fingerprint):
    """Atomically publish one HDF5 checkpoint after all local states are written."""
    if _is_tdvp(vmc):
        return _save_tdvp_checkpoint(vmc, path, fingerprint=fingerprint)
    if _is_excited(vmc):
        return _save_excited_checkpoint(vmc, path, fingerprint=fingerprint)
    parallel = getattr(vmc.state, "parallel", SampleParallel())
    device = model_device(vmc.state.model)
    work = None
    target = None
    error = None
    try:
        if parallel.rank == 0:
            target = _checkpoint_file(Path(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            work = TemporaryDirectory(prefix=".checkpoint-", dir=target.parent)
    except Exception as exc:
        error = exc
    try:
        _check_collective(error, parallel, device)
        directory_name = parallel.broadcast_object(work.name if work is not None else None)
        assert directory_name is not None
        directory = Path(directory_name)
        output = directory / "checkpoint.chk"
        identity = local = None
        try:
            identity = _identity(vmc, fingerprint)
            local = _local_state(vmc, device)
            # Each rank has an independent HDF5 writer. Rank zero assembles the final file.
            if parallel.size > 1:
                with h5py.File(directory / f"rank-{parallel.rank}.h5", "w") as shard:
                    shard.attrs["identity"] = identity
                    shard.attrs["iteration"] = vmc.iteration
                    _hdf5.write(shard, "local", local)
        except Exception as exc:
            error = exc
        _check_collective(error, parallel, device)
        if parallel.rank == 0:
            try:
                assert target is not None and identity is not None and local is not None
                with h5py.File(output, "w") as file:
                    file.attrs.update(
                        format=_FORMAT,
                        version=_VERSION,
                        identity=identity,
                        generation=uuid4().hex,
                        world_size=parallel.size,
                        iteration=vmc.iteration,
                    )
                    _hdf5.write(file, "model", vmc.state.model.state_dict())
                    _hdf5.write(file, "optimizer", vmc.optimizer.state_dict())
                    ranks = file.create_group("ranks")
                    if parallel.size == 1:
                        _hdf5.write(ranks, "0", local)
                    else:
                        for rank in range(parallel.size):
                            with h5py.File(directory / f"rank-{rank}.h5", "r") as shard:
                                if shard.attrs["identity"] != identity:
                                    raise ValueError("checkpoint fingerprints differ across ranks")
                                if shard.attrs["iteration"] != vmc.iteration:
                                    raise ValueError("checkpoint iterations differ across ranks")
                                shard.copy("local", ranks, name=str(rank))
                    file.attrs["complete"] = True
                with output.open("rb") as stream:
                    os.fsync(stream.fileno())
                output.replace(target)
            except Exception as exc:
                error = exc
        _check_collective(error, parallel, device)
    finally:
        if work is not None:
            work.cleanup()


def _legacy_manifest(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("version") != 1 or manifest.get("complete") is not True:
        raise ValueError("incomplete or unsupported legacy checkpoint")
    _generation_name(manifest["generation"])
    return manifest


def _legacy_data(path, manifest, filename):
    location = path / manifest["generation"] / filename
    if _digest(location) != manifest["sha256"][filename]:
        raise ValueError(f"checkpoint file has changed: {filename}")
    return torch.load(location, weights_only=True, map_location="cpu")


def _metadata(file):
    attrs = file.attrs
    if (
        attrs.get("format") != _FORMAT
        or attrs.get("version") != _VERSION
        or not attrs.get("complete")
    ):
        raise ValueError("incomplete or unsupported HDF5 checkpoint")
    return {key: attrs[key] for key in ("generation", "identity", "world_size")}


def _dynamics_metadata(file):
    attrs = file.attrs
    if (
        attrs.get("format") != _DYNAMICS_FORMAT
        or attrs.get("version") not in (1, _DYNAMICS_VERSION)
        or not attrs.get("complete")
    ):
        raise ValueError("incomplete or unsupported dynamics HDF5 checkpoint")
    return {key: attrs[key] for key in ("generation", "identity", "world_size", "version")}


def load_checkpoint_metadata(path) -> dict[str, Any]:
    """Read complete HDF5 checkpoint header and excited/dynamics metadata without loading tensors."""
    target = _checkpoint_file(Path(path))
    with h5py.File(target, "r") as file:
        fmt = file.attrs.get("format")
        if fmt == _EXCITED_FORMAT:
            meta = _excited_metadata(file)
            excited = _hdf5.read(file["excited"])
            return {
                "format": fmt,
                **meta,
                "version": int(cast(SupportsInt, meta["version"])),
                "iteration": int(cast(SupportsInt, file.attrs["iteration"])),
                "excited": excited,
            }
        if fmt == _DYNAMICS_FORMAT:
            meta = _dynamics_metadata(file)
            return {
                "format": fmt,
                **meta,
                "version": int(cast(SupportsInt, meta["version"])),
                "step_index": int(cast(SupportsInt, file.attrs["step_index"])),
                "dynamics": _hdf5.read(file["dynamics"]),
            }
        meta = _metadata(file)
        return {
            "format": fmt,
            "version": int(cast(SupportsInt, file.attrs["version"])),
            **meta,
            "iteration": int(cast(SupportsInt, file.attrs["iteration"])),
        }


def load_tuple_configurations(path) -> torch.Tensor:
    """Read NES starts from all ranks, without any saved measure, RNG or optimizer."""
    batches = []
    with h5py.File(_checkpoint_file(Path(path)), "r") as file:
        meta = _excited_metadata(file)
        for rank in range(int(cast(SupportsInt, meta["world_size"]))):
            chains = _hdf5.read(file[f"ranks/{rank}/chains"])
            if chains is None:
                continue
            if chains.get("kind") != "TupleSamplerState":
                raise ValueError("expected NES tuple walkers in the source checkpoint")
            rows = chains["configurations"]
            if rows.ndim != 3 or rows.dtype != torch.int64:
                raise ValueError("expected int64 NES walkers [chains,K,L]")
            if len(rows):
                batches.append(rows)
    if not batches:
        raise ValueError("source checkpoint has no NES walkers")
    return torch.cat(batches)


def load_model_state(path):
    """Read the CPU model state dict from a complete HDF5 or legacy checkpoint."""
    path = Path(path)
    target = _checkpoint_file(path)
    if target.exists() or not path.is_dir():
        with h5py.File(target, "r") as file:
            fmt = file.attrs.get("format")
            if fmt == _DYNAMICS_FORMAT:
                _dynamics_metadata(file)
            elif fmt == _EXCITED_FORMAT:
                _excited_metadata(file)
            else:
                _metadata(file)
            return _hdf5.read(file["model"])
    return _legacy_data(path, _legacy_manifest(path), "shared.pt")["model"]


def load_checkpoint(vmc, path, *, fingerprint):
    """Restore committed model, optimizer/dynamics, and rank state with matching inputs."""
    if _is_tdvp(vmc):
        return _load_tdvp_checkpoint(vmc, path, fingerprint=fingerprint)
    if _is_excited(vmc):
        return _load_excited_checkpoint(vmc, path, fingerprint=fingerprint)
    path = Path(path)
    parallel = getattr(vmc.state, "parallel", SampleParallel())
    device = model_device(vmc.state.model)
    metadata = None
    error = None
    if parallel.rank == 0:
        try:
            target = _checkpoint_file(path)
            if target.exists() or not path.is_dir():
                with h5py.File(target, "r") as file:
                    metadata = (str(target), _metadata(file))
            else:
                metadata = (None, _legacy_manifest(path))
        except Exception as exc:
            error = exc
    _check_collective(error, parallel, device)
    published = parallel.broadcast_object(metadata)
    assert published is not None
    target, expected = published
    shared = local = precision = None
    changed_device = False
    try:
        if expected["world_size"] != parallel.size or expected["identity"] != _identity(
            vmc, fingerprint
        ):
            raise ValueError("checkpoint fingerprint or world size does not match")
        if target is None:
            shared = _legacy_data(path, expected, "shared.pt")
            local = _legacy_data(path, expected, f"rank-{parallel.rank}.pt")
        else:
            with h5py.File(target, "r") as file:
                if _metadata(file) != expected:
                    raise ValueError("checkpoint changed while opening it across ranks")
                shared = {
                    "model": _hdf5.read_model(file["model"], device),
                    "optimizer": _hdf5.read(file["optimizer"]),
                    "iteration": int(cast(SupportsInt, file.attrs["iteration"])),
                }
                ranks = file["ranks"]
                if not isinstance(ranks, h5py.Group):
                    raise ValueError("checkpoint ranks must be an HDF5 group")
                local = _hdf5.read(ranks[str(parallel.rank)])
        if not isinstance(local, dict):
            raise ValueError("checkpoint rank state must be a mapping")
        saved_precision = local.get("precision")
        has_device_rng = "device_rng" in local
        if saved_precision is None:
            if (device.type == "cuda") != has_device_rng:
                raise ValueError("checkpoint device type must match for restart")
            changed_device = False
        else:
            stored_device = torch.device(saved_precision["device"])
            if (stored_device.type == "cuda") != has_device_rng:
                raise ValueError("checkpoint RNG does not match its saved device type")
            changed_device = stored_device.type != device.type
        prepare_precision = getattr(vmc.state, "_prepare_precision_resume", None)
        precision = (
            None
            if prepare_precision is None
            else prepare_precision(saved_precision, changed_device=changed_device)
        )
        if changed_device and precision is None:
            raise ValueError("checkpoint device type must match for restart")
    except Exception as exc:
        error = exc
    _check_collective(error, parallel, device)
    assert shared is not None and isinstance(local, dict)
    if precision is not None:
        vmc.state._check_precision_ranks(*precision[:2])
    vmc.state.model.load_state_dict(shared["model"])
    vmc.optimizer.load_state_dict(shared["optimizer"])
    vmc.iteration = shared["iteration"]
    torch.set_rng_state(local["cpu_rng"])
    if device.type == "cuda" and not changed_device:
        torch.cuda.set_rng_state(local["device_rng"], device)
    if hasattr(vmc.state, "sampler_rng"):
        state = vmc.state
        if changed_device:
            for rng in (state.sampler_rng, state.estimator_rng):
                rng.manual_seed(rng.initial_seed())
        else:
            state.sampler_rng.set_state(local["sampler_rng"])
            state.estimator_rng.set_state(local["estimator_rng"])
        chains = None if precision is not None and precision[3] else local["chains"]
        if chains is not None:
            chains["configurations"] = chains["configurations"].to(device)
        state.sampler_state = None if chains is None else SamplerState(**chains)
    if precision is None:
        vmc.state.reset()
    else:
        vmc.state._resume_precision(*precision, changed_device=changed_device)


def _generation_name(value):
    if (
        not isinstance(value, str)
        or len(value) != 32
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("checkpoint manifest has an invalid generation ID")
    return value
