"""Transactional checkpoint generations with per-rank RNG and chain data."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, SupportsInt, TypeGuard, cast
from uuid import uuid4

import h5py
import torch

from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import SamplerState

from . import _hdf5
from ._fingerprint import (
    _DYNAMICS_FORMAT,
    _DYNAMICS_VERSION,
    _EXCITED_FORMAT,
    _EXCITED_VERSION,
    _FORMAT,
    _VERSION,
    _excited_identity,
    _identity,
    _tdvp_identity,
)
from ._payload import _chain_state, _deserialize_sampler_state, snapshot, write_shared

if TYPE_CHECKING:
    from nqs_torch.driver import TDVP, VMC, ExcitedVMC
    from nqs_torch.driver._vmc import _State
    from nqs_torch.hamiltonian._providers import _ActionOperator
    from nqs_torch.objective import ExcitedObjective
    from nqs_torch.vqs import FullSumState, MCState

    type _Driver[S: _State, O: ExcitedObjective, D: FullSumState | MCState, H: _ActionOperator] = (
        VMC[S] | ExcitedVMC[O] | TDVP[D, H]
    )

__all__ = [
    "load_checkpoint",
    "load_checkpoint_metadata",
    "load_model_state",
    "load_tuple_configurations",
    "save_checkpoint",
]


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def _is_excited(driver) -> TypeGuard[ExcitedVMC]:
    return (
        hasattr(driver, "objective")
        and hasattr(driver, "state")
        and hasattr(driver, "optimizer")
        and hasattr(driver.state, "freeze")
    )


def _excited_metadata(file):
    attrs = file.attrs
    if (
        attrs.get("format") != _EXCITED_FORMAT
        or attrs.get("version") not in (1, _EXCITED_VERSION)
        or not attrs.get("complete")
    ):
        raise ValueError("incomplete or unsupported excited-state HDF5 checkpoint")
    return {key: attrs[key] for key in ("generation", "identity", "world_size", "version")}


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


def load_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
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


def load_tuple_configurations(path: str | os.PathLike[str]) -> torch.Tensor:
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


def load_model_state(path: str | os.PathLike[str]) -> dict[str, Any]:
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


def _generation_name(value):
    if (
        not isinstance(value, str)
        or len(value) != 32
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("checkpoint manifest has an invalid generation ID")
    return value


def _store_ranks(file, directory, parallel, identity, counter, step, local):
    ranks = file.create_group("ranks")
    if parallel.size == 1:
        _hdf5.write(ranks, "0", local)
        return
    for rank in range(parallel.size):
        with h5py.File(directory / f"rank-{rank}.h5", "r") as shard:
            if shard.attrs["identity"] != identity:
                raise ValueError("checkpoint fingerprints differ across ranks")
            if shard.attrs[counter] != step:
                key = "step indices" if counter == "step_index" else "iterations"
                raise ValueError(f"checkpoint {key} differ across ranks")
            shard.copy("local", ranks, name=str(rank))


def save_checkpoint[S: _State, O: ExcitedObjective, D: FullSumState | MCState, H: _ActionOperator](
    vmc: _Driver[S, O, D, H], path: str | os.PathLike[str], *, fingerprint: str
) -> None:
    """Atomically publish an HDF5 checkpoint after all ranks agree on the generation."""
    parallel = getattr(vmc.state, "parallel", SampleParallel())
    device = None
    if _is_tdvp(vmc):
        kind, version, counter = _DYNAMICS_FORMAT, _DYNAMICS_VERSION, "step_index"
    elif _is_excited(vmc):
        device = vmc.state.device
        kind, version, counter = _EXCITED_FORMAT, _EXCITED_VERSION, "iteration"
    else:
        kind, version, counter = _FORMAT, _VERSION, "iteration"
    if device is None:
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

        identity = local = step = None
        try:
            identity, local, step = snapshot(vmc, kind, device, fingerprint)
            if parallel.size > 1:
                with h5py.File(directory / f"rank-{parallel.rank}.h5", "w") as shard:
                    shard.attrs["identity"] = identity
                    shard.attrs[counter] = step
                    _hdf5.write(shard, "local", local)
        except Exception as exc:
            error = exc
        _check_collective(error, parallel, device)
        if parallel.rank == 0:
            try:
                assert target is not None and identity is not None and local is not None
                with h5py.File(output, "w") as file:
                    file.attrs.update(
                        format=kind,
                        version=version,
                        identity=identity,
                        generation=uuid4().hex,
                        world_size=parallel.size,
                    )
                    file.attrs[counter] = step
                    write_shared(file, vmc, kind, fingerprint)
                    _store_ranks(file, directory, parallel, identity, counter, step, local)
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


def _published(path, parallel, device, read_metadata):
    """Resolve one generation on rank zero before the ranks independently read it."""
    metadata = None
    error = None
    if parallel.rank == 0:
        try:
            target = _checkpoint_file(path)
            if read_metadata is _metadata and path.is_dir() and not target.exists():
                metadata = (None, _legacy_manifest(path))
            else:
                with h5py.File(target, "r") as file:
                    metadata = (str(target), read_metadata(file))
        except Exception as exc:
            error = exc
    _check_collective(error, parallel, device)
    published = parallel.broadcast_object(metadata)
    assert published is not None
    return published


def _read_payload(target, expected, read_metadata, device, rank, *groups):
    with h5py.File(target, "r") as file:
        if read_metadata(file) != expected:
            raise ValueError("checkpoint changed while opening it across ranks")
        shared = {"model": _hdf5.read_model(file["model"], device)}
        for group in groups:
            shared[group] = _hdf5.read(file[group])
        if read_metadata is _metadata:
            shared["iteration"] = int(cast(SupportsInt, file.attrs["iteration"]))
        ranks = file["ranks"]
        if not isinstance(ranks, h5py.Group):
            raise ValueError("checkpoint ranks must be an HDF5 group")
        local = _hdf5.read(ranks[str(rank)])
    if not isinstance(local, dict):
        raise ValueError("checkpoint rank state must be a mapping")
    return shared, local


def _check_model(model, saved):
    """Reject corrupt tensors before PyTorch copies the first matching parameter."""
    live = model.state_dict()
    if not isinstance(saved, dict) or live.keys() != saved.keys():
        raise ValueError("checkpoint model keys do not match")
    for key, value in live.items():
        if not isinstance(value, torch.Tensor):
            continue
        source = saved[key]
        if (
            not isinstance(source, torch.Tensor)
            or source.shape != value.shape
            or source.dtype != value.dtype
        ):
            raise ValueError(f"incompatible checkpoint tensor {key!r}")


def _check_optimizer(optimizer, saved):
    if not isinstance(optimizer, torch.optim.Optimizer):
        return
    groups = saved.get("param_groups", ())
    live = optimizer.param_groups
    if len(groups) != len(live) or any(
        len(a["params"]) != len(b["params"]) for a, b in zip(groups, live, strict=True)
    ):
        raise ValueError("checkpoint optimizer parameter groups do not match")


def _check_rng(driver, local, device, *, changed_device=False):
    """Validate saved generators without changing live streams on any rank."""

    def check(key, target):
        try:
            torch.Generator(device=target).set_state(local[key])
        except (KeyError, RuntimeError, TypeError) as exc:
            raise ValueError(f"invalid checkpoint random state for {key}") from exc

    check("cpu_rng", "cpu")
    if changed_device:
        return
    if device.type == "cuda":
        check("device_rng", device)
    if hasattr(driver.state, "sampler_rng"):
        for key in ("sampler_rng", "estimator_rng"):
            check(key, getattr(driver.state, key).device)
    if _is_tdvp(driver):
        for key in (
            "measurement_rng",
            "measurement_estimator_rng",
            "validation_rng",
            "validation_estimator_rng",
        ):
            check(key, getattr(driver, key).device)


@contextmanager
def _preflight(parallel, device):
    """Leave the live chains intact if any rank rejects the checkpoint."""
    with ExitStack() as rollback:
        error = None
        try:
            yield rollback
        except Exception as exc:
            error = exc
        _check_collective(error, parallel, device)
        rollback.pop_all()


def _load_tdvp_checkpoint(tdvp, path, *, fingerprint):
    from nqs_torch.dynamics._protocols import ActiveParameterLayout

    path = Path(path)
    parallel = getattr(tdvp.state, "parallel", SampleParallel())
    device = model_device(tdvp.state.model)
    target, expected = _published(path, parallel, device, _dynamics_metadata)
    shared = local = None
    with _preflight(parallel, device) as rollback:
        version = int(cast(SupportsInt, expected["version"]))
        identity = _tdvp_identity(tdvp, fingerprint, version=version)
        if expected["world_size"] != parallel.size or expected["identity"] != identity:
            raise ValueError("dynamics checkpoint fingerprint or world size does not match")
        shared, local = _read_payload(
            target, expected, _dynamics_metadata, device, parallel.rank, "dynamics"
        )
        has_device_rng = "device_rng" in local
        if (device.type == "cuda") != has_device_rng:
            raise ValueError("dynamics checkpoint device type must match for restart")
        # Validate active layout before mutating model state
        saved_layout = shared["dynamics"]["active_layout"]
        saved_entries = [(e[0], tuple(e[1]), e[2]) for e in saved_layout["active_entries"]]
        if tuple(saved_entries) != tdvp.layout.entries:
            raise ValueError("dynamics checkpoint active parameter layout does not match driver")
        _check_model(tdvp.state.model, shared["model"])
        _check_rng(tdvp, local, device)
        space = getattr(getattr(tdvp.state, "sampler", None), "space", None)
        measurement = _deserialize_sampler_state(
            local.get("measurement_chains"), tdvp.measurement_sampler_state, device, space, rollback
        )
        validation = _deserialize_sampler_state(
            local.get("validation_chains"), tdvp.validation_sampler_state, device, space, rollback
        )
        chains = _deserialize_sampler_state(
            local.get("chains"), getattr(tdvp.state, "sampler_state", None), device, space, rollback
        )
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
    tdvp.measurement_sampler_state = measurement
    tdvp.validation_sampler_state = validation
    if hasattr(tdvp.state, "sampler_rng"):
        tdvp.state.sampler_rng.set_state(local["sampler_rng"])
        tdvp.state.estimator_rng.set_state(local["estimator_rng"])
        tdvp.state.sampler_state = chains
        tdvp.state.reset(chains=False)
    else:
        tdvp.state.reset(operator=True)


def _load_excited_checkpoint(driver, path, *, fingerprint):
    path = Path(path)
    parallel = getattr(driver.state, "parallel", SampleParallel())
    device = driver.state.device
    target, expected = _published(path, parallel, device, _excited_metadata)
    shared = local = local_plan = None
    saved_n_samples: int | None = None
    with _preflight(parallel, device) as rollback:
        if expected["world_size"] != parallel.size or expected["identity"] != _excited_identity(
            driver, fingerprint
        ):
            raise ValueError("excited-state checkpoint fingerprint or world size does not match")
        shared, local = _read_payload(
            target,
            expected,
            _excited_metadata,
            device,
            parallel.rank,
            "optimizer",
            "excited",
            "references",
        )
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
        if hasattr(driver.objective, "checkpoint_config"):
            for key, value in driver.objective.checkpoint_config().items():
                if exc_meta["objective"].get(key) != value:
                    raise ValueError(f"checkpoint objective {key} mismatch")
            if hasattr(driver.objective, "validate_state_dict"):
                driver.objective.validate_state_dict(
                    exc_meta.get("objective_state"),
                    n_states=driver.state.n_states,
                    iteration=exc_meta["iteration"],
                )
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
        _check_model(driver.state.model, shared["model"])
        _check_optimizer(driver.optimizer, shared["optimizer"])
        _check_rng(driver, local, device)
        chains = _deserialize_sampler_state(
            local.get("chains"),
            driver.state.sampler_state,
            device,
            driver.state.space,
            rollback,
            n_states=driver.state.n_states,
        )
        validate = getattr(driver.state.sampling, "_check_walkers", None)
        if validate is not None and chains is not None:
            validate(chains)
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
    assert shared is not None and isinstance(local, dict)

    if saved_n_samples is not None:
        driver.state.n_samples = saved_n_samples
    if local_plan is not None and hasattr(driver.state, "finalize_memory_plan"):
        driver.state.finalize_memory_plan(local_plan)
    driver.state.model.load_state_dict(shared["model"])
    driver.state._invalidate_values()
    driver.optimizer.load_state_dict(shared["optimizer"])
    exc_meta = shared["excited"]
    driver.iteration = int(exc_meta["iteration"])
    driver.root_history = list(exc_meta.get("root_history", ()))
    if exc_meta.get("objective_state") is not None:
        driver.objective.load_state_dict(exc_meta["objective_state"])
    sched = getattr(driver.objective, "beta_schedule", None)
    if sched is not None and exc_meta.get("beta_schedule") is not None:
        sched.load_state_dict(exc_meta["beta_schedule"])

    torch.set_rng_state(local["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["device_rng"], device)
    driver.state.sampler_rng.set_state(local["sampler_rng"])
    driver.state.estimator_rng.set_state(local["estimator_rng"])
    driver.state.sampler_state = chains
    driver.state.reset(chains=False)
    if hasattr(driver, "_uncontinuable"):
        driver._uncontinuable = False
        driver._uncontinuable_reason = None


def load_checkpoint[S: _State, O: ExcitedObjective, D: FullSumState | MCState, H: _ActionOperator](
    vmc: _Driver[S, O, D, H], path: str | os.PathLike[str], *, fingerprint: str
) -> None:
    """Restore committed model, optimizer/dynamics, and rank state with matching inputs."""
    if _is_tdvp(vmc):
        return _load_tdvp_checkpoint(vmc, path, fingerprint=fingerprint)
    if _is_excited(vmc):
        return _load_excited_checkpoint(vmc, path, fingerprint=fingerprint)
    return _load_vmc_checkpoint(vmc, path, fingerprint=fingerprint)


def _load_vmc_checkpoint(vmc, path, *, fingerprint):
    path = Path(path)
    parallel = getattr(vmc.state, "parallel", SampleParallel())
    device = model_device(vmc.state.model)
    target, expected = _published(path, parallel, device, _metadata)
    shared = local = precision = None
    changed_device = False
    with _preflight(parallel, device):
        if expected["world_size"] != parallel.size or expected["identity"] != _identity(
            vmc, fingerprint
        ):
            raise ValueError("checkpoint fingerprint or world size does not match")
        if target is None:
            shared = _legacy_data(path, expected, "shared.pt")
            local = _legacy_data(path, expected, f"rank-{parallel.rank}.pt")
        else:
            shared, local = _read_payload(
                target, expected, _metadata, device, parallel.rank, "optimizer"
            )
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
        _check_model(vmc.state.model, shared["model"])
        _check_optimizer(vmc.optimizer, shared["optimizer"])
        _check_rng(vmc, local, device, changed_device=changed_device)
        chains = None
        if hasattr(vmc.state, "sampler_rng") and not (precision is not None and precision[3]):
            if local["chains"] is not None:
                space = getattr(getattr(vmc.state, "sampler", None), "space", None)
                chains = _chain_state(SamplerState, local["chains"], device, space)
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
        state.sampler_state = chains
    if precision is None:
        vmc.state.reset()
    else:
        vmc.state._resume_precision(*precision, changed_device=changed_device)
