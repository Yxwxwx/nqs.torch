"""Transactional checkpoint generations with per-rank RNG and chain data."""

import json
import os
from dataclasses import fields
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, SupportsInt, cast
from uuid import uuid4

import h5py
import torch

from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.sampler import SamplerState

from . import _hdf5

__all__ = ["load_checkpoint", "load_model_state", "save_checkpoint"]

_FORMAT = "nqs-torch-vmc"
_VERSION = 2


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def save_checkpoint(vmc, path, *, fingerprint):
    """Atomically publish one HDF5 checkpoint after all local states are written."""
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


def load_model_state(path):
    """Read the CPU model state dict from a complete HDF5 or legacy checkpoint."""
    path = Path(path)
    target = _checkpoint_file(path)
    if target.exists() or not path.is_dir():
        with h5py.File(target, "r") as file:
            _metadata(file)
            return _hdf5.read(file["model"])
    return _legacy_data(path, _legacy_manifest(path), "shared.pt")["model"]


def load_checkpoint(vmc, path, *, fingerprint):
    """Restore committed model, optimizer, and rank state with matching inputs."""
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
                    "model": _hdf5.read(file["model"]),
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
