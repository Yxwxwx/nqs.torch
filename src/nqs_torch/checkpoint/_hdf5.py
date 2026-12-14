"""Encode PyTorch state as typed HDF5 groups and datasets."""

import json
from collections import OrderedDict
from itertools import groupby
from typing import Any
from urllib.parse import quote, unquote

import numpy as np
import torch


def _key(value):
    if type(value) is int:
        return f"@{value}"
    if type(value) is str:
        if value in ("", ".", ".."):
            return "%" + value
        return quote(value, safe="")
    raise TypeError(f"unsupported checkpoint dictionary key: {type(value).__name__}")


def _unkey(name):
    if name.startswith("@"):
        return int(name[1:])
    if name in ("%", "%.", "%.."):
        return name[1:]
    return unquote(name)


# Keep temporary GPU storage bounded even for a many-GB optimizer.
_STAGE_BYTES = 8 << 20


def _cuda_tensors(value):
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            yield value.detach()
    elif isinstance(value, dict):
        for item in value.values():
            yield from _cuda_tensors(item)
        if hasattr(value, "_metadata"):
            yield from _cuda_tensors(getattr(value, "_metadata"))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _cuda_tensors(item)


def _pack(rows, device):
    """One transfer for adjacent small tensors. Never cast or change order."""
    sizes = [row.numel() for row in rows]
    flat = [row.reshape(-1) for row in rows]
    host = torch.empty(sum(sizes), dtype=rows[0].dtype, pin_memory=True)
    if rows[0].is_cuda:
        source = torch.cat(flat)
        host.copy_(source, non_blocking=True)
        torch.cuda.current_stream(source.device).synchronize()
        packed = host
    else:
        torch.cat(flat, out=host)
        packed = host.to(device, non_blocking=True)
    return [part.view(row.shape) for row, part in zip(rows, packed.split(sizes), strict=True)]


def _stage(rows, device):
    for _, group in groupby(rows, key=lambda row: (row.device, row.dtype)):
        pending = []
        size = 0
        for row in group:
            if size + row.nbytes > _STAGE_BYTES and pending:
                yield from _transfer(pending, device)
                pending, size = [], 0
            pending.append(row)
            size += row.nbytes
        if pending:
            yield from _transfer(pending, device)


def _transfer(rows, device):
    if len(rows) > 1:
        try:
            return _pack(rows, device)
        except torch.OutOfMemoryError:
            # The live model may already occupy the allocator's process cap.
            pass
    return [row.to(device) for row in rows]


def write(parent, name, value):
    """Store tensors without converting their numerical precision."""
    _write(parent, name, value, _stage(_cuda_tensors(value), torch.device("cpu")))


def _write(parent, name, value, staged):
    if isinstance(value, torch.Tensor):
        raw = next(staged) if value.is_cuda else value.detach().cpu()
        tensor = raw.resolve_conj().resolve_neg().contiguous()
        try:
            data = tensor.numpy()
        except TypeError:
            data = tensor.reshape(-1).view(torch.uint8).numpy()
            node = parent.create_dataset(name, data=data, fletcher32=bool(data.size))
            node.attrs["torch_dtype"] = str(tensor.dtype).removeprefix("torch.")
            node.attrs["shape"] = tensor.shape
        else:
            parent.create_dataset(name, data=data, fletcher32=bool(data.ndim and data.size))
        return
    node = parent.create_group(name, track_order=True)
    if isinstance(value, dict):
        node.attrs["kind"] = "ordered" if isinstance(value, OrderedDict) else "dict"
        for key, item in value.items():
            _write(node, _key(key), item, staged)
        if hasattr(value, "_metadata"):
            _write(node, "@metadata", getattr(value, "_metadata"), staged)
    elif isinstance(value, (list, tuple)):
        node.attrs["kind"] = type(value).__name__
        for index, item in enumerate(value):
            _write(node, str(index), item, staged)
    elif value is None or type(value) in (str, bool, int, float):
        node.attrs["kind"] = "scalar"
        node.attrs["value"] = json.dumps(value)
    else:
        raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")


def read(node) -> Any:
    """Decode CPU tensors and ordinary Python containers from the file."""
    if hasattr(node, "dtype"):
        tensor = torch.from_numpy(np.asarray(node[()]))
        if "torch_dtype" in node.attrs:
            dtype = getattr(torch, node.attrs["torch_dtype"], None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError("checkpoint contains an unknown torch dtype")
            tensor = tensor.view(dtype).reshape(tuple(node.attrs["shape"]))
        return tensor
    kind = node.attrs["kind"]
    if kind == "scalar":
        return json.loads(node.attrs["value"])
    if kind in ("list", "tuple"):
        values = (read(node[str(index)]) for index in range(len(node)))
        return list(values) if kind == "list" else tuple(values)
    if kind not in ("dict", "ordered"):
        raise ValueError(f"unknown checkpoint container: {kind}")
    values = ((_unkey(key), read(child)) for key, child in node.items() if key != "@metadata")
    if kind == "dict":
        return dict(values)
    result = OrderedDict(values)
    if "@metadata" in node:
        setattr(result, "_metadata", read(node["@metadata"]))
    return result


def read_model(node, device):
    """Batch small state-dict entries only when the full copy fits in scratch.

    Large models and non-CUDA targets keep the standard CPU load_state_dict
    path, which streams parameters without a second model on the accelerator.
    """
    state = read(node)
    if device.type != "cuda" or not isinstance(state, dict):
        return state
    keys = [k for k, v in state.items() if isinstance(v, torch.Tensor)]
    if len(keys) < 2 or sum(state[k].nbytes for k in keys) > _STAGE_BYTES:
        return state
    try:
        staged = list(_stage((state[k] for k in keys), device))
    except torch.OutOfMemoryError:
        return state
    state.update(zip(keys, staged, strict=True))
    return state
