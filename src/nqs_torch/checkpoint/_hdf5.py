"""Encode PyTorch state as typed HDF5 groups and datasets."""

import json
from collections import OrderedDict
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


def write(parent, name, value):
    """Store tensors without converting their numerical precision."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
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
            write(node, _key(key), item)
        if hasattr(value, "_metadata"):
            write(node, "@metadata", getattr(value, "_metadata"))
    elif isinstance(value, (list, tuple)):
        node.attrs["kind"] = type(value).__name__
        for index, item in enumerate(value):
            write(node, str(index), item)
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
