"""Deployment payloads shared by projected, refined and Lanczos wavefunctions."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from .multistate import FrozenState, _copy_module


def _tensor_digest(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().resolve_conj().resolve_neg().numpy())
    h = sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _module_digest(mod: nn.Module | None) -> str:
    if mod is None:
        return "none"
    h = sha256()
    for name, item in mod.state_dict().items():
        h.update(name.encode("utf-8"))
        if isinstance(item, torch.Tensor):
            h.update(_tensor_digest(item).encode("utf-8"))
        else:
            h.update(repr(item).encode("utf-8"))
    return h.hexdigest()


def cpu_state_dict(module: nn.Module) -> dict[str, Any]:
    """Keep the payload independent even for a live CPU model."""
    return {
        k: v.detach().to("cpu", copy=True) if isinstance(v, torch.Tensor) else deepcopy(v)
        for k, v in module.state_dict().items()
    }


def load_module(
    spec: nn.Module | Callable[[], nn.Module], weights: dict[str, Any], device=None
) -> nn.Module:
    if isinstance(spec, nn.Module):
        return _copy_module(spec, weights=weights, device=device)
    model = spec()
    if any(isinstance(child, FrozenState) for child in model.modules()):
        return _copy_module(model, weights=weights, device=device)
    # Factories can build modules with non-copyable backend resources.
    model.load_state_dict(weights, strict=True)
    return model if device is None else model.to(device)


def frozen_offsets(module: nn.Module) -> dict[str, float]:
    offsets = {}
    for name, child in module.named_modules():
        if isinstance(child, FrozenState):
            child.verify_immutable()
            offsets[name] = child.log_scale_offset
    return offsets


def deployment_digest(module: nn.Module, weights: str) -> str:
    offsets = frozen_offsets(module)
    if not offsets:
        return weights
    return sha256(f"{weights}|{sorted(offsets.items())!r}".encode()).hexdigest()


def restore_offsets(module, payload: dict[str, Any], *, verify: bool) -> None:
    offsets = payload.get("frozen_offsets")
    if offsets is not None:
        if not isinstance(offsets, dict) or offsets.keys() != frozen_offsets(module).keys():
            raise ValueError("FrozenState layout does not match the deployment payload")
        for name, value in offsets.items():
            child = module.get_submodule(name)
            child.log_scale_offset = float(value)
    if verify:
        # Older archives have tensor digests only and rely on the template's scale.
        actual = module._weights_digest() if offsets is None else module.deploy_digest()
        if actual != payload.get("deploy_digest"):
            raise ValueError(f"{type(module).__name__} deploy_digest mismatch on reload")
