"""Device-aware limits for memory used by VMC and independent estimators."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from operator import index
from time import perf_counter
from typing import Literal

import torch
from torch.utils._pytree import tree_iter

from ._backend import available_memory, is_nvidia

_inference_budget = ContextVar[int | None]("inference_budget", default=None)


@contextmanager
def _inference_workspace(budget):
    """Lend model scratch for one frozen value or affine factor evaluation."""
    token = _inference_budget.set(budget)
    try:
        yield
    finally:
        _inference_budget.reset(token)


@dataclass(frozen=True)
class MemoryPolicy:
    """Plan within a positive byte budget or the device's current capacity.

    An execution budget bounds planned live storage. It does not reserve GPU
    memory or constrain the allocator, other processes, or opaque user code.
    ``tune`` permits calibration of deterministic, isolated work.
    """

    budget_bytes: int | Literal["auto"] = "auto"
    tune: bool = True

    def __post_init__(self) -> None:
        if self.budget_bytes != "auto":
            limit = index(self.budget_bytes)
            if limit <= 0 or isinstance(self.budget_bytes, bool):
                raise ValueError("memory budget must be positive or 'auto'")
            object.__setattr__(self, "budget_bytes", limit)
        if not isinstance(self.tune, bool):
            raise TypeError("tune must be a bool")

    def _limit(self, device, resident, *, reuse_segments=False):
        nvidia = is_nvidia(device)
        if nvidia and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        free = available_memory(device, 1 << 62)
        if nvidia:
            # Driver-free bytes can exceed the allocator's per-process ceiling.
            fraction = torch.cuda.get_per_process_memory_fraction(device)
            if fraction < 1:
                cap = int(torch.cuda.get_device_properties(device).total_memory * fraction)
                # A lowered cap can leave the old pool over budget. Credit idle
                # segments against that deficit before offering new workspace.
                free = min(free, cap - torch.cuda.memory_reserved(device))
        ceiling = resident + free
        if (
            reuse_segments
            and nvidia
            and (self.budget_bytes == "auto" or ceiling < self.budget_bytes)
            and torch.cuda.get_allocator_backend() == "native"
        ):
            # Driver free memory excludes cached segments from previous steps.
            # Count only complete idle segments in the ordinary allocator.
            ceiling += sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot(include_traces=False)
                if segment["device"] == device.index
                and segment.get("segment_pool_id") == (0, 0)
                and segment["active_size"] == 0
            )
        ceiling = max(resident, ceiling)
        if self.budget_bytes == "auto":
            if device.type != "cuda":
                return 2 << 30
            return ceiling - (ceiling - resident) // 10
        return min(self.budget_bytes, ceiling)


def _device_policy(memory, device):
    if memory == "auto":
        return MemoryPolicy() if is_nvidia(device) else None
    if memory is not None and not isinstance(memory, MemoryPolicy):
        raise TypeError("memory must be 'auto', a MemoryPolicy or None")
    return memory


@dataclass
class _ValueTuning:
    """One stable forward tile selected from frozen, deduplicated inputs."""

    key: tuple | None = None
    chunk: int | None = None
    seconds: float = 0.0

    def select(self, model, inputs, chunk, workspace, sites, bits, evaluate):
        candidate = chunk // 2
        if candidate < 256 or len(inputs) < 2 * chunk or 128 * chunk > workspace:
            return chunk
        capability = getattr(model, "_memory_calibration_identity", None)
        identity = None if capability is None else capability()
        if identity is None:
            return chunk
        key = (identity, inputs.device, inputs.dtype, sites, bits, chunk)
        if self.key == key and self.chunk is not None:
            return self.chunk
        # Both candidates have already passed the capacity plan. Only their
        # bounded value work is warmed and timed, with no live cache or RNG.
        sample = inputs[: 2 * chunk]
        torch.cuda.synchronize(inputs.device)
        start = perf_counter()
        times = {}
        outputs = []
        for option in (chunk, candidate):
            evaluate(sample, option)
            torch.cuda.synchronize(inputs.device)
            before = perf_counter()
            outputs.append(evaluate(sample, option))
            torch.cuda.synchronize(inputs.device)
            times[option] = perf_counter() - before
        equivalent = torch.allclose(*outputs, atol=1e-10, rtol=1e-9)
        chosen = candidate if equivalent and times[candidate] <= 0.97 * times[chunk] else chunk
        self.key, self.chunk, self.seconds = key, chosen, perf_counter() - start
        return chosen


def _resource_limit(value, default, *, name, memory, allow_zero=False):
    if value == "auto":
        if memory is None:
            raise ValueError(f"{name}='auto' requires a MemoryPolicy")
        return default
    bound = index(value)
    if bound < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return bound


def _storages(device, tensors) -> dict[int, int]:
    """Count backing storages once, including memory retained by a view."""
    storages = {}
    for tensor in tensors:
        if tensor is not None and tensor.device == device:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return storages


def _storage_bytes(device, tensors):
    return sum(_storages(device, tensors).values())


def _proposal_tensors(sampler):
    rule = getattr(sampler, "rule", None)
    rules = rule if isinstance(rule, tuple) and not callable(rule) else (rule,)
    for proposal in rules:
        yield from getattr(proposal, "storage_tensors", tuple)()


def _model_tensors(model):
    return (*model.parameters(), *model.buffers()) if isinstance(model, torch.nn.Module) else ()


def _optimizer_tensors(optimizer) -> Iterator[tuple[object, torch.Tensor]]:
    """Yield state tensors, including history buffers nested under one optimizer key."""
    state = getattr(optimizer, "state", None)
    if not isinstance(state, dict):
        return
    for entry in state.values():
        for key, value in entry.items() if isinstance(entry, dict) else (("state", entry),):
            if isinstance(value, torch.Tensor):
                yield key, value
            elif isinstance(value, (dict, list, tuple)):
                for leaf in tree_iter(value):
                    if isinstance(leaf, torch.Tensor):
                        yield key, leaf


@dataclass(frozen=True)
class _TrainingStorage:
    resident: int
    allocated: int
    parameters: int
    gradients: int
    optimizer_live: int
    optimizer_snapshot: int
    optimizer_lazy: int
    optimizer_unknown: bool


def _training_storage(device, tensors, parameters, gradients, optimizer) -> _TrainingStorage:
    """Separate existing allocations from work still to allocate in the next step."""
    stores = _storages(device, tensors)
    resident = sum(stores.values())
    buffers = _storages(device, (t for _, t in _optimizer_tensors(optimizer)))
    stores.update(buffers)
    before_grad = sum(stores.values())
    stores.update(_storages(device, gradients))
    allocated = sum(stores.values())
    param_bytes = _storage_bytes(device, parameters)
    lazy, unknown = _lazy_optimizer_bytes(optimizer, param_bytes, device)
    return _TrainingStorage(
        resident,
        allocated,
        param_bytes,
        allocated - before_grad,
        before_grad - resident,
        sum(buffers.values()),
        lazy,
        unknown,
    )


def _lazy_optimizer_bytes(optimizer, param_bytes, device):
    if optimizer is None:
        return 0, False
    lazy = 0
    kind = type(optimizer)
    known = kind in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW)
    if known:
        for group in optimizer.param_groups:
            copies = (
                int(bool(group["momentum"]))
                if kind is torch.optim.SGD
                else 2 + int(group["amsgrad"])
            )
            lazy += copies * sum(
                p.numel() * p.element_size()
                for p in group["params"]
                if p.requires_grad and p.device == device and not optimizer.state.get(p)
            )
    else:
        lazy = 3 * param_bytes
    return lazy, not known


def _forward_row_bytes(model, sites):
    """Budget tensors visible at the forward boundary and standard dense layers."""
    width = 8 * sites + 16  # int64 inputs and up to two normalized log-amplitude components
    if isinstance(model, torch.nn.Module):
        workspace = getattr(model, "_memory_forward_workspace", None)
        if workspace is not None and (known := workspace(sites)) > 0:
            return width + known
        for layer in model.modules():
            if type(layer) is torch.nn.Linear:
                width += 3 * layer.out_features * layer.weight.element_size()
    return width


def _ordered_row_bytes(heads, sites):
    """Only borrow sequential workspace when every head accounts for its own storage."""
    largest = 0
    for head in heads:
        estimate = getattr(head, "_memory_ordered_workspace", None)
        if estimate is None or (cost := index(estimate(sites))) <= 0:
            return 0
        largest = max(largest, cost)
    return largest


def _forward_chunk(model, device, sites, workspace, cap, *, tune):
    """Size a deterministic forward independently of the connection and RNG blocks."""
    chunk = min(cap, workspace // (4 * _forward_row_bytes(model, sites)))
    if chunk > 0 and tune:
        select = getattr(model, "_memory_forward_chunk", None)
        if select is not None:
            chunk = min(chunk, select(device, chunk))
    return chunk
