"""Resolve and execute wavefunction precision with batch-local roles."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import singledispatch
from threading import RLock
from typing import NotRequired, TypedDict, overload

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as nn_module

from nqs_torch._backend import nvidia_arch
from nqs_torch._dispatch import (
    use_certified_projection_runtime,
    use_nvidia_triton,
    use_wavefunction_compute,
)

from .policy import PrecisionPolicy, as_policy

_ACTIVE: ContextVar[tuple["PrecisionExecution", bool] | None] = ContextVar(
    "nqs_torch_precision", default=None
)
_GEMM_LOCK = RLock()


class PrecisionReport(TypedDict):
    """Resolved device, operand precision and optional state recovery metadata."""

    requested: dict[str, object]
    device: str
    backend: dict[str, object]
    effective: dict[str, list[str]]
    fallback: str | None
    generation: int
    compute_operand_bytes_max: int
    value_gemm: str | None
    numerical_fallback: NotRequired[dict[str, object] | None]
    resume: NotRequired[dict[str, bool] | None]


@singledispatch
def precision_regions(model: object) -> dict[str, bool] | None:
    """Return {Linear module path: lower by default} for explicitly adapted models.

    A declared forward boundary calls :func:`dense` in place of the Linear and
    consumes its output at FP32 or higher. True includes it in the mixed preset.
    """
    declare = getattr(model, "precision_regions", None)
    return None if declare is None else declare()


def _describe(model, *, try_graph):
    declared = precision_regions(model)
    if declared is not None:
        return declared, {}
    components = getattr(model, "precision_components", None)
    if components is not None:
        regions, graphs = {}, {}
        for path, value_floor in components().items():
            child = model.get_submodule(path)
            local, qualified = _describe(child, try_graph=try_graph)
            regions.update(
                {
                    f"{path}.{name}": (value_floor or enabled) if enabled else False
                    for name, enabled in local.items()
                }
            )
            graphs.update(qualified)
        return regions, graphs
    if try_graph:
        from .graph import real_network

        graph, paths = real_network(model)
        if paths:
            # Tracing qualifies graph structure. FP16 needs explicit numerical qualification.
            return dict.fromkeys(paths, torch.float32), {id(model): (graph, paths)}
    return {}, {}


def resolve_policy(model, device, precision):
    """Only qualified FP64 reconstruction may replace the default arithmetic."""
    if precision is None:
        prefer = getattr(model, "_prefer_certified_projection", None)
        if callable(prefer) and use_certified_projection_runtime(device) and prefer():
            return PrecisionPolicy.certified_projection()
    return as_policy(precision)


class PrecisionExecution:
    """One model/device's effective plan and inference-only operand copies."""

    def __init__(self, model, device, precision):
        self.model = model
        self.device = torch.device(device)
        self.policy = resolve_policy(model, self.device, precision)
        self.generation = 0
        self._operands = {}
        self.sampler_graph: tuple | None = None
        self.neighbor_graph: tuple | None = None
        self.vjp_graph: tuple | None = None
        self._regions = {}
        self._effective = {}
        self._reason = None
        self._graphs = {}
        self._owners = (set(), set())
        self._certified_projection = False
        self._resolve(model)
        self.lowered = any(
            modes != ("reference", "reference") for modes in self._effective.values()
        )
        self._half_value = any(value == torch.float16 for value, _ in self._effective.values())
        copies = set()
        for layer, modes in self._regions.items():
            for dtype in modes:
                if dtype != "reference":
                    for tensor, operand_dtype in (
                        (layer.weight, dtype),
                        (layer.bias, torch.float32),
                    ):
                        if tensor is not None and tensor.dtype != operand_dtype:
                            copies.add((tensor, operand_dtype))
        if self.lowered and not self._certified_projection and isinstance(model, nn.Module):
            for layer in model.modules():
                if type(layer) is nn.LayerNorm:
                    copies.update(
                        (tensor, torch.float32)
                        for tensor in layer.parameters(recurse=False)
                        if tensor.dtype == torch.float64
                    )
        self.compute_bytes = sum(t.numel() * dtype.itemsize for t, dtype in copies)

    def _resolve(self, model):
        policy = self.policy
        if policy._certified_projection:
            supported = getattr(model, "_supports_certified_projection", None)
            if (
                not use_certified_projection_runtime(self.device)
                or not callable(supported)
                or not supported()
            ):
                self._unsupported(
                    "certified Slater projection is unavailable for this model and device"
                )
                return
            self._certified_projection = True
            self._effective["backflow"] = ("certified_projection", "reference")
            return
        if not policy._rules and policy.forward_dtype == policy.derivative_dtype == "reference":
            return

        rules = {name: (value, derivative) for name, value, derivative in policy._rules}
        supported = use_wavefunction_compute(self.device, policy.forward_dtype)
        declared, graphs = _describe(model, try_graph=bool(supported or rules))
        unknown = rules.keys() - declared.keys()
        if unknown:
            raise ValueError(f"unknown precision module paths: {', '.join(sorted(unknown))}")
        if not supported:
            self._unsupported(
                f"{policy.forward_dtype} value execution is unavailable on {self.device}"
            )
            return
        if not declared:
            self._unsupported("no eligible wavefunction regions")
            return

        parameter_modes = {}
        for name, enabled in sorted(declared.items()):
            layer = model.get_submodule(name)
            value = policy.forward_dtype
            if enabled == torch.float32 and value == torch.float16:
                value = torch.float32
            dtypes = rules.get(
                name,
                (value, policy.derivative_dtype) if enabled else ("reference", "reference"),
            )
            if not _eligible_linear(layer, self.device) or not all(
                use_wavefunction_compute(self.device, dtype) for dtype in dtypes
            ):
                if dtypes != ("reference", "reference"):
                    self._unsupported(f"unsupported precision region {name!r}")
                dtypes = ("reference", "reference")
            if layer in self._regions and self._regions[layer] != dtypes:
                raise ValueError(f"conflicting precision for shared module {name!r}")
            for parameter in layer.parameters(recurse=False):
                if parameter_modes.setdefault(parameter, dtypes) != dtypes:
                    raise ValueError(f"conflicting precision for tied parameter at {name!r}")
            self._regions[layer] = dtypes
            self._effective[name] = dtypes
            parts = name.split(".")
            for owners, dtype in zip(self._owners, dtypes, strict=True):
                if dtype != "reference":
                    owners.update(
                        id(model.get_submodule(".".join(parts[:i]))) for i in range(len(parts))
                    )
        if graphs:
            from .graph import lower_linears

            for module, (graph, paths) in graphs.items():
                if any(module in owners for owners in self._owners):
                    lower_linears(graph, paths, dense)
                    self._graphs[module] = graph

    def _unsupported(self, reason):
        if self.policy.on_unsupported == "error":
            raise ValueError(reason)
        self._reason = reason if self._reason is None else f"{self._reason}; {reason}"

    def report(self) -> PrecisionReport:
        """Describe requested and resolved policies before any compiler or device timing."""
        mixed_cuda = self.lowered and self.device.type == "cuda"
        capability = nvidia_arch(self.device) if mixed_cuda else None
        return {
            "requested": self.policy.to_dict(),
            "device": str(self.device),
            "backend": {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda if self.device.type == "cuda" else None,
                "hip": torch.version.hip if self.device.type == "cuda" else None,
                "compute_capability": None if capability is None else list(capability),
                **({"fp32_matmul": "ieee"} if mixed_cuda else {}),
            },
            "effective": {
                name: [str(value), str(derivative)]
                for name, (value, derivative) in self._effective.items()
            },
            "fallback": self._reason,
            "generation": self.generation,
            "compute_operand_bytes_max": self.compute_bytes,
            "value_gemm": (
                "int8_certified_projection"
                if self._certified_projection
                else "cuda_mm_fp16_fp32"
                if self._half_value
                else None
            ),
        }

    def invalidate(self):
        self._operands.clear()
        self.generation += 1

    @contextmanager
    def capture_operands(self):
        """Keep captured compute buffers separate from the eager operand cache."""
        operands, self._operands = self._operands, {}
        try:
            yield self._operands
        finally:
            self._operands = operands

    @overload
    def operand(self, tensor: torch.Tensor, dtype) -> torch.Tensor: ...

    @overload
    def operand(self, tensor: None, dtype) -> None: ...

    def operand(self, tensor, dtype):
        if tensor is None or tensor.dtype == dtype:
            return tensor
        if (
            torch.is_grad_enabled()
            or torch._C._are_functorch_transforms_active()
            or torch.is_inference(tensor)
        ):
            return tensor.to(dtype)
        key = (id(tensor), dtype)
        version = (tensor._version, tensor.device, tensor.dtype)
        cached = self._operands.get(key)
        if cached is None or cached[0] is not tensor or cached[1] != version:
            cached = self._operands[key] = (tensor, version, tensor.to(dtype))
        return cached[2]

    @contextmanager
    def scope(self, role):
        if role not in ("value", "derivative"):
            raise ValueError("precision role must be 'value' or 'derivative'")
        assigned = (self, role == "derivative") if self.lowered else None
        if _ACTIVE.get() == assigned:
            yield
            return
        token = _ACTIVE.set(assigned)
        try:
            if self.lowered and not self._certified_projection and self.device.type == "cuda":
                with _cuda_precision(self._half_value and role == "value"):
                    yield
            else:
                yield
        finally:
            _ACTIVE.reset(token)


def _eligible_linear(layer, device):
    return (
        type(layer) is nn.Linear
        and layer.in_features > 0
        and layer.out_features > 0
        and not nn_module._global_forward_hooks
        and not nn_module._global_forward_pre_hooks
        and not nn_module._global_backward_hooks
        and not nn_module._global_backward_pre_hooks
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer._backward_hooks
        and not layer._backward_pre_hooks
        and layer._compiled_call_impl is None
        and "forward" not in vars(layer)
        and all(
            p.device == device and p.dtype in (torch.float32, torch.float64)
            for p in layer.parameters()
        )
    )


def precision_identity():
    """Numerical identity for ephemeral logs and prepared batches."""
    active = _ACTIVE.get()
    if active is None:
        return None
    execution, derivative = active
    return execution, execution.generation, derivative


@contextmanager
def reference_scope():
    """Temporarily suppress extra lowering when a reference consumer nests a scope."""
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def compute_operand_bytes():
    """Additional parameter storage of active views, outside the scientific workspace."""
    active = _ACTIVE.get()
    return 0 if active is None else active[0].compute_bytes


def uses_precision(model):
    """Check whether the scope owns this model's declared operations."""
    active = _ACTIVE.get()
    return active is not None and id(model) in active[0]._owners[active[1]]


def uses_certified_projection(model, device):
    """Select the opted-in value path without altering affine or derivative dtypes."""
    active = _ACTIVE.get()
    return (
        active is not None
        and not active[1]
        and active[0]._certified_projection
        and active[0].model is model
        and active[0].device == device
    )


def forward(model, inputs, parameters=None):
    """Use a qualified graph when present, including with functional AD parameters."""
    active = _ACTIVE.get()
    graph = (
        active[0]._graphs.get(id(model))
        if active is not None and id(model) in active[0]._owners[active[1]]
        else None
    )
    call = model if graph is None else graph
    values = (
        call(inputs)
        if parameters is None
        else torch.func.functional_call(call, parameters, (inputs,))
    )
    return values if graph is None else values.to(next(model.parameters()).dtype)


def dense_dtype(layer):
    """Return the effective operand dtype for a declared Linear boundary."""
    active = _ACTIVE.get()
    if active is None:
        return "reference"
    execution, derivative = active
    return execution._regions.get(layer, ("reference", "reference"))[derivative]


@overload
def dense_parameter(layer, tensor: torch.Tensor, *, dtype=None) -> torch.Tensor: ...


@overload
def dense_parameter(layer, tensor: None, *, dtype=None) -> None: ...


def dense_parameter(layer, tensor, *, dtype=None):
    """Return the operand used by an affine replay, including for analytic products."""
    requested = dense_dtype(layer)
    if requested == "reference":
        return tensor
    active = _ACTIVE.get()
    assert active is not None
    return active[0].operand(tensor, dtype or requested)


def compute_parameter(tensor, dtype):
    """Obtain an operand for an adapted non-affine computation region."""
    active = _ACTIVE.get()
    assert active is not None
    return active[0].operand(tensor, dtype)


def dense(
    layer: nn.Linear,
    inputs: torch.Tensor,
    *,
    activation: Callable[[torch.Tensor], torch.Tensor] | None = None,
    next_layer: nn.Module | None = None,
) -> torch.Tensor:
    """Apply the current Linear rule and return at least FP32 network values."""
    dtype = dense_dtype(layer)
    if dtype == "reference":
        values = layer(inputs.to(layer.weight.dtype))
        return values if activation is None else activation(values)
    active = _ACTIVE.get()
    assert active is not None
    execution, _ = active
    if dtype == torch.float16 and torch.is_grad_enabled():
        raise RuntimeError("FP16 value evaluation requires no_grad; use the derivative role for AD")
    weight = execution.operand(layer.weight, dtype)
    device_type = inputs.device.type
    scope = (
        torch.autocast(device_type, enabled=False)
        if torch.is_autocast_enabled(device_type)
        else nullcontext()
    )
    with scope:
        bias = execution.operand(layer.bias, torch.float32)
        if dtype == torch.float32:
            values = F.linear(inputs.to(dtype), weight, bias)
            return values if activation is None else activation(values)
        values = _half_linear(inputs, weight)
        if (
            (
                activation is F.gelu
                or (type(activation) is nn.GELU and getattr(activation, "approximate") == "none")
            )
            and (bias is None or bias.is_contiguous())
            and use_nvidia_triton(inputs.device)
        ):
            from nqs_torch._kernels.triton.models.affine import gelu

            output_dtype = (
                torch.float16 if dense_dtype(next_layer) == torch.float16 else torch.float32
            )
            return gelu(values, bias, dtype=output_dtype)
        values = values if bias is None else values.add_(bias)
        return values if activation is None else activation(values)


def _half_linear(inputs, weight):
    flattened = inputs.reshape(-1, weight.shape[1]).to(torch.float16)
    return torch.mm(flattened, weight.T, out_dtype=torch.float32).reshape(
        *inputs.shape[:-1], weight.shape[0]
    )


@contextmanager
def _cuda_precision(half_value):
    # These controls are process-wide, so apply them only within the active precision scope.
    matmul = torch.backends.cuda.matmul
    with _GEMM_LOCK:
        fp32 = matmul.fp32_precision
        fp16 = None
        if half_value:
            fp16 = (
                (
                    matmul.allow_fp16_reduced_precision_reduction,
                    getattr(matmul, "allow_fp16_reduced_precision_reduction_split_k", True),
                ),
                matmul.allow_fp16_accumulation,
            )
        try:
            if fp32 != "ieee":
                matmul.fp32_precision = "ieee"
            if half_value:
                matmul.allow_fp16_reduced_precision_reduction = False
                matmul.allow_fp16_accumulation = False
            yield
        finally:
            if fp16 is not None:
                matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_accumulation = fp16
            if fp32 != "ieee":
                matmul.fp32_precision = fp32
