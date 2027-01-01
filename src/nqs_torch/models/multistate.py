"""Method-neutral multi-state wavefunction containers, views, and frozen snapshots."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from operator import index
from typing import Any, Sequence

import torch
from torch import nn

from nqs_torch._module_guards import has_plain_tree
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import (
    _ar_component,
    _can_sample_ar,
    _require,
    amplitude_from_logs,
    check_wavefunction_values,
    log_scale_axes,
    model_device,
    scaled_wavefunction,
    wavefunction_values,
)
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import (
    SpatialOrder,
    log_born_normalizer,
    packed_spatial_order,
    reusable_signed_logs,
    shared_log_values,
    state_columns,
)


def _same_space(left, right) -> bool:
    if left is right:
        return True
    return (
        left.charges,
        left.axes,
        left.target,
        left.legacy_parity,
    ) == (
        right.charges,
        right.axes,
        right.target,
        right.legacy_parity,
    )


def _common_space(states: Sequence[nn.Module]) -> Space | None:
    space = None
    for state in states:
        other = getattr(state, "space", None)
        if space is None:
            space = other
        elif other is not None and not _same_space(space, other):
            raise ValueError("all states must share one Space")
    return space


def _tensor_fingerprint(tensors: Sequence[torch.Tensor]) -> str:
    digest = sha256()
    for t in tensors:
        arr = t.detach().cpu().resolve_conj().resolve_neg().contiguous()
        digest.update(str(tuple(arr.shape)).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _check_multistate_values(
    values: torch.Tensor, states: torch.Tensor, n_states: int
) -> torch.Tensor:
    if (
        not isinstance(values, torch.Tensor)
        or values.shape != (len(states), n_states)
        or values.device != states.device
        or not (values.is_floating_point() or values.is_complex())
    ):
        raise ValueError(
            f"multi-state model must return floating or complex [B, {n_states}] on the input device"
        )
    return values


def _promote_stack(columns: list[torch.Tensor]) -> torch.Tensor:
    dtype = columns[0].dtype
    for col in columns[1:]:
        dtype = torch.promote_types(dtype, col.dtype)
    return torch.stack([col.to(dtype) for col in columns], dim=1)


class FrozenState(nn.Module):
    """Deep-copied, immutable single-state wavefunction snapshot for deflation or evaluation.

    Unlike ``detach()`` or a shallow ``state_dict()`` view, ``FrozenState`` owns
    independent backing storage for every parameter and buffer (including shared
    trunks, spin expansions, and tensor-network leaves) and rejects any subsequent
    in-place mutation.
    """

    amplitude_supports_row_scale = True

    def __init__(
        self,
        model: nn.Module,
        *,
        source_metadata: Mapping[str, object] | None = None,
        log_scale_offset: float = 0.0,
    ):
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("FrozenState requires an nn.Module")
        self.model: nn.Module = _copy_module(model).eval().requires_grad_(False)
        if (space := getattr(self.model, "space", None)) is not None:
            self.space: Space = space
        self.log_scale_offset: float = float(log_scale_offset)
        self.source_metadata: dict[str, object] = dict(source_metadata or {})
        self._seal()
        self.eval()

    def _seal(self) -> None:
        tensors = (*self.model.parameters(), *self.model.buffers())
        self._versions = tuple((id(t), t._version) for t in tensors)
        self.fingerprint: str = _tensor_fingerprint(tensors)

    def verify_immutable(self) -> None:
        """Confirm that no parameter or buffer in the frozen snapshot has been mutated."""
        tensors = (*self.model.parameters(), *self.model.buffers())
        if len(tensors) != len(self._versions) or any(
            (id(t), t._version) != sig for t, sig in zip(tensors, self._versions, strict=True)
        ):
            raise RuntimeError("FrozenState parameters or buffers were mutated after freezing")

    def log_born_normalizer(self, *, space: Space, device: torch.device) -> torch.Tensor | None:
        """Include the frozen log-amplitude offset in the raw Born norm."""
        self.verify_immutable()
        norm = log_born_normalizer(self.model, space=space, device=device)
        if norm is None:
            if not self.log_scale_offset or not _can_sample_ar(self.model):
                return None
            norm = torch.zeros((), dtype=torch.float64, device=device)
        return norm - 2 * self.log_scale_offset

    def shares_storage_with(self, other: nn.Module) -> bool:
        """Return True if any parameter or buffer shares backing storage with ``other``."""
        mine = {
            t.untyped_storage().data_ptr()
            for t in (*self.model.parameters(), *self.model.buffers())
            if t.numel() > 0
        }
        theirs = {
            t.untyped_storage().data_ptr()
            for t in (*other.parameters(), *other.buffers())
            if t.numel() > 0
        }
        return bool(mine & theirs)

    @property
    def has_amplitude(self) -> bool:
        return getattr(self.model, "amplitude", None) is not None

    @property
    def real_amplitudes(self) -> bool:
        return getattr(self.model, "real_amplitudes", False) is True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.verify_immutable()
        with torch.no_grad():
            vals = wavefunction_values(self.model, x)
            if self.log_scale_offset != 0.0:
                vals = vals - self.log_scale_offset
            return vals

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        self.verify_immutable()
        with torch.no_grad():
            total_scale = (
                log_scale + self.log_scale_offset if self.log_scale_offset != 0.0 else log_scale
            )
            return scaled_wavefunction(self.model, x, log_scale=total_scale)


def _copy_module(model: nn.Module, *, weights=None, device=None) -> nn.Module:
    """Own all tensors but retain immutable Hilbert and prefix descriptors."""
    memo: dict[int, Any] = {}
    for mod in model.modules():
        if isinstance(mod, FrozenState):
            mod.verify_immutable()
        space = getattr(mod, "space", None)
        for item in (
            space,
            getattr(space, "prefix_constraint", None),
            getattr(mod, "constraint", None),
        ):
            if item is not None:
                memo[id(item)] = item
    snapshot = deepcopy(model, memo)
    if weights is not None:
        snapshot.load_state_dict(weights, strict=True)
    if device is not None:
        snapshot.to(device)
    # Copies, device transfers and state loads all change tensor identities or versions.
    for mod in snapshot.modules():
        if isinstance(mod, FrozenState):
            mod._seal()
    return snapshot


def freeze_wavefunction_module(model: nn.Module) -> nn.Module:
    """Take one storage-isolated copy, preserving shared backbones."""
    if isinstance(model, FrozenState):
        model.verify_immutable()
        return model
    return _copy_module(model).eval().requires_grad_(False)


class _ColumnStateView(nn.Module):
    """Single-state nn.Module view selecting one column of a multi-state container."""

    amplitude_supports_row_scale = True

    def __init__(self, parent: nn.Module, col: int):
        super().__init__()
        self._parent = parent
        self._col = index(col)
        if getattr(parent, "space", None) is not None:
            self.space = parent.space

    @property
    def real_amplitudes(self) -> bool:
        return getattr(self._parent, "real_amplitudes", False) is True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._parent(x)[:, self._col]

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        scale = log_scale_axes(log_scale, len(x), 1, x.device)
        amplitude = getattr(self._parent, "amplitude")
        return amplitude(x, log_scale=scale)[:, self._col]


class LinearCombinationWavefunction(nn.Module):
    """Normalized-safe linear combination chi(x) = sum_a c_a exp(-offset_a) psi_a(x).

    Does not inherit autoregressive Born normalization even when components are AR.
    """

    sample_log_reuse = False
    coefficients: torch.Tensor
    log_scales: torch.Tensor

    amplitude_supports_row_scale = True

    def __init__(
        self,
        states: Sequence[nn.Module],
        coefficients: torch.Tensor,
        *,
        log_scales: torch.Tensor | Sequence[float] | None = None,
    ):
        super().__init__()
        if not states:
            raise ValueError("LinearCombinationWavefunction requires at least one state")
        coef = torch.as_tensor(coefficients)
        if coef.ndim != 1 or len(coef) != len(states):
            raise ValueError("coefficients must be a 1D tensor matching len(states)")
        if (space := _common_space(states)) is not None:
            self.space: Space = space
        self.states: nn.ModuleList = nn.ModuleList(states)
        device = model_device(self.states)
        coef_dtype = torch.complex128 if coef.is_complex() else torch.float64
        self.register_buffer("coefficients", coef.detach().to(device=device, dtype=coef_dtype))
        if log_scales is None:
            scales = torch.zeros(len(states), dtype=torch.float64, device=device)
        else:
            scales = torch.as_tensor(log_scales, dtype=torch.float64, device=device).detach()
            if scales.shape != (len(states),):
                raise ValueError("log_scales must have shape [K]")
        self.register_buffer("log_scales", scales)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        scale = (
            log_scale
            if isinstance(log_scale, torch.Tensor)
            else torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        )
        total = None
        for idx, state in enumerate(self.states):
            c = self.coefficients[idx]
            if c == 0:
                continue
            offset = scale + self.log_scales[idx] - c.abs().log()
            term = c.sgn() * scaled_wavefunction(state, x, log_scale=offset)
            total = term if total is None else total + term
        if total is None:
            return x.new_zeros(len(x), dtype=self.coefficients.dtype)
        return total

    @property
    def real_amplitudes(self) -> bool:
        return not self.coefficients.is_complex() and all(
            getattr(s, "real_amplitudes", False) is True for s in self.states
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            col_logs = []
            for idx, state in enumerate(self.states):
                logs = wavefunction_values(state, x).real - self.log_scales[idx]
                c_abs = self.coefficients[idx].abs()
                if c_abs > 0:
                    col_logs.append(logs + c_abs.log())
            if not col_logs:
                return torch.full(
                    (len(x),), complex(-torch.inf, 0.0), dtype=torch.complex128, device=x.device
                )
            peak = torch.stack(col_logs, dim=1).amax(dim=1)
            peak = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))
        val = self.amplitude(x, log_scale=peak)
        mag = val.abs()
        phase = val.angle() if val.is_complex() else (val < 0).to(val.dtype) * torch.pi
        return torch.complex(peak + mag.log(), torch.where(mag == 0, 0.0, phase))


class StateCollection(nn.Module):
    """Method-neutral collection of K single-state PyTorch wavefunctions.

    Preserves the ordinary ``int64[B, L] -> logpsi[B]`` contract of every member,
    supports heterogeneous models, repeated module references, and shared trunks,
    and deduplicates trainable parameters cleanly.
    """

    # Opt in only when the entire scaled amplitude is deterministic and
    # CUDA-graph safe, including any custom components of the collection.
    cuda_graph_safe: bool = False

    def __init__(self, states: Sequence[nn.Module]):
        super().__init__()
        if not states or not all(isinstance(s, nn.Module) for s in states):
            raise TypeError("StateCollection requires a nonempty sequence of nn.Module states")
        if (space := _common_space(states)) is not None:
            self.space: Space = space
        self.states: nn.ModuleList = nn.ModuleList(states)

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def has_amplitude(self) -> bool:
        return all(getattr(s, "amplitude", None) is not None for s in self.states)

    def state_view(self, state_index: int) -> nn.Module:
        """Return the single-state module at ``state_index``."""
        return self.states[index(state_index)]

    def precision_components(self) -> dict[str, None]:
        """Resolve eligible inference regions independently for each head."""
        return (
            {f"states.{i}": None for i in range(self.n_states)}
            if type(self) is StateCollection
            else {}
        )

    def state_columns(self) -> tuple[nn.Module, ...] | None:
        """Subclasses may mix outputs, so only expose unmodified columns."""
        if type(self) is StateCollection and has_plain_tree(self) and "amplitude" not in vars(self):
            return tuple(self.states)
        return None

    def packed_spatial_order(self) -> SpatialOrder | None:
        """Only share inference work when all columns have the same symmetry action."""
        if type(self) is StateCollection:
            plan = packed_spatial_order(self.states[0])
            if plan is not None and all(
                packed_spatial_order(state) == plan for state in self.states
            ):
                return plan
        return None

    def reusable_signed_logs(self) -> bool:
        """Only reuse a whole log batch if every column supports exact rescaling."""
        return type(self) is StateCollection and all(
            reusable_signed_logs(state) for state in self.states
        )

    @property
    def real_amplitudes(self) -> bool:
        return all(getattr(s, "real_amplitudes", False) is True for s in self.states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate raw log amplitudes [B, K] for all K candidate states."""
        if type(self) is StateCollection:
            values = self.shared_log_values(x, cache={})
            if values is not None:
                return values
        cols = [wavefunction_values(state, x) for state in self.states]
        return _check_multistate_values(_promote_stack(cols), x, self.n_states)

    def shared_log_values(
        self, x: torch.Tensor, *, cache: MutableMapping[object, object] | None
    ) -> torch.Tensor | None:
        """Share the input transform of one tile across compatible heads."""
        if not (
            type(self) is StateCollection
            and self.n_states > 1
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and len(x) >= 1024
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and precision_identity() is None
            and has_plain_tree(self)
        ):
            return None
        if cache is None:
            cache = {}
        cols = []
        for state in self.states:
            values = shared_log_values(state, x, cache=cache)
            if values is None:
                cache.clear()
                cols.append(wavefunction_values(state, x))
            else:
                cols.append(check_wavefunction_values(values, x))
        return _check_multistate_values(_promote_stack(cols), x, self.n_states)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate scaled amplitudes [B, K], preserving node derivatives where supported."""
        scale = log_scale_axes(log_scale, len(x), self.n_states, x.device)
        if scale.ndim == 0:
            cols = [scaled_wavefunction(state, x, log_scale=scale) for state in self.states]
        else:
            cols = [
                scaled_wavefunction(state, x, log_scale=col[0] if len(col) == 1 else col)
                for state, col in zip(
                    self.states, scale.expand(scale.shape[0], self.n_states).unbind(1), strict=True
                )
            ]
        return _check_multistate_values(_promote_stack(cols), x, self.n_states)

    def linear_combination(
        self,
        coefficients: torch.Tensor,
        *,
        log_scales: torch.Tensor | Sequence[float] | None = None,
    ) -> LinearCombinationWavefunction:
        """Build a single-state linear combination from these candidate states."""
        return LinearCombinationWavefunction(list(self.states), coefficients, log_scales=log_scales)

    def clone_frozen(
        self,
        state_index: int = 0,
        *,
        source_metadata: Mapping[str, object] | None = None,
        log_scale_offset: float = 0.0,
    ) -> FrozenState:
        """Deep-copy and freeze one complete single-state function with disjoint storage."""
        idx = index(state_index)
        meta = dict(source_metadata or {})
        meta.setdefault("state_index", idx)
        meta.setdefault("container", type(self).__name__)
        frozen = FrozenState(
            self.states[idx], source_metadata=meta, log_scale_offset=log_scale_offset
        )
        if frozen.shares_storage_with(self):
            raise RuntimeError("frozen state snapshot unexpectedly shares storage with live model")
        return frozen

    def parameter_sharing_map(self) -> dict[str, list[int]]:
        """Record which state indices reference each unique parameter tensor."""
        seen: dict[int, tuple[str, list[int]]] = {}
        for idx, state in enumerate(self.states):
            for name, param in state.named_parameters():
                pid = id(param)
                if pid not in seen:
                    seen[pid] = (f"states.{idx}.{name}", [idx])
                elif idx not in seen[pid][1]:
                    seen[pid][1].append(idx)
        return {label: indices for label, indices in seen.values()}

    def version_signature(self) -> tuple[tuple[int, int], ...]:
        """O(1) parameter and buffer mutation signature for cache invalidation."""
        return tuple((id(t), t._version) for t in (*self.parameters(), *self.buffers()))


class SharedBackboneStates(nn.Module):
    """Multi-head adapter for a single nn.Module returning [B, K] log amplitudes.

    Registers shared trunk and head parameters exactly once (never copies the trunk)
    and supports deep-copying a completely frozen single-state function via
    ``clone_frozen(index)``.
    """

    def __init__(self, module: nn.Module, *, n_states: int, space: Space | None = None) -> None:
        super().__init__()
        if not isinstance(module, nn.Module):
            raise TypeError("SharedBackboneStates requires an nn.Module")
        k = index(n_states)
        if k < 1:
            raise ValueError("n_states must be positive")
        self.module = module
        self._n_states = k
        resolved_space = space if space is not None else getattr(module, "space", None)
        if resolved_space is not None:
            self.space: Space = resolved_space

    @property
    def n_states(self) -> int:
        return self._n_states

    @property
    def has_amplitude(self) -> bool:
        return getattr(self.module, "amplitude", None) is not None

    @property
    def amplitude_supports_matrix_scale(self) -> bool:
        return getattr(self.module, "amplitude_supports_matrix_scale", False) is True

    def state_view(self, state_index: int) -> nn.Module:
        idx = index(state_index)
        if not 0 <= idx < self._n_states:
            raise IndexError("state_index out of range")
        return _ColumnStateView(self, idx)

    @property
    def real_amplitudes(self) -> bool:
        return getattr(self.module, "real_amplitudes", False) is True

    @property
    def kramers_paired(self) -> bool:
        """Whether adjacent columns obey the spinor time-reversal convention."""
        return getattr(self.module, "kramers_paired", False) is True

    def _transparent(self):
        # A wrapper that mixes columns or intercepts a forward must keep its own semantics.
        return (
            type(self) is SharedBackboneStates
            and has_plain_tree(self)
            and "amplitude" not in vars(self)
            and "amplitude" not in vars(self.module)
        )

    def state_columns(self) -> tuple[nn.Module, ...] | None:
        return state_columns(self.module) if self._transparent() else None

    def packed_spatial_order(self) -> SpatialOrder | None:
        return packed_spatial_order(self.module) if self._transparent() else None

    def reusable_signed_logs(self) -> bool | None:
        return self._transparent() and self.has_amplitude and reusable_signed_logs(self.module)

    def shared_log_values(
        self, x: torch.Tensor, *, cache: MutableMapping[object, object] | None
    ) -> torch.Tensor | None:
        if torch.is_grad_enabled() or precision_identity() is not None or not self._transparent():
            return None
        values = shared_log_values(self.module, x, cache=cache)
        if values is None:
            return None
        return _check_multistate_values(values, x, self._n_states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = self.module(x)
        return _check_multistate_values(values, x, self._n_states)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        amp_fn = getattr(self.module, "amplitude", None)
        scale = log_scale_axes(log_scale, len(x), self._n_states, x.device)
        if amp_fn is None:
            return amplitude_from_logs(self.forward(x), scale)
        if scale.ndim == 0 or self.amplitude_supports_matrix_scale:
            return _check_multistate_values(amp_fn(x, log_scale=scale), x, self._n_states)
        if not len(x):
            return _check_multistate_values(amp_fn(x, log_scale=0.0), x, self._n_states)

        def at_scale(rows, shift):
            values = _check_multistate_values(amp_fn(rows, log_scale=shift), rows, self._n_states)
            _require(values.isfinite().all(), "shared amplitude overflows at a scalar log_scale")
            return values

        pieces = []
        for rows, shifts in (
            [(x, scale[0])] if scale.shape[0] == 1 else zip(x.split(1), scale.unbind(), strict=True)
        ):
            if shifts.numel() == 1:
                pieces.append(at_scale(rows, shifts[0]))
            else:
                pieces.append(
                    torch.stack(
                        [
                            at_scale(rows, shift)[:, col]
                            for col, shift in enumerate(shifts.unbind())
                        ],
                        dim=1,
                    )
                )
        return torch.cat(pieces, dim=0)

    def linear_combination(
        self,
        coefficients: torch.Tensor,
        *,
        log_scales: torch.Tensor | Sequence[float] | None = None,
    ) -> LinearCombinationWavefunction:
        views = [self.state_view(i) for i in range(self._n_states)]
        return LinearCombinationWavefunction(views, coefficients, log_scales=log_scales)

    def clone_frozen(
        self,
        state_index: int = 0,
        *,
        source_metadata: Mapping[str, object] | None = None,
        log_scale_offset: float = 0.0,
    ) -> FrozenState:
        """Deep-copy the entire shared backbone and wrap the selected head as FrozenState."""
        idx = index(state_index)
        if not 0 <= idx < self._n_states:
            raise IndexError("state_index out of range")
        meta = dict(source_metadata or {})
        meta.setdefault("state_index", idx)
        meta.setdefault("container", type(self).__name__)
        frozen = FrozenState(
            self.state_view(idx), source_metadata=meta, log_scale_offset=log_scale_offset
        )
        if frozen.shares_storage_with(self):
            raise RuntimeError("frozen state snapshot unexpectedly shares storage with live model")
        return frozen

    def parameter_sharing_map(self) -> dict[str, list[int]]:
        all_states = list(range(self._n_states))
        return {name: list(all_states) for name, _ in self.module.named_parameters()}

    def version_signature(self) -> tuple[tuple[int, int], ...]:
        return tuple((id(t), t._version) for t in (*self.parameters(), *self.buffers()))


@dataclass(frozen=True)
class MultiStateCapabilities:
    """Explicit runtime capabilities of a multi-state wavefunction container."""

    n_states: int
    supports_amplitude: bool
    ar_component_indices: tuple[int, ...]
    all_ar_normalized: bool
    has_shared_parameters: bool
    spin_adapted_indices: tuple[int, ...]


def _spin_adapted(state: nn.Module) -> bool:
    raw = _ar_component(state)
    return getattr(raw, "spin_adapted", False) is True or (
        hasattr(raw, "two_s") and hasattr(raw, "spin_loss")
    )


def multistate_capabilities(family: nn.Module) -> MultiStateCapabilities:
    """Inspect a multi-state family without branching on concrete model classes."""
    n_states = int(getattr(family, "n_states", 1))
    if isinstance(family, StateCollection):
        ar_indices = tuple(i for i, state in enumerate(family.states) if _can_sample_ar(state))
        sharing = family.parameter_sharing_map()
        has_shared = any(len(indices) > 1 for indices in sharing.values())
        sa_indices = tuple(i for i, state in enumerate(family.states) if _spin_adapted(state))
        return MultiStateCapabilities(
            n_states=n_states,
            supports_amplitude=family.has_amplitude,
            ar_component_indices=ar_indices,
            all_ar_normalized=len(ar_indices) == n_states,
            has_shared_parameters=has_shared,
            spin_adapted_indices=sa_indices,
        )
    if isinstance(family, SharedBackboneStates):
        return MultiStateCapabilities(
            n_states=n_states,
            supports_amplitude=family.has_amplitude,
            ar_component_indices=(),
            all_ar_normalized=False,
            has_shared_parameters=n_states > 1,
            spin_adapted_indices=(),
        )
    ar = (0,) if _can_sample_ar(family) else ()
    sa = (0,) if _spin_adapted(family) else ()
    return MultiStateCapabilities(
        n_states=1,
        supports_amplitude=getattr(family, "amplitude", None) is not None,
        ar_component_indices=ar,
        all_ar_normalized=bool(ar),
        has_shared_parameters=False,
        spin_adapted_indices=sa,
    )


def as_multistate(model: nn.Module | Sequence[nn.Module]) -> StateCollection | SharedBackboneStates:
    """Normalize a single module, multi-head module, sequence of modules, or multi-state container."""
    if isinstance(model, (StateCollection, SharedBackboneStates)):
        return model
    if isinstance(model, nn.Module):
        n_states = getattr(model, "n_states", None)
        if n_states is not None:
            return SharedBackboneStates(model, n_states=int(n_states))
        return StateCollection([model])
    if isinstance(model, Sequence):
        return StateCollection(model)
    raise TypeError("expected a StateCollection, SharedBackboneStates, nn.Module, or sequence")
