"""Differentiable quimb tensor-network amplitudes with trainable real PyTorch coordinates."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from copy import deepcopy
from importlib.metadata import version
from operator import index
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch
from torch import nn

from nqs_torch._module_guards import has_plain_forward, has_plain_tree
from nqs_torch._quimb._boundary import BoundaryMPS
from nqs_torch._quimb._contraction import DenseContraction, polar
from nqs_torch._wavefunction import _require, scale_amplitude
from nqs_torch.hilbert import Space
from nqs_torch.wavefunction import PreparedNeighbors, _DecodeSession

if TYPE_CHECKING:
    from nqs_torch._quimb import TensorNetwork

    type _SiteBasis = Sequence[Sequence[tuple[int, int]]]

    class _MPSSession(_DecodeSession, Protocol):
        log_normalizer: torch.Tensor

    class _Conditional(Protocol):
        def __call__(self, prefix: torch.Tensor, *, site: int) -> torch.Tensor: ...

    class _Prepare(Protocol):
        def __call__(
            self, *, space: Space, device: str | torch.device, cache: str, memory_budget_bytes: int
        ) -> _MPSSession: ...

    class _Normalizer(Protocol):
        def __call__(self, *, space: Space, device: str | torch.device) -> torch.Tensor: ...

    class _Neighbors(Protocol):
        def __call__(self, x: torch.Tensor, *, n_neighbors: int) -> PreparedNeighbors | None: ...


def _scaled_output(value, scale, shift):
    if shift is None:
        return polar(value, scale)
    return scale_amplitude(value, scale - shift).to(torch.complex128)


class TensorNetworkWavefunction(nn.Module):
    """Map x[:, i] to site_inds[i]. Forward returns raw complex128 log amplitudes."""

    sample_log_reuse = False
    _conditioned = False
    _extra_row_bytes = 0

    amplitude_supports_row_scale = True

    def __init__(
        self,
        space: Space,
        tn: TensorNetwork,
        *,
        site_inds: Iterable[Hashable],
        site_basis: _SiteBasis | None = None,
        trainable: bool = True,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        optimize: str = "auto",
        boundary_chi: int | None = None,
        memory_budget_bytes: int = 2 << 30,
    ) -> None:
        super().__init__()
        import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]

        if not isinstance(tn, qtn.TensorNetwork) or dtype != torch.float64:
            raise TypeError("expected a quimb TensorNetwork and real FP64 parameter coordinates")
        if not isinstance(optimize, str):
            raise TypeError("optimize must name an exact cotengra path strategy")
        if boundary_chi is not None:
            if isinstance(boundary_chi, bool) or index(boundary_chi) < 1:
                raise ValueError("boundary_chi must be a positive integer")
            boundary_chi = index(boundary_chi)
        self.space: Space = space
        self._budget = index(memory_budget_bytes)
        if self._budget <= 0:
            raise ValueError("memory budget must be positive")
        inds = tuple(site_inds)
        if len(inds) != len(space.dims) or len(set(inds)) != len(inds):
            raise ValueError("provide one distinct physical index per site in Space order")
        self._sites = inds
        tensors = tuple(tn.tensor_map.values())
        counts = Counter(i for t in tensors for i in t.inds)
        if {i for i, n in counts.items() if n == 1} != set(inds):
            raise ValueError("physical indices must cover exactly the open legs of the network")
        sizes = {}
        for t in tensors:
            for name, size in zip(t.inds, t.shape, strict=True):
                if size < 1 or sizes.setdefault(name, size) != size:
                    raise ValueError(f"inconsistent bond dimension for {name!r}")
        if tuple(sizes[i] for i in inds) != space.dims:
            raise ValueError("physical dimensions do not match Space in the supplied order")
        packed, skeleton = qtn.pack(tn)
        # quimb returns a tensor-ID mapping here, despite its generic pack annotation.
        arrays = cast(dict, packed)
        sparse = any(isinstance(p, dict) for p in arrays.values())
        sparse_plan = None
        self._dynamic_blocks = False
        if sparse:
            from nqs_torch._quimb._graded import graded_plan
            from nqs_torch._quimb._symmetry import SparseContraction

            sparse_plan = SparseContraction(
                tn,
                deepcopy(skeleton),
                space,
                inds,
                site_basis,
                optimize,
                plan_path=boundary_chi is None,
            )
            first = next(iter(next(iter(arrays.values())).values()))
            plan_device = (
                first.device if device is None and isinstance(first, torch.Tensor) else device
            )
            if boundary_chi is None:
                flat = graded_plan(tensors, sparse_plan, space, plan_device, self._budget)
                self._dynamic_blocks = flat is None
                self._plan = sparse_plan if flat is None else flat
        elif site_basis is not None:
            raise ValueError("site_basis specifies external symmray charge blocks")
        self._sparse = sparse
        self._sectors = []
        self._layout = []
        identities, ranges = {}, []
        self._leaves = []

        def register(array):
            if not isinstance(array, (np.ndarray, torch.Tensor)):
                raise TypeError("expected dense NumPy or Torch parameter leaves")
            if isinstance(array, np.ndarray) and any(s < 0 for s in array.strides):
                raise ValueError("negative-stride parameter views are unsupported")
            t = torch.as_tensor(array).detach()
            if not (t.is_floating_point() or t.is_complex()):
                raise TypeError("tensor-network parameters must be floating point or complex")
            span = 1
            for stride, extent in sorted(zip(t.stride(), t.shape)):
                if extent > 1:
                    if stride < span:
                        raise ValueError(
                            "overlapping parameter views inside one tensor are unsupported"
                        )
                    span += (extent - 1) * stride
            key = (t.device, t.data_ptr(), t.shape, t.stride(), t.dtype, t.is_conj(), t.is_neg())
            if key in identities:
                return identities[key]
            start = t.data_ptr()
            end = (
                start
                + (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))) * t.element_size()
            )
            if any(dev == t.device and lo < end and start < hi for dev, lo, hi in ranges):
                raise ValueError("overlapping parameter views must be identical to preserve tying")
            ranges.append((t.device, start, end))
            lid = len(self._leaves)
            identities[key] = lid
            names = []
            for component, suffix in (
                ((t.real, "real"), (t.imag, "imag")) if t.is_complex() else ((t, "real"),)
            ):
                name = f"tensor_{lid}_{suffix}"
                value = component.to(device=device, dtype=dtype, copy=True).contiguous()
                if trainable:
                    self.register_parameter(name, nn.Parameter(value))
                else:
                    self.register_buffer(name, value)
                names.append(name)
            self._leaves.append(tuple(names))
            return lid

        for params in arrays.values():
            if sparse:
                keys = sorted(params)
                if not keys:
                    raise ValueError("the sparse network contains a tensor without any blocks")
                self._sectors.append(keys)
                self._layout.append(tuple(register(params[k]) for k in keys))
            else:
                self._layout.append(register(params))
        self._complex = any(len(names) == 2 for names in self._leaves)
        self._exponent = float(tn.exponent) * math.log(10)
        if not math.isfinite(self._exponent):
            raise ValueError("the quimb network exponent must be finite")
        self.boundary_chi: int | None = boundary_chi
        if boundary_chi is not None:
            self._plan = BoundaryMPS(
                tn,
                tensors,
                inds,
                space,
                sparse_plan,
                getattr(self, self._leaves[0][0]).device,
                boundary_chi,
                self._budget,
            )
        elif not sparse:
            from nqs_torch._quimb._mps import MPSContraction, mps_axes

            self._mps_axes = None if self._conditioned else mps_axes(tensors, inds)
            if self._mps_axes is not None:
                self._mps_shapes = []
                for i, (tid, order) in enumerate(self._mps_axes):
                    dims = [tensors[tid].shape[j] for j in order]
                    if i == 0:
                        dims.insert(1, 1)
                    if i == len(inds) - 1:
                        dims.append(1)
                    self._mps_shapes.append(tuple(dims))
                self.conditional_log_probs: _Conditional = self._conditional
                self.prepare_autoregressive: _Prepare = self._prepare
                self.log_born_normalizer: _Normalizer = self._normalizer
                self.prepare_neighbors: _Neighbors = self._neighbors
            # Tiny chains spend more time in GEMM setup and differentiation than
            # moving physical slices. Keep cotengra's tensor plan in that regime.
            if (
                self._mps_axes is not None
                and len(inds) * max(max(shape[1:]) for shape in self._mps_shapes) ** 2 >= 128
            ):
                self._plan = MPSContraction(
                    self._mps_axes, self._mps_shapes, 16 if self._complex else 8
                )
            else:
                self._plan = DenseContraction(tensors, inds, optimize, 16 if self._complex else 8)
        self._fixed_bytes = sum(
            16 * getattr(self, names[0]).numel() for names in self._leaves if self._complex
        ) + getattr(self._plan, "fixed_bytes", 0)
        # Internal bond names can be random. Their incidence and dimensions identify the graph.
        labels = {ind: i for i, ind in enumerate(dict.fromkeys((*inds, *sizes)))}
        versions = {k: version(k) for k in ("quimb", "cotengra", "autoray")}
        description: dict[str, object] = dict(
            format=1,
            site_inds=inds,
            groups=space.charges[0][0].types,
            charges=tuple(tuple(q.values for q in row) for row in space.charges),
            axes=space.axes,
            target=space.target,
            legacy_parity=space.legacy_parity,
            tensors=[([labels[i] for i in t.inds], t.shape) for t in tensors],
            leaves=self._leaves,
            layout=self._layout,
            trainable=bool(trainable),
            optimize=optimize,
            exponent=self._exponent,
            versions=versions,
        )
        if isinstance(self._plan, BoundaryMPS):
            description.update(
                boundary_chi=boundary_chi, sweep=self._plan.sites, width=self._plan.width
            )
        if sparse_plan is not None:
            description.update(sparse=sparse_plan.metadata, site_basis=sparse_plan.basis)
            versions["symmray"] = version("symmray")
        self._description = json.dumps(description, sort_keys=True, allow_nan=False)

    @property
    def memory_budget_bytes(self) -> int:
        return self._budget

    def get_extra_state(self) -> dict[str, object]:
        return json.loads(self._description)

    def set_extra_state(self, state: object) -> None:
        if state != self.get_extra_state():
            raise ValueError(
                "checkpoint tensor-network topology, basis or parameter layout differs"
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if (key := prefix + "_extra_state") in state_dict:
            self.set_extra_state(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _arrays(self):
        values = []
        for names in self._leaves:
            real = getattr(self, names[0])
            a = torch.complex(real, getattr(self, names[1])) if len(names) == 2 else real
            values.append(a.to(torch.complex128) if self._complex else a)
        if self._sparse:
            return tuple(
                {k: values[i] for k, i in zip(keys, ids, strict=True)}
                for keys, ids in zip(self._sectors, self._layout, strict=True)
            )
        return tuple(values[i] for i in self._layout)

    def _memory_forward_workspace(self, sites):
        return self._plan.row_bytes + self._extra_row_bytes

    def _deltas(self, states):
        return None

    def _contract(self, arrays, states):
        return self._plan(arrays, states, self._exponent)

    @torch.no_grad()
    def boundary_error(self, x: torch.Tensor) -> torch.Tensor:
        """Largest relative discarded squared norm per row absorption, one value per sample."""
        if self.boundary_chi is None:
            raise ValueError("boundary_error requires boundary_chi")
        return self._evaluate(x, None, diagnostics=True)

    def _evaluate(self, x, log_scale, *, diagnostics=False):
        anchor = getattr(self, self._leaves[0][0])
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[1] != len(self._sites)
            or x.dtype != torch.int64
            or x.device != anchor.device
        ):
            raise ValueError("expected same-device int64 configurations [batch, sites]")
        if isinstance(log_scale, torch.Tensor) and log_scale.ndim and log_scale.shape != (len(x),):
            raise ValueError("log_scale must be a real scalar or one value per configuration")

        logical_rows = len(x)
        selection = None
        result_bytes = 32
        if self._dynamic_blocks and torch._C._are_functorch_transforms_active():
            from nqs_torch._quimb._symmetry import ConfigurationRows

            x, selection = ConfigurationRows.apply(x)
            # Moved integer rows, indices, complex values and scales coexist with the output.
            result_bytes = 96 + 8 * x.shape[1]
        if not len(x):
            return anchor.new_empty(
                logical_rows, dtype=torch.float64 if diagnostics else torch.complex128
            )
        available = self._budget - self._fixed_bytes - result_bytes * len(x)
        row_bytes = self._memory_forward_workspace(x.shape[1])
        if not torch.is_grad_enabled():
            row_bytes = (
                getattr(self._plan, "inference_row_bytes", self._plan.row_bytes)
                + self._extra_row_bytes
            )
        chunk = available // row_bytes
        if chunk < 1 or (
            torch.is_grad_enabled()
            and any(p.requires_grad for p in self.parameters())
            and len(x) > chunk
        ):
            raise MemoryError(
                "tensor-network contraction, saved intermediates or output exceed budget"
            )
        arrays = self._arrays()
        output, scales = [], []
        for start in range(0, len(x), chunk):
            states = x[start : start + chunk]
            if selection is not None:
                self.space.check(states)
            else:
                _require(
                    self.space.contains(states, execution="torch").all(),
                    "illegal local ID or configuration outside the selected sector",
                )
            if diagnostics:
                assert isinstance(self._plan, BoundaryMPS)
                corrections = self._deltas(states)
                output.append(
                    self._plan(arrays, states, self._exponent, corrections, diagnostics=True)[2]
                )
                continue
            value, scale = self._contract(arrays, states)
            if selection is not None:
                output.append(value)
                assert isinstance(scale, torch.Tensor)
                scales.append(scale.expand(len(states)))
                continue
            shift = (
                log_scale[start : start + chunk]
                if isinstance(log_scale, torch.Tensor) and log_scale.ndim
                else log_scale
            )
            output.append(_scaled_output(value, scale, shift))
        result = output[0] if len(output) == 1 else torch.cat(output)
        if selection is None:
            return result
        raw = result.index_select(0, selection)
        scale = scales[0] if len(scales) == 1 else torch.cat(scales)
        return _scaled_output(raw, scale.index_select(0, selection), log_scale)

    def real_log_derivatives(self) -> bool:
        return (
            type(self) is TensorNetworkWavefunction and not self._complex and has_plain_tree(self)
        )

    def _neighbors(self, x: torch.Tensor, *, n_neighbors: int) -> PreparedNeighbors | None:
        from nqs_torch._quimb._neighbors import prepare

        if type(self) is not TensorNetworkWavefunction or not has_plain_forward(self):
            return None
        # Grouping intervals pays off when the ordinary neighbor batch would
        # contract enough site tensors per center to amortize the two sweeps.
        if len(self._sites) * n_neighbors < 256 * len(x):
            return None
        return prepare(self, x, n_neighbors=n_neighbors)

    @torch.no_grad()
    def _prepare(
        self, *, space: Space, device: str | torch.device, cache: str, memory_budget_bytes: int
    ) -> _MPSSession:
        from nqs_torch._quimb._sampling import MPSSession

        device = torch.device(device)
        if device.type != "cpu" and device.index is None:
            device = torch.empty(0, device=device).device
        if (
            space is not self.space
            or torch.device(device) != getattr(self, self._leaves[0][0]).device
        ):
            raise ValueError("MPS sampling must use the model's Space and device")
        return MPSSession(self, device, cache, memory_budget_bytes)

    def _normalizer(self, *, space: Space, device: str | torch.device) -> torch.Tensor:
        session = self._prepare(
            space=space, device=device, cache="none", memory_budget_bytes=self._budget
        )
        try:
            return session.log_normalizer
        finally:
            session.close()

    @torch.no_grad()
    def _conditional(self, prefix: torch.Tensor, *, site: int) -> torch.Tensor:
        session = self._prepare(
            space=self.space, device=prefix.device, cache="none", memory_budget_bytes=self._budget
        )
        try:
            return session.step(prefix, site=site, cache=None)[0]
        finally:
            session.close()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._evaluate(x, None)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor) -> torch.Tensor:
        """Return exp(-log_scale) times the actual amplitude, including its node derivative."""
        return self._evaluate(x, log_scale)
