"""Frozen deployable linear-combination wavefunctions for ModelSpaceRefinement (MSR)."""

from __future__ import annotations

import copy
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from nqs_torch._wavefunction import (
    amplitude_from_logs,
    log_scale_axes,
    scale_amplitude,
    scaled_wavefunction,
)

from .multistate import FrozenState, _same_space


def _lookup_sorted_keys(
    sorted_keys: torch.Tensor, query_keys: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(sorted_keys.numel())
    if n == 0 or query_keys.numel() == 0:
        return (
            torch.zeros(query_keys.shape, dtype=torch.bool, device=query_keys.device),
            torch.zeros(query_keys.shape, dtype=torch.int64, device=query_keys.device),
        )
    pos = torch.searchsorted(sorted_keys, query_keys)
    clamped = pos.clamp(max=n - 1)
    found = (pos < n) & (sorted_keys[clamped] == query_keys)
    return found, clamped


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


def freeze_wavefunction_module(model: nn.Module) -> nn.Module:
    """Create a single deep-copied, mutation-isolated frozen snapshot of any wavefunction module.

    Preserves shared backbones (single deepcopy memo, never duplicating shared trunks per head)
    and immutable Space / prefix-constraint descriptors by identity.
    """
    if isinstance(model, FrozenState):
        return model
    memo: dict[int, Any] = {}
    for mod in model.modules():
        sp = getattr(mod, "space", None)
        if sp is not None:
            memo[id(sp)] = sp
            pc = getattr(sp, "prefix_constraint", None)
            if pc is not None:
                memo[id(pc)] = pc
        con = getattr(mod, "constraint", None)
        if con is not None:
            memo[id(con)] = con
    snap = copy.deepcopy(model, memo)
    snap.eval()
    for p in snap.parameters():
        p.requires_grad_(False)
    return snap


def evaluate_raw_columns(
    model: nn.Module,
    x: torch.Tensor,
    log_scales: torch.Tensor | float = 0.0,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Evaluate node-safe raw amplitudes ``[B, K]`` for a single-state or multi-state module."""
    n = len(x)
    n_states = int(getattr(model, "n_states", 1))
    is_multi = hasattr(model, "n_states")
    if n == 0:
        return torch.empty((0, n_states), dtype=torch.float64, device=x.device)

    ls_t = torch.as_tensor(log_scales, dtype=torch.float64, device=x.device)
    if ls_t.ndim == 1 and len(ls_t) == n_states and n_states > 1:
        ls_t = ls_t[None, :]
    scale_t = log_scale_axes(ls_t, n, n_states, x.device)
    amp_fn: Callable[..., torch.Tensor] | None = getattr(model, "amplitude", None)

    def _eval_chunk(xb: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
        if not is_multi:
            s_arg = sb.reshape(()) if sb.numel() == 1 else sb[:, 0]
            return scaled_wavefunction(model, xb, s_arg).unsqueeze(1)
        if callable(amp_fn):
            out = amp_fn(xb, log_scale=sb)
        else:
            out = amplitude_from_logs(model(xb), sb)
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out

    if chunk_size <= 0 or n <= chunk_size:
        return _eval_chunk(x, scale_t)

    parts: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        xb = x[start : start + chunk_size]
        sb = (
            scale_t[start : start + len(xb)]
            if (scale_t.ndim > 0 and scale_t.shape[0] > 1)
            else scale_t
        )
        parts.append(_eval_chunk(xb, sb))
    dtype = parts[0].dtype
    for p in parts[1:]:
        dtype = torch.promote_types(dtype, p.dtype)
    return torch.cat([p.to(dtype) for p in parts], dim=0)


class _RefinedRootView(nn.Module):
    """Single-root view of a multi-root :class:`RefinedWavefunction`."""

    def __init__(self, parent: RefinedWavefunction, root_index: int) -> None:
        super().__init__()
        self._parent = parent
        self._root_index = int(root_index)
        self.space = parent.space

    @property
    def real_amplitudes(self) -> bool:
        return self._parent.real_amplitudes

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        return self._parent.amplitude_matrix(x, log_scale=log_scale)[:, self._root_index]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._parent.log_matrix(x)[:, self._root_index]


class RefinedWavefunction(nn.Module):
    """Self-contained, mutation-isolated linear combination ``X = B_ref C_ref + B_anc C_anc + F C_net``.

    Supports both single-state (``n_roots == 1``, returning ``[B]`` from ``forward`` / ``amplitude``)
    and multi-state (``n_roots > 1``, returning ``[B, m]``, exposing ``n_states`` and ``state_view``).
    Intentionally does NOT expose autoregressive ``conditional_log_probs`` because a linear
    combination of model-space columns and an AR network is not normalized in Born space.
    """

    ref_rows: torch.Tensor | None
    ref_keys: torch.Tensor | None
    ref_values: torch.Tensor | None
    coef_ref: torch.Tensor | None
    anchor_rows: torch.Tensor | None
    anchor_keys: torch.Tensor | None
    anchor_values: torch.Tensor | None
    coef_anchor: torch.Tensor | None
    coef_network: torch.Tensor | None
    network_log_scales: torch.Tensor | None
    coef_extra: torch.Tensor | None
    extra_log_scales: torch.Tensor | None

    def __init__(
        self,
        space: Any,
        *,
        n_roots: int,
        ref_rows: torch.Tensor | None = None,
        ref_keys: torch.Tensor | None = None,
        ref_values: torch.Tensor | None = None,
        coef_ref: torch.Tensor | None = None,
        anchor_rows: torch.Tensor | None = None,
        anchor_keys: torch.Tensor | None = None,
        anchor_values: torch.Tensor | None = None,
        coef_anchor: torch.Tensor | None = None,
        network: nn.Module | None = None,
        coef_network: torch.Tensor | None = None,
        network_log_scales: torch.Tensor | None = None,
        extra_modules: Sequence[nn.Module] = (),
        coef_extra: torch.Tensor | None = None,
        extra_log_scales: torch.Tensor | None = None,
        chunk_size: int = 1024,
        label: str = "refined",
        metadata: dict[str, Any] | None = None,
        already_frozen: bool = False,
    ) -> None:
        super().__init__()
        self.space = space
        self._n_roots = int(n_roots)
        if self._n_roots < 1:
            raise ValueError(f"n_roots must be >= 1, got {self._n_roots}")
        # Expose ``n_states`` ONLY for multi-root wavefunctions so single-root states
        # follow the ordinary 1D ``[B]`` public operator contract.
        if self._n_roots > 1:
            self.n_states = self._n_roots
        self.chunk_size = int(chunk_size)
        self.label = str(label)
        self.metadata: dict[str, Any] = copy.deepcopy(metadata or {})

        # Determine common work dtype (float64 or complex128)
        is_cplx = any(
            t is not None and t.is_complex()
            for t in (ref_values, coef_ref, anchor_values, coef_anchor, coef_network, coef_extra)
        )
        self._work_dtype = torch.complex128 if is_cplx else torch.float64

        def _reg(name: str, tensor: torch.Tensor | None, dtype: torch.dtype | None = None) -> None:
            if tensor is None:
                self.register_buffer(name, None)
            else:
                t = tensor.detach().clone()
                if dtype is not None:
                    t = t.to(dtype)
                self.register_buffer(name, t)

        _reg("ref_rows", ref_rows, torch.int64)
        _reg("ref_keys", ref_keys, torch.int64)
        _reg("ref_values", ref_values, self._work_dtype)
        _reg("coef_ref", coef_ref, self._work_dtype)

        _reg("anchor_rows", anchor_rows, torch.int64)
        _reg("anchor_keys", anchor_keys, torch.int64)
        _reg("anchor_values", anchor_values, self._work_dtype)
        _reg("coef_anchor", coef_anchor, self._work_dtype)

        if network is not None:
            net_sp = getattr(network, "space", None)
            if net_sp is not None and not _same_space(space, net_sp):
                raise ValueError("network Space does not match refinement Space")
            self.network: nn.Module | None = (
                network if already_frozen else freeze_wavefunction_module(network)
            )
        else:
            self.network = None

        _reg("coef_network", coef_network, self._work_dtype)
        _reg("network_log_scales", network_log_scales, torch.float64)

        if extra_modules:
            frozen_extras = [
                (m if already_frozen else freeze_wavefunction_module(m)) for m in extra_modules
            ]
            self.extra_modules: nn.ModuleList | None = nn.ModuleList(frozen_extras)
        else:
            self.extra_modules = None
        _reg("coef_extra", coef_extra, self._work_dtype)
        _reg("extra_log_scales", extra_log_scales, torch.float64)

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def n_roots(self) -> int:
        return self._n_roots

    @property
    def has_ref(self) -> bool:
        return (
            self.ref_keys is not None
            and self.ref_values is not None
            and self.coef_ref is not None
            and self.ref_keys.numel() > 0
            and bool((self.coef_ref != 0).any().item())
        )

    @property
    def has_anchor(self) -> bool:
        return (
            self.anchor_keys is not None
            and self.anchor_values is not None
            and self.coef_anchor is not None
            and self.anchor_keys.numel() > 0
            and bool((self.coef_anchor != 0).any().item())
        )

    @property
    def has_network(self) -> bool:
        return (
            self.network is not None
            and self.coef_network is not None
            and bool((self.coef_network != 0).any().item())
        )

    @property
    def has_extra(self) -> bool:
        return (
            self.extra_modules is not None
            and self.coef_extra is not None
            and bool((self.coef_extra != 0).any().item())
        )

    @property
    def real_amplitudes(self) -> bool:
        if self._work_dtype.is_complex:
            return False
        if self.has_network and self.network is not None:
            if getattr(self.network, "real_amplitudes", False) is not True:
                return False
        return True

    def state_view(self, root_index: int) -> _RefinedRootView:
        if not (0 <= root_index < self._n_roots):
            raise IndexError(f"root_index {root_index} out of range for {self._n_roots} roots")
        return _RefinedRootView(self, root_index)

    @torch.no_grad()
    def amplitude_matrix(
        self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0
    ) -> torch.Tensor:
        """Evaluate raw amplitude matrix ``X(x)`` of shape ``[B, n_roots]``."""
        dev = x.device
        n = len(x)
        out = torch.zeros((n, self._n_roots), dtype=self._work_dtype, device=dev)
        if n == 0:
            return out

        keys = self.space.index.rank(x) if (self.has_ref or self.has_anchor) else None
        if self.has_ref and keys is not None:
            assert (
                self.ref_keys is not None
                and self.ref_values is not None
                and self.coef_ref is not None
            )
            found, pos = _lookup_sorted_keys(self.ref_keys.to(dev), keys)
            if bool(found.any()):
                v_ref = self.ref_values.to(dev) @ self.coef_ref.to(dev)
                out[found] = out[found] + v_ref[pos[found]]

        if self.has_anchor and keys is not None:
            assert (
                self.anchor_keys is not None
                and self.anchor_values is not None
                and self.coef_anchor is not None
            )
            found_a, pos_a = _lookup_sorted_keys(self.anchor_keys.to(dev), keys)
            if bool(found_a.any()):
                v_anc = self.anchor_values.to(dev) @ self.coef_anchor.to(dev)
                out[found_a] = out[found_a] + v_anc[pos_a[found_a]]

        if self.has_network:
            assert self.network is not None and self.coef_network is not None
            ls = self.network_log_scales.to(dev) if self.network_log_scales is not None else 0.0
            f_vals = evaluate_raw_columns(self.network, x, ls, chunk_size=self.chunk_size)
            tdtype = torch.promote_types(out.dtype, f_vals.dtype)
            if out.dtype != tdtype:
                out = out.to(tdtype)
            out = out + f_vals.to(tdtype) @ self.coef_network.to(device=dev, dtype=tdtype)

        if self.has_extra:
            assert self.extra_modules is not None and self.coef_extra is not None
            cols: list[torch.Tensor] = []
            offset = 0
            for mod in self.extra_modules:
                k_m = int(getattr(mod, "n_states", 1))
                ls_m = (
                    self.extra_log_scales[offset : offset + k_m].to(dev)
                    if self.extra_log_scales is not None
                    else 0.0
                )
                cols.append(evaluate_raw_columns(mod, x, ls_m, chunk_size=self.chunk_size))
                offset += k_m
            e_vals = torch.cat(cols, dim=1)
            tdtype = torch.promote_types(out.dtype, e_vals.dtype)
            if out.dtype != tdtype:
                out = out.to(tdtype)
            out = out + e_vals.to(tdtype) @ self.coef_extra.to(device=dev, dtype=tdtype)

        scale_t = log_scale_axes(log_scale, n, self._n_roots, dev)
        if bool((scale_t != 0).any().item()):
            out = scale_amplitude(out, -scale_t)
        return out

    @torch.no_grad()
    def log_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate log-amplitude matrix ``[B, n_roots]`` with exact nodal ``-inf`` handling."""
        amp = self.amplitude_matrix(x)
        mag = amp.abs()
        log_abs = torch.where(mag > 0, mag.log(), torch.full_like(mag, -torch.inf))
        if amp.is_complex():
            phase = torch.where(mag > 0, amp.angle(), torch.zeros_like(mag))
            return torch.complex(log_abs, phase)
        phase = torch.where(
            (mag > 0) & (amp < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag)
        )
        return torch.complex(log_abs, phase)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        mat = self.amplitude_matrix(x, log_scale=log_scale)
        return mat[:, 0] if self._n_roots == 1 else mat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mat = self.log_matrix(x)
        return mat[:, 0] if self._n_roots == 1 else mat

    def deploy_digest(self) -> str:
        h = sha256()
        h.update(f"n_roots:{self._n_roots}|label:{self.label}".encode("utf-8"))
        for name in (
            "ref_rows",
            "ref_keys",
            "ref_values",
            "coef_ref",
            "anchor_rows",
            "anchor_keys",
            "anchor_values",
            "coef_anchor",
            "coef_network",
            "network_log_scales",
            "coef_extra",
            "extra_log_scales",
        ):
            buf = getattr(self, name)
            h.update(name.encode("utf-8"))
            h.update((_tensor_digest(buf) if buf is not None else "none").encode("utf-8"))
        h.update(f"network:{_module_digest(self.network)}".encode("utf-8"))
        if self.extra_modules is not None:
            for idx, mod in enumerate(self.extra_modules):
                h.update(f"extra_{idx}:{_module_digest(mod)}".encode("utf-8"))
        return h.hexdigest()

    def state_dict_payload(self) -> dict[str, Any]:
        """Serialize to a self-verifying CPU payload with per-tensor SHA-256 digests."""
        buffers: dict[str, torch.Tensor | None] = {}
        buf_digests: dict[str, str] = {}
        for name in (
            "ref_rows",
            "ref_keys",
            "ref_values",
            "coef_ref",
            "anchor_rows",
            "anchor_keys",
            "anchor_values",
            "coef_anchor",
            "coef_network",
            "network_log_scales",
            "coef_extra",
            "extra_log_scales",
        ):
            buf = getattr(self, name)
            if buf is None:
                buffers[name] = None
            else:
                bc = buf.detach().cpu().clone()
                buffers[name] = bc
                buf_digests[name] = _tensor_digest(bc)

        def _dump_mod(mod: nn.Module | None) -> tuple[dict[str, Any] | None, dict[str, str]]:
            if mod is None:
                return None, {}
            sd: dict[str, Any] = {}
            digs: dict[str, str] = {}
            for k, v in mod.state_dict().items():
                if isinstance(v, torch.Tensor):
                    vc = v.detach().cpu().clone()
                    sd[k] = vc
                    digs[k] = _tensor_digest(vc)
                else:
                    sd[k] = copy.deepcopy(v)
            return sd, digs

        net_sd, net_digs = _dump_mod(self.network)
        extra_sds: list[dict[str, Any]] = []
        extra_digs: list[dict[str, str]] = []
        if self.extra_modules is not None:
            for mod in self.extra_modules:
                sd, dg = _dump_mod(mod)
                assert sd is not None
                extra_sds.append(sd)
                extra_digs.append(dg)

        return {
            "schema": "nqs_torch.refined_wavefunction.v1",
            "n_roots": self._n_roots,
            "chunk_size": self.chunk_size,
            "label": self.label,
            "metadata": copy.deepcopy(self.metadata),
            "buffers": buffers,
            "buffer_digests": buf_digests,
            "network_state_dict": net_sd,
            "network_digests": net_digs,
            "extra_state_dicts": extra_sds,
            "extra_digests": extra_digs,
            "deploy_digest": self.deploy_digest(),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict_payload(), out)
        return out

    @classmethod
    def from_state_dict_payload(
        cls,
        payload: dict[str, Any],
        space: Any,
        *,
        network: nn.Module | Callable[[], nn.Module] | None = None,
        extra_modules: Sequence[nn.Module | Callable[[], nn.Module]] = (),
        device: str | torch.device | None = None,
        verify: bool = True,
    ) -> RefinedWavefunction:
        """Reload a :class:`RefinedWavefunction` and verify every tensor and overall digest."""
        if payload.get("schema") != "nqs_torch.refined_wavefunction.v1":
            raise ValueError(f"unsupported RefinedWavefunction schema: {payload.get('schema')}")

        buffers = payload["buffers"]
        if verify:
            for k, expected in payload.get("buffer_digests", {}).items():
                actual = _tensor_digest(buffers[k])
                if actual != expected:
                    raise ValueError(f"RefinedWavefunction buffer digest mismatch for {k}")

        def _load_mod(
            spec: nn.Module | Callable[[], nn.Module] | None,
            sd: dict[str, Any] | None,
            digs: dict[str, str],
            label: str,
        ) -> nn.Module | None:
            if sd is None:
                return None
            if spec is None:
                raise ValueError(f"payload contains {label} weights; provide a module or factory")
            if verify:
                for k, expected in digs.items():
                    actual = _tensor_digest(sd[k])
                    if actual != expected:
                        raise ValueError(
                            f"RefinedWavefunction {label} tensor digest mismatch for {k}"
                        )
            mod = (
                spec()
                if (callable(spec) and not isinstance(spec, nn.Module))
                else freeze_wavefunction_module(spec)
            )
            mod.load_state_dict(sd, strict=True)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            return mod

        loaded_net = _load_mod(
            network,
            payload.get("network_state_dict"),
            payload.get("network_digests", {}),
            "network",
        )
        loaded_extras: list[nn.Module] = []
        ext_sds = payload.get("extra_state_dicts", [])
        ext_digs = payload.get("extra_digests", [])
        if ext_sds:
            if len(extra_modules) != len(ext_sds):
                raise ValueError(
                    f"expected {len(ext_sds)} extra module factories, got {len(extra_modules)}"
                )
            for idx, (sp, sd, dg) in enumerate(zip(extra_modules, ext_sds, ext_digs, strict=True)):
                mod = _load_mod(sp, sd, dg, f"extra[{idx}]")
                assert mod is not None
                loaded_extras.append(mod)

        wf = cls(
            space,
            n_roots=int(payload["n_roots"]),
            ref_rows=buffers.get("ref_rows"),
            ref_keys=buffers.get("ref_keys"),
            ref_values=buffers.get("ref_values"),
            coef_ref=buffers.get("coef_ref"),
            anchor_rows=buffers.get("anchor_rows"),
            anchor_keys=buffers.get("anchor_keys"),
            anchor_values=buffers.get("anchor_values"),
            coef_anchor=buffers.get("coef_anchor"),
            network=loaded_net,
            coef_network=buffers.get("coef_network"),
            network_log_scales=buffers.get("network_log_scales"),
            extra_modules=loaded_extras,
            coef_extra=buffers.get("coef_extra"),
            extra_log_scales=buffers.get("extra_log_scales"),
            chunk_size=int(payload.get("chunk_size", 1024)),
            label=str(payload.get("label", "refined")),
            metadata=copy.deepcopy(payload.get("metadata", {})),
            already_frozen=True,
        )
        if verify and "deploy_digest" in payload:
            actual_d = wf.deploy_digest()
            if actual_d != payload["deploy_digest"]:
                raise ValueError(
                    f"RefinedWavefunction deploy_digest mismatch: {actual_d} != {payload['deploy_digest']}"
                )
        return wf if device is None else wf.to(device)

    @classmethod
    def load(
        cls,
        path: str | Path,
        space: Any,
        *,
        network: nn.Module | Callable[[], nn.Module] | None = None,
        extra_modules: Sequence[nn.Module | Callable[[], nn.Module]] = (),
        device: str | torch.device | None = None,
        verify: bool = True,
    ) -> RefinedWavefunction:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls.from_state_dict_payload(
            payload,
            space,
            network=network,
            extra_modules=extra_modules,
            device=device,
            verify=verify,
        )
