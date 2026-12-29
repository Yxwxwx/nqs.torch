"""Frozen Lanczos amplitudes and verified deployment payloads."""

from __future__ import annotations

import copy
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from nqs_torch._wavefunction import scaled_wavefunction
from nqs_torch.local_energy import apply_operator
from nqs_torch.models._refinement import (
    _module_digest,
    _tensor_digest,
    freeze_wavefunction_module,
)

from ._defensive import (
    _DefensiveFermionPrior,
)


def _hamiltonian_fingerprint(H: Any, space: Any, *, probe_rows: torch.Tensor | None = None) -> str:
    """Compute a deterministic content fingerprint of ``H`` without enumerating large sectors."""
    h = sha256()
    dims = tuple(int(d) for d in space.dims)
    h.update(f"dims:{dims}|dim:{int(space.index.dimension)}".encode("utf-8"))
    if probe_rows is None:
        dim = int(space.index.dimension)
        if dim <= 64:
            probe_rows = space.index.unrank(torch.arange(min(dim, 8), dtype=torch.int64))
        else:
            # Deterministic valid state via _DefensiveFermionPrior without full-sector unrank
            prior = _DefensiveFermionPrior(
                space, core_rows=None, core_keys=None, ref_row=None, device=torch.device("cpu")
            )
            gen = torch.Generator(device="cpu").manual_seed(20261225)
            probe_rows = prior.sample(4, gen)
    assert probe_rows is not None
    rows_cpu = probe_rows.detach().to(device="cpu", dtype=torch.int64)
    conn = H.connections(rows_cpu)
    h.update(_tensor_digest(rows_cpu).encode("utf-8"))
    h.update(_tensor_digest(conn.diagonal).encode("utf-8"))
    h.update(_tensor_digest(conn.row_offsets).encode("utf-8"))
    if len(conn.values) > 0:
        # Sort within each row by destination rank for permutation-invariant digest
        rk = space.index.rank(conn.states)
        offs = conn.row_offsets.detach().cpu().tolist()
        for r_i in range(len(rows_cpu)):
            s0, s1 = int(offs[r_i]), int(offs[r_i + 1])
            if s1 > s0:
                ord_i = torch.argsort(rk[s0:s1])
                h.update(_tensor_digest(rk[s0:s1][ord_i]).encode("utf-8"))
                h.update(_tensor_digest(conn.values[s0:s1][ord_i]).encode("utf-8"))
    return h.hexdigest()


def _eval_single_amp(
    model: nn.Module, x: torch.Tensor, log_scale: float | torch.Tensor = 0.0
) -> torch.Tensor:
    """Evaluate node-safe single-state raw amplitude ``[B]``."""
    amp_fn: Callable[..., torch.Tensor] | None = getattr(model, "amplitude", None)
    if callable(amp_fn):
        out = amp_fn(x, log_scale=log_scale)
    else:
        s_t = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        out = scaled_wavefunction(model, x, s_t)
    if out.ndim == 2 and out.shape[1] == 1:
        out = out[:, 0]
    if out.ndim != 1:
        raise ValueError(f"expected single-state amplitude [B], got shape {tuple(out.shape)}")
    return out


class LanczosWavefunction(nn.Module):
    """Frozen, deterministic one-step Lanczos wavefunction ``g(x) = u_0 f(x) + u_1 (H - cI) f(x)``.

    Single-state contract: ``forward([B, L]) -> [B]`` (complex log-amplitude with exact ``-inf``
    at nodes) and ``amplitude([B, L], log_scale=s) -> [B]`` (``e^{-s} g(x)``).
    Never exposes ``n_states`` or ``conditional_log_probs``.
    """

    coeffs: torch.Tensor

    def __init__(
        self,
        H: Any,
        base_model: nn.Module,
        *,
        coeffs: Sequence[float] | np.ndarray | torch.Tensor,
        center_c: float,
        chunk_size: int = 1024,
        label: str = "lanczos",
        metadata: dict[str, Any] | None = None,
        already_frozen: bool = False,
        h_fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if hasattr(base_model, "n_states"):
            raise ValueError("LanczosWavefunction supports single-state wavefunctions only")
        self.H = H
        self.space = H.space
        self.base_model = base_model if already_frozen else freeze_wavefunction_module(base_model)
        self.center_c = float(center_c)
        self.chunk_size = int(chunk_size)
        self.label = str(label)
        self.metadata: dict[str, Any] = copy.deepcopy(metadata or {})

        dev = torch.device("cpu")
        for t in (*self.base_model.parameters(), *self.base_model.buffers()):
            dev = t.device
            break
        c_t = torch.as_tensor(coeffs, dtype=torch.float64, device=dev).reshape(2).clone()
        self.register_buffer("coeffs", c_t)
        self._h_fingerprint = (
            str(h_fingerprint)
            if h_fingerprint is not None
            else _hamiltonian_fingerprint(self.H, self.space)
        )

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def is_bare(self) -> bool:
        return abs(float(self.coeffs[1].item())) == 0.0

    @property
    def real_amplitudes(self) -> bool:
        return bool(getattr(self.base_model, "real_amplitudes", False))

    @torch.no_grad()
    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate deterministic ``e^{-log_scale} (u_0 f(x) + u_1 (H - cI) f(x))`` of shape ``[B]``."""
        dev = x.device
        n = len(x)
        if n == 0:
            return torch.empty(0, dtype=torch.float64, device=dev)
        u0 = self.coeffs[0].to(dev)
        u1 = self.coeffs[1].to(dev)
        f_x = _eval_single_amp(self.base_model, x, log_scale=log_scale)
        if abs(float(u1.item())) == 0.0:
            return u0.to(f_x.dtype) * f_x

        hf_x = apply_operator(
            self.H,
            self.base_model,
            x,
            log_scale=log_scale,
            method="exact",
            chunk_size=self.chunk_size,
        )
        if hf_x.ndim == 2 and hf_x.shape[1] == 1:
            hf_x = hf_x[:, 0]
        tdtype = torch.promote_types(f_x.dtype, hf_x.dtype)
        r_x = hf_x.to(tdtype) - self.center_c * f_x.to(tdtype)
        return u0.to(tdtype) * f_x.to(tdtype) + u1.to(tdtype) * r_x

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate log-amplitude ``[B]`` with exact nodal ``-inf`` and zero NaN."""
        dev = x.device
        n = len(x)
        if n == 0:
            return torch.empty(0, dtype=torch.complex128, device=dev)
        # Use detached per-row log scale from base_model to avoid overflow on extreme rows
        base_logs = self.base_model(x)
        if base_logs.ndim == 2 and base_logs.shape[1] == 1:
            base_logs = base_logs[:, 0]
        re = base_logs.real.to(torch.float64)
        shift = torch.where(torch.isfinite(re), re, torch.zeros_like(re))
        amp_s = self.amplitude(x, log_scale=shift)
        mag = amp_s.abs()
        nz = mag > 0
        safe_mag = torch.where(nz, mag, torch.ones_like(mag))
        log_abs = torch.where(
            nz, safe_mag.log() + shift.to(mag.dtype), torch.full_like(mag, -torch.inf)
        )
        if amp_s.is_complex():
            phase = torch.where(nz, amp_s.angle(), torch.zeros_like(mag))
        else:
            phase = torch.where(
                nz & (amp_s < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag)
            )
        return torch.complex(log_abs, phase)

    def deploy_digest(self) -> str:
        h = sha256()
        h.update(
            f"label:{self.label}|c:{self.center_c:.17g}|H:{self._h_fingerprint}".encode("utf-8")
        )
        h.update(_tensor_digest(self.coeffs).encode("utf-8"))
        h.update(_module_digest(self.base_model).encode("utf-8"))
        return h.hexdigest()

    def to_state_dict_payload(self) -> dict[str, Any]:
        return {
            "format": "nqs_torch.LanczosWavefunction.v1",
            "label": self.label,
            "center_c": self.center_c,
            "chunk_size": self.chunk_size,
            "coeffs": self.coeffs.detach().cpu(),
            "space_dims": tuple(int(d) for d in self.space.dims),
            "space_dim": int(self.space.index.dimension),
            "h_fingerprint": self._h_fingerprint,
            "base_model_state_dict": {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                for k, v in self.base_model.state_dict().items()
            },
            "metadata": copy.deepcopy(self.metadata),
            "deploy_digest": self.deploy_digest(),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_state_dict_payload(), p)
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        H: Any,
        model: nn.Module | Callable[[], nn.Module],
        device: str | torch.device = "cpu",
        verify: bool = True,
    ) -> LanczosWavefunction:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "nqs_torch.LanczosWavefunction.v1":
            raise ValueError(f"unsupported LanczosWavefunction format: {payload.get('format')!r}")
        dev = torch.device(device)
        if tuple(int(d) for d in H.space.dims) != tuple(payload["space_dims"]) or int(
            H.space.index.dimension
        ) != int(payload["space_dim"]):
            raise ValueError("supplied Hamiltonian Space does not match saved LanczosWavefunction")
        h_fp = _hamiltonian_fingerprint(H, H.space)
        if verify and h_fp != payload.get("h_fingerprint"):
            raise ValueError(
                "Hamiltonian fingerprint mismatch on LanczosWavefunction.load "
                "(mismatched integrals, ecore, or orbital order)"
            )
        mod = (
            model()
            if callable(model) and not isinstance(model, nn.Module)
            else copy.deepcopy(model)
        )
        assert isinstance(mod, nn.Module)
        mod.load_state_dict(payload["base_model_state_dict"], strict=True)
        mod = freeze_wavefunction_module(mod.to(dev))
        obj = cls(
            H,
            mod,
            coeffs=payload["coeffs"].to(dev),
            center_c=float(payload["center_c"]),
            chunk_size=int(payload.get("chunk_size", 1024)),
            label=str(payload.get("label", "lanczos")),
            metadata=payload.get("metadata"),
            already_frozen=True,
            h_fingerprint=h_fp,
        )
        if verify and obj.deploy_digest() != payload.get("deploy_digest"):
            raise ValueError("LanczosWavefunction deploy_digest mismatch on reload")
        return obj
