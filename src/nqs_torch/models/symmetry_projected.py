"""Finite-group 1D unitary symmetry projection wrapper for variational wavefunctions.

Implements coherent projection onto a 1D unitary irreducible representation ``chi`` of a
closed finite site-permutation group ``G``:

    (P_chi f)(x) = (1 / |G|) sum_{g in G} conj(chi(g)) * s_g(g^{-1} x) * f(g^{-1} x),

where ``permutations[g, i] = p_g(i)`` maps old site ``i`` to new site ``p_g(i)``, so
``y = g^{-1} x`` satisfies ``y_i = x_{p_g(i)}``.

Supports:
  - ``layout="unsigned"``: ordinary site permutations (spins / bosons, ``s_g = +1``)
  - ``layout="sgf"``: spinless fermions (1 mode/site, local basis ``{0, 1}``)
  - ``layout="sz"``: spinful fermions (local basis ``0=empty, 1=up, 2=down, 3=up-down`` in
    mode order ``(0a, 0b, 1a, 1b, ...)``)

The wrapper preserves standard PyTorch autograd and ``train()/eval()`` semantics, does not
mutate the wrapped model, and intentionally does not expose autoregressive
``conditional_log_probs`` or multi-state ``n_states``.
"""

from __future__ import annotations

import copy
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
from torch import nn

from nqs_torch._wavefunction import amplitude_from_logs

from ._refinement import _module_digest, _tensor_digest
from .multistate import _same_space

SymmetryLayout = Literal["unsigned", "sgf", "sz"]


def _validate_group_and_characters(
    permutations: torch.Tensor,
    characters: torch.Tensor,
    *,
    tol: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Validate finite permutation group closure, identity, inverses, and 1D unitary character."""
    if permutations.ndim != 2:
        raise ValueError(f"permutations must be 2D [|G|, L], got shape {tuple(permutations.shape)}")
    n_g, n_sites = int(permutations.shape[0]), int(permutations.shape[1])
    if n_g < 1 or n_sites < 1:
        raise ValueError("permutations must have at least 1 group element and 1 site")
    if permutations.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"permutations must have integer dtype, got {permutations.dtype}")

    perms_cpu = permutations.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if characters.ndim != 1 or int(characters.shape[0]) != n_g:
        raise ValueError(
            f"characters must be 1D of length |G|={n_g}, got shape {tuple(characters.shape)}"
        )

    is_cplx = bool(characters.is_complex())
    chi_dtype = torch.complex128 if is_cplx else torch.float64
    chi_cpu = (
        characters.detach()
        .resolve_conj()
        .resolve_neg()
        .to(device="cpu", dtype=chi_dtype)
        .contiguous()
    )
    if not bool(torch.isfinite(chi_cpu.real).all()) or (
        is_cplx and not bool(torch.isfinite(chi_cpu.imag).all())
    ):
        raise ValueError("characters must be finite")

    # Check unit modulus |chi(g)| == 1
    mod_err = float((chi_cpu.abs() - 1.0).abs().max().item())
    if mod_err > tol:
        raise ValueError(f"characters must have unit modulus (max | |chi|-1 | = {mod_err:.3e})")

    # Check every row is a bijection of 0..L-1 and unique
    expected_range = tuple(range(n_sites))
    elem_to_idx: dict[tuple[int, ...], int] = {}
    for g in range(n_g):
        row = tuple(int(v) for v in perms_cpu[g].tolist())
        if tuple(sorted(row)) != expected_range:
            raise ValueError(f"permutation row {g} is not a bijection of 0..{n_sites - 1}: {row}")
        if row in elem_to_idx:
            raise ValueError(f"duplicate permutation at indices {elem_to_idx[row]} and {g}")
        elem_to_idx[row] = g

    if expected_range not in elem_to_idx:
        raise ValueError("permutation group must contain the identity element")
    id_idx = elem_to_idx[expected_range]
    if abs(complex(chi_cpu[id_idx].item()) - 1.0) > tol:
        raise ValueError(f"character of identity must be 1, got {chi_cpu[id_idx].item()}")

    # Check closure under composition (p_a o p_b)(i) = p_a[p_b[i]] and homomorphism chi(a o b) = chi(a)*chi(b)
    # Process in chunks to avoid allocating [|G|, |G|, L]
    has_inv = [False] * n_g
    perms_np = perms_cpu.numpy()
    chi_np = chi_cpu.numpy()
    for a in range(n_g):
        pa = perms_np[a]
        ca = chi_np[a]
        for b in range(n_g):
            comp = tuple(int(v) for v in pa[perms_np[b]].tolist())
            c_idx = elem_to_idx.get(comp)
            if c_idx is None:
                raise ValueError(f"permutation set is not closed under composition ({a} o {b})")
            if c_idx == id_idx:
                has_inv[a] = True
            err = abs(complex(chi_np[c_idx]) - complex(ca) * complex(chi_np[b]))
            if err > tol:
                raise ValueError(
                    f"characters violate 1D homomorphism at ({a}, {b}): "
                    f"|chi(ab) - chi(a)chi(b)| = {err:.3e}"
                )
    if not all(has_inv):
        raise ValueError("permutation set is missing inverse elements")

    return perms_cpu, chi_cpu, is_cplx


def _build_inversion_matrices(perms: torch.Tensor) -> torch.Tensor:
    """Precompute strict upper-triangular inversion indicators ``inv[g, i, j] = (i < j) & (p_g[i] > p_g[j])``."""
    n_sites = int(perms.shape[1])
    idx = torch.arange(n_sites, device=perms.device)
    upper = idx[:, None] < idx[None, :]  # [L, L]
    inv = upper[None, :, :] & (perms[:, :, None] > perms[:, None, :])  # [G, L, L]
    return inv.to(torch.float64)


class SymmetryProjected(nn.Module):
    """Finite-group 1D unitary symmetry projection wrapper ``P_chi f``.

    Wraps an ordinary single-state wavefunction ``model`` and projects it coherently onto the
    specified 1D unitary character ``chi`` of the finite site-permutation group ``permutations``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        permutations: torch.Tensor | np.ndarray | Sequence[Sequence[int]],
        characters: torch.Tensor | np.ndarray | Sequence[complex | float] | None = None,
        layout: SymmetryLayout = "unsigned",
        space: Any = None,
        group_chunk_size: int | None = None,
        batch_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        if hasattr(model, "n_states"):
            raise ValueError(
                "SymmetryProjected wraps a single-state wavefunction (multi-state n_states unsupported)"
            )
        if layout not in ("unsigned", "sgf", "sz"):
            raise ValueError(f"layout must be 'unsigned', 'sgf', or 'sz', got {layout!r}")

        perms_t = torch.as_tensor(permutations, dtype=torch.int64)
        if characters is None:
            chi_t = torch.ones(perms_t.shape[0], dtype=torch.float64)
        else:
            chi_t = torch.as_tensor(characters)
            if not chi_t.is_complex():
                chi_t = chi_t.to(torch.float64)
            else:
                chi_t = chi_t.to(torch.complex128)

        perms_val, chi_val, chi_is_cplx = _validate_group_and_characters(perms_t, chi_t)
        n_g, n_sites = int(perms_val.shape[0]), int(perms_val.shape[1])

        resolved_space = space if space is not None else getattr(model, "space", None)
        if resolved_space is not None:
            dims = tuple(int(d) for d in resolved_space.dims)
            if len(dims) != n_sites:
                raise ValueError(
                    f"permutations have {n_sites} sites, but Space has {len(dims)} sites"
                )
            if len(set(dims)) != 1:
                raise ValueError(
                    f"site-permutation SymmetryProjected requires uniform local dims, got {dims}"
                )
            d0 = dims[0]
            if layout == "sgf" and d0 != 2:
                raise ValueError(f"layout='sgf' requires local dim 2, got {d0}")
            if layout == "sz" and d0 != 4:
                raise ValueError(f"layout='sz' requires local dim 4, got {d0}")

        if group_chunk_size is not None and int(group_chunk_size) < 1:
            raise ValueError("group_chunk_size must be >= 1")
        if batch_chunk_size is not None and int(batch_chunk_size) < 1:
            raise ValueError("batch_chunk_size must be >= 1")

        # Determine model device so buffers live on the same device
        dev = torch.device("cpu")
        for t in (*model.parameters(), *model.buffers()):
            dev = t.device
            break

        self.model = model
        self.space = resolved_space
        self.layout: SymmetryLayout = layout
        self.n_sites = n_sites
        self.group_size = n_g
        self.group_chunk_size = int(group_chunk_size) if group_chunk_size is not None else n_g
        self.batch_chunk_size = int(batch_chunk_size) if batch_chunk_size is not None else 0
        self._chi_is_complex = chi_is_cplx

        self.register_buffer("permutations", perms_val.to(dev))
        self.register_buffer("characters", chi_val.to(dev))
        self.register_buffer("characters_conj", chi_val.conj().to(dev))
        if layout in ("sgf", "sz"):
            self.register_buffer("inversion_matrices", _build_inversion_matrices(perms_val).to(dev))
        else:
            self.register_buffer("inversion_matrices", None)

    @property
    def real_amplitudes(self) -> bool:
        if self._chi_is_complex:
            return False
        return bool(getattr(self.model, "real_amplitudes", False))

    def _fermion_signs(self, y: torch.Tensor, g_start: int, g_end: int) -> torch.Tensor | None:
        """Compute fermionic sign ``s_g(y)`` of shape ``[K, B]`` for chunk ``[g_start:g_end]``."""
        if self.layout == "unsigned":
            return None
        assert self.inversion_matrices is not None
        # y has shape [K, B, L]
        if self.layout == "sgf":
            par = (y == 1).to(torch.float64)
        else:
            # layout == "sz": local 0=empty(0), 1=up(1), 2=down(1), 3=doubly(2 -> 0 mod 2)
            par = ((y == 1) | (y == 2)).to(torch.float64)
        inv_chunk = self.inversion_matrices[g_start:g_end].to(device=y.device)  # [K, L, L]
        # sum_{i<j, p_g(i)>p_g(j)} par[k,b,i] * par[k,b,j]
        counts = torch.einsum("kbi,kij,kbj->kb", par, inv_chunk, par)
        inversions = torch.round(counts).to(torch.int64)
        return torch.where(
            (inversions & 1) == 0,
            torch.ones_like(counts),
            -torch.ones_like(counts),
        )

    def _eval_model_amp(self, y_flat: torch.Tensor, shift_flat: torch.Tensor) -> torch.Tensor:
        amp_fn = getattr(self.model, "amplitude", None)
        if callable(amp_fn):
            return amp_fn(y_flat, log_scale=shift_flat)
        logs = self.model(y_flat)
        return amplitude_from_logs(logs, shift_flat)

    def _projected_amp_batch(self, x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        """Evaluate ``e^{-shift} (P_chi f)(x)`` of shape ``[B]`` with group chunking."""
        n = len(x)
        dev = x.device
        perms = self.permutations.to(dev)
        chi_conj = self.characters_conj.to(dev)
        g_step = min(self.group_chunk_size, self.group_size)

        acc: torch.Tensor | None = None
        for g0 in range(0, self.group_size, g_step):
            g1 = min(self.group_size, g0 + g_step)
            k = g1 - g0
            p_chunk = perms[g0:g1]  # [K, L]
            # y[k, b, i] = x[b, p_chunk[k, i]] -> shape [K, B, L]
            y = x[:, p_chunk].permute(1, 0, 2).contiguous()
            y_flat = y.reshape(k * n, self.n_sites)
            s_flat = shift.unsqueeze(0).expand(k, n).reshape(k * n)
            vals = self._eval_model_amp(y_flat, s_flat).reshape(k, n)

            weights = chi_conj[g0:g1][:, None]  # [K, 1]
            signs = self._fermion_signs(y, g0, g1)
            if signs is not None:
                weights = weights * signs.to(weights.dtype)

            tdtype = torch.promote_types(vals.dtype, weights.dtype)
            term = (vals.to(tdtype) * weights.to(tdtype)).sum(dim=0)
            if acc is None:
                acc = term
            else:
                out_dtype = torch.promote_types(acc.dtype, term.dtype)
                acc = acc.to(out_dtype) + term.to(out_dtype)

        assert acc is not None
        return acc / float(self.group_size)

    def _estimate_row_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Detached per-row real log shift ``max_g Re(log f(g^{-1} x))`` for stable coherent sum."""
        with torch.no_grad():
            n = len(x)
            dev = x.device
            perms = self.permutations.to(dev)
            g_step = min(self.group_chunk_size, self.group_size)
            max_re = torch.full((n,), -torch.inf, dtype=torch.float64, device=dev)
            for g0 in range(0, self.group_size, g_step):
                g1 = min(self.group_size, g0 + g_step)
                k = g1 - g0
                y = x[:, perms[g0:g1]].permute(1, 0, 2).contiguous().reshape(k * n, self.n_sites)
                logs = self.model(y).reshape(k, n)
                re = logs.real.to(torch.float64)
                max_re = torch.maximum(max_re, re.amax(dim=0))
            return torch.where(torch.isfinite(max_re), max_re, torch.zeros_like(max_re))

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate projected raw amplitude ``e^{-log_scale} (P_chi f)(x)`` of shape ``[B]``."""
        if x.ndim != 2 or x.shape[1] != self.n_sites:
            raise ValueError(f"expected x of shape [B, {self.n_sites}], got {tuple(x.shape)}")
        n = len(x)
        dev = x.device
        if n == 0:
            out_dt = torch.complex128 if self._chi_is_complex else torch.float64
            return torch.empty(0, dtype=out_dt, device=dev)

        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=dev).detach()
        if scale.ndim == 0:
            shift_vec = scale.expand(n)
        elif scale.ndim == 1 and len(scale) == n:
            shift_vec = scale
        elif scale.ndim == 2 and scale.shape in ((n, 1), (1, 1)):
            shift_vec = scale.reshape(-1).expand(n)
        else:
            raise ValueError(f"unsupported log_scale shape {tuple(scale.shape)} for batch {n}")

        b_step = self.batch_chunk_size if self.batch_chunk_size > 0 else n
        if b_step >= n:
            return self._projected_amp_batch(x, shift_vec)

        parts = [
            self._projected_amp_batch(x[b0 : b0 + b_step], shift_vec[b0 : b0 + b_step])
            for b0 in range(0, n, b_step)
        ]
        out_dt = parts[0].dtype
        for p in parts[1:]:
            out_dt = torch.promote_types(out_dt, p.dtype)
        return torch.cat([p.to(out_dt) for p in parts], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate log-amplitude ``log((P_chi f)(x))`` of shape ``[B]`` with exact nodal ``-inf``."""
        if x.ndim != 2 or x.shape[1] != self.n_sites:
            raise ValueError(f"expected x of shape [B, {self.n_sites}], got {tuple(x.shape)}")
        n = len(x)
        dev = x.device
        if n == 0:
            return torch.empty(0, dtype=torch.complex128, device=dev)

        b_step = self.batch_chunk_size if self.batch_chunk_size > 0 else n
        parts: list[torch.Tensor] = []
        for b0 in range(0, n, b_step):
            xb = x[b0 : b0 + b_step]
            shift = self._estimate_row_shift(xb)
            amp_s = self._projected_amp_batch(xb, shift)
            mag = amp_s.abs()
            nonzero = mag > 0
            safe_mag = torch.where(nonzero, mag, torch.ones_like(mag))
            log_abs = torch.where(
                nonzero, safe_mag.log() + shift.to(mag.dtype), torch.full_like(mag, -torch.inf)
            )
            if amp_s.is_complex():
                # Avoid atan2(0, 0) gradient NaN at exact cancellation nodes
                safe_re = torch.where(nonzero, amp_s.real, torch.ones_like(amp_s.real))
                safe_im = torch.where(nonzero, amp_s.imag, torch.zeros_like(amp_s.imag))
                phase = torch.where(nonzero, torch.atan2(safe_im, safe_re), torch.zeros_like(mag))
                parts.append(torch.complex(log_abs, phase))
            else:
                phase = torch.where(
                    nonzero & (amp_s < 0), torch.full_like(mag, torch.pi), torch.zeros_like(mag)
                )
                parts.append(torch.complex(log_abs, phase))
        return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]

    def deploy_digest(self) -> str:
        h = sha256()
        h.update(f"layout:{self.layout}|n_sites:{self.n_sites}|G:{self.group_size}".encode("utf-8"))
        h.update(_tensor_digest(self.permutations).encode("utf-8"))
        h.update(_tensor_digest(self.characters).encode("utf-8"))
        h.update(_module_digest(self.model).encode("utf-8"))
        return h.hexdigest()

    def to_state_dict_payload(self) -> dict[str, Any]:
        return {
            "format": "nqs_torch.SymmetryProjected.v1",
            "layout": self.layout,
            "n_sites": self.n_sites,
            "group_chunk_size": self.group_chunk_size,
            "batch_chunk_size": self.batch_chunk_size,
            "permutations": self.permutations.detach().cpu(),
            "characters": self.characters.detach().cpu(),
            "model_state_dict": {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                for k, v in self.model.state_dict().items()
            },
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
        model: nn.Module | Callable[[], nn.Module],
        space: Any = None,
        device: str | torch.device = "cpu",
        verify: bool = True,
    ) -> SymmetryProjected:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "nqs_torch.SymmetryProjected.v1":
            raise ValueError(f"unsupported SymmetryProjected format: {payload.get('format')!r}")
        dev = torch.device(device)
        mod = (
            model()
            if callable(model) and not isinstance(model, nn.Module)
            else copy.deepcopy(model)
        )
        assert isinstance(mod, nn.Module)
        mod.load_state_dict(payload["model_state_dict"], strict=True)
        mod = mod.to(dev)
        if space is not None and getattr(mod, "space", None) is not None:
            if not _same_space(space, mod.space):
                raise ValueError("loaded model Space does not match supplied Space")
        obj = cls(
            mod,
            permutations=payload["permutations"],
            characters=payload["characters"],
            layout=payload["layout"],
            space=space,
            group_chunk_size=payload.get("group_chunk_size") or None,
            batch_chunk_size=payload.get("batch_chunk_size") or None,
        ).to(dev)
        if verify and obj.deploy_digest() != payload.get("deploy_digest"):
            raise ValueError("SymmetryProjected deploy_digest mismatch on reload")
        return obj


__all__ = ["SymmetryProjected", "SymmetryLayout"]
