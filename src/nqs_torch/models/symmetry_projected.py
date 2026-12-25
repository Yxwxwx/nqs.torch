"""Finite-group 1D unitary symmetry projection wrapper for variational wavefunctions.

Implements coherent projection onto a 1D unitary irreducible representation ``chi`` of a
closed finite symmetry group ``G`` acting by site/orbital permutations, optional
per-orbital unitary phases, and optional spin-flip (for ``layout="sz"``):

    (P_chi f)(x) = (1 / |G|) sum_{g in G} conj(chi(g)) * s_g(y) * eta_g(y) * f(y),

where ``permutations[g, i] = p_g(i)`` maps old site ``i`` to new site ``p_g(i)``, so
``y = g^{-1} x`` satisfies ``y_i = F_g(x_{p_g(i)})`` (with ``F_g`` swapping ``1 <-> 2`` when
``spin_flips[g]`` is True), ``s_g(y)`` is the exact fermionic sign from both site permutation
and doubly-occupied spin-flip (``-1`` per doubly-occupied orbital under ``F``), and
``eta_g(y) = prod_i orbital_phases[g, i] ** n_i(y)``.

Supports:
  - ``layout="unsigned"``: ordinary site permutations / local phases (spins / bosons, ``s_g = +1``)
  - ``layout="sgf"``: spinless fermions (1 mode/site, local basis ``{0, 1}``)
  - ``layout="sz"``: spinful fermions (local basis ``0=empty, 1=up, 2=down, 3=up-down`` in
    mode order ``(0a, 0b, 1a, 1b, ...)``), including quantum chemistry orbital permutations,
    Abelian point-group orbital phases, and ``Sz=0`` spin-flip projection.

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


def _phase_key(row: np.ndarray, *, decimals: int = 8) -> tuple[tuple[int, int], ...]:
    """Quantized hashable key for a 1D complex/real phase vector."""
    scale = 10**decimals
    re = np.rint(np.real(row) * scale).astype(np.int64)
    im = np.rint(np.imag(row) * scale).astype(np.int64)
    return tuple(zip(re.tolist(), im.tolist()))


def _validate_group_and_characters(
    permutations: torch.Tensor,
    characters: torch.Tensor,
    *,
    orbital_phases: torch.Tensor | None = None,
    spin_flips: torch.Tensor | None = None,
    tol: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor | None, bool, torch.Tensor | None]:
    """Validate finite symmetry group closure, identity, inverses, and 1D unitary character."""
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

    phases_cpu: torch.Tensor | None = None
    phases_is_cplx = False
    if orbital_phases is not None:
        if orbital_phases.ndim != 2 or tuple(orbital_phases.shape) != (n_g, n_sites):
            raise ValueError(
                f"orbital_phases must have shape ({n_g}, {n_sites}), "
                f"got {tuple(orbital_phases.shape)}"
            )
        phases_is_cplx = bool(orbital_phases.is_complex())
        ph_dtype = torch.complex128 if phases_is_cplx else torch.float64
        phases_cpu = (
            orbital_phases.detach()
            .resolve_conj()
            .resolve_neg()
            .to(device="cpu", dtype=ph_dtype)
            .contiguous()
        )
        if not bool(torch.isfinite(phases_cpu.real).all()) or (
            phases_is_cplx and not bool(torch.isfinite(phases_cpu.imag).all())
        ):
            raise ValueError("orbital_phases must be finite")
        ph_mod_err = float((phases_cpu.abs() - 1.0).abs().max().item())
        if ph_mod_err > tol:
            raise ValueError(
                f"orbital_phases must have unit modulus (max | |eta|-1 | = {ph_mod_err:.3e})"
            )

    flips_cpu: torch.Tensor | None = None
    if spin_flips is not None:
        if spin_flips.ndim != 1 or int(spin_flips.shape[0]) != n_g:
            raise ValueError(
                f"spin_flips must be 1D of length |G|={n_g}, got shape {tuple(spin_flips.shape)}"
            )
        flips_cpu = spin_flips.detach().to(device="cpu", dtype=torch.bool).contiguous()

    # Check every permutation row is a bijection of 0..L-1 and every group element is unique
    expected_range = tuple(range(n_sites))
    perms_np = perms_cpu.numpy()
    chi_np = chi_cpu.numpy()
    phases_np = phases_cpu.numpy() if phases_cpu is not None else None
    flips_np = flips_cpu.numpy() if flips_cpu is not None else None

    ones_key = _phase_key(np.ones(n_sites, dtype=np.float64)) if phases_np is not None else None

    def _elem_key(perm_row: np.ndarray, flip_val: bool, phase_row: np.ndarray | None) -> tuple:
        p_t = tuple(int(v) for v in perm_row.tolist())
        if phase_row is None:
            return (p_t, bool(flip_val))
        return (p_t, bool(flip_val), _phase_key(phase_row))

    elem_to_idx: dict[tuple, int] = {}
    for g in range(n_g):
        row = tuple(int(v) for v in perms_np[g].tolist())
        if tuple(sorted(row)) != expected_range:
            raise ValueError(f"permutation row {g} is not a bijection of 0..{n_sites - 1}: {row}")
        f_g = bool(flips_np[g]) if flips_np is not None else False
        ph_g = phases_np[g] if phases_np is not None else None
        key = _elem_key(perms_np[g], f_g, ph_g)
        if key in elem_to_idx:
            raise ValueError(
                f"duplicate symmetry group element at indices {elem_to_idx[key]} and {g}"
            )
        elem_to_idx[key] = g

    id_key = (expected_range, False) if phases_np is None else (expected_range, False, ones_key)
    if id_key not in elem_to_idx:
        raise ValueError("symmetry group must contain the identity element")
    id_idx = elem_to_idx[id_key]
    if abs(complex(chi_np[id_idx]) - 1.0) > tol:
        raise ValueError(f"character of identity must be 1, got {chi_np[id_idx]}")

    # Check closure under monomial group composition:
    # (p_a, eta_a, f_a) o (p_b, eta_b, f_b) = (p_a o p_b, eta_a(p_b(.)) * eta_b(.), f_a ^ f_b)
    has_inv = [False] * n_g
    for a in range(n_g):
        pa = perms_np[a]
        ca = chi_np[a]
        fa = bool(flips_np[a]) if flips_np is not None else False
        pha = phases_np[a] if phases_np is not None else None
        for b in range(n_g):
            pb = perms_np[b]
            comp_p = pa[pb]
            comp_f = fa ^ (bool(flips_np[b]) if flips_np is not None else False)
            comp_ph = (
                (pha[pb] * phases_np[b]) if (pha is not None and phases_np is not None) else None
            )
            c_idx = elem_to_idx.get(_elem_key(comp_p, comp_f, comp_ph))
            if c_idx is None:
                raise ValueError(f"symmetry group is not closed under composition ({a} o {b})")
            if comp_ph is not None and phases_np is not None:
                ph_err = float(np.max(np.abs(phases_np[c_idx] - comp_ph)))
                if ph_err > tol:
                    raise ValueError(
                        f"orbital_phases violate group composition at ({a} o {b}): max err={ph_err:.3e}"
                    )
            if c_idx == id_idx:
                has_inv[a] = True
            err = abs(complex(chi_np[c_idx]) - complex(ca) * complex(chi_np[b]))
            if err > tol:
                raise ValueError(
                    f"characters violate 1D homomorphism at ({a}, {b}): "
                    f"|chi(ab) - chi(a)chi(b)| = {err:.3e}"
                )
    if not all(has_inv):
        raise ValueError("symmetry group is missing inverse elements")

    return perms_cpu, chi_cpu, is_cplx, phases_cpu, phases_is_cplx, flips_cpu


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
    specified 1D unitary character ``chi`` of a closed finite symmetry group acting via
    site/orbital permutations, optional per-orbital unitary phases, and optional spin-flip
    (``layout="sz"``).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        permutations: torch.Tensor | np.ndarray | Sequence[Sequence[int]] | None = None,
        characters: torch.Tensor | np.ndarray | Sequence[complex | float] | None = None,
        orbital_phases: torch.Tensor
        | np.ndarray
        | Sequence[Sequence[complex | float]]
        | None = None,
        spin_flips: torch.Tensor | np.ndarray | Sequence[bool | int] | None = None,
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

        resolved_space = space if space is not None else getattr(model, "space", None)

        phases_t: torch.Tensor | None = None
        if orbital_phases is not None:
            phases_t = torch.as_tensor(orbital_phases)
            if not phases_t.is_complex():
                phases_t = phases_t.to(torch.float64)
            else:
                phases_t = phases_t.to(torch.complex128)

        flips_t: torch.Tensor | None = None
        if spin_flips is not None:
            if layout != "sz":
                raise ValueError(f"spin_flips is only supported for layout='sz', got {layout!r}")
            flips_t = torch.as_tensor(spin_flips, dtype=torch.bool)

        if permutations is None:
            # Infer (|G|, L) from orbital_phases / spin_flips / space
            if phases_t is not None:
                if phases_t.ndim != 2:
                    raise ValueError(
                        f"orbital_phases must be 2D [|G|, L], got shape {tuple(phases_t.shape)}"
                    )
                inferred_g, inferred_l = int(phases_t.shape[0]), int(phases_t.shape[1])
            elif flips_t is not None:
                if flips_t.ndim != 1:
                    raise ValueError(
                        f"spin_flips must be 1D [|G|], got shape {tuple(flips_t.shape)}"
                    )
                if resolved_space is None:
                    raise ValueError(
                        "permutations is required when orbital_phases is None and space cannot be inferred"
                    )
                inferred_g = int(flips_t.shape[0])
                inferred_l = len(tuple(int(d) for d in resolved_space.dims))
            else:
                raise ValueError(
                    "must provide at least one of permutations, orbital_phases, or spin_flips"
                )
            perms_t = (
                torch.arange(inferred_l, dtype=torch.int64)
                .unsqueeze(0)
                .expand(inferred_g, -1)
                .clone()
            )
        else:
            perms_t = torch.as_tensor(permutations, dtype=torch.int64)

        if characters is None:
            chi_t = torch.ones(perms_t.shape[0], dtype=torch.float64)
        else:
            chi_t = torch.as_tensor(characters)
            if not chi_t.is_complex():
                chi_t = chi_t.to(torch.float64)
            else:
                chi_t = chi_t.to(torch.complex128)

        (
            perms_val,
            chi_val,
            chi_is_cplx,
            phases_val,
            phases_is_cplx,
            flips_val,
        ) = _validate_group_and_characters(
            perms_t, chi_t, orbital_phases=phases_t, spin_flips=flips_t
        )
        n_g, n_sites = int(perms_val.shape[0]), int(perms_val.shape[1])

        if resolved_space is not None:
            dims = tuple(int(d) for d in resolved_space.dims)
            if len(dims) != n_sites:
                raise ValueError(
                    f"symmetry group has {n_sites} sites, but Space has {len(dims)} sites"
                )
            if len(set(dims)) != 1:
                raise ValueError(f"SymmetryProjected requires uniform local dims, got {dims}")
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
        self._phases_is_complex = phases_is_cplx

        self.register_buffer("permutations", perms_val.to(dev))
        self.register_buffer("characters", chi_val.to(dev))
        self.register_buffer("characters_conj", chi_val.conj().to(dev))
        if phases_val is not None:
            self.register_buffer("orbital_phases", phases_val.to(dev))
        else:
            self.register_buffer("orbital_phases", None)
        if flips_val is not None:
            self.register_buffer("spin_flips", flips_val.to(dev))
        else:
            self.register_buffer("spin_flips", None)
        if layout in ("sgf", "sz"):
            self.register_buffer("inversion_matrices", _build_inversion_matrices(perms_val).to(dev))
        else:
            self.register_buffer("inversion_matrices", None)

    @classmethod
    def from_spin_flip(
        cls,
        model: nn.Module,
        *,
        parity: int = 1,
        n_sites: int | None = None,
        space: Any = None,
        group_chunk_size: int | None = None,
        batch_chunk_size: int | None = None,
    ) -> SymmetryProjected:
        """Project a spinful (``layout='sz'``) wavefunction onto ``Sz=0`` spin-flip parity.

        The spin-flip operator ``F`` swaps ``alpha <-> beta`` on every spatial orbital and
        contributes ``-1`` per doubly-occupied orbital, so an ``N_e``-electron state with
        total spin ``S`` and ``S_z = 0`` has eigenvalue ``(-1)^{N_e / 2 - S}``.
        """
        if parity not in (-1, 1):
            raise ValueError(f"parity must be +1 or -1, got {parity!r}")
        resolved_space = space if space is not None else getattr(model, "space", None)
        if n_sites is None:
            if resolved_space is None:
                raise ValueError("n_sites or space is required for from_spin_flip")
            n_sites = len(tuple(int(d) for d in resolved_space.dims))
        id_perm = torch.arange(int(n_sites), dtype=torch.int64)
        perms = torch.stack([id_perm, id_perm], dim=0)
        return cls(
            model,
            permutations=perms,
            characters=torch.tensor([1.0, float(parity)], dtype=torch.float64),
            spin_flips=torch.tensor([False, True], dtype=torch.bool),
            layout="sz",
            space=resolved_space,
            group_chunk_size=group_chunk_size,
            batch_chunk_size=batch_chunk_size,
        )

    @classmethod
    def from_abelian_irreps(
        cls,
        model: nn.Module,
        *,
        orbital_irreps: Sequence[int] | np.ndarray | torch.Tensor,
        target_irrep: int = 0,
        n_generators: int | None = None,
        layout: SymmetryLayout = "sz",
        space: Any = None,
        group_chunk_size: int | None = None,
        batch_chunk_size: int | None = None,
    ) -> SymmetryProjected:
        """Project onto an ``AbelianPG`` (XOR point group ``Z_2^k``) irrep sector.

        Accepts the same non-negative integer XOR irrep labels used by ``nqs_torch.hilbert.Q``
        (e.g., PySCF / block2 ``D2h`` 0..7, ``C2v`` 0..3, ``Ci/Cs/C2`` 0..1).
        """
        irreps = [int(v) for v in np.asarray(orbital_irreps, dtype=np.int64).reshape(-1).tolist()]
        if not irreps:
            raise ValueError("orbital_irreps must be non-empty")
        if any(v < 0 for v in irreps) or int(target_irrep) < 0:
            raise ValueError("AbelianPG irrep labels must be non-negative integers")
        max_label = max(max(irreps), int(target_irrep))
        min_gens = max(1, max_label.bit_length())
        k = min_gens if n_generators is None else int(n_generators)
        if k < min_gens:
            raise ValueError(
                f"n_generators={k} is too small to represent irrep label {max_label} (need >= {min_gens})"
            )
        n_g = 1 << k
        n_sites = len(irreps)
        phases = np.empty((n_g, n_sites), dtype=np.float64)
        chars = np.empty((n_g,), dtype=np.float64)
        tgt = int(target_irrep)
        for g in range(n_g):
            chars[g] = -1.0 if (g & tgt).bit_count() & 1 else 1.0
            for i, ir in enumerate(irreps):
                phases[g, i] = -1.0 if (g & ir).bit_count() & 1 else 1.0
        return cls(
            model,
            orbital_phases=torch.from_numpy(phases),
            characters=torch.from_numpy(chars),
            layout=layout,
            space=space,
            group_chunk_size=group_chunk_size,
            batch_chunk_size=batch_chunk_size,
        )

    @property
    def real_amplitudes(self) -> bool:
        if self._chi_is_complex or self._phases_is_complex:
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

    def _apply_spin_flips(
        self, y: torch.Tensor, g_start: int, g_end: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply spin-flip ``1 <-> 2`` and return doubly-occupied sign ``(-1)^{N_d}`` of shape ``[K, B]``."""
        if self.spin_flips is None:
            return y, None
        flips = self.spin_flips[g_start:g_end].to(device=y.device)  # [K]
        if not bool(flips.any()):
            return y, None
        fmask = flips[:, None, None]  # [K, 1, 1]
        y_flipped = torch.where(
            y == 1, torch.full_like(y, 2), torch.where(y == 2, torch.full_like(y, 1), y)
        )
        y_out = torch.where(fmask, y_flipped, y)
        n_doubly = (y == 3).sum(dim=-1)  # [K, B]
        flip_sign = torch.where(
            flips[:, None] & ((n_doubly & 1) == 1),
            torch.full(n_doubly.shape, -1.0, dtype=torch.float64, device=y.device),
            torch.ones(n_doubly.shape, dtype=torch.float64, device=y.device),
        )
        return y_out, flip_sign

    def _orbital_phase_factors(
        self, y: torch.Tensor, g_start: int, g_end: int
    ) -> torch.Tensor | None:
        """Compute ``prod_i eta_g(i)^{n_i(y)}`` of shape ``[K, B]`` for chunk ``[g_start:g_end]``."""
        if self.orbital_phases is None:
            return None
        ph = self.orbital_phases[g_start:g_end].to(device=y.device)  # [K, L]
        if self.layout == "sgf":
            occ = (y == 1).to(torch.int64)
        elif self.layout == "sz":
            occ = ((y == 1) | (y == 2)).to(torch.int64) + 2 * (y == 3).to(torch.int64)
        else:
            occ = y.to(torch.int64)
        # ph[:, None, :] ** occ -> [K, B, L], then product over sites
        return torch.pow(ph[:, None, :], occ).prod(dim=-1)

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
            # y_perm[k, b, i] = x[b, p_chunk[k, i]] -> shape [K, B, L]
            y_perm = x[:, p_chunk].permute(1, 0, 2).contiguous()
            y, flip_signs = self._apply_spin_flips(y_perm, g0, g1)
            y_flat = y.reshape(k * n, self.n_sites)
            s_flat = shift.unsqueeze(0).expand(k, n).reshape(k * n)
            vals = self._eval_model_amp(y_flat, s_flat).reshape(k, n)

            weights = chi_conj[g0:g1][:, None]  # [K, 1]
            signs = self._fermion_signs(y_perm, g0, g1)
            if signs is not None:
                weights = weights * signs.to(weights.dtype)
            if flip_signs is not None:
                weights = weights * flip_signs.to(weights.dtype)
            phase_fac = self._orbital_phase_factors(y_perm, g0, g1)
            if phase_fac is not None:
                wdtype = torch.promote_types(weights.dtype, phase_fac.dtype)
                weights = weights.to(wdtype) * phase_fac.to(wdtype)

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
                y_perm = x[:, perms[g0:g1]].permute(1, 0, 2).contiguous()
                y, _ = self._apply_spin_flips(y_perm, g0, g1)
                logs = self.model(y.reshape(k * n, self.n_sites)).reshape(k, n)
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
            out_dt = (
                torch.complex128
                if (self._chi_is_complex or self._phases_is_complex)
                else torch.float64
            )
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
        if self.orbital_phases is not None:
            h.update(b"orbital_phases:")
            h.update(_tensor_digest(self.orbital_phases).encode("utf-8"))
        if self.spin_flips is not None:
            h.update(b"spin_flips:")
            h.update(_tensor_digest(self.spin_flips).encode("utf-8"))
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
            "orbital_phases": (
                self.orbital_phases.detach().cpu() if self.orbital_phases is not None else None
            ),
            "spin_flips": self.spin_flips.detach().cpu() if self.spin_flips is not None else None,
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
            orbital_phases=payload.get("orbital_phases"),
            spin_flips=payload.get("spin_flips"),
            layout=payload["layout"],
            space=space,
            group_chunk_size=payload.get("group_chunk_size") or None,
            batch_chunk_size=payload.get("batch_chunk_size") or None,
        ).to(dev)
        if verify and obj.deploy_digest() != payload.get("deploy_digest"):
            raise ValueError("SymmetryProjected deploy_digest mismatch on reload")
        return obj


__all__ = ["SymmetryProjected", "SymmetryLayout"]
