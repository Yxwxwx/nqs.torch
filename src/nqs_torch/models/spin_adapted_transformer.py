"""Autoregressive spatial occupations with a coherent, normalized fixed-spin tail."""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from operator import index

import torch
from torch import Tensor, nn

from nqs_torch._module_guards import has_plain_tree
from nqs_torch._wavefunction import _require, frozen_scale, scale_amplitude
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import pack_ids, unique_word_indices
from nqs_torch.wavefunction import SpatialOrder, _DrawRows, _ScaledBasis, _SplitRows

from ._ops._occupation import check_shape
from .autoregressive import _normalized
from .spin._coupled_basis import SpatialOccupations, coupled_basis
from .transformer import Transformer


class SpinAdaptedTransformer(nn.Module):
    """Normalized complex determinant amplitudes at fixed N, S and M.

    A causal decoder models the ternary occupancy of each spatial orbital. Its
    last hidden state gives complex coefficients in an orthonormal spin basis.
    Use an AutoregressiveSampler to draw complete determinants. The spatial
    decoder's conditionals are internal and do not condition on physical spins.
    An optional spatial_prior mixes in a second normalized distribution with
    equal probability for each legal next occupation at every prefix.
    """

    spin_adapted: bool = True
    amplitude_supports_row_scale = True
    sample_log_reuse = True
    _coupling: torch.Tensor
    _spins: torch.Tensor
    _blocks: torch.Tensor
    _rank: torch.Tensor
    _witness: torch.Tensor

    def __init__(
        self,
        space: Space,
        *,
        two_s: int,
        two_sz: int | None = None,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int | None = None,
        tail_hidden: int = 64,
        spatial_prior: float = 0.0,
        memory_budget_bytes: int = 256 << 20,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device | None = None,
        execution: str = "auto",
    ) -> None:
        super().__init__()
        bits, electrons, m = space.fermion_layout
        if bits != 2 or m is None or (two_sz is not None and index(two_sz) != m):
            raise ValueError("expected a spatial SZ space with fixed N and matching two_sz")
        self.space: Space = space
        self.two_s: int = index(two_s)
        self.two_sz: int = m
        self.spatial_prior: float = float(spatial_prior)
        if not 0 <= self.spatial_prior < 1:
            raise ValueError("spatial_prior must be in [0, 1)")
        nmax = min(electrons, 2 * len(space.dims) - electrons)
        if not abs(m) <= self.two_s <= nmax or (self.two_s - m) % 2:
            raise ValueError("two_s is incompatible with N or two_sz")
        self.tail_hidden: int = index(tail_hidden)
        if self.tail_hidden < 1:
            raise ValueError("tail_hidden must be positive")
        budget = index(memory_budget_bytes)
        singles = range(self.two_s, nmax + 1, 2)
        self.paths: dict[int, tuple[tuple[int, ...], ...]]
        arrays, self.paths, self._table_hash = coupled_basis(singles, self.two_s, m, budget // 2)
        self._max_spin_rows = int(arrays[2][:, 1].max())
        occupations = SpatialOccupations(space, m, singles, budget // 2)
        for name, tensor in zip(("_coupling", "_spins", "_blocks", "_rank"), arrays, strict=True):
            self.register_buffer(name, tensor.to(device=device), persistent=False)
        # Forbidden spin blocks have zero amplitude. Evaluate the decoder on a legal prefix there.
        witness = []
        node = 0
        for table in occupations.prefix_constraint.tables("cpu"):
            token = int((table[node] >= 0).long().argmax())
            node = int(table[node, token])
            witness.append(token)
        self.register_buffer("_witness", torch.tensor(witness, device=device), persistent=False)
        self.spatial: Transformer[SpatialOccupations] = Transformer(
            occupations,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dim_feedforward=4 * d_model if dim_feedforward is None else dim_feedforward,
            complex_phase=False,
            device=device,
            dtype=dtype,
            execution=execution,
        )
        self.spatial.amplitude_model.position = nn.Embedding(
            len(space.dims) + 1, d_model, device=device, dtype=dtype
        )
        self.tail: nn.Sequential = nn.Sequential(
            nn.Linear(d_model, tail_hidden, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(tail_hidden, 2 * self._coupling.shape[1], device=device, dtype=dtype),
        )

    def checkpoint_identity(self) -> dict[str, object]:
        return dict(
            two_s=self.two_s,
            two_sz=self.two_sz,
            basis="left-to-right/alpha-first/Condon-Shortley/v1",
            table_sha256=self._table_hash,
            heads=self.spatial.amplitude_model.heads,
            **({"spatial_prior": self.spatial_prior} if self.spatial_prior else {}),
        )

    def packed_spatial_order(self) -> SpatialOrder | None:
        if type(self) is SpinAdaptedTransformer:
            parity = None
            if self.two_sz == 0 and self.spatial.execution == "auto":
                electrons = self.space.fermion_layout[1]
                parity = ((electrons + self.two_s) // 2) & 1
            return SpatialOrder(flip_parity=parity, prefix_first=self.spatial.execution == "auto")
        return None

    def _memory_forward_workspace(self, sites):
        return self.spatial._memory_forward_workspace(sites + 1) + 8 * (
            16 * sites + 12 * self._coupling.shape[1] + 4 * self.tail_hidden
        )

    def _readout(self, a):
        legal = self.spatial._masks(a)
        logits, last = self.spatial._spatial_readout(self.spatial._tokens(a), legal)
        lp = _normalized(logits, legal).gather(2, a.unsqueeze(-1)).sum((1, 2))
        if self.spatial_prior:
            prior = -legal.sum(-1).to(lp.dtype).log().sum(-1)
            lp = torch.logaddexp(
                lp + math.log1p(-self.spatial_prior), prior + math.log(self.spatial_prior)
            )
        return 0.5 * lp, self.tail(last).unflatten(1, (-1, 2))

    @staticmethod
    def _unit_spin(z):
        peak = z.detach().abs().amax((1, 2), keepdim=True)
        _require(((peak > 0) & peak.isfinite()).all(), "zero or nonfinite spin coefficient norm")
        z = z / peak
        return torch.view_as_complex(z / torch.linalg.vector_norm(z, dim=(1, 2), keepdim=True))

    def _decode(self, a):
        """Return log spatial amplitude and unit-norm complex spin coefficients."""
        singles = (a == 1).sum(1)
        lp, z = self._readout(a)
        valid = torch.arange(z.shape[1], device=a.device) < self._blocks[singles, 2, None]
        return lp, self._unit_spin(z.masked_fill(~valid[..., None], 0))

    def _rows(self, x):
        check_shape(x, len(self.space.dims))
        _require(self.space.contains(x, execution="torch").all(), "invalid physical occupation")
        a = (x & 1) + (x >> 1)
        singles = a == 1
        n = singles.sum(1)
        remaining = n[:, None] - singles.cumsum(1)
        alpha = (n[:, None] + self.two_sz) // 2 - (x == 1).cumsum(1)
        rank = (self._rank[remaining, alpha] * (x == 2)).sum(1)
        active = n >= self.two_s
        row = torch.where(active, self._blocks[n, 0] + rank, 0)
        if self.two_s > 1:
            a = torch.where(active[:, None], a, self._witness)
        a, inverse = self._group_spatial(a)
        return a, inverse, row, active

    def _group_spatial(self, a):
        inverse = None
        if (
            self.spatial.execution == "auto"
            and len(a) > 1
            and not torch._C._are_functorch_transforms_active()
        ):
            # Low-first packing of reversed occupations makes adjacent prefixes contiguous.
            keys = a.flip(1) if a.is_cuda and not torch.is_grad_enabled() else a
            first, inverse = unique_word_indices(pack_ids(keys, 2).T)
            a = a[first]
        return a, inverse

    def _active_blocks(self, singles):
        for n, (start, size, dim) in enumerate(self._blocks.tolist()):
            if size:
                idx = (singles == n).nonzero().flatten()
                if len(idx):
                    yield idx, start, size, dim

    def _parts(self, x, cache=None):
        key = (id(self.space), self.two_s, self.spatial.execution)
        if cache is None:
            rows = self._rows(x)
        else:
            if key not in cache:
                cache[key] = self._rows(x)
            rows = cache[key]
        a, inverse, row, active = rows
        if (
            x.device.type == "cpu"
            and inverse is not None
            and not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level < 0
            and self._coupling.shape[1] * len(x) >= 1 << 18
        ):
            # Avoid padding every physical row to the largest possible spin block.
            logabs, z = self._readout(a)
            singles = (a == 1).sum(1)[inverse]
            spin = torch.view_as_complex(z).new_empty(len(row))
            for idx, _, _, dim in self._active_blocks(singles):
                c = self._unit_spin(z[inverse[idx], :dim])
                spin[idx] = (self._coupling[row[idx], :dim] * c).sum(1)
            return logabs[inverse], spin.masked_fill(~active, 0)
        logabs, c = self._decode(a)
        if inverse is not None:
            logabs, c = logabs[inverse], c[inverse]
        spin = (self._coupling[row] * c).sum(1)
        return logabs, spin.masked_fill(~active, 0)

    def amplitude(self, x: Tensor, *, log_scale: float | torch.Tensor = 0.0) -> Tensor:
        """Preserve the derivative of a vanishing spin component."""
        logabs, spin = self._parts(x)
        value = scale_amplitude(spin, logabs - frozen_scale(log_scale, x.device))
        _require(
            (value.isfinite() & ((spin == 0) | (value != 0))).all(),
            "scaled spin amplitude overflow or underflow",
        )
        return value

    def scaled_amplitude_basis(self, x: Tensor, *, log_scale: Tensor) -> _ScaledBasis | None:
        """Use all spin coefficients of a spatial occupation only when fewer than its rows."""
        if (
            type(self) is not SpinAdaptedTransformer
            or self.spatial.execution != "auto"
            or next(self.parameters()).dtype != torch.float64
            or self._coupling.shape[1] > len(x)
        ):
            return None
        a, inv, row, active = self._rows(x)
        if inv is None:
            return None
        count = inv.new_zeros(len(a)).scatter_add_(0, inv, torch.ones_like(inv))
        dim = self._blocks[(a == 1).sum(1), 2]
        size = torch.minimum(count, dim)
        rank = int(size.sum())
        if rank >= len(x) or not bool(active.all()):
            return None

        # Mix physical amplitudes of small groups and individual CSFs of large groups.
        order = inv.argsort()
        pos = torch.arange(len(x), device=x.device) - (count.cumsum(0) - count)[inv[order]]
        take = pos < size[inv[order]]
        selected = order[take]
        group = inv[selected]
        large = count > dim
        cols = torch.arange(self._coupling.shape[1], device=x.device)
        weights = torch.where(
            large[group, None], (pos[take, None] == cols), self._coupling[row[selected]]
        )
        scale = frozen_scale(log_scale, x.device).expand(len(x))
        ref = scale.new_full(count.shape, torch.inf).scatter_reduce_(0, inv, scale, "amin")
        shift = torch.where(large[group], ref[group], scale[selected])
        # A common gauge keeps reconstruction factors bounded. Avoid underflow at extreme gauges.
        idx = torch.where(large[inv])[0]
        delta = ref[inv[idx]] - scale[idx]
        if not bool((delta > math.log(torch.finfo(scale.dtype).eps)).all()):
            return None
        matrix = scale.new_zeros(len(x), rank)
        matrix[selected, torch.arange(rank, device=x.device)] = 1
        valid = cols < dim[inv[idx], None]
        target = (size.cumsum(0) - size)[inv[idx], None] + cols
        matrix[idx[:, None].expand_as(valid)[valid], target[valid]] = (
            self._coupling[row[idx]] * delta.exp()[:, None]
        )[valid]
        spatial = a[group]

        def values(module, ids):
            lp, c = module._decode(spatial.index_select(0, ids))
            spin = (c * weights.index_select(0, ids)).sum(1)
            return scale_amplitude(spin, lp - shift.index_select(0, ids))

        return matrix, values

    def forward(self, x: Tensor) -> Tensor:
        return self.shared_log_values(x, cache=None)

    def shared_log_values(
        self, x: Tensor, *, cache: MutableMapping[object, object] | None
    ) -> Tensor:
        logabs, spin = self._parts(x, cache)
        return torch.complex(logabs + spin.abs().log(), spin.angle())

    def log_born_normalizer(self, *, space: Space, device: str | torch.device) -> Tensor:
        if space is not self.space:
            raise ValueError("model and sampler must share the physical space")
        return torch.zeros((), device=device, dtype=torch.float64)

    def _mix_spatial(self, a, counts, split, budget):
        # Thin the decoder draws independently, even when a leaf carries many samples.
        choice = torch.tensor(
            [math.log1p(-self.spatial_prior), math.log(self.spatial_prior)],
            dtype=torch.float64,
            device=a.device,
        )
        parent, which, mass = split(choice.expand(len(a), 2), counts)
        replace = which.bool()
        indices = parent[replace]
        if not len(indices):
            return a, counts
        n = len(indices) if mass is None else 1
        draws = None if mass is None else mass[replace].sum().view(1)
        prefix = a.new_empty((n, 0))
        constraint = self.spatial.constraint
        node = constraint.initial(n, device=a.device)
        for table in constraint.tables(a.device):
            # A count-tree prefix can branch into three children.
            if 4 * a.nbytes + 3 * len(node) * (256 + 32 * a.shape[1]) > budget:
                raise MemoryError("spatial prior prefix expansion exceeds the sampling budget")
            transitions = table[node]
            valid = (transitions >= 0).to(torch.float64)
            logp = (valid / valid.sum(1, keepdim=True)).log()
            i, token, draws = split(logp, draws)
            prefix = torch.cat((prefix[i], token[:, None]), 1)
            node = transitions[i, token]
        if mass is None:
            return a.index_copy(0, indices, prefix), None
        assert draws is not None
        merged, inverse = torch.unique(
            torch.cat((a[parent[~replace]], prefix)), dim=0, return_inverse=True
        )
        total = a.new_zeros(len(merged)).index_add_(0, inverse, torch.cat((mass[~replace], draws)))
        return merged, total

    def _project_blocks(self, singles, c):
        """Share the CPU coupling matrix among all strings with the same seniority."""
        spin = c.new_zeros((len(c), self._max_spin_rows))
        for idx, start, size, dim in self._active_blocks(singles):
            basis = self._coupling[start : start + size, :dim]
            values = basis @ torch.view_as_real(c[idx, :dim])
            spin[idx, :size] = torch.view_as_complex(values)
        return spin

    def sample_physical_rows(
        self, *, draw: _DrawRows, split: _SplitRows, chunk_size: int, memory_budget_bytes: int
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Draw spatial strings, then sample coherent spin projections within each block."""
        a, counts = draw(self.spatial)
        if self.spatial_prior:
            a, counts = self._mix_spatial(a, counts, split, memory_budget_bytes)
        # Bound one tail tile including the gathered spin matrices and live spatial leaves.
        max_rows = self._max_spin_rows
        per_row = self._memory_forward_workspace(a.shape[1]) + max_rows * 64
        gather = max_rows * 8 * self._coupling.shape[1]
        available = memory_budget_bytes - a.nbytes
        grouped = a.device.type == "cpu" and (gather > per_row or available < per_row + gather)
        # Keep existing RNG tile boundaries whenever a dense tile was feasible.
        tile = min(chunk_size, available // (per_row + gather))
        if tile < 1 and grouped:
            tile = min(chunk_size, available // per_row)
        if tile < 1:
            raise MemoryError("one spin decoding tile exceeds the sampling budget")
        samples, logs, masses = [], [], []
        for start in range(0, len(a), tile):
            block = a[start : start + tile]
            inverse = None
            if (
                counts is None
                and block.is_cuda
                and type(self) is SpinAdaptedTransformer
                and len(block) >= 256
                and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled()
                and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing()
                and self._coupling.dtype == torch.float64
                and has_plain_tree(self)
            ):
                block, inverse = self._group_spatial(block)
            lp, c = self._decode(block)
            singles = (block == 1).sum(1)
            offset, size, _ = self._blocks[singles].unbind(1)
            if grouped:
                spin = self._project_blocks(singles, c)
            else:
                col = torch.arange(max_rows, device=a.device)
                ids = offset[:, None] + col
                basis = self._coupling[ids.clamp_max(len(self._coupling) - 1)]
                spin = torch.view_as_complex(torch.bmm(basis, torch.view_as_real(c))).masked_fill(
                    col >= size[:, None], 0
                )
            logits = 2 * spin.abs().log()
            if inverse is not None:
                # Restore the original IID order before drawing a spin for every physical row.
                logits = logits[inverse]
            i, j, mass = split(logits, None if counts is None else counts[start : start + tile])
            if inverse is not None:
                i = inverse[i]
            bits = self._spins[offset[i] + j]
            spatial = block[i]
            single = spatial == 1
            ids = (single.cumsum(1) - 1).clamp_min(0)
            samples.append(torch.where(single, bits.gather(1, ids), 3 * (spatial // 2)))
            selected = spin[i, j]
            logs.append(torch.complex(lp[i] + selected.abs().log(), selected.angle()))
            if mass is not None:
                masses.append(mass)
        return torch.cat(samples), torch.cat(logs), torch.cat(masses) if masses else None
