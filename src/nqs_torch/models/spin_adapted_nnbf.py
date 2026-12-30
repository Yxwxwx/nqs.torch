"""Second-quantized spin-adapted backflow in the common spatial-orbital SZ basis."""

from collections.abc import Iterable, MutableMapping
from math import isfinite
from operator import index
from typing import NotRequired, SupportsIndex, TypedDict

import torch
from torch import nn

from nqs_torch._backend import nvidia_arch
from nqs_torch._dispatch import (
    use_nvidia_triton,
    use_spin_support_filter,
    use_warp_slogdet_shape,
    validate_execution,
)
from nqs_torch._module_guards import has_plain_tree
from nqs_torch._wavefunction import frozen_scale
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import spin_exchange_invariant, unique_word_indices
from nqs_torch.memory import _inference_budget
from nqs_torch.wavefunction import FactorLayout, SpatialOrder

from ._ops._determinant import tile_capacity
from ._ops._occupation import check_shape, hole_phase, occupied_rows
from ._ops._spatial_factors import spatial_forward, spatial_layout
from ._ops._spin_slater import (
    grouped_spin_capacity,
    grouped_spin_inference,
    grouped_spin_row_tile,
    indexed_spin_slater,
    spin_slater,
)
from .spin import (
    Couple,
    Spin,
    SpinExpansion,
    prepare_spin_expansion,
    projected_loss,
    verify_expansion,
)
from .spin._cg_tree import _TreeData, tree_data, validate_tree


def _backbone(sites, columns, hidden_sizes, dtype, device, n_orbital_sets=1):
    out_shape = (sites, columns) if n_orbital_sets == 1 else (n_orbital_sets, sites, columns)
    widths = (3 * sites, *map(index, hidden_sizes), n_orbital_sets * sites * columns)
    if min(widths[:-1]) < 1:
        raise ValueError("hidden sizes must be positive")
    if not columns:
        return None
    layers = [nn.Embedding(3, 3, dtype=dtype, device=device), nn.Flatten()]
    for left, right in zip(widths, widths[1:-1]):
        layers.extend((nn.Linear(left, right, dtype=dtype, device=device), nn.SiLU()))
    layers.append(nn.Linear(widths[-2], widths[-1], dtype=dtype, device=device))
    module = nn.Sequential(*layers, nn.Unflatten(-1, out_shape))
    object.__setattr__(module, "real_orbitals", True)
    object.__setattr__(module, "rowwise_occupations", True)
    return module


class _SpinIdentity(TypedDict):
    version: int
    order: str
    tree: _TreeData
    decomposition: str
    representation: str
    two_s: int
    two_sz: int
    two_sz_effective: int
    effective_particles: int
    sites: int
    core_pairs: int
    n_orbital_sets: NotRequired[int]


class _SpinState(TypedDict):
    identity: _SpinIdentity
    spin_loss: float
    fingerprint: str


class SpinAdaptedNNBF(nn.Module):
    """Spatial backflow combined with a fixed, exact or fitted CG spin function.

    ``decomposition="spin_quadrature"`` gives exact real products at M=±S for
    two symmetric blocks and at every M for their minimum allowed total spin.
    The default coupling tree supports all projections. Use ``"fourier"`` for
    arbitrary trees.

    A user backbone accepts int64 total occupations [B,K] and returns real or
    complex spatial orbitals [B,K,columns] (when ``n_orbital_sets=1``) or
    [B,D,K,columns] (for arbitrary ``n_orbital_sets=D >= 1``). All D orbital sets
    share the same fixed spin function while preserving signs, complex phases,
    cancellations, and determinant polynomial node derivatives.

    A deterministic backbone with batch-independent forward results and no
    forward side effects may declare ``rowwise_occupations = True``. Inference
    may then evaluate repeated total occupations once per tile.
    """

    _spin_factors: torch.Tensor
    _spin_weights: torch.Tensor
    _spin_factors_imag: torch.Tensor | None
    _spin_weights_imag: torch.Tensor | None
    _modes: torch.Tensor
    _columns: torch.Tensor
    _core_spin: torch.Tensor
    _representatives: torch.Tensor | None
    _multiplicities: torch.Tensor | None

    amplitude_supports_row_scale = True

    def __init__(
        self,
        space: Space,
        *,
        two_s: SupportsIndex,
        two_sz: SupportsIndex | None = None,
        hidden_sizes: Iterable[int] = (128,),
        n_orbital_sets: SupportsIndex = 1,
        backbone: nn.Module | None = None,
        spin_tree: Spin | Couple | None = None,
        decomposition: str = "fourier",
        spin_tol: float = 1e-7,
        spin_rank: SupportsIndex | None = None,
        max_spin_rank: SupportsIndex = 128,
        max_spin_terms: SupportsIndex = 4096,
        spin_seed: SupportsIndex = 0,
        representation: str = "auto",
        n_core_pairs: SupportsIndex = 0,
        spin_expansion: SpinExpansion | None = None,
        determinant_chunk_size: SupportsIndex | None = None,
        memory_budget_bytes: SupportsIndex | None = None,
        execution: str = "auto",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        validate_execution(execution)
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("SpinAdaptedNNBF uses real float32 or float64 parameters")
        bits, electrons, ms2 = space.fermion_layout
        if bits != 2 or ms2 is None:
            raise ValueError(
                "SpinAdaptedNNBF requires canonical SZ with fixed particle number and two_sz"
            )
        if two_sz is not None and index(two_sz) != ms2:
            raise ValueError("two_sz must match the space projection")
        two_s = index(two_s)
        n_sets = index(n_orbital_sets)
        if n_sets < 1:
            raise ValueError("n_orbital_sets must be positive")
        sites = len(space.dims)
        holes = 2 * sites - electrons
        if not abs(ms2) <= two_s <= min(electrons, holes) or (electrons - two_s) % 2:
            raise ValueError("two_s is incompatible with the electron count and projection")
        if not spin_exchange_invariant(space):
            raise ValueError("the fixed charge sector must be invariant under spin exchange")

        if representation == "auto":
            representation = "hole" if holes < electrons else "electron"
        if representation not in ("electron", "hole"):
            raise ValueError("representation must be 'auto', 'electron' or 'hole'")
        effective, projection = (holes, -ms2) if representation == "hole" else (electrons, ms2)
        pairs = index(n_core_pairs)
        if not 0 <= 2 * pairs <= effective:
            raise ValueError("core pairs must fit within the effective particle count")
        active = effective - 2 * pairs
        if spin_expansion is not None:
            if not isinstance(spin_expansion, SpinExpansion):
                raise TypeError("spin_expansion must be a SpinExpansion")
            if spin_tree is None:
                spin_tree = spin_expansion.tree
        tree = validate_tree(active, two_s, projection, spin_tree)
        budget = 256 << 20 if memory_budget_bytes is None else index(memory_budget_bytes)
        rank_cap, term_cap = map(index, (max_spin_rank, max_spin_terms))
        if determinant_chunk_size is not None and index(determinant_chunk_size) < 1:
            raise ValueError("determinant_chunk_size must be positive")
        if spin_expansion is None:
            spin_expansion = prepare_spin_expansion(
                active,
                two_s=two_s,
                two_sz=projection,
                spin_tree=tree,
                decomposition=decomposition,
                spin_tol=spin_tol,
                spin_rank=spin_rank,
                max_spin_rank=rank_cap,
                max_spin_terms=term_cap,
                spin_seed=spin_seed,
                representation=representation,
                memory_budget_bytes=budget,
            )
        elif spin_rank is not None and (
            decomposition != "projected_cp" or index(spin_rank) != len(spin_expansion.coefficients)
        ):
            raise ValueError("spin_rank does not match the imported projected CP plan")
        factors, weights, loss, partners = verify_expansion(
            spin_expansion,
            tree,
            projection,
            decomposition,
            representation,
            spin_tol,
            rank_cap,
            term_cap,
            budget,
        )
        if decomposition == "projected_cp" and (
            factors.real.dtype != dtype or weights.real.dtype != dtype
        ):
            complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
            factors, weights = (
                tensor.to(complex_dtype if tensor.is_complex() else dtype)
                for tensor in (factors, weights)
            )
            loss = projected_loss(tree, projection, factors.numpy(), weights.numpy())
            if loss > spin_tol:
                raise ValueError(
                    f"projected CP loss {loss:.6g} at model precision exceeds spin_tol"
                )
        self._n_orbital_sets = n_sets
        self._identity: _SpinIdentity = {
            "version": spin_expansion.version,
            "order": spin_expansion.order,
            "tree": tree_data(tree),
            "decomposition": decomposition,
            "representation": representation,
            "two_s": two_s,
            "two_sz": ms2,
            "two_sz_effective": projection,
            "effective_particles": effective,
            "sites": sites,
            "core_pairs": pairs,
        }
        if n_sets > 1:
            self._identity["n_orbital_sets"] = n_sets
        self._spin_loss = loss
        self._spin_tree = tree
        self._operator_budget = budget
        self._adaptive_operator_budget = memory_budget_bytes is None
        self._term_cap = (
            len(weights) if determinant_chunk_size is None else index(determinant_chunk_size)
        )
        self.execution: str = execution
        self.backbone: nn.Module | None = (
            _backbone(sites, effective - pairs, hidden_sizes, dtype, device, n_orbital_sets=n_sets)
            if backbone is None
            else backbone
        )
        if self.backbone is not None:
            if not isinstance(self.backbone, nn.Module):
                raise TypeError("backbone must be an nn.Module")
            if any(not p.is_floating_point() for p in self.backbone.parameters()):
                raise TypeError("backbone parameters must be real floating-point tensors")
            if backbone is not None and device is not None:
                self.backbone.to(device=device)
        self.register_buffer(
            "_spin_factors", factors.real.to(device=device, dtype=dtype).contiguous().clone()
        )
        self.register_buffer(
            "_spin_weights", weights.real.to(device=device, dtype=dtype).contiguous().clone()
        )
        complex_plan = factors.is_complex() or weights.is_complex()
        for name, tensor in (("_spin_factors_imag", factors), ("_spin_weights_imag", weights)):
            imag = tensor.imag if tensor.is_complex() else torch.zeros_like(tensor)
            self.register_buffer(
                name,
                imag.to(device=device, dtype=dtype).contiguous().clone() if complex_plan else None,
            )
        self.register_buffer("_modes", torch.arange(2 * sites, device=device), persistent=False)
        columns = torch.arange(effective - pairs, device=device)
        self.register_buffer(
            "_columns",
            torch.cat((columns[:active], columns[active:].repeat_interleave(2))),
            persistent=False,
        )
        self.register_buffer(
            "_core_spin",
            torch.eye(2, dtype=dtype, device=device).repeat(pairs, 1),
            persistent=False,
        )
        # Canonical Fourier pairs have conjugate factors and weights. For real
        # spatial orbitals the pair contributes twice the real part of one term.
        representatives = multiplicities = None
        if complex_plan and partners is not None:
            partners = torch.from_numpy(partners)
            terms = torch.arange(len(weights))
            representatives = terms[terms <= partners]
            multiplicities = 1 + (representatives != partners[representatives]).to(dtype)
            representatives, multiplicities = (
                tensor.to(device=device) for tensor in (representatives, multiplicities)
            )
        self.register_buffer("_representatives", representatives, persistent=False)
        self.register_buffer("_multiplicities", multiplicities, persistent=False)

    @property
    def real_amplitudes(self) -> bool:
        real_orbitals = (
            self.backbone is None or getattr(self.backbone, "real_orbitals", False) is True
        )
        return real_orbitals and (
            self._identity["decomposition"] == "fourier" or self._spin_weights_imag is None
        )

    def packed_spatial_order(self) -> SpatialOrder | None:
        """Group identical spatial charges of a row-independent backbone."""
        if (
            type(self) is not SpinAdaptedNNBF
            or self.execution != "auto"
            or getattr(self.backbone, "rowwise_occupations", False) is not True
        ):
            return None
        parity = None
        if self._spin_reversal and self.real_amplitudes:
            beta = self.n_effective_electrons // 2
            if self.representation == "hole":
                beta = self._identity["sites"] - beta
            parity = (beta + self.two_s // 2) & 1
        return SpatialOrder(parity)

    def _memory_ordered_workspace(self, sites):
        """Per-row live storage in a plain ordered FP64 forward, excluding operator scratch."""
        net = self.backbone
        if (
            not self.reusable_signed_logs()
            or type(net) is not nn.Sequential
            or len(self._core_spin)
            or not len(net)
            or type(embedding := net[0]) is not nn.Embedding
        ):
            return 0
        # Decoded inputs, modes, occupations, maps, phase and embedding can overlap.
        width = (8 + embedding.embedding_dim) * sites + 16
        for layer in tuple(net)[1:]:
            if type(layer) is nn.Linear:
                width += 3 * layer.out_features
            elif type(layer) not in (nn.Flatten, nn.Unflatten, nn.SiLU):
                return 0
        return 8 * width

    def reusable_signed_logs(self) -> bool:
        """The real determinant sum and forward use the same signed log magnitude."""
        return (
            type(self) is SpinAdaptedNNBF
            and self.execution == "auto"
            and self.real_amplitudes
            and self._spin_weights.dtype == torch.float64
            and getattr(self.backbone, "rowwise_occupations", False) is True
        )

    @property
    def _spin_reversal(self):
        return self.two_sz == 0 and self._identity["decomposition"] != "projected_cp"

    @property
    def _min_singles(self) -> int:
        # The charge sector already enforces this bound at extremal projection.
        return self.two_s if abs(self.two_sz) < self.two_s else 0

    @property
    def representation(self) -> str:
        """Electron or hole representation selected after resolving auto."""
        return self._identity["representation"]

    @property
    def two_s(self) -> int:
        """Twice the total spin of the physical state."""
        return self._identity["two_s"]

    @property
    def two_sz(self) -> int:
        """Twice the physical electron spin projection."""
        return self._identity["two_sz"]

    @property
    def two_sz_effective(self) -> int:
        """Projection in the expansion, equal to -two_sz for holes."""
        return self._identity["two_sz_effective"]

    @property
    def n_effective_electrons(self) -> int:
        """Number of electrons or holes, including both members of each core pair."""
        return self._identity["effective_particles"]

    @property
    def n_spatial_columns(self) -> int:
        """Number of distinct spatial columns after pairing the core."""
        return self.n_effective_electrons - self._identity["core_pairs"]

    @property
    def n_orbital_sets(self) -> int:
        """Number of independent spatial orbital sets D_orb summed per state."""
        return self._n_orbital_sets

    @property
    def n_spin_terms(self) -> int:
        """Number of product terms per orbital set."""
        return self._spin_weights.numel()

    @property
    def spin_loss(self) -> float:
        """Squared loss of the prepared spin expansion, separate from wavefunction S²."""
        return self._spin_loss

    def get_extra_state(self) -> _SpinState:
        factors, weights = self._expansion_tensors()
        plan = SpinExpansion(self._spin_tree, self.two_sz_effective, factors, weights)
        return {
            "identity": self._identity.copy(),
            "spin_loss": self.spin_loss,
            "fingerprint": plan.fingerprint,
        }

    def _checked_loss(self, state: _SpinState) -> float:
        if not isinstance(state, dict) or state.get("identity") != self._identity:
            raise ValueError("checkpoint spin model metadata does not match the requested model")
        loss = state.get("spin_loss")
        if not isinstance(loss, (int, float)) or not isfinite(loss) or loss < 0:
            raise ValueError("checkpoint spin_loss must be finite and nonnegative")
        return loss

    def set_extra_state(self, state: _SpinState) -> None:
        self._spin_loss = self._checked_loss(state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        extra = state_dict.get(prefix + "_extra_state")
        if extra is not None:
            self._checked_loss(extra)
            SpinExpansion.from_state_dict(state_dict, prefix=prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _expansion_tensors(self):
        factors, weights = self._spin_factors, self._spin_weights
        if self._spin_factors_imag is not None:
            assert self._spin_weights_imag is not None
            factors = torch.complex(factors, self._spin_factors_imag)
            weights = torch.complex(weights, self._spin_weights_imag)
        return factors, weights

    def _spin_tensors(self):
        factors, weights = self._expansion_tensors()
        if len(self._core_spin):
            factors = torch.cat((factors, self._core_spin.expand(self.n_spin_terms, -1, -1)), dim=1)
        return factors.transpose(1, 2), weights

    def _tile_sizes(self, batch, budget=None):
        order = self.n_effective_electrons
        budget = self._operator_budget if budget is None else budget
        # Bound explicit matrix/cofactor scratch and the gathered rows saved for
        # differentiation. A user backbone's activations are outside this budget.
        saved = (
            16 * batch * self._n_orbital_sets * max(1, order**2) if torch.is_grad_enabled() else 0
        )
        capacity = tile_capacity(order, budget - saved)
        terms = min(self._term_cap, self.n_spin_terms, capacity)
        return max(1, capacity // terms), terms

    def _inference_chunk(
        self, batch, sample_chunk, term_chunk, factors, weights, can_group, budget
    ):
        from nqs_torch._native import native_operator

        order = self.n_effective_electrons
        if (
            self.execution == "auto"
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and not weights.is_complex()
            and term_chunk == self.n_spin_terms
            and use_warp_slogdet_shape(
                factors.device, factors.dtype, order, sample_chunk * term_chunk
            )
            and native_operator(factors.device, "warp_slogdet") is not None
        ):
            # One tile of real FP64 terms: the warp LU keeps its factors in
            # registers. Budget gathered rows, spin values, the matrix tile
            # and small indexing/polar tensors; no cofactor buffers are live.
            capacity = budget // (40 * order**2 + 128)
            return max(sample_chunk, capacity // term_chunk)
        if can_group:
            return grouped_spin_row_tile(
                batch,
                sample_chunk,
                term_chunk,
                self._n_orbital_sets,
                order,
                budget,
            )
        return sample_chunk

    def _encode_rows(
        self, batch: torch.Tensor, reuse: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        order = self.n_effective_electrons
        holes = self.representation == "hole"
        if (
            reuse
            and len(batch) >= 64
            and order > 0
            and batch.shape[1] <= 64
            and nvidia_arch(batch.device) in {(7, 0), (8, 9)}
        ):
            from nqs_torch._kernels.triton.models.occupations import spin_rows

            return spin_rows(
                batch, order, holes, self._spin_reversal, self.two_s // 2, self._min_singles
            )

        phase = None
        singly = None
        if self._spin_reversal or self._min_singles:
            singly = (batch == 1) | (batch == 2)
        if singly is not None and self._spin_reversal and batch.shape[1] > 0:
            # A pi rotation maps reversed assignments to the same representative.
            # Consistent evaluation avoids spurious weight at NES nodes.
            first = singly.to(torch.int64).argmax(dim=1, keepdim=True)
            flip = batch.gather(1, first)[:, 0] == 2
            sign = ((batch == 2).sum(dim=1) + self.two_s // 2) & 1
            phase = 1 - 2 * (flip & sign.bool()).to(torch.int64)
            batch = torch.where(flip[:, None], ((batch & 1) << 1) | (batch >> 1), batch)
        local = 3 - batch if holes else batch
        rows = occupied_rows(local, self._modes, 2, order)
        if holes:
            sign = hole_phase(rows)
            phase = sign if phase is None else phase * sign
        if singly is not None and self._min_singles:
            # A zero Fock multiplier kills both the polynomial and its derivatives.
            allowed = singly.sum(dim=1) >= self._min_singles
            phase = allowed.long() if phase is None else phase * allowed
        occupations = (local & 1) + (local >> 1) if self.backbone is not None else None
        return occupations, rows, phase

    def _prepare_rows(self, batch, fast_rows, deduplicate, budget, groups=None):
        if not deduplicate or len(batch) < 1024:
            return (*self._encode_rows(batch, fast_rows), None)
        from nqs_torch._kernels.triton.hamiltonian.packed import pack_cuda, unpack_cuda

        if batch.shape[1] <= 32 and nvidia_arch(batch.device) in {(7, 0), (8, 9)}:
            from nqs_torch._kernels.triton.models.occupations import spin_words

            codes, rows, basis_phase = spin_words(
                batch,
                self.n_effective_electrons,
                self.representation == "hole",
                self._spin_reversal,
                self.two_s // 2,
                self._min_singles,
            )
            if groups is not None:
                keys, inverse = groups
                occupations = unpack_cuda(keys, batch.shape[1], 2)
                if self.representation == "hole":
                    occupations = 2 - occupations
                return occupations, rows, basis_phase, inverse
        else:
            occupations, rows, basis_phase = self._encode_rows(batch, fast_rows)
            if occupations is None:
                return None, rows, basis_phase, None
            codes = pack_cuda(occupations, 2)
        if codes.ndim == 1:
            # Two int32 tables below 4N slots plus keys, positions and inverse.
            packed = None
            if budget >= 64 * len(codes) and not torch.are_deterministic_algorithms_enabled():
                from nqs_torch._kernels.native.cuda.local_energy.unique import (
                    try_unique_codes,
                )

                packed = try_unique_codes(codes)
            codes, inverse = torch.unique(codes, return_inverse=True) if packed is None else packed
        else:
            selected, inverse = unique_word_indices(codes.unbind(0))
            codes = codes[:, selected]
        occupations = unpack_cuda(codes, batch.shape[1], 2)
        return occupations, rows, basis_phase, inverse

    def shared_log_values(
        self, x: torch.Tensor, *, cache: MutableMapping[object, object] | None
    ) -> torch.Tensor | None:
        """Reuse only the integer input transform, never a state's orbital values."""
        if type(self) is not SpinAdaptedNNBF or self.execution != "auto":
            return None
        return self._evaluate(x, None, row_cache=cache)

    def _evaluate(self, x, log_scale, *, orbital_fn=None, row_cache=None):
        check_shape(x, self._identity["sites"])
        factors, weights = self._spin_tensors()
        can_group = (
            self._n_orbital_sets > 1
            and self.real_amplitudes
            and grouped_spin_inference(factors.device, factors.dtype, self.execution)
        )
        budget = self._operator_budget
        if can_group and (available := _inference_budget.get()) is not None:
            if self._adaptive_operator_budget and nvidia_arch(x.device) == (8, 9):
                budget = available
            else:
                budget = min(available, budget)
        support = None
        if (
            self._min_singles
            and can_group
            and orbital_fn is None
            and (scratch := 2 * x.nbytes + 64 * len(x)) <= budget // 8
            and use_spin_support_filter(x, self.n_effective_electrons, self.two_s, self.two_sz)
            and getattr(self.backbone, "rowwise_occupations", False) is True
            and has_plain_tree(self.backbone)
        ):
            # Keep one row to obtain the output dtype if the entire batch is forbidden.
            keep = (((x == 1) | (x == 2)).sum(1) >= self.two_s).nonzero().flatten()
            if 8 * len(keep) <= 7 * len(x):
                if not len(keep):
                    keep = x.new_zeros(1)
                support = len(x), keep
                x = x.index_select(0, keep)
                if isinstance(log_scale, torch.Tensor) and log_scale.ndim:
                    log_scale = log_scale.index_select(0, keep)
                # A caller's prepared spatial groups describe the unfiltered batch.
                row_cache = None
                budget -= scratch
        sample_chunk, term_chunk = self._tile_sizes(len(x), budget)
        matrix_capacity = sample_chunk * term_chunk
        if (
            orbital_fn is not None
            and self._adaptive_operator_budget
            and self._n_orbital_sets > 1
            and (available := _inference_budget.get()) is not None
            and available > budget
            and nvidia_arch(x.device) == (8, 9)
        ):
            # Batch independent orbital sets without changing the backbone or spin term tiles.
            rows, terms = self._tile_sizes(len(x), available)
            matrix_capacity = rows * terms
        columns = self.n_spatial_columns
        core_row_cap = None
        groups = None if row_cache is None else row_cache.get(SpatialOrder)
        keep_tile = False
        if can_group and len(x):
            order = self.n_effective_electrons
            gathered_one = 8 * self._n_orbital_sets * order**2
            per_row_capacity = grouped_spin_capacity(order, budget, gathered_one)
            can_group = per_row_capacity > 0
            if can_group:
                term_chunk = min(term_chunk, per_row_capacity)
                if groups is not None and not len(self._core_spin):
                    # Keep a prepared tile intact if even the gathered two-set fallback fits.
                    capacity = grouped_spin_capacity(order, budget, len(x) * gathered_one)
                    keep_tile = capacity >= 2 * len(x) * term_chunk
            if len(self._core_spin):
                # Core expansion holds the gathered columns and expanded result together.
                expansion_row = 8 * self._n_orbital_sets * order * (columns + order)
                core_row_cap = budget // max(1, expansion_row)
                if core_row_cap == 0:
                    raise MemoryError(
                        "the determinant workspace cannot expand one gathered core row"
                    )
                sample_chunk = min(sample_chunk, core_row_cap)
        inference_chunk = self._inference_chunk(
            len(x), sample_chunk, term_chunk, factors, weights, can_group, budget
        )
        if keep_tile:
            inference_chunk = len(x)
        backbone = self.backbone if orbital_fn is None else orbital_fn
        fast_rows = (
            backbone is not None
            and len(x) >= 64
            and x.shape[1] > 0
            and (not torch.is_grad_enabled() or orbital_fn is not None)
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and use_nvidia_triton(x.device, self.execution)
        )
        # The static scan is capture-safe. Only the dynamic unique count requires a sync.
        rowwise = fast_rows and getattr(backbone, "rowwise_occupations", False) is True
        group_charges = rowwise and len(x) >= 1024
        deduplicate = False
        if group_charges:
            with torch.cuda.device(x.device):
                deduplicate = (
                    groups is not None
                    and inference_chunk >= len(x)
                    and x.shape[1] <= 32
                    and nvidia_arch(x.device) in {(7, 0), (8, 9)}
                ) or not torch.cuda.is_current_stream_capturing()
        if core_row_cap is not None:
            inference_chunk = min(inference_chunk, core_row_cap)
        # A prepared charge window can span several independently bounded LU tiles.
        forward_chunk = inference_chunk
        if groups is not None and can_group and deduplicate and core_row_cap is None:
            forward_chunk = len(x)
        result = []
        scales = (
            log_scale.split(forward_chunk)
            if isinstance(log_scale, torch.Tensor) and log_scale.ndim
            else None
        )
        arch = nvidia_arch(x.device) if fast_rows else None
        index_rows = (
            rowwise
            and not torch.is_grad_enabled()
            and (
                (self._n_orbital_sets == 1 and (group_charges or arch == (8, 9)))
                or (factors.is_complex() and self.real_amplitudes and arch == (8, 9))
            )
        )
        fast_rows = deduplicate or arch in {(7, 0), (8, 9)}
        project = not len(self._core_spin) and (
            (can_group and group_charges) or (rowwise and self.real_amplitudes and arch == (8, 9))
        )
        projection_budget = budget
        if project and (available := _inference_budget.get()) is not None:
            projection_budget = min(available, budget)
        for ib, batch in enumerate(x.split(forward_chunk)):
            if row_cache is not None and deduplicate and len(batch) == len(x):
                key = (
                    SpinAdaptedNNBF,
                    self.n_effective_electrons,
                    self.representation,
                    self._spin_reversal,
                    self.two_s,
                    self._min_singles,
                    budget,
                )
                if key not in row_cache:
                    row_cache.clear()
                    if groups is not None:
                        row_cache[SpatialOrder] = groups
                    row_cache[key] = self._prepare_rows(
                        batch, fast_rows, deduplicate, budget, groups
                    )
                occupations, rows, basis_phase, inverse = row_cache[key]
            else:
                if row_cache is not None:
                    row_cache.clear()
                occupations, rows, basis_phase, inverse = self._prepare_rows(
                    batch, fast_rows, deduplicate, budget
                )
            count = len(batch) if occupations is None else len(occupations)
            spatial = (
                self._spin_weights.new_empty(
                    (len(batch), batch.shape[1], 0)
                    if self._n_orbital_sets == 1
                    else (len(batch), self._n_orbital_sets, batch.shape[1], 0)
                )
                if backbone is None
                else spatial_forward(
                    backbone,
                    occupations,
                    self.execution,
                    order=columns if project else None,
                    budget=projection_budget,
                )
            )
            grouped_shape = (count, self._n_orbital_sets, batch.shape[1], columns)
            if (
                not isinstance(spatial, torch.Tensor)
                or (
                    spatial.shape != grouped_shape
                    and not (
                        self._n_orbital_sets == 1
                        and spatial.shape == (count, batch.shape[1], columns)
                    )
                )
                or spatial.device != batch.device
                or spatial.real.dtype != self._spin_weights.dtype
            ):
                expected = (
                    "[B, K, columns]"
                    if self._n_orbital_sets == 1
                    else f"[B, {self._n_orbital_sets}, K, columns]"
                )
                raise ValueError(
                    f"backbone must return floating spatial orbitals {expected} on the input device at the model precision"
                )
            if self._n_orbital_sets == 1 and spatial.ndim == 4:
                spatial = spatial[:, 0]
            real_projection = (
                not spatial.is_complex() and self._identity["decomposition"] == "fourier"
            )
            term_factors, term_weights = factors, weights
            if real_projection and self._representatives is not None:
                assert self._multiplicities is not None
                term_factors = factors.index_select(0, self._representatives)
                term_weights = weights.index_select(0, self._representatives) * self._multiplicities
            # A user backbone may produce complex orbitals with a real spin
            # plan. Only real tiles qualify for the smaller warp workspace.
            chunk = sample_chunk if spatial.is_complex() else inference_chunk
            batch_scale = log_scale if scales is None else scales[ib]
            if self._min_singles and batch_scale is not None:
                # Never exponentiate a large inverse scale on a forbidden row.
                batch_scale = torch.where(basis_phase == 0, 0.0, batch_scale)
            indexed = (
                (can_group or index_rows)
                and not len(self._core_spin)
                and len(term_factors) <= term_chunk
            )
            if (
                indexed
                and arch == (8, 9)
                and groups is not None
                and inverse is not None
                and spatial.ndim == 4
                and len(rows) > chunk
            ):
                # Indexed LU stores no gathered matrices. Try the entire prepared window first.
                direct = indexed_spin_slater(
                    spatial,
                    rows,
                    inverse,
                    term_factors,
                    term_weights,
                    batch_scale,
                    basis_phase,
                    budget,
                    real_projection=real_projection,
                )
                if direct is not None:
                    result.append(direct)
                    continue
            for start in range(0, max(1, len(rows)), chunk):
                occupied = rows[start : start + chunk]
                shift = (
                    batch_scale
                    if batch_scale is None or not batch_scale.ndim
                    else batch_scale[start : start + chunk]
                )
                phase = None if basis_phase is None else basis_phase[start : start + chunk]
                source = None if inverse is None else inverse[start : start + chunk]
                if indexed:
                    tile = spatial[start : start + chunk] if source is None else spatial
                    direct = indexed_spin_slater(
                        tile if tile.ndim == 4 else tile[:, None],
                        occupied,
                        source,
                        term_factors,
                        term_weights,
                        shift,
                        phase,
                        budget,
                        real_projection=real_projection,
                    )
                    if direct is not None:
                        result.append(direct)
                        continue
                if source is not None:
                    if spatial.ndim == 4:
                        sets = torch.arange(self._n_orbital_sets, device=source.device)
                        gathered = spatial[
                            source[:, None, None], sets[None, :, None], (occupied // 2)[:, None]
                        ]
                    else:
                        gathered = spatial[source[:, None], occupied // 2]
                elif spatial.ndim == 4:
                    orb_idx = (occupied // 2)[:, None, :, None].expand(
                        -1, self._n_orbital_sets, -1, columns
                    )
                    gathered = spatial[start : start + chunk].gather(2, orb_idx)
                else:
                    gathered = spatial[start : start + chunk].gather(
                        1, (occupied // 2)[..., None].expand(-1, -1, columns)
                    )
                if len(self._core_spin):
                    gathered = gathered.index_select(-1, self._columns)
                result.append(
                    spin_slater(
                        gathered,
                        occupied & 1,
                        term_factors,
                        term_weights,
                        shift,
                        term_chunk,
                        self.execution,
                        real_projection,
                        phase,
                        matrix_capacity
                        if torch.is_grad_enabled()
                        else grouped_spin_capacity(
                            occupied.shape[1],
                            budget,
                            gathered.numel() * gathered.element_size(),
                        ),
                    )
                )
                del gathered
        value = result[0] if len(result) == 1 else torch.cat(result)
        if support is not None:
            size, keep = support
            fill = -torch.inf if log_scale is None else 0.0
            return value.new_full((size,), fill).index_copy_(0, keep, value)
        return value

    def log_derivative_factors(self) -> FactorLayout | None:
        """Expose exact row factors for a real sequential spatial backbone."""
        if type(self) is not SpinAdaptedNNBF or self.execution != "auto":
            return None
        return spatial_layout(self)

    def amplitude_derivative_factors(self) -> FactorLayout | None:
        """Use the polynomial amplitude VJP at frozen row scales, including nodes."""
        return self.log_derivative_factors() if type(self) is SpinAdaptedNNBF else None

    def precision_components(self) -> dict[str, torch.dtype]:
        """Keep the spin representation and Slater assembly in their original dtype."""
        if type(self) is SpinAdaptedNNBF and self.backbone is not None:
            return {"backbone": torch.float32}
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B] log amplitudes in the original electron Fock basis."""
        return self._evaluate(x, None)

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate scaled amplitudes with the determinant polynomial derivative at nodes."""
        scale = frozen_scale(log_scale, x.device, self._spin_weights.dtype)
        if scale.ndim and scale.shape != (len(x),):
            raise ValueError("log_scale must be a scalar or one value per configuration")
        return self._evaluate(x, scale)
