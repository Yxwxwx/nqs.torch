"""Deterministic Rayleigh quotient with a bounded sector enumeration."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sized
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from operator import index

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from nqs_torch._dispatch import use_nvidia_csr, validate_execution
from nqs_torch._precision.failure import (
    before_collective,
    coordinated,
    coordination_scope,
)
from nqs_torch._wavefunction import check_wavefunction_values, model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.exact._operator import _bytes_per_row, _csr_budget
from nqs_torch.gradient import trainable_parameters, vjp
from nqs_torch.gradient._log_derivatives import flatten, unflatten
from nqs_torch.hamiltonian._providers import (
    _RowOperator,
    _uses_compiled_rows,
    bind_rows,
    prepare_rows,
)
from nqs_torch.hamiltonian._sector_rows import SectorRows
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import bounded_dimension, lookup_packed, pack_ids
from nqs_torch.sampler import SampleBatch
from nqs_torch.wavefunction import prepare_log_adjoint

from ._full_sum_amplitudes import evaluate, from_logs
from ._full_sum_operator import apply_csr, build_csr


@dataclass(frozen=True)
class FullSumEvaluation:
    """Normalized state, operator action, energy, variance, and scaling metadata."""

    samples: SampleBatch
    state: torch.Tensor
    log_scale: torch.Tensor
    norm_sq: torch.Tensor
    applied: torch.Tensor
    energy: torch.Tensor
    variance: torch.Tensor
    has_node: bool
    amplitude_fallback: bool = False


class FullSumState[Model: Callable[[Tensor], Tensor]]:
    """Evaluate a bounded Rayleigh quotient using independent matrix rows.

    Optional distinct configurations in caller order define a projected
    Hamiltonian on that support. Supply a bound on the original off-diagonal
    entries per row. Each rank provides the same support and owns a slice.
    """

    def __init__(
        self,
        space: Space,
        model: Model,
        *,
        chunk_size: int | None = None,
        max_states: int = 100_000,
        configurations: Tensor | ArrayLike | None = None,
        max_row_entries: int | None = None,
        memory_budget_bytes: int = 1 << 30,
        execution: str = "auto",
        parallel: SampleParallel = SampleParallel(),
    ) -> None:
        validate_execution(execution)
        self.space = space
        self.model = model
        self.execution = execution
        self.parallel = parallel
        self._automatic_chunk = chunk_size is None
        self.chunk_size: int = 256 if chunk_size is None else index(chunk_size)
        self.memory_budget_bytes: int = index(memory_budget_bytes)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self._state_bytes = 8 * len(space.dims) + 128
        self._selected = None
        device = model_device(model)

        def support():
            if configurations is None:
                if max_row_entries is not None:
                    raise ValueError("max_row_entries requires selected configurations")
                dimension = bounded_dimension(
                    space,
                    max_states=max_states,
                    memory_budget_bytes=memory_budget_bytes,
                    bytes_per_state=self._state_bytes,
                )
                return None, dimension, dimension
            if max_row_entries is None or index(max_row_entries) < 1:
                raise ValueError("supply max_row_entries bounding each unprojected row")
            if not isinstance(configurations, Sized) or not len(configurations):
                raise ValueError("selected configurations cannot be empty")
            # Include retained rows, key table, permutation and sorting scratch.
            self._state_bytes += 32 * len(space.dims) + 96
            count = len(configurations)
            if count > index(max_states) or count * self._state_bytes > self.memory_budget_bytes:
                raise MemoryError("selected configurations exceed the enumeration budget")
            rows = space.check(torch.as_tensor(configurations, device=device)).clone()
            return rows, count, index(max_row_entries)

        with coordination_scope(parallel, device):
            rows, self._dimension, self._row_bound = before_collective(support)
        if parallel.group is not None:
            # A full basis and an equally long user ordering need different collectives.
            counts = parallel.row_counts(-self._dimension if rows is None else len(rows), device)
            if min(counts) != max(counts):
                raise ValueError("selected configurations differ across ranks")
        if rows is not None:
            if parallel.group is not None:
                maximum = parallel.max_(rows.clone())
                if parallel.max_((rows != maximum).any().int()):
                    raise ValueError("selected configurations differ across ranks")
            self._bits = max(1, (max(space.dims) - 1).bit_length())
            keys = pack_ids(rows, self._bits)
            if len(torch.unique(keys, dim=0)) != len(keys):
                raise ValueError("selected configurations must be distinct")
            order = keys[:, 0].argsort()
            self._selected = (rows, keys[order], order)
        self._offset, self._count = parallel.partition(self._dimension)
        q, r = divmod(self._dimension, parallel.size)
        self._counts = tuple(q + (i < r) for i in range(parallel.size))
        self._csr = None
        self._csr_cache = OrderedDict()
        self._csr_bytes = 0
        self._csr_max_entries = 4
        self._gradient_states = None
        self._cached_configs = None
        if self._available() < 0:
            raise MemoryError("sector vectors and gather padding exceed the enumeration budget")
        if self._automatic_chunk and self._count > 0:
            # Avoid splitting small/medium sectors into tiny chunks while staying within budget.
            row_work = max(1, 256 * len(space.dims) + 1024)
            budget_cap = max(1, self._available() // row_work)
            self.chunk_size = max(1, min(self._count, 1024, budget_cap))

    @torch.no_grad()
    def sample(self) -> SampleBatch:
        """Recompute the local enumeration slice with a common Born weight scale."""
        samples = self._samples()[0]
        return SampleBatch(
            samples.configurations.clone(),
            weights=samples.weights,
            log_psi=samples.log_psi,
        )

    def _configurations(self, device):
        if self._selected is not None:
            rows, _, _ = self._selected
            if rows.device != device:
                raise ValueError("rebuild the selected support after moving the model")
            return rows.narrow(0, self._offset, self._count).clone()
        cached = self._cached_configs
        if cached is not None and cached[0] == device:
            return cached[1]
        x = self.space.index.unrank(
            torch.arange(self._offset, self._offset + self._count, device=device)
        )
        self._cached_configs = (device, x)
        return x

    def _samples(self):
        self._gradient_states = None
        device = model_device(self.model)
        with (
            nullcontext()
            if self.parallel.group is None or coordinated()
            else coordination_scope(self.parallel, device)
        ):
            x = before_collective(self._configurations, device)
            return evaluate(self.model, x, self.chunk_size, self.parallel)

    def _available(self):
        # Padded complex all-gather needs one entry even for an empty rank.
        padding = max(0, max(self._counts) * len(self._counts) - self._dimension)
        return self.memory_budget_bytes - self._dimension * self._state_bytes - 16 * padding

    def _evict_csr(self, keep_bytes, keep_entries):
        while self._csr_cache and (
            self._csr_bytes > keep_bytes or len(self._csr_cache) > keep_entries
        ):
            _, entry = self._csr_cache.popitem(last=False)
            self._csr_bytes -= entry[2][1]

    def _row_workspace(self, capacity=None):
        # A padded external evaluator may reserve more slots than there are distinct kets.
        per_row = max(self._row_bound, capacity or 0) * (8 * len(self.space.dims) + 72)
        if self._selected is not None:
            per_row += self._row_bound * (24 * len(self.space.dims) + 64)
        budget = self._available() - self._csr_bytes
        if budget < per_row:
            self._csr = None
            self._evict_csr(self._available() - per_row, self._csr_max_entries)
            budget = self._available() - self._csr_bytes
        chunk = min(self.chunk_size, budget // per_row)
        if not chunk:
            raise MemoryError("full sum budget cannot hold one complete matrix row")
        return chunk, budget - chunk * per_row

    def _matrix(self, H, device):
        other = getattr(H, "space", self.space)
        if other is None or (other.charges, other.axes, other.target) != (
            self.space.charges,
            self.space.axes,
            self.space.target,
        ):
            raise ValueError("operator and variational space differ")
        if (
            self._selected is not None
            or self.execution != "auto"
            or not _uses_compiled_rows(H)
            or (device.type != "cpu" and not use_nvidia_csr(device, self.execution))
        ):
            self._csr = None
            return None, 0
        revision = getattr(H, "revision", None)
        settings = (device, self.memory_budget_bytes, self.chunk_size, revision)
        key = id(H)
        cached = self._csr_cache.get(key)
        if cached is not None and cached[0] is H and cached[1] == settings:
            self._csr_cache.move_to_end(key)
            self._csr = cached
            return cached[2]
        self._csr = None
        if cached is not None:
            self._csr_cache.pop(key)
            self._csr_bytes -= cached[2][1]
            del cached
        available = self._available()
        rows = SectorRows(H, torch.device("cpu"), self.execution)
        assembly = _csr_budget(rows, self._count) * (1 if device.type == "cpu" else 2)
        assembly += _bytes_per_row(rows)
        if not self._count or assembly > available:
            return None, 0
        self._evict_csr(available - assembly, self._csr_max_entries - 1)
        csr = build_csr(
            rows, self._offset, self._count, device, available - self._csr_bytes, self.chunk_size
        )
        entry = (H, settings, csr)
        self._csr = entry
        self._csr_cache[key] = entry
        self._csr_bytes += csr[1]
        return csr

    def _apply(self, H, states, amplitude):
        matrix, _ = self._matrix(H, states.device)
        if matrix is not None:
            return apply_csr(matrix, amplitude)
        dtype = torch.promote_types(H.dtype, amplitude.dtype)
        result = torch.empty(len(states), dtype=dtype, device=states.device)
        if not len(states):
            return result
        provider = bind_rows(H, states.device, self.execution)
        chunk, _ = self._row_workspace(provider.capacity if not _uses_compiled_rows(H) else None)
        start = 0
        for batch in states.split(chunk):
            rows = provider.unpacked(batch)
            stop = start + len(batch)
            diagonal = (
                rows.diagonal.to(dtype) * amplitude[self._offset + start : self._offset + stop]
            )
            if rows.values.numel():
                if self._selected is None:
                    order = None
                    indices = self.space.index.rank(rows.states)
                else:
                    if rows.row_offsets.diff().max() > self._row_bound:
                        raise MemoryError("operator exceeded max_row_entries")
                    _, keys, order = self._selected
                    indices = lookup_packed(pack_ids(rows.states, self._bits), keys)
                bra = torch.repeat_interleave(
                    torch.arange(len(batch), device=batch.device),
                    rows.row_offsets.diff(),
                    output_size=rows.values.numel(),
                )
                values = rows.values
                if order is not None:
                    keep = indices >= 0
                    bra, values, indices = bra[keep], values[keep], order[indices[keep]]
                diagonal.index_add_(0, bra, values * amplitude[indices])
            result[start:stop] = diagonal
            start = stop
        return result

    @torch.no_grad()
    def _evaluate(self, H):
        samples, amplitude, scale, has_node, fallback = self._samples()
        samples, amplitude, scale, applied, norm, energy = self._rayleigh(
            H, samples, amplitude, scale
        )
        return samples, amplitude, scale, applied, norm, energy, has_node, fallback

    def _rayleigh(self, H, samples, amplitude, scale):
        across = self.parallel.gather_vector(amplitude, self._counts)
        with torch.cuda.device_of(across):
            if self._selected is None and _uses_compiled_rows(H):
                applied = self._apply(H, samples.configurations, across)
            else:
                with coordination_scope(self.parallel, across.device):
                    applied = before_collective(self._apply, H, samples.configurations, across)
        norm = amplitude.abs().square().sum()
        numerator = torch.vdot(amplitude.to(applied.dtype), applied)
        total_norm, total_energy = self.parallel.sum_(torch.stack((norm, numerator)))
        return samples, amplitude, scale, applied, total_norm.real, total_energy / total_norm.real

    @torch.no_grad()
    def normalized_state(self) -> tuple[Tensor, Tensor, Tensor, bool]:
        """Return (configurations, normalized amplitude z, detached log_scale, has_node)."""
        samples, amplitude, scale, has_node, _ = self._samples()
        norm_sq = amplitude.abs().square().sum()
        total_norm = self.parallel.sum_(norm_sq).real
        if not torch.isfinite(total_norm) or total_norm <= 0:
            raise ValueError("enumeration needs a finite, nonzero wavefunction")
        z = amplitude / total_norm.sqrt()
        return samples.configurations, z, scale.detach(), has_node

    @torch.no_grad()
    def rayleigh_data(self, H: _RowOperator) -> FullSumEvaluation:
        """Return normalized state, H|z>, energy <z|H|z>, Var(H), log_scale and node flag."""
        samples, amplitude, scale, applied, norm, energy, has_node, fallback = self._evaluate(H)
        inv_sqrt_norm = norm.rsqrt()
        z = amplitude * inv_sqrt_norm
        hz = applied * inv_sqrt_norm
        delta = hz - energy * z
        variance = self.parallel.sum_(delta.abs().square().sum()).real
        return FullSumEvaluation(
            samples=samples,
            state=z,
            log_scale=scale.detach(),
            norm_sq=norm.detach(),
            applied=hz,
            energy=energy,
            variance=variance,
            has_node=has_node,
            amplitude_fallback=fallback,
        )

    def expect(self, H: _RowOperator) -> Tensor:
        """Return the exact normalized expectation, including its complex component."""
        return self._evaluate(H)[5]

    @torch.no_grad()
    def _joint_grad[M: torch.nn.Module](self: FullSumState[M], H):
        if self.execution == "torch" or type(self) is not FullSumState:
            return None
        prepare = prepare_log_adjoint.resolve(self.model)
        if prepare is None and self.parallel.group is None:
            self._gradient_states = None
            return None
        device = model_device(self.model)
        matrix, _ = self._matrix(H, device)
        available = 0
        if self._count:
            if matrix is not None:
                available = self._available() - self._csr_bytes
            elif _uses_compiled_rows(H) or prepare_rows.resolve(H) is None:
                # External padded storage is unknown until the provider binds in _apply.
                available = self._row_workspace()[1]
        x = self._gradient_states
        if not isinstance(matrix, torch.Tensor) or (x is not None and x.device != device):
            self._gradient_states = x = None
        if x is None:
            x = self._configurations(device)
        chunk = None if self._automatic_chunk and matrix is not None else self.chunk_size
        prepared = (
            prepare(x, chunk_size=chunk, memory_budget_bytes=available)
            if len(x) and prepare is not None
            else None
        )
        logs, adjoint, invalid = prepared if prepared is not None else (None, None, x.new_ones(()))
        if bool(self.parallel.max_(invalid)):
            self._gradient_states = None
            return None
        logs = check_wavefunction_values(logs, x)
        logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
        if isinstance(matrix, torch.Tensor):
            self._gradient_states = x
        scale = self.parallel.max_(logs.real.max().clone())
        _, amplitude, _, applied, norm, energy = self._rayleigh(H, *from_logs(x, logs, scale))
        cotangent = (2 / norm) * (applied - energy.real * amplitude) * amplitude.conj()
        assert adjoint is not None
        gradient = self.parallel.sum_(adjoint(cotangent))
        return energy, unflatten(gradient, trainable_parameters(self.model))

    def expect_and_grad[M: torch.nn.Module](
        self: FullSumState[M], H: _RowOperator
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Differentiate a Hermitian expectation in real parameter coordinates.

        A model with nodes can provide amplitude(x, log_scale=...) returning
        exp(-log_scale) * psi(x), including its derivative at nodes.
        """
        joint = self._joint_grad(H)
        if joint is not None:
            return joint
        samples, amplitude, scale, applied, norm, energy, has_node, fallback = self._evaluate(H)
        force = 2 * (applied - energy.real * amplitude) / norm
        return energy, self._pullback(samples, amplitude, scale, has_node or fallback, force)

    def infidelity_and_grad[M: torch.nn.Module](
        self: FullSumState[M], target: Tensor | ArrayLike
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Return one minus squared normalized CI overlap and its real-parameter gradient.

        Supply one finite, nonzero vector in global enumeration order on every rank.
        The training loss is invariant to a global complex phase.
        """
        with torch.no_grad():
            samples, amplitude, scale, has_node, fallback = self._samples()
            target = torch.as_tensor(target, dtype=torch.complex128, device=amplitude.device)
            invalid = target.shape != (self._dimension,)
            if self.parallel.max_(target.real.new_tensor(int(invalid))):
                raise ValueError("expected a CI coefficient per configuration")
            if self.parallel.group is not None:
                parts = torch.view_as_real(target.resolve_conj())
                largest = self.parallel.max_(parts.contiguous().clone())
                if self.parallel.max_((parts != largest).any().int()):
                    raise ValueError("CI coefficients differ across ranks")
            peak = target.abs().max()
            if not torch.isfinite(peak) or not peak:
                raise ValueError("CI coefficients must be finite and nonzero in norm")
            ref = target.narrow(0, self._offset, self._count) / peak
            cross = torch.vdot(ref, amplitude.to(ref.dtype))
            stats = self.parallel.sum_(
                torch.stack((cross, ref.abs().square().sum(), amplitude.abs().square().sum()))
            )
            overlap = stats[0]
            ref_norm, norm = stats[1:].real
            fidelity = overlap.abs().square() / ref_norm / norm
            force = (2 / norm) * (fidelity * amplitude - ref * overlap / ref_norm)
        return 1 - fidelity, self._pullback(samples, amplitude, scale, has_node or fallback, force)

    def _pullback[M: torch.nn.Module](
        self: FullSumState[M], samples, amplitude, scale, use_amplitude, force
    ):
        if not use_amplitude:
            call = self.model
            force = force * amplitude.conj()
        else:
            amplitude_fn = getattr(self.model, "amplitude", None)
            if amplitude_fn is None:
                raise ValueError("differentiation at a node requires model.amplitude")
            call = partial(amplitude_fn, log_scale=scale)
        parameters = trainable_parameters(self.model)
        gradient = vjp(call, parameters, samples.configurations, force, chunk_size=self.chunk_size)
        if gradient and self.parallel.group is not None:
            gradient = unflatten(self.parallel.sum_(flatten(gradient)), parameters)
        return gradient

    def reset(self, *, operator: bool = False) -> None:
        """Refresh parameter-dependent values per call; optionally drop cached CSR rows."""
        self._gradient_states = None
        if operator:
            self._csr = None
            self._csr_cache.clear()
            self._csr_bytes = 0
            self._cached_configs = None
