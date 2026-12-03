"""Deterministic Rayleigh quotient with a bounded sector enumeration."""

from functools import partial
from operator import index

import torch

from nqs_torch._dispatch import use_device_assembly, use_nvidia_csr, validate_execution
from nqs_torch._wavefunction import (
    check_wavefunction_values,
    model_device,
    on_model_device,
    wavefunction_logs,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters, vjp
from nqs_torch.gradient._log_derivatives import flatten, unflatten
from nqs_torch.hamiltonian import _row_query, _uses_compiled_rows
from nqs_torch.hilbert._configuration import bounded_dimension
from nqs_torch.sampler import SampleBatch
from nqs_torch.wavefunction import prepare_log_adjoint

from ._full_sum_operator import apply_csr, build_csr


class FullSumState:
    """Evaluate the exact Rayleigh quotient using bounded, independent matrix rows."""

    def __init__(
        self,
        space,
        model,
        *,
        chunk_size=None,
        max_states=100_000,
        memory_budget_bytes=1 << 30,
        execution="auto",
        parallel=SampleParallel(),
    ):
        validate_execution(execution)
        self.space = space
        self.model = model
        self.execution = execution
        self.parallel = parallel
        self._automatic_chunk = chunk_size is None
        self.chunk_size = 256 if self._automatic_chunk else index(chunk_size)
        self.memory_budget_bytes = index(memory_budget_bytes)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self._state_bytes = 8 * len(space.dims) + 128
        self._dimension = bounded_dimension(
            space,
            max_states=max_states,
            memory_budget_bytes=memory_budget_bytes,
            bytes_per_state=self._state_bytes,
        )
        self._offset, self._count = parallel.partition(self._dimension)
        q, r = divmod(self._dimension, parallel.size)
        self._counts = tuple(q + (i < r) for i in range(parallel.size))
        self._csr = None
        self._gradient_states = None
        if self._available() < 0:
            raise MemoryError("sector vectors and gather padding exceed the enumeration budget")

    @torch.no_grad()
    @on_model_device
    def sample(self):
        """Recompute the local lexicographic slice with a common Born weight scale."""
        return self._samples()[0]

    def _configurations(self, device):
        return self.space.index.unrank(
            torch.arange(self._offset, self._offset + self._count, device=device)
        )

    def _samples(self):
        # Keep one configuration allocation in the budget and leave public samples mutable.
        self._gradient_states = None
        x = self._configurations(model_device(self.model))
        logs = wavefunction_logs(self.model, x, self.chunk_size)
        if self.parallel.group is None:
            scale = logs.real.max()
            invalid = logs.is_complex() and not torch.isfinite(logs.imag).all()
        else:
            logs = logs.to(torch.complex128)
            invalid = (~logs.imag.isfinite() | logs.real.isnan() | logs.real.isposinf()).any()
            peak = logs.real.max() if len(x) else logs.real.new_full((), -torch.inf)
            scale, invalid = self.parallel.max_(torch.stack((peak, invalid)))
        if invalid or not scale.isfinite():
            raise ValueError("enumeration needs a finite, nonzero wavefunction")
        return self._amplitudes(x, logs, scale)

    def _amplitudes(self, x, logs, scale):
        amplitude = (logs - scale).exp()
        samples = SampleBatch(x, weights=amplitude.abs().square(), log_psi=logs)
        return samples, amplitude, scale

    def _available(self):
        # Padded complex all-gather needs one entry even for an empty rank.
        padding = max(0, max(self._counts) * len(self._counts) - self._dimension)
        return self.memory_budget_bytes - self._dimension * self._state_bytes - 16 * padding

    def _row_workspace(self):
        budget = self._available()
        # An external row provider may return up to D coalesced coefficients per bra.
        per_row = self._dimension * (8 * len(self.space.dims) + 72)
        chunk = min(self.chunk_size, budget // per_row)
        if not chunk:
            raise MemoryError("full sum budget cannot hold one complete matrix row")
        return chunk, budget - chunk * per_row

    def _matrix(self, H, device):
        other = getattr(H, "space", self.space)
        if (other.charges, other.axes, other.target) != (
            self.space.charges,
            self.space.axes,
            self.space.target,
        ):
            raise ValueError("operator and variational space differ")
        self._row_workspace()
        if (
            self.execution != "auto"
            or not _uses_compiled_rows(H)
            or (
                device.type != "cpu"
                and not use_device_assembly(device)
                and not use_nvidia_csr(device, self.execution)
            )
        ):
            self._csr = None
            return None, 0
        settings = (device, self.memory_budget_bytes, self.chunk_size)
        if self._csr is None or self._csr[0] is not H or self._csr[1] != settings:
            self._csr = None
            csr = build_csr(
                H, self._offset, self._count, device, self._available(), self.chunk_size
            )
            self._csr = (H, settings, csr)
        return self._csr[2]

    def _apply(self, H, states, amplitude):
        matrix, _ = self._matrix(H, states.device)
        if matrix is not None:
            return apply_csr(matrix, amplitude)
        dtype = torch.promote_types(H.dtype, amplitude.dtype)
        result = torch.empty(len(states), dtype=dtype, device=states.device)
        if not len(states):
            return result
        chunk, _ = self._row_workspace()
        connections = _row_query(H, self.execution)
        start = 0
        for batch in states.split(chunk):
            rows = connections(batch)
            stop = start + len(batch)
            diagonal = (
                rows.diagonal.to(dtype) * amplitude[self._offset + start : self._offset + stop]
            )
            if rows.values.numel():
                indices = self.space.index.rank(rows.states)
                bra = torch.repeat_interleave(
                    torch.arange(len(batch), device=batch.device),
                    rows.row_offsets.diff(),
                    output_size=rows.values.numel(),
                )
                diagonal.index_add_(0, bra, rows.values * amplitude[indices])
            result[start:stop] = diagonal
            start = stop
        return result

    @torch.no_grad()
    def _evaluate(self, H):
        return self._rayleigh(H, *self._samples())

    def _rayleigh(self, H, samples, amplitude, scale):
        across = self.parallel.gather_vector(amplitude, self._counts)
        applied = self._apply(H, samples.configurations, across)
        norm = amplitude.abs().square().sum()
        numerator = torch.vdot(amplitude.to(applied.dtype), applied)
        total_norm, total_energy = self.parallel.sum_(torch.stack((norm, numerator)))
        return samples, amplitude, scale, applied, total_norm.real, total_energy / total_norm.real

    @on_model_device
    def expect(self, H):
        """Return the exact normalized expectation, including its complex component."""
        return self._evaluate(H)[-1]

    @torch.no_grad()
    def _joint_grad(self, H):
        if self.execution == "torch" or type(self) is not FullSumState:
            return None
        prepare = prepare_log_adjoint.resolve(self.model)
        if prepare is None and self.parallel.group is None:
            self._gradient_states = None
            return None
        device = model_device(self.model)
        matrix, size = self._matrix(H, device)
        available = (
            (self._available() - size if matrix is not None else self._row_workspace()[1])
            if self._count
            else 0
        )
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
        _, amplitude, _, applied, norm, energy = self._rayleigh(
            H, *self._amplitudes(x, logs, scale)
        )
        cotangent = (2 / norm) * (applied - energy.real * amplitude) * amplitude.conj()
        gradient = self.parallel.sum_(adjoint(cotangent))
        return energy, unflatten(gradient, trainable_parameters(self.model))

    @on_model_device
    def expect_and_grad(self, H):
        """Differentiate a Hermitian expectation in real parameter coordinates.

        A model with nodes can provide amplitude(x, log_scale=...) returning
        exp(-log_scale) * psi(x), including its derivative at nodes.
        """
        joint = self._joint_grad(H)
        if joint is not None:
            return joint
        samples, amplitude, scale, applied, norm, energy = self._evaluate(H)
        force = 2 * (applied - energy.real * amplitude) / norm
        has_node = self.parallel.max_(samples.log_psi.real.isneginf().any().to(torch.int64))
        if not has_node:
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
        return energy, gradient

    def reset(self):
        """Refresh parameter-dependent values per call and retain the fixed operator rows."""
