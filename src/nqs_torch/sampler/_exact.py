"""Independent Born draws on a bounded, explicitly enumerable sector."""

from operator import index

import torch

from nqs_torch._wavefunction import wavefunction_logs
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import bounded_dimension

from ._state import SampleBatch, _Wavefunction


class ExactSampler:
    """Draw exact IID samples from |ψ|² with explicit state and memory limits."""

    provides_sample_logs = True
    rank_local = True

    def __init__(
        self,
        space: Space,
        *,
        chunk_size: int = 256,
        max_states: int = 100_000,
        memory_budget_bytes: int = 1 << 28,
    ) -> None:
        self.space = space
        self.memory_budget_bytes: int = index(memory_budget_bytes)
        self._bytes_per_state = 8 * len(space.dims) + 96
        self.dimension: int = bounded_dimension(
            space,
            max_states=max_states,
            memory_budget_bytes=memory_budget_bytes,
            bytes_per_state=self._bytes_per_state,
        )
        self.chunk_size: int = index(chunk_size)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")

    @torch.no_grad()
    def sample(
        self,
        model: _Wavefunction,
        *,
        n_samples: int,
        generator: torch.Generator,
        state: None = None,
    ) -> tuple[SampleBatch, None]:
        """Draw independent physical rows without persistent sampler state."""
        if state is not None:
            raise ValueError("exact sampling does not carry persistent chains")
        n_samples = index(n_samples)
        if n_samples < 0:
            raise ValueError("n_samples must be nonnegative")
        if not n_samples:
            empty = torch.empty(
                (0, len(self.space.dims)), device=generator.device, dtype=torch.int64
            )
            return SampleBatch(empty), None
        requested = self.dimension * self._bytes_per_state + n_samples * self._bytes_per_state
        if requested > self.memory_budget_bytes:
            raise MemoryError("exact configurations and requested samples exceed the memory budget")
        x = self.space.index.unrank(torch.arange(self.dimension, device=generator.device))
        logs = wavefunction_logs(model, x, self.chunk_size)
        scale = logs.real.max()
        if not torch.isfinite(scale) or (logs.is_complex() and not torch.isfinite(logs.imag).all()):
            raise ValueError("enumeration needs a finite, nonzero wavefunction")
        mass = (2 * (logs.real - scale)).exp()
        selected = torch.multinomial(mass, n_samples, replacement=True, generator=generator)
        return SampleBatch(x[selected], log_psi=logs[selected]), None
