"""Independent observable estimators for variational states."""

from dataclasses import dataclass
from operator import index

import torch

from nqs_torch.local_energy import local_energy
from nqs_torch.wavefunction import inference_chunk_size

from ._observations import Observations, observe_counts


@dataclass(frozen=True)
class LocalEnergyEstimator:
    """Configure a row estimator; the caller owns the independent RNG stream."""

    method: str = "exact"
    threshold: float = 0.0
    n_draws: int = 100
    chunk_size: int = 4096
    execution: str = "auto"

    def __call__(self, H, model, x, *, generator=None):
        chunk_size = self.chunk_size
        if (
            self.method == "direct"
            and self.threshold != 0
            and self.execution == "auto"
            and isinstance(x, torch.Tensor)
        ):
            suggestion = inference_chunk_size(model, device=x.device, chunk_size=chunk_size)
            if suggestion is not None:
                chunk_size = min(index(chunk_size), index(suggestion))
        inverse = None
        if len(x) > 1 and (self.method == "exact" or self.threshold == 0):
            x, inverse = torch.unique(x, dim=0, return_inverse=True)
        result = local_energy(
            H,
            model,
            x,
            method=self.method,
            threshold=self.threshold,
            n_draws=self.n_draws,
            chunk_size=chunk_size,
            execution=self.execution,
            generator=generator,
        )
        return result if inverse is None else result[inverse]

    def estimate_batch(self, H, model, samples, *, generator, chunk_size):
        """Compute means and within-row moments for independent repeated draws."""
        if self.method == "exact" or self.threshold == 0:
            return Observations(self(H, model, samples.configurations, generator=generator))
        return observe_counts(self, H, model, samples, generator, min(chunk_size, self.chunk_size))
