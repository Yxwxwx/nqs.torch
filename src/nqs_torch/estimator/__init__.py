"""Independent observable estimators for variational states."""

from dataclasses import dataclass
from operator import index

import torch

from nqs_torch.local_energy import local_energy
from nqs_torch.models import NNBF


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
            and x.device.type == "cpu"
            and type(model) is NNBF
            and model.phase is None
            and model.orbitals.dtype == torch.float64
        ):
            # Bound the repeated projection and LU working set in CPU direct estimates.
            if model.spin_restricted and 12 <= model.order <= 32:
                chunk_size = min(index(chunk_size), 1024)
            elif not model.spin_restricted and model.orbitals.numel() >= 4096:
                chunk_size = min(index(chunk_size), 512)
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
