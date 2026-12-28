"""Pulay mixing of replicated post-update parameter vectors."""

from math import isfinite
from operator import index

import torch


class DIIS(torch.nn.Module):
    """Mix real parameter vectors using a sliding window of signed residuals.

    Pass a flat template at construction. Call after each accepted update with
    the new vector and residual. Save the mixer state with the optimizer.
    """

    vectors: torch.Tensor
    errors: torch.Tensor
    steps: torch.Tensor
    beta: torch.Tensor

    def __init__(self, template: torch.Tensor, *, history: int = 5, beta: float = 0.01):
        super().__init__()
        history = index(history)
        if (
            template.ndim != 1
            or not template.numel()
            or template.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("DIIS needs a nonempty flat FP32 or FP64 template")
        if history < 2 or not isfinite(beta):
            raise ValueError("DIIS requires history >= 2 and finite beta")
        self.register_buffer("vectors", template.new_zeros(history, template.numel()))
        self.register_buffer("errors", torch.zeros_like(self.vectors))
        self.register_buffer("beta", template.new_tensor(beta))
        self.register_buffer("steps", template.new_zeros((), dtype=torch.int64))

    @torch.no_grad()
    def forward(self, vector: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        for x in (vector, residual):
            if (
                x.shape != self.vectors.shape[1:]
                or x.dtype != self.vectors.dtype
                or x.device != self.vectors.device
            ):
                raise ValueError("DIIS inputs must match the template")
        if not (vector.isfinite().all() & residual.isfinite().all()):
            raise ValueError("DIIS inputs must be finite")
        m = len(self.vectors)
        step = int(self.steps)
        self.vectors[step % m].copy_(vector)
        self.errors[step % m].copy_(residual)
        self.steps.add_(1)
        if step < m:
            return vector
        e = self.errors.double()
        system = e.new_ones(m + 1, m + 1)
        system[:m, :m] = e @ e.T
        system[m, m] = 0
        rhs = e.new_zeros(m + 1)
        rhs[m] = 1
        solution, info = torch.linalg.solve_ex(system, rhs)
        coeff = solution[:m].to(vector)
        mixed = coeff @ (self.vectors + self.beta * self.errors)
        valid = (info == 0) & (coeff.abs().amax() <= 100) & mixed.isfinite().all()
        valid = valid & (torch.linalg.matrix_rank(system) == m + 1)
        return torch.where(valid, mixed, vector)
