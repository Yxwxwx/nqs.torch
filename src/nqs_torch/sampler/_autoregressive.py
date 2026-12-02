"""Independent Born draws from a wavefunction's normalized conditional probabilities."""

from operator import index

import torch

from nqs_torch._dispatch import validate_execution
from nqs_torch._wavefunction import check_wavefunction_values
from nqs_torch.wavefunction import conditional_log_probs, finalize_autoregressive

from ._state import SampleBatch


class AutoregressiveSampler:
    """Rank-local sampling in the space's declared site order with an explicit RNG."""

    def __init__(
        self,
        space,
        *,
        method="iid",
        chunk_size=2048,
        memory_budget_bytes=2 << 30,
        execution="auto",
        validate=False,
    ):
        validate_execution(execution)
        if method != "iid":
            raise ValueError("expected sampling method iid")
        self.space, self.method = space, method
        self.chunk_size, self.memory_budget_bytes = map(index, (chunk_size, memory_budget_bytes))
        if min(self.chunk_size, self.memory_budget_bytes) < 1:
            raise ValueError("chunk size and workspace budget must be positive")
        self.execution, self.validate = execution, validate

    @torch.no_grad()
    def sample(self, model, *, n_samples, generator, state=None):
        n_samples = index(n_samples)
        if state is not None or n_samples < 0:
            raise ValueError("AR sampling needs nonnegative n_samples and no persistent state")
        if getattr(model, "space", self.space) is not self.space:
            raise ValueError("model and sampler must have the same space")
        device = generator.device
        if isinstance(model, torch.nn.Module) and any(
            t.device != device for t in (*model.parameters(), *model.buffers())
        ):
            raise ValueError("model and sampler generator must use the same device")
        conditional = conditional_log_probs.resolve(model)
        if conditional is None:
            raise TypeError("AR sampling requires conditional_log_probs")
        length = len(self.space.dims)
        if not n_samples:
            return SampleBatch(torch.empty((0, length), device=device, dtype=torch.int64)), None
        finish = finalize_autoregressive.resolve(model)
        row_bytes = 8 * length + 16
        space_left = self.memory_budget_bytes - n_samples * row_bytes
        chunk = min(self.chunk_size, space_left // (row_bytes + 48 * max(self.space.dims)))
        if chunk < 1:
            raise MemoryError("IID output and conditional workspace exceed sampling budget")
        x = torch.empty((n_samples, length), device=device, dtype=torch.int64)
        logs = None
        for start in range(0, n_samples, chunk):
            batch = x[start : start + chunk]
            logp = torch.zeros(len(batch), device=device, dtype=torch.float64)
            for site, dim in enumerate(self.space.dims):
                prefix = batch[:, :site]
                values = conditional(prefix, site=site)
                if (
                    values is None
                    or values.shape != (len(batch), dim)
                    or values.dtype != torch.float64
                    or values.device != device
                ):
                    raise ValueError(
                        "conditional_log_probs must return FP64 [batch, local_dim] on the input device"
                    )
                if self.validate:
                    node = self.space.prefix_constraint.initial(len(batch), device=device)
                    for j in range(site):
                        node = self.space.prefix_constraint.advance(
                            node, site=j, values=batch[:, j]
                        )
                    legal = self.space.prefix_constraint.allowed(node, site=site)
                    if (
                        not torch.allclose(values.logsumexp(-1), torch.zeros_like(logp), atol=1e-11)
                        or not values[~legal].isneginf().all()
                    ):
                        raise ValueError("invalid normalization or nonzero forbidden probability")
                choice = torch.multinomial(values.exp(), 1, generator=generator)
                batch[:, site] = choice[:, 0]
                logp += values.gather(1, choice)[:, 0]
            value = None if finish is None else finish(batch, log_probability=logp)
            if value is None:
                value = model(batch)
            value = check_wavefunction_values(value, batch)
            if logs is None:
                logs = value.new_empty(n_samples)
            logs[start : start + len(batch)] = value
        return SampleBatch(x, log_psi=logs), None
