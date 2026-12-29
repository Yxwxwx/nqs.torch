"""Physical-row proposals and mixture densities shared by guided and tuple samplers."""

from __future__ import annotations

from math import log

import torch

from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.wavefunction import conditional_log_probs, log_born_normalizer, sample_physical_rows

from ._autoregressive import AutoregressiveSampler


def _resolve_guide(space, guide):
    resolved = space.constrained_proposal if guide is None else guide
    if not hasattr(resolved, "sample") or not hasattr(resolved, "log_probability"):
        raise TypeError("guide must provide .sample(n, generator=...) and .log_probability(x)")
    return resolved


def _guide_jump(probability, generator):
    # Preserve the proposal stream at both endpoints without a host synchronization.
    coin = torch.rand(1, dtype=torch.float64, device=generator.device, generator=generator)
    return probability == 1.0 or (probability > 0.0 and coin.item() < probability)


def _guide_identity(guide) -> str:
    return f"{type(guide).__module__}.{type(guide).__qualname__}"


def _extract_components(target) -> list[torch.nn.Module]:
    """Extract single-state component modules from a container or sequence without importing models."""
    if isinstance(target, (list, tuple)):
        return list(target)
    if hasattr(target, "states") and hasattr(target, "n_states"):
        return list(target.states)
    if hasattr(target, "n_states") and hasattr(target, "state_view"):
        return [target.state_view(i) for i in range(int(target.n_states))]
    return [target]


def _ar_component(module: torch.nn.Module) -> torch.nn.Module:
    model = getattr(module, "model", None)
    if hasattr(module, "verify_immutable") and isinstance(model, torch.nn.Module):
        return _ar_component(model)
    return module


def _can_sample_ar(module: torch.nn.Module) -> bool:
    raw = _ar_component(module)
    return (
        conditional_log_probs.resolve(raw) is not None
        or sample_physical_rows.resolve(raw) is not None
    )


def _eval_log_abs_components(
    components: list[torch.nn.Module], x: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Return [B, M] FP64 log |psi_m(x)| for each component (exact -inf at nodes)."""
    m = len(components)
    if len(x) == 0:
        return torch.empty((0, m), dtype=torch.float64, device=x.device)
    cols = []
    for comp in components:
        parts = []
        for batch in x.split(chunk_size):
            vals = wavefunction_values(comp, batch)
            parts.append(vals.real.to(torch.float64))
        cols.append(torch.cat(parts, dim=0))
    return torch.stack(cols, dim=1)


def _mixture_density(components, log_w, comp_scales, guide, eps, chunk_size):
    """Use the same unnormalized physical measure for MH moves and proposal construction."""
    log_eps = log(eps) if eps > 0.0 else -float("inf")

    def eval_log_u(
        states_batch: torch.Tensor,
        known_log_r: torch.Tensor | None = None,
        *,
        log_abs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if log_abs is None:
            log_abs = _eval_log_abs_components(components, states_batch, chunk_size)
        terms = log_w[None, :] + 2.0 * (log_abs - comp_scales[None, :])
        if eps > 0.0:
            lr = (
                guide.log_probability(states_batch).to(torch.float64)
                if known_log_r is None
                else known_log_r
            )
            g_term = (log_eps + lr)[:, None]
            all_terms = torch.cat((terms, g_term), dim=1)
        else:
            all_terms = terms
        return torch.logsumexp(all_terms, dim=1)

    return eval_log_u


class _ARMixture:
    """Normalized independent row proposal, frozen for one sampling call."""

    def __init__(self, space, components, weights, guide, strength, chunk_size):
        self.components = [_ar_component(c) for c in components]
        self.sampler = AutoregressiveSampler(space, method="iid", chunk_size=chunk_size)
        self.sites = len(space.dims)
        self.chunk_size = chunk_size
        self.guide = guide
        self.with_guide = strength > 0
        self.probabilities = torch.cat((weights, weights.new_tensor([strength]))) / (
            weights.sum() + strength
        )
        self.log_weights = self.probabilities.log()
        norms = []
        for model in self.components:
            value = log_born_normalizer(model, space=space, device=weights.device)
            norms.append(weights.new_zeros(()) if value is None else value.to(weights).reshape(()))
        self.log_norms = torch.stack(norms)

    def log_probability(self, rows):
        # Remove the frozen-state gauge before forming the normalized physical density.
        la = _eval_log_abs_components(self.components, rows, self.chunk_size)
        terms = self.log_weights[:-1] + 2.0 * la - self.log_norms
        if self.with_guide:
            guide = self.log_weights[-1] + self.guide.log_probability(rows).to(torch.float64)
            terms = torch.cat((terms, guide[:, None]), 1)
        return torch.logsumexp(terms, dim=1)

    def sample(self, count, *, generator):
        labels = torch.multinomial(self.probabilities, count, replacement=True, generator=generator)
        # Preserve iid order within each component and synchronize the small histogram just once.
        order = labels.argsort(stable=True)
        sizes = labels.new_zeros(len(self.probabilities)).scatter_add_(
            0, labels, torch.ones_like(labels)
        )
        rows = labels.new_empty((count, self.sites))
        start = 0
        for column, size in enumerate(sizes.tolist()):
            if not size:
                continue
            if column == len(self.components):
                block, _ = self.guide.sample(size, generator=generator)
            else:
                batch, _ = self.sampler.sample(
                    self.components[column], n_samples=size, generator=generator
                )
                block = batch.configurations
            rows.index_copy_(0, order[start : start + size], block)
            start += size
        return rows, self.log_probability(rows)
