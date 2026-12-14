"""Install validated chain starts without advancing RNGs on a failed rank."""

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope


def initialize_chains(owner, sampler, configurations, weights, *, states=None):
    rng = owner.sampler_rng
    device = rng.device

    def prepare():
        initialize = getattr(sampler, "initial_state", None)
        if initialize is None:
            raise TypeError("this sampler does not support explicit initial chains")
        if states is None and weights is None:
            # Keep the minimal hook for ordinary user samplers.
            return initialize(configurations, device=device)
        space = owner.space if states is not None else sampler.space
        rows = torch.as_tensor(configurations, device=device)
        if states is not None:
            if rows.ndim == 2:
                rows = rows.unsqueeze(0)
            if rows.ndim != 3 or rows.shape[1] != states:
                raise ValueError("expected NES tuples [K,L] or [N,K,L]")
            rows = space.check(rows.flatten(0, 1)).reshape_as(rows)
        else:
            rows = space.check(rows)
        if weights is not None:
            w = torch.as_tensor(weights, device=device)
            if w.is_complex() or w.shape != (len(rows),) or not len(rows):
                raise ValueError("initial weights must be a nonempty real vector [N]")
            w = torch.as_tensor(weights, dtype=torch.float64, device=device)
            if not ((w >= 0).all() & torch.isfinite(w).all() & (w.max() > 0)):
                raise ValueError(
                    "initial weights must be finite, nonnegative and have positive mass"
                )
            # Scale before summing to avoid overflowing the categorical CDF.
            ids = torch.multinomial(w / w.max(), sampler.n_chains, replacement=True, generator=rng)
            rows = rows[ids]
        return initialize(rows, device=device)

    with coordination_scope(owner.parallel, device):
        saved = rng.get_state() if weights is not None else None
        try:
            state = before_collective(prepare)
        except BaseException:
            if saved is not None:
                rng.set_state(saved)
            raise
    owner.reset()
    owner.sampler_state = state
    owner._memory_plan = None
