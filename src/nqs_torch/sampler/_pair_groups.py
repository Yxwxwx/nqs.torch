"""Independent streams for vectorized groups of frozen Kramers walkers."""

from dataclasses import replace

import torch

from .rules import _apply_fermion_moves


class GroupProposals:
    """Generate small blocks per logical group, then apply the usual fermion hops."""

    block = 8

    def __init__(self, seeds, device, chains, k, sites, n):
        self.rng = [torch.Generator(device=device).manual_seed(s) for s in seeds]
        self.local = chains // len(seeds)
        self.k, self.sites, self.n = k, sites, n
        self.device = device

    def _rows(self, values):
        slots = values.view(*values.shape[:-1], self.k, self.sites).topk(self.n, dim=-1).indices
        return slots.new_zeros((*slots.shape[:-1], self.sites)).scatter_(-1, slots, 1)

    def start(self, invalid=None):
        # Finished groups must not advance their streams on another group's redraw.
        use = (
            [True] * len(self.rng)
            if invalid is None
            else invalid.view(len(self.rng), -1).any(1).tolist()
        )
        shape = (self.local, self.k * self.sites)
        return self._rows(
            torch.cat(
                [
                    torch.rand(shape, device=self.device, dtype=torch.float64, generator=g)
                    if active
                    else torch.zeros(shape, device=self.device, dtype=torch.float64)
                    for active, g in zip(use, self.rng, strict=True)
                ]
            )
        )

    def proposals(self, steps):
        for i in range(0, steps, self.block):
            count = min(self.block, steps - i)

            def integer(high):
                return torch.cat(
                    [
                        torch.randint(high, (count, self.local), device=self.device, generator=g)
                        for g in self.rng
                    ],
                    1,
                )

            slot = integer(self.k)
            src = integer(self.n).unsqueeze(2)
            dest = integer(self.sites - self.n).unsqueeze(2)
            u = torch.cat(
                [
                    torch.rand(
                        (count, self.local, 3 + self.k * self.sites),
                        device=self.device,
                        dtype=torch.float64,
                        generator=g,
                    )
                    for g in self.rng
                ],
                1,
            )
            fresh = self._rows(u[:, :, 3:])
            for j in range(count):
                yield slot[j], src[j], dest[j], fresh[j], u[j, :, :3].T

    def hop(self, x, src, dest):
        return _apply_fermion_moves(
            x, 1, None, (self.n,), self.sites, torch.zeros_like(src), [(src, dest)]
        )[0]


def extract_group(batch, group, groups, sweeps, rank):
    """Split a time-major draw without changing sweep order or local chain identity."""

    def take(t):
        return t.unflatten(0, (sweeps, groups, -1))[:, group].flatten(0, 1)

    x = take(batch.configurations)
    ids = torch.arange(len(x), device=x.device)
    local = len(x) // sweeps
    return replace(
        batch,
        configurations=x,
        log_measure=take(batch.log_measure),
        time_ids=ids // local,
        chain_ids=ids % local + rank * local,
        n_draws_local=len(x),
        fit_batch=None
        if batch.fit_batch is None
        else extract_group(batch.fit_batch, group, groups, sweeps, rank),
    )
