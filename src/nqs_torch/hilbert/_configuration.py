"""Bounded enumeration, constrained random states, and multiword encoding."""

from functools import cached_property
from math import log
from operator import index

import torch


def bounded_dimension(space, *, max_states, memory_budget_bytes, bytes_per_state):
    """Reject full-space work before allocating any state tensors."""
    max_states, budget = index(max_states), index(memory_budget_bytes)
    if max_states < 1 or budget < 1:
        raise ValueError("state and memory budgets must be positive")
    dimension = space.index.dimension
    if dimension == 0:
        raise ValueError("selected charge sector is empty")
    if dimension > max_states or dimension * bytes_per_state > budget:
        raise MemoryError(f"sector D={dimension} exceeds the enumeration budget")
    return dimension


class ConstrainedProposal:
    """Independent full-support proposal using viable local successors.

    The conditional distribution is uniform among viable local IDs at each
    site. Joint probabilities multiply along the path and need not be uniform.
    """

    def __init__(self, space):
        self.space = space
        self._tables = {}

    @cached_property
    def _levels(self):
        space = self.space
        if space.target not in space._suffix[0]:
            raise ValueError("selected charge sector is empty")
        levels = []
        remaining = [space.target]
        for site, suffix in zip(space.local, space._suffix[1:], strict=True):
            transition_rows, choice_rows, log_probabilities = [], [], []
            destinations = {}
            for rest in remaining:
                next_ids = []
                for q in site:
                    tail = space.add(rest, q, sign=-1)
                    next_ids.append(
                        destinations.setdefault(tail, len(destinations)) if tail in suffix else -1
                    )
                choices = [i for i, tail in enumerate(next_ids) if tail >= 0]
                log_probabilities.append(-log(len(choices)))
                transition_rows.append(next_ids)
                choice_rows.append(choices + [0] * (len(site) - len(choices)))
            levels.append((transition_rows, choice_rows, log_probabilities))
            remaining = tuple(destinations)
        return levels

    def _on(self, device):
        if device not in self._tables:
            self._tables[device] = [
                (
                    torch.tensor(transitions, device=device, dtype=torch.int64),
                    torch.tensor(choices, device=device, dtype=torch.int64),
                    torch.tensor(probabilities, device=device, dtype=torch.float64),
                    torch.tensor(
                        [sum(t >= 0 for t in row) for row in transitions],
                        device=device,
                        dtype=torch.int64,
                    ),
                )
                for transitions, choices, probabilities in self._levels
            ]
        return self._tables[device]

    def sample(self, size, *, generator):
        """Return legal state IDs [B,L] and the log joint proposal probability [B]."""
        size = index(size)
        if size < 0:
            raise ValueError("size must be nonnegative")
        device = generator.device
        node = torch.zeros(size, device=device, dtype=torch.int64)
        columns = []
        log_probability = torch.zeros(size, device=device, dtype=torch.float64)
        uniforms = torch.rand(
            (len(self.space.dims), size), device=device, dtype=torch.float64, generator=generator
        )
        for u, (transitions, choices, log_probs, counts) in zip(
            uniforms, self._on(device), strict=True
        ):
            state = choices[node, (u * counts[node]).long()]
            log_probability.add_(log_probs[node])
            columns.append(state)
            node = transitions[node, state]
        return torch.stack(columns, dim=1), log_probability

    def log_probability(self, x):
        """Compute proposal log probabilities for previously validated legal states."""
        node = torch.zeros(len(x), dtype=torch.int64, device=x.device)
        log_probability = torch.zeros(len(x), dtype=torch.float64, device=x.device)
        for site, (transitions, _, log_probs, _) in enumerate(self._on(x.device)):
            log_probability.add_(log_probs[node])
            node = transitions[node, x[:, site]]
        return log_probability


def pack_configurations(space, x):
    """Pack legal states into int64 [B,words], low bits first, with no word-count limit."""
    x = space.check(x)
    bits = max(1, (max(space.dims) - 1).bit_length())
    per_word = 64 // bits
    shifts = bits * torch.arange(min(per_word, x.shape[1]), device=x.device)
    return torch.stack(
        [(word << shifts[: word.shape[1]]).sum(1) for word in x.split(per_word, dim=1)], dim=1
    )


def unpack_configurations(space, words):
    """Decode a signed-word representation created by pack_configurations."""
    bits = max(1, (max(space.dims) - 1).bit_length())
    sites = len(space.dims)
    per_word = 64 // bits
    if (
        not isinstance(words, torch.Tensor)
        or words.dtype != torch.int64
        or words.ndim != 2
        or words.shape[1] != (sites + per_word - 1) // per_word
    ):
        raise ValueError("invalid int64 packed configuration shape")
    shifts = bits * torch.arange(min(per_word, sites), device=words.device)
    x = ((words[:, :, None] >> shifts) & ((1 << bits) - 1)).flatten(1)[:, :sites]
    return space.check(x)


def fermion_layout(space):
    """Return bit width, electron count and optional ms2 in the molecular basis."""
    dimensions = set(space.dims)
    if dimensions not in ({2}, {4}) or 0 not in space.axes:
        raise ValueError("a fixed-electron SZ or SGF space is required")
    bits = 1 if dimensions == {2} else 2
    ordering = (0, 1) if bits == 1 else (0, 1, 1, 2)
    if any(
        not all(q.types[0] == "U1Fermi" for q in site)
        or tuple(q.values[0] for q in site) != ordering
        for site in space.charges
    ):
        raise ValueError("electron axis 0 and the standard molecular occupation order are required")
    n_electrons = space.target[space.axes.index(0)]
    if not 0 <= n_electrons <= bits * len(space.dims):
        raise ValueError("electron count is outside the orbital space")
    ms2 = None
    if (
        bits == 2
        and 1 in space.axes
        and all(
            len(site[0].types) >= 2
            and site[0].types[1] == "U1"
            and tuple(q.values[1] for q in site) == (0, 1, -1, 0)
            for site in space.charges
        )
    ):
        ms2 = space.target[space.axes.index(1)]
        if (n_electrons - ms2) % 2 or abs(ms2) > min(
            n_electrons, 2 * len(space.dims) - n_electrons
        ):
            raise ValueError("spin projection is incompatible with the electron count")
    return bits, n_electrons, ms2
