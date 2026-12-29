"""Bounded enumeration, constrained random states, and multiword encoding."""

from math import log
from operator import index
from typing import TYPE_CHECKING, SupportsIndex

import torch

if TYPE_CHECKING:
    from ._space import Space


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

    def __init__(self, space: "Space") -> None:
        self.space = space
        self._tables = {}
        self._unconstrained_dims = {}
        self._uniform_log_probability = -sum(map(log, space.dims)) if not space.axes else None

    def _on(self, device):
        if device not in self._tables:
            levels = []
            for table in self.space.prefix_constraint.tables("cpu"):
                valid = table >= 0
                count = valid.sum(1)
                # Stable partition preserves the old viable-ID order and RNG replay.
                choices = (~valid).long().argsort(dim=1, stable=True)
                levels.append(
                    (
                        table.to(device),
                        choices.to(device),
                        -count.to(torch.float64).log().to(device),
                        count.to(device),
                    )
                )
            self._tables[device] = levels
        return self._tables[device]

    def sample(
        self, size: SupportsIndex, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return legal state IDs [B,L] and the log joint proposal probability [B]."""
        size = index(size)
        if size < 0:
            raise ValueError("size must be nonnegative")
        device = generator.device
        uniforms = torch.rand(
            (len(self.space.dims), size), device=device, dtype=torch.float64, generator=generator
        )
        if self._uniform_log_probability is not None:
            dims = self._unconstrained_dims.get(device)
            if dims is None:
                dims = torch.tensor(self.space.dims, dtype=torch.float64, device=device)
                self._unconstrained_dims[device] = dims
            states = (uniforms.T * dims).to(torch.int64).contiguous()
            return states, self.log_probability(states)
        node = torch.zeros(size, device=device, dtype=torch.int64)
        columns = []
        log_probability = torch.zeros(size, device=device, dtype=torch.float64)
        for u, (transitions, choices, log_probs, counts) in zip(
            uniforms, self._on(device), strict=True
        ):
            state = choices[node, (u * counts[node]).long()]
            log_probability.add_(log_probs[node])
            columns.append(state)
            node = transitions[node, state]
        return torch.stack(columns, dim=1), log_probability

    def log_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Compute proposal log probabilities for previously validated legal states."""
        if self._uniform_log_probability is not None:
            return x.new_full((len(x),), self._uniform_log_probability, dtype=torch.float64)
        node = torch.zeros(len(x), dtype=torch.int64, device=x.device)
        log_probability = torch.zeros(len(x), dtype=torch.float64, device=x.device)
        for site, (transitions, _, log_probs, _) in enumerate(self._on(x.device)):
            log_probability.add_(log_probs[node])
            node = transitions[node, x[:, site]]
        return log_probability


def pack_configurations(space: "Space", x: torch.Tensor) -> torch.Tensor:
    """Pack legal states into int64 [B,words], low bits first, with no word-count limit."""
    return pack_ids(space.check(x), max(1, (max(space.dims) - 1).bit_length()))


def pack_ids(x, bits):
    """Pack validated site IDs using the same low-first word layout."""
    per_word = 64 // bits
    shifts = bits * torch.arange(min(per_word, x.shape[1]), device=x.device)
    return torch.stack(
        [(word << shifts[: word.shape[1]]).sum(1) for word in x.split(per_word, dim=1)], dim=1
    )


def lookup_packed(keys, table):
    """Return the matching index or -1. A single-word table must be sorted and nonempty."""
    if keys.shape[1] == 1:
        slot = torch.searchsorted(table[:, 0].contiguous(), keys[:, 0].contiguous()).clamp_max_(
            len(table) - 1
        )
        return torch.where(table[slot, 0] == keys[:, 0], slot, -1)
    # Assign IDs to complete words. Equal hashes or shared low words cannot alias.
    _, inverse = torch.unique(torch.cat((table, keys)), dim=0, return_inverse=True)
    owners = inverse.new_full((len(inverse),), -1)
    owners[inverse[: len(table)]] = torch.arange(len(table), device=keys.device)
    return owners[inverse[len(table) :]]


def unique_word_indices(keys):
    """Return representatives and inverse indices for a batch of packed words."""
    order = keys[-1].argsort(stable=True)
    for key in reversed(keys[:-1]):
        order = order[key[order].argsort(stable=True)]
    heads = torch.ones(len(order), dtype=torch.bool, device=order.device)
    heads[1:] = keys[0][order[1:]] != keys[0][order[:-1]]
    for key in keys[1:]:
        heads[1:] |= key[order[1:]] != key[order[:-1]]
    inverse = torch.empty_like(order)
    inverse[order] = heads.cumsum(0) - 1
    return order[heads], inverse


def unpack_configurations(space: "Space", words: torch.Tensor) -> torch.Tensor:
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


def fixed_spin_projection(charges, sector):
    """Recognize selected copies of the spatial (0,+1,-1,0) spin projection."""
    targets = {
        target
        for axis, target in sector.items()
        if charges[0][0].types[axis] == "U1"
        and all(tuple(q.values[axis] for q in site) == (0, 1, -1, 0) for site in charges)
    }
    if len(targets) > 1:
        raise ValueError("conflicting targets for equivalent spin projection axes")
    return next(iter(targets), None)


def spin_exchange_invariant(space):
    """Swapping α and β on two sites must cancel on every selected axis."""
    reference = space.charges[0][1] - space.charges[0][2]
    for site in space.charges[1:]:
        difference = site[1] - site[2]
        if any(difference.values[i] != reference.values[i] for i in space.axes):
            return False
    return True


def fermion_layout(space):
    """Return bit width, fixed electron count and optional physical 2Sz."""
    dimensions = set(space.dims)
    groups = space.charges[0][0].types
    if dimensions not in ({2}, {4}) or groups.count("U1Fermi") != 1:
        raise ValueError("a fixed-electron SZ or SGF space is required")
    bits = 1 if dimensions == {2} else 2
    axis = groups.index("U1Fermi")
    ordering = (0, 1) if bits == 1 else (0, 1, 1, 2)
    sector = dict(zip(space.axes, space.target, strict=True))
    if axis not in sector or any(
        tuple(q.values[axis] for q in site) != ordering for site in space.charges
    ):
        raise ValueError(
            "a fixed-electron axis and the standard molecular occupation order are required"
        )
    n_electrons = sector[axis]
    if not 0 <= n_electrons <= bits * len(space.dims):
        raise ValueError("electron count is outside the orbital space")
    ms2 = fixed_spin_projection(space.charges, sector) if bits == 2 else None
    if ms2 is not None and (
        (n_electrons - ms2) % 2 or abs(ms2) > min(n_electrons, 2 * len(space.dims) - n_electrons)
    ):
        raise ValueError("spin projection is incompatible with the electron count")
    return bits, n_electrons, ms2
