"""Metropolis transition rules for ordinary int64 configuration tensors."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import combinations, combinations_with_replacement, product, repeat
from operator import index
from typing import Protocol

import torch

from nqs_torch._dispatch import use_triton_fermion_moves
from nqs_torch.hilbert import Space

from ._bonds import active_hop
from ._hamiltonian import HamiltonianRule
from ._independent import IndependentRule

__all__ = [
    "CompositeRule",
    "ConstrainedRule",
    "DoubleExcitationRule",
    "ExchangeRule",
    "FermionExchangeRule",
    "FermionHopRule",
    "HamiltonianRule",
    "IndependentRule",
    "LocalRule",
    "MetropolisRule",
    "SpinExchangeRule",
    "UniformExcitationRule",
]


class MetropolisRule(Protocol):
    """Propose states and log(q(reverse)/q(forward)); None denotes symmetry.

    Invalid local IDs or out-of-sector proposals are rejected by the sampler.
    A custom rule supplies the unconditional log ratio for every possible move.
    Born NES can also call an optional propose_born(space, x, tuples, *, generator)
    on the current row batch x and its [B,K,L] tuples. Return the same pair
    with the reverse probability evaluated on the proposed tuples.
    """

    def __call__(
        self, space: Space, x: torch.Tensor, /, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


def _check_move(x, proposed, correction):
    if (
        not isinstance(proposed, torch.Tensor)
        or proposed.dtype != torch.int64
        or proposed.device != x.device
        or proposed.shape != x.shape
    ):
        raise ValueError("rules must return int64 proposals matching the chain batch")
    if correction is not None and (
        not isinstance(correction, torch.Tensor)
        or correction.shape != (len(x),)
        or correction.device != x.device
        or not correction.is_floating_point()
    ):
        raise ValueError("proposal log ratios must be real [n_chains] on the same device")


def _sweep_size(rule, size):
    """A tuple schedules complete MH transitions in deterministic order."""
    if isinstance(rule, tuple) and not callable(rule):
        if not rule or not all(callable(step) for step in rule):
            raise ValueError("a sweep requires a nonempty tuple of callable proposal rules")
        if size is not None and index(size) != len(rule):
            raise ValueError("sweep_size must match the number of ordered proposal rules")
        return len(rule)
    return 1 if size is None else index(size)


def _sweep_rules(rule, size):
    if isinstance(rule, tuple) and not callable(rule):
        # Staged runs can replace either field between sample calls.
        _sweep_size(rule, size)
        return rule
    return repeat(rule, size)


def _propose_row(rule, space, x, tuples, *, generator):
    if tuples is not None and (propose := getattr(rule, "propose_born", None)) is not None:
        return propose(space, x, tuples, generator=generator)
    return rule(space, x, generator=generator)


class LocalRule:
    """Choose a random site and a uniform local state ID, possibly the current one."""

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        sites = torch.randint(x.shape[1], (len(x), 1), device=x.device, generator=generator)
        dims = x.new_tensor(space.dims)
        u = torch.rand(sites.shape, dtype=torch.float64, device=x.device, generator=generator)
        return x.scatter(1, sites, (u * dims[sites]).long()), None


class ExchangeRule:
    """Exchange local state IDs at two independently chosen sites."""

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        sites = torch.randint(x.shape[1], (len(x), 2), device=x.device, generator=generator)
        return x.scatter(1, sites, x.gather(1, sites.flip(1))), None


def _fermion_layout(space, x):
    bits, ne, ms2 = space.fermion_layout
    populations = (ne,) if ms2 is None else ((ne + ms2) // 2, (ne - ms2) // 2)
    width = x.shape[1] * (bits if ms2 is None else 1)
    return bits, ms2, populations, width


def _fermion_channels(x, bits, ms2):
    occupation = x if bits == 1 else torch.stack((x & 1, (x >> 1) & 1), dim=-1).flatten(1)
    channels = (
        occupation[:, None, :]
        if ms2 is None
        else occupation.reshape(len(x), x.shape[1], 2).transpose(1, 2)
    )
    return occupation, channels


def _fermion_moves(space, x, generator, degree):
    bits, ms2, populations, width = _fermion_layout(space, x)
    shape = (len(x), degree)
    channel = torch.randint(len(populations), shape, device=x.device, generator=generator)
    draws = [
        (
            torch.randint(max(1, count), shape, device=x.device, generator=generator),
            torch.randint(max(1, width - count), shape, device=x.device, generator=generator),
        )
        for count in populations
    ]
    return _apply_fermion_moves(x, bits, ms2, populations, width, channel, draws)


def _apply_fermion_moves(x, bits, ms2, populations, width, channel, draws):
    degree = channel.shape[1]
    if use_triton_fermion_moves(x, bits, ms2):
        from nqs_torch._kernels.triton.sampler.excitation import fermion_moves

        return fermion_moves(x, channel, draws), None
    occupation, channels = _fermion_channels(x, bits, ms2)
    # Per spin channel, occupied IDs come first. Each list has a fixed length.
    positions = torch.arange(width, device=x.device)
    permutation = (positions + width * (channels == 0)).argsort(dim=-1)
    occupied, virtual = torch.zeros_like(channel), torch.zeros_like(channel)
    valid = torch.ones_like(channel, dtype=torch.bool)
    for s, count in enumerate(populations):
        if count in (0, width):
            valid &= channel != s
        sources, reverse_targets = draws[s]
        targets = width - 1 - reverse_targets
        occupied = torch.where(channel == s, permutation[:, s].gather(1, sources), occupied)
        virtual = torch.where(channel == s, permutation[:, s].gather(1, targets), virtual)
    if len(populations) == 2:
        occupied, virtual = 2 * occupied + channel, 2 * virtual + channel
    legal = valid.all(1)
    if degree == 2:
        legal &= (occupied[:, 0] != occupied[:, 1]) & (virtual[:, 0] != virtual[:, 1])
    candidate = occupation.scatter(1, occupied, 0).scatter_(1, virtual, 1)
    if bits == 2:
        candidate = candidate[:, ::2] + 2 * candidate[:, 1::2]
    return torch.where(legal[:, None], candidate, x), None


class FermionHopRule:
    """Propose a global hop or an exchange on a list of site pairs.

    Fixed pairs are sampled symmetrically, including blocked hops. With
    active=True, sample a legal spin hop or one self loop and correct for
    the different forward and reverse neighborhood sizes.
    """

    def __init__(
        self, pairs: Iterable[Iterable[int]] | None = None, *, active: bool = False
    ) -> None:
        self.active = active
        if active and pairs is None:
            raise ValueError("active hops require site pairs")
        if pairs is not None:
            pairs = tuple(tuple(map(index, pair)) for pair in pairs)
            if not pairs or any(len(pair) != 2 for pair in pairs):
                raise ValueError("pairs must contain two site positions per edge")
            if active:
                if any(i == j for i, j in pairs):
                    raise ValueError("bonds must have distinct endpoints")
                pairs = tuple(sorted({(min(i, j), max(i, j)) for i, j in pairs}))
        self.pairs: tuple[tuple[int, ...], ...] | None = pairs
        self._pairs_on = {}

    def storage_tensors(self) -> Iterator[torch.Tensor]:
        yield from self._pairs_on.values()

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.pairs is None:
            return _fermion_moves(space, x, generator, degree=1)
        bits, _, _ = space.fermion_layout
        key = (x.device, x.shape[1])
        if key not in self._pairs_on:
            if any(i < 0 or i >= x.shape[1] for edge in self.pairs for i in edge):
                raise ValueError("an orbital pair is outside the space")
            self._pairs_on[key] = x.new_tensor(self.pairs)
        if self.active:
            return active_hop(x, self._pairs_on[key], bits, generator)
        edge = torch.randint(len(self.pairs), (len(x),), device=x.device, generator=generator)
        spin = torch.randint(bits, (len(x),), device=x.device, generator=generator)
        site = self._pairs_on[key][edge]
        occupations = x.gather(1, site)
        exchange = (occupations[:, 0] ^ occupations[:, 1]) & (1 << spin)
        return x.scatter(1, site, occupations ^ exchange[:, None]), None


@dataclass(frozen=True)
class FermionExchangeRule:
    """One symmetric bond update for sites encoded as up + 2 * down.

    Supply a tuple of rules to MetropolisSampler for an ordered exchange sweep.
    On two unequal spin bits, propose either single hop with probability 1/4
    each and a full exchange with probability 3/8. With one unequal bit both
    moves coincide. A 1/8 self loop breaks periodicity, even for flat weights.
    """

    i: int
    j: int

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        if space.fermion_layout[0] != 2:
            raise ValueError("FermionExchangeRule requires spatial orbital occupations")
        if not (0 <= self.i < x.shape[1] and 0 <= self.j < x.shape[1] and self.i != self.j):
            raise ValueError("expected two different site indices in the space")
        diff = x[:, self.i] ^ x[:, self.j]
        draw = torch.randint(8, diff.shape, device=x.device, generator=generator)
        # The XOR difference is identical after the move, including its reverse.
        flip = torch.where((diff == 3) & (draw <= 4), 1 + (draw & 1), diff)
        flip = torch.where(draw == 0, 0, flip)
        y = x.clone()
        y[:, self.i] ^= flip
        y[:, self.j] ^= flip
        return y, None


class SpinExchangeRule:
    """Swap the spins of two singly occupied spatial orbitals.

    Choose one up-only and one down-only site uniformly. If either set is
    empty, stay put. Combine with charge-changing moves to explore different
    spatial occupations.
    """

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        bits, _, ms2 = space.fermion_layout
        if bits != 2:
            raise ValueError("SpinExchangeRule requires spatial orbital occupations")
        u = torch.rand((len(x), 2), dtype=torch.float64, device=x.device, generator=generator)
        if use_triton_fermion_moves(x, bits, ms2):
            from nqs_torch._kernels.triton.sampler.excitation import spin_exchange

            return spin_exchange(x, u), None
        mask = torch.stack((x == 1, x == 2), dim=1)
        count = mask.sum(-1)
        rank = (u * count).long() + 1
        chosen = (mask & (mask.cumsum(-1) == rank[..., None])).any(1)
        # A swap preserves both set sizes, hence the reverse probability.
        active = (count > 0).all(1, keepdim=True)
        return torch.where(chosen & active, 3 - x, x), None


class DoubleExcitationRule:
    """Two distinct occupied-to-empty hops, with overlap attempts kept as nulls."""

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        return _fermion_moves(space, x, generator, degree=2)


class UniformExcitationRule:
    """Draw uniformly from singles, optional doubles and one null move.

    Fixed channel populations give the same count for the forward and reverse
    neighborhoods. With ``include_doubles=False``, every occupied-to-empty
    pair has the same probability, even for unequal spin populations.
    The sampler still rejects any violation of additional charges.
    """

    def __init__(self, *, include_doubles: bool = True):
        self.include_doubles = include_doubles
        self._layouts = {}

    def storage_tensors(self) -> Iterator[torch.Tensor]:
        for _, *tables in self._layouts.values():
            yield from tables

    def _layout(self, device, width, populations):
        key = (device, width, populations, self.include_doubles)
        if key in self._layouts:
            return self._layouts[key]
        groups = range(len(populations))
        sentinel = width * len(populations)
        filled = [range(s * width, s * width + n) for s, n in enumerate(populations)]
        empty = [range(s * width + n, (s + 1) * width) for s, n in enumerate(populations)]
        donors, acceptors, limits, offsets = [], [], [], []

        def append(sources, targets):
            if sources and targets:
                start = limits[-1] if limits else 0
                offsets.append((start, len(donors), len(acceptors), len(targets)))
                donors.extend(sources)
                acceptors.extend(targets)
                limits.append(start + len(sources) * len(targets))

        append([(sentinel, sentinel)], [(sentinel, sentinel)])
        for s in groups:
            append([(i, sentinel) for i in filled[s]], [(i, sentinel) for i in empty[s]])
        if self.include_doubles:
            for s, t in combinations_with_replacement(groups, 2):
                if s == t:
                    append(list(combinations(filled[s], 2)), list(combinations(empty[s], 2)))
                else:
                    append(list(product(filled[s], filled[t])), list(product(empty[s], empty[t])))
        tables = (torch.tensor(a, device=device) for a in (limits, offsets, donors, acceptors))
        self._layouts[key] = (limits[-1], *tables)
        return self._layouts[key]

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, None]:
        bits, ms2, populations, width = _fermion_layout(space, x)
        total, limits, offsets, donors, acceptors = self._layout(x.device, width, populations)
        draw = torch.randint(total, (len(x),), device=x.device, generator=generator)
        if use_triton_fermion_moves(x, bits, ms2):
            from nqs_torch._kernels.triton.sampler.excitation import uniform_moves

            return uniform_moves(x, draw, limits, offsets, donors, acceptors, populations), None
        occupation, channels = _fermion_channels(x, bits, ms2)
        lower, i, j, stride = offsets[torch.searchsorted(limits, draw, right=True)].unbind(1)
        rank = draw - lower
        positions = torch.arange(width, device=x.device)
        ordered = (positions + width * (channels == 0)).argsort(dim=-1)
        if len(populations) == 2:
            ordered = 2 * ordered + torch.arange(2, device=x.device)[None, :, None]
        ordered = torch.cat((ordered.flatten(1), x.new_full((len(x), 1), occupation.shape[1])), 1)
        occupied = ordered.gather(1, donors[i + rank // stride])
        virtual = ordered.gather(1, acceptors[j + rank % stride])
        padded = torch.cat((occupation, x.new_zeros((len(x), 1))), 1)
        candidate = padded.scatter_(1, occupied, 0).scatter_(1, virtual, 1)[:, :-1]
        if bits == 2:
            candidate = candidate[:, ::2] + 2 * candidate[:, 1::2]
        return candidate, None


class ConstrainedRule:
    """Independent, full-support constrained proposal with a Hastings correction."""

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proposal = space.constrained_proposal
        states, log_q_forward = proposal.sample(len(x), generator=generator)
        return states, proposal.log_probability(x) - log_q_forward


@dataclass(frozen=True)
class CompositeRule:
    """Choose a component per chain. Each component defines its own MH transition."""

    rules: tuple[MetropolisRule, ...]
    probabilities: tuple[float, ...] | None = None
    _weights: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        if not self.rules or not all(map(callable, self.rules)):
            raise ValueError("provide at least one Metropolis rule")
        if self.probabilities is not None:
            from math import isfinite

            if len(self.probabilities) != len(self.rules) or any(
                not isfinite(p) or p <= 0 for p in self.probabilities
            ):
                raise ValueError("provide one finite, positive weight per rule")
            probabilities = tuple(map(float, self.probabilities))
            if not isfinite(sum(probabilities)):
                raise ValueError("sum of component weights must be finite")
            object.__setattr__(self, "probabilities", probabilities)

    def storage_tensors(self) -> Iterator[torch.Tensor]:
        yield from self._weights.values()
        for rule in self.rules:
            yield from getattr(rule, "storage_tensors", tuple)()

    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._propose(space, x, None, generator=generator)

    def propose_born(
        self, space: Space, x: torch.Tensor, tuples: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._propose(space, x, tuples, generator=generator)

    def _propose(self, space, x, tuples, *, generator):
        if not len(x):
            return x, x.new_empty(0, dtype=torch.float64)
        if self.probabilities is None:
            selected = torch.randint(
                len(self.rules), (len(x),), device=x.device, generator=generator
            )
        else:
            weights = self._weights.get(x.device)
            if weights is None:
                weights = self._weights[x.device] = x.new_tensor(
                    self.probabilities, dtype=torch.float64
                )
            selected = torch.multinomial(weights, len(x), replacement=True, generator=generator)
        candidate = x
        correction = torch.zeros(len(x), dtype=torch.float64, device=x.device)
        for i, rule in enumerate(self.rules):
            proposed, log_ratio = _propose_row(rule, space, x, tuples, generator=generator)
            _check_move(x, proposed, log_ratio)
            mask = selected == i
            candidate = torch.where(mask[:, None], proposed, candidate)
            if log_ratio is not None:
                correction = torch.where(mask, log_ratio, correction)
        return candidate, correction


def _has_fermion_layout(space):
    """Only the validated fixed-population encoding admits electron moves."""
    try:
        space.fermion_layout
    except (AttributeError, ValueError):
        return False
    return True


def _default_sweep(space, size):
    if not _has_fermion_layout(space):
        return ConstrainedRule()
    single = UniformExcitationRule(include_doubles=False)
    cycle = (single, single, single, ConstrainedRule())
    # Preserve explicit attempt budgets, including one-step sweeps. For short
    # or uneven sweeps randomize the same kernels instead of dropping jumps.
    return (
        cycle
        if size is None or index(size) == len(cycle)
        else CompositeRule((single, cycle[-1]), (0.75, 0.25))
    )
