"""Fixed-particle Slater–Condon singles and heat-bath doubles proposals."""

from math import log

import numpy as np
import torch

from ._proposal import (
    RNG_STEPS,
    ConnectionEvents,
    categorical,
    level_log_probability,
    quantile_levels,
    static_cdf,
)
from ._qc import _double_sign, _double_templates, _single_templates

_WEAK_DOUBLE_SCREEN = 16
_MAX_PAIR_SLOTS = 1 << 16


def _prefix_layout(bounds, pairs, accelerate):
    """Bound ragged strong lists and reinvest saved padding in Pauli screening."""
    start, cut, end = bounds.T
    lengths = cut - start
    longest = int(lengths.max(initial=0))
    # Distinct occupied pairs select distinct lists. Even the P longest lists
    # fit in this bound regardless of orbital order, occupation or spin sector.
    upper = int(np.sort(lengths)[-pairs:].sum()) if pairs else 0
    padded = longest * pairs
    # Release whole scan tiles. Avoid a prefix kernel and preserve the old
    # random partition if the saving is less than eight targets per pair.
    slots = padded - ((padded - upper) // 1024) * 1024
    weak = int((end - cut).max(initial=0))
    screen = min(_WEAK_DOUBLE_SCREEN, weak)
    original = padded + pairs * (screen + 1)
    if original <= _MAX_PAIR_SLOTS and padded - slots < 8 * pairs:
        slots = padded
    if accelerate and pairs and screen < weak:
        spare = min(original, _MAX_PAIR_SLOTS) - slots - pairs * (screen + 1)
        extra = max(0, spare // (8 * pairs)) * 8
        screen = min(weak, 64, screen + extra)
    return longest, upper, slots, screen, weak - screen, original


def _tail_distribution(values, bounds, screen, threshold):
    """Use the same cutoff for the stored mass and the conditional inverse CDF."""
    mass = np.zeros(len(bounds), dtype=np.float64)
    cdf = np.zeros(len(values), dtype=np.int64)
    for source, (_, cut, end) in enumerate(bounds):
        begin = cut + screen
        if begin >= end:
            continue
        tail = np.abs(values[begin:end]).astype(np.longdouble)
        # Accumulate from the smallest coefficient. Reserve a tick even for
        # rare transitions whose normalized weight would round to zero.
        cdf[begin:end] = static_cdf(np.log(tail[::-1]))
        mass[source] = max(tail.sum() / np.longdouble(threshold), np.nextafter(0.0, 1.0))
    return mass, cdf


class MolecularProposal:
    """One sorted static bucket per canonical source pair, with a strong/weak cut."""

    def __init__(self, plan, threshold, device, triton=False):
        self.constant = plan.constant
        self.triton = triton
        self.threshold = threshold
        self.ne = plan.ne
        self.bits = plan.bits
        h1, direct, mode_ids, pair_ids, antisym = plan._integrals
        self.diag, self.interaction = (t.to(device) for t in plan._diagonal)
        singles, field, h = _single_templates(h1, mode_ids, antisym)
        self.singles = torch.as_tensor(singles, device=device)
        self.field, self.h = (
            torch.as_tensor(a, device=device, dtype=plan.dtype) for a in (field, h)
        )
        n = len(h1)
        bounds = np.zeros((n * (n - 1) // 2, 3), dtype=np.int64)
        value, target = [], []
        offset = 0
        for i, j, a, b, h in _double_templates(pair_ids, antisym):
            source = j * (j - 1) // 2 + i
            order = np.argsort(-np.abs(h), kind="stable")
            h = h[order]
            k = int(np.count_nonzero(np.abs(h) >= threshold))
            bounds[source] = offset, offset + k, offset + len(h)
            offset += len(h)
            target.append(np.stack((a[order], b[order]), axis=1).astype(np.int32))
            value.append(h)
        pairs = np.stack(np.tril_indices(self.ne, k=-1)[::-1], axis=1)
        self.occupied_pairs = torch.as_tensor(pairs, device=device)
        fixed = plan.fixed_sz if self.bits == 2 else (self.ne, 0)
        accelerate = triton and fixed is not None and n <= 128
        self.max_head, max_heads, self.head_slots, self.screen, self.max_tail, original = (
            _prefix_layout(bounds, len(pairs), accelerate)
        )
        values = np.concatenate(value) if value else np.empty(0)
        mass, cdf = _tail_distribution(values, bounds, self.screen, threshold)
        self.source_mass = torch.as_tensor(mass, device=device)
        self.bounds = torch.as_tensor(bounds, device=device)
        self.targets = torch.as_tensor(
            np.concatenate(target) if target else np.empty((0, 2), np.int32), device=device
        )
        self.values = torch.as_tensor(values, device=device, dtype=plan.dtype)
        self.cdf = torch.as_tensor(cdf, device=device)
        width = self.head_slots + (self.screen + 1) * len(pairs)
        self.packed_slots = 0
        if accelerate and fixed is not None and width <= _MAX_PAIR_SLOTS:
            from ._qc_occupations import single_tables

            self.n = n // self.bits
            self.na, self.nb = fixed
            self._packed_tables = tuple(
                torch.from_numpy(np.ascontiguousarray(a)).to(device)
                for a in single_tables(
                    self.n, self.na, self.nb, self.bits, h1, direct, mode_ids, self.constant
                )
            )
            self.packed_slots = len(self._packed_tables[0]) + width
            # Keep established CUDA RNG partitions when replacing a padded plan.
            self.draw_slots = (
                len(self._packed_tables[0]) + original
                if original <= _MAX_PAIR_SLOTS
                else self.packed_slots
            )
            self.extra_row_bytes = (
                4 * self.head_slots if self.head_slots < self.max_head * len(pairs) else 0
            )
        single_slots = len(self._packed_tables[0]) if self.packed_slots else len(self.singles)
        self.strong_slots = single_slots + int(max_heads)
        self.row_chunk = max(
            1, (1 << 18) // max(1, len(self.singles) + int(max_heads) + self.screen * len(pairs))
        )

    def sample_packed(self, x, *, n_draws, generator, max_events):
        """Resolve screened sources and their conditional draws inside the proposal."""
        from .._kernels.triton.local_energy.sample import sample_rows

        centers, diagonal, orbital, dense = self.sample_data(x)
        offsets, selected, values, multiplier, capacity = sample_rows(
            dense,
            self.threshold,
            n_draws,
            generator,
            RNG_STEPS,
            source_count=len(self.occupied_pairs),
            max_events=max_events,
        )
        keys = self.sample_states(centers, orbital, selected, values, multiplier, generator)
        return centers, diagonal, offsets, keys, values, multiplier, capacity

    def sample_data(self, x):
        from .._kernels.triton.hamiltonian.packed import pack_cuda
        from .._kernels.triton.hamiltonian.qc_proposal import direct_candidates

        codes = pack_cuda(x, self.bits)
        diagonal, orbital, values = direct_candidates(
            codes,
            self._packed_tables,
            self.occupied_pairs,
            self.bounds,
            self.source_mass,
            self.targets,
            self.values,
            self.n,
            self.na,
            self.nb,
            self.bits,
            self.max_head,
            self.head_slots,
            self.screen,
        )
        return codes, diagonal, orbital, values

    def sample_states(self, codes, orb, selected, values, reweight, generator):
        from .._kernels.triton.hamiltonian.qc_proposal import direct_targets

        return direct_targets(
            codes,
            orb,
            self._packed_tables[0],
            self.occupied_pairs,
            self.bounds,
            self.targets,
            self.values,
            self.cdf,
            selected,
            values,
            reweight,
            generator,
            RNG_STEPS,
            self.n,
            self.na,
            self.bits,
            self.max_head,
            self.head_slots,
            self.screen,
            self.max_tail,
        )

    def _occupied(self, x):
        return torch.stack((x & 1, x >> 1), dim=-1).flatten(1) if self.bits == 2 else x

    def _sources(self, occupied):
        modes = torch.arange(occupied.shape[1], device=occupied.device)
        # Ordered occupied modes, independent of how many machine words encode them.
        order = torch.where(occupied != 0, modes, occupied.shape[1]).sort(dim=1).values
        i, j = order[:, : self.ne][:, self.occupied_pairs].unbind(2)
        key = j * (j - 1) // 2 + i
        return i, j, key

    def _states(self, x, row, *modes):
        if self.triton:
            from .._kernels.triton.hamiltonian.qc_proposal import flip_states

            return flip_states(x, row, *modes, bits=self.bits)
        states = x[row]
        event = torch.arange(len(row), device=x.device)
        for mode in modes:
            states[event, mode // self.bits] ^= 1 << (mode % self.bits)
        return states

    def _doubles(self, x, occupied, prefix, row, i, j, index, log_p=None):
        a, b = self.targets[index].unbind(1)
        take = ((occupied[row, a] == 0) & (occupied[row, b] == 0)).nonzero().flatten()
        row, i, j, a, b, index = (t[take] for t in (row, i, j, a, b, index))
        sign = _double_sign(i, j, a, b, *(prefix[row, k] for k in (i, j, a, b)))
        states = self._states(x, row, i, j, a, b)
        return ConnectionEvents(
            row, states, self.values[index] * sign, None if log_p is None else log_p[take]
        )

    def _single_values(self, occupied, number):
        i, a = self.singles.unbind(1)
        legal = (occupied[:, i] != 0) & (occupied[:, a] == 0)
        return (number.to(self.field.dtype) @ self.field + self.h).masked_fill(~legal, 0)

    def _single_events(self, x, prefix, values, row, slot, log_p=None):
        i, a = self.singles[slot].unbind(1)
        sign = 1 - 2 * ((prefix[row, i] + prefix[row, a] - (i < a).to(x.dtype)) & 1)
        return ConnectionEvents(row, self._states(x, row, i, a), values[row, slot] * sign, log_p)

    def _batch(self, x):
        occupied = self._occupied(x)
        prefix = occupied.cumsum(1) - occupied
        number = occupied.to(torch.float64)
        values = self._single_values(occupied, number)
        return occupied, prefix, number, values, values.abs(), self._sources(occupied)

    def sample_events(self, x, *, n_draws, generator):
        """Share the occupation and single-excitation pass within this batch only."""
        batch = self._batch(x)
        diagonal, strong = self._deterministic(x, batch)
        weak = self._draw(x, batch, n_draws, generator) if self.threshold and len(x) else None
        return diagonal, strong, weak

    def deterministic(self, x):
        """Exact diagonal and the legal singles and doubles at or above threshold."""
        return self._deterministic(x, self._batch(x))

    def _deterministic(self, x, batch):
        occupied, prefix, number, value, magnitude, (i, j, key) = batch
        diagonal = number @ self.diag + 0.5 * ((number @ self.interaction) * number).sum(1)
        diagonal += self.constant
        row, single = ((magnitude >= self.threshold) & (magnitude > 0)).nonzero(as_tuple=True)
        singles = self._single_events(x, prefix, value, row, single)

        bra, slots, pair = self._head_addresses(self.bounds[key])
        doubles = self._doubles(
            x, occupied, prefix, bra, i.flatten()[pair], j.flatten()[pair], slots
        )
        return diagonal, ConnectionEvents(
            torch.cat((singles.rows, doubles.rows)),
            torch.cat((singles.states, doubles.states)),
            torch.cat((singles.values, doubles.values)),
        )

    @staticmethod
    def _head_addresses(bounds):
        """Ragged head traversal, returning center, static slot and occupied pair index."""
        start, stop, _ = bounds.unbind(2)
        lengths = (stop - start).flatten()
        if not lengths.numel():
            empty = lengths.new_empty(0)
            return empty, empty, empty
        entry = torch.arange(lengths.numel(), device=start.device).repeat_interleave(lengths)
        addresses = start.flatten()[entry] + torch.arange(len(entry), device=start.device)
        addresses -= (lengths.cumsum(0) - lengths)[entry]
        return entry // start.shape[1], addresses, entry

    def _screened_mass(self, occupied, cut, stop):
        """Resolve occupation conflicts on the dominant weak double coefficients."""
        if not self.screen:
            return self.source_mass.new_empty((len(occupied), 0)), cut.new_empty((len(occupied), 0))
        slots = cut[..., None] + torch.arange(self.screen, device=cut.device)
        enabled = slots < stop[..., None]
        slots = slots.clamp_max(len(self.values) - 1).flatten(1)
        a, b = self.targets[slots].unbind(2)
        legal = enabled.flatten(1) & (occupied.gather(1, a.long()) == 0)
        legal &= occupied.gather(1, b.long()) == 0
        h = self.values[slots].abs().masked_fill(~legal, 0)
        return h, slots

    def draw(self, x, *, n_draws, generator):
        """Choose a legal short candidate or a draw from an unscreened static tail."""
        if not self.threshold or not len(x):
            return None
        return self._draw(x, self._batch(x), n_draws, generator)

    def _draw(self, x, batch, n_draws, generator):
        occupied, prefix, _, values, abs_single, (i, j, key) = batch
        weak_single = (abs_single > 0) & (abs_single < self.threshold)
        single_mass = (abs_single.masked_fill(~weak_single, 0).log() - log(self.threshold)).exp()
        _, cut, stop = self.bounds[key].unbind(2)
        start = torch.minimum(cut + self.screen, stop)
        front, front_slots = self._screened_mass(occupied, cut, stop)
        has_tail = stop > start
        valid = torch.cat((weak_single, front > 0, has_tail), dim=1)
        active = valid.any(1).nonzero().flatten()
        if not len(active):
            return None
        if not n_draws:
            raise ValueError("n_draws must be positive when the proposal has a weak tail")
        front_mass = (front[active].log() - log(self.threshold)).exp()
        mass = torch.cat((single_mass[active], front_mass, self.source_mass[key[active]]), dim=1)
        cdf = quantile_levels(mass, valid[active])
        u = torch.randint(
            RNG_STEPS, (2, len(active), n_draws), device=x.device, generator=generator
        )
        slot, log_p = categorical(cdf, u[0])
        row = active[:, None].expand_as(slot).flatten()
        slot, log_p = slot.flatten(), log_p.flatten()
        single = slot < len(self.singles)
        singles = self._single_events(x, prefix, values, row[single], slot[single], log_p[single])
        front_end = len(self.singles) + front.shape[1]
        screen = ((~single) & (slot < front_end)).nonzero().flatten()
        sampled = (slot >= front_end).nonzero().flatten()
        screen_index = slot[screen] - len(self.singles)
        tail_rows, tail_source = row[sampled], slot[sampled] - front_end
        begin, end = start[tail_rows, tail_source], stop[tail_rows, tail_source]
        index, log_target = self._weak_targets(begin, end, u[1].flatten()[sampled])
        sources = torch.cat((screen_index // max(self.screen, 1), tail_source))
        indices = torch.cat((front_slots[row[screen], screen_index], index))
        double_rows = torch.cat((row[screen], tail_rows))
        doubles = self._doubles(
            x,
            occupied,
            prefix,
            double_rows,
            i[double_rows, sources],
            j[double_rows, sources],
            indices,
            torch.cat((log_p[screen], log_p[sampled] + log_target)),
        )
        return ConnectionEvents(
            torch.cat((singles.rows, doubles.rows)),
            torch.cat((singles.states, doubles.states)),
            torch.cat((singles.values, doubles.values)),
            torch.cat((singles.log_probability, doubles.log_probability)),  # pyright: ignore[reportArgumentType]
        )

    def _weak_targets(self, begin, end, target):
        if self.triton:
            from .._kernels.triton.hamiltonian.qc_proposal import weak_targets

            return weak_targets(self.cdf, begin, end, target, self.max_tail, RNG_STEPS)
        lo, hi = begin, end
        for _ in range(self.max_tail.bit_length()):
            mid = (lo + hi) // 2
            below = self.cdf[torch.minimum(mid, end - 1)] <= target
            lo = torch.where((lo < hi) & below, mid + 1, lo)
            hi = torch.where(~below, mid, hi)
        prior = self.cdf[(lo - 1).clamp_min(0)].masked_fill(lo == begin, 0)
        return begin + end - 1 - lo, level_log_probability(self.cdf[lo] - prior)
