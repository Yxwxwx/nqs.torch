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
        i, j = np.tril_indices(n, k=-1)
        bounds = np.zeros((len(i), 3), dtype=np.int64)
        log_mass = np.full(len(i), -np.inf, dtype=np.longdouble)
        value, target, cdf = [], [], []
        offset = 0
        for i, j, a, b, h in _double_templates(pair_ids, antisym):
            source = j * (j - 1) // 2 + i
            order = np.argsort(-np.abs(h), kind="stable")
            h = h[order]
            k = int(np.count_nonzero(np.abs(h) >= threshold))
            bounds[source] = offset, offset + k, offset + len(h)
            offset += len(h)
            screen_end = min(k + _WEAK_DOUBLE_SCREEN, len(h))
            tail = h[screen_end:]
            if len(tail):
                log_weights = np.log(np.abs(tail).astype(np.longdouble))
                log_mass[source] = np.log(np.abs(tail).sum(dtype=np.longdouble))
                # Accumulate weak probabilities from the smallest nonzero coefficient.
                weak = static_cdf(log_weights[::-1])
            else:
                weak = np.empty(0, np.int64)
            cdf.append(np.concatenate((np.zeros(screen_end, np.int64), weak)))
            target.append(np.stack((a[order], b[order]), axis=1).astype(np.int32))
            value.append(h)
        mass = np.zeros(len(log_mass), dtype=np.float64)
        active = np.isfinite(log_mass)
        if active.any():
            # Use threshold units for both singles and static source buckets.
            mass[active] = np.maximum(
                np.exp(log_mass[active] - np.log(np.longdouble(threshold))),
                np.nextafter(0.0, 1.0),
            )
        self.source_mass = torch.as_tensor(mass, device=device)
        self.bounds = torch.as_tensor(bounds, device=device)
        self.targets = torch.as_tensor(
            np.concatenate(target) if target else np.empty((0, 2), np.int32), device=device
        )
        self.values = torch.as_tensor(
            np.concatenate(value) if value else np.empty(0), device=device, dtype=plan.dtype
        )
        self.cdf = torch.as_tensor(
            np.concatenate(cdf) if cdf else np.empty(0, np.int64), device=device
        )
        weak_width = int((bounds[:, 2] - bounds[:, 1]).max(initial=0))
        self.screen = min(_WEAK_DOUBLE_SCREEN, weak_width)
        self.max_tail = weak_width - self.screen
        pairs = np.stack(np.tril_indices(self.ne, k=-1)[::-1], axis=1)
        self.occupied_pairs = torch.as_tensor(pairs, device=device)
        self.max_head = int((bounds[:, 1] - bounds[:, 0]).max(initial=0))
        width = (self.max_head + self.screen + 1) * len(pairs)
        self.packed_slots = 0
        fixed = plan.fixed_sz if self.bits == 2 else (self.ne, 0)
        if triton and fixed is not None and n <= 128 and width <= 1 << 16:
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
        # Upper bound on strong slots visited in one row, before rejecting occupied targets.
        max_heads = np.sort(bounds[:, 1] - bounds[:, 0])[-len(pairs) :].sum() if len(pairs) else 0
        single_slots = len(self._packed_tables[0]) if self.packed_slots else len(self.singles)
        self.strong_slots = single_slots + int(max_heads)
        self.row_chunk = max(
            1, (1 << 18) // max(1, len(self.singles) + int(max_heads) + self.screen * len(pairs))
        )

    def sample_data(self, x):
        from .._kernels.triton.hamiltonian.packed import pack_cuda
        from .._kernels.triton.hamiltonian.qc_proposal import direct_candidates

        codes = pack_cuda(x, self.bits)
        diagonal, orb, values = direct_candidates(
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
            self.screen,
        )
        return codes, diagonal, orb, values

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

    def deterministic(self, x):
        """Exact diagonal and the legal singles and doubles at or above threshold."""
        occupied = self._occupied(x)
        prefix = occupied.cumsum(1) - occupied
        number = occupied.to(torch.float64)
        diagonal = number @ self.diag + 0.5 * ((number @ self.interaction) * number).sum(1)
        diagonal += self.constant
        value = self._single_values(occupied, number)
        magnitude = value.abs()
        row, single = ((magnitude >= self.threshold) & (magnitude > 0)).nonzero(as_tuple=True)
        singles = self._single_events(x, prefix, value, row, single)

        i, j, key = self._sources(occupied)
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
        occupied = self._occupied(x)
        prefix = occupied.cumsum(1) - occupied
        values = self._single_values(occupied, occupied.to(torch.float64))
        abs_single = values.abs()
        weak_single = (abs_single > 0) & (abs_single < self.threshold)
        single_mass = (abs_single.masked_fill(~weak_single, 0).log() - log(self.threshold)).exp()
        i, j, key = self._sources(occupied)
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
