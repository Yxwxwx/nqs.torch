"""Bounded charge automaton for prefixes in the declared local basis order."""

from operator import index

import torch


def suffix_counts(space, budget=None):
    """Count reachable tails with Python integers, optionally bounding DP construction."""
    suffix = [{(0,) * len(space.axes): 1}]
    if budget is not None:
        # Conservative dict/set entry, tuple, integer charges and arbitrary-precision count.
        entry = 256 + 48 * len(space.axes) + sum(d.bit_length() for d in space.dims) // 8
        used = entry + 128 * (len(space.dims) + 1)
        if used > budget:
            raise MemoryError("suffix charge table exceeds the construction budget")
    for site in reversed(space.local):
        counts = {}
        for q in site:
            for tail, count in suffix[-1].items():
                total = space.add(q, tail)
                if budget is not None and total not in counts:
                    used += entry
                    if used > budget:
                        raise MemoryError("suffix charge table exceeds the construction budget")
                counts[total] = counts.get(total, 0) + count
        suffix.append(counts)
    return suffix[::-1]


class PrefixConstraint:
    """Legal successor table per site. Node zero at site zero is the root."""

    def __init__(self, space, *, memory_budget_bytes=256 << 20):
        budget = index(memory_budget_bytes)
        if budget < 1:
            raise ValueError("prefix table budget must be positive")
        suffix = suffix_counts(space, budget // 2)
        if space.target not in suffix[0]:
            raise ValueError("selected charge sector is empty")
        self.space = space
        levels = []
        remaining = [space.target]
        retained = 0
        for site, tails in zip(space.local, suffix[1:], strict=True):
            slots = len(remaining) * len(site)
            # Include temporary host lists/destination dictionary while building each level.
            if retained + slots * (320 + 48 * len(space.axes)) > budget // 2:
                raise MemoryError("prefix transitions exceed the construction budget")
            destinations = {}
            rows = []
            for rest in remaining:
                row = []
                for q in site:
                    tail = space.add(rest, q, sign=-1)
                    row.append(
                        destinations.setdefault(tail, len(destinations)) if tail in tails else -1
                    )
                rows.append(row)
            levels.append(torch.tensor(rows, dtype=torch.int64))
            retained += 8 * slots
            remaining = destinations
        self.nbytes = retained
        self._devices = {torch.device("cpu"): tuple(levels)}

    def tables(self, device):
        device = torch.device(device)
        if device not in self._devices:
            self._devices[device] = tuple(t.to(device) for t in self._devices[torch.device("cpu")])
        return self._devices[device]

    def initial(self, batch_size, *, device):
        return torch.zeros(batch_size, device=device, dtype=torch.int64)

    def allowed(self, node, *, site):
        return self.tables(node.device)[site][node] >= 0

    def advance(self, node, *, site, values):
        """Advance validated IDs; an illegal transition has destination -1."""
        return self.tables(node.device)[site][node, values]
