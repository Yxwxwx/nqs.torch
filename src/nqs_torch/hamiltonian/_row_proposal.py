"""Direct sampling of compiled local operator paths, including exact self-connections."""

import numpy as np
import torch

from nqs_torch._backend import on_configurations

from ._proposal import RNG_STEPS, ConnectionEvents, categorical, static_cdf

_SLOT_WORKSPACE = 1 << 17


class RowProposal:
    """Each weak event identifies one compiled (group, slot) before looking up its row."""

    def __init__(self, plan, threshold, device):
        self.constant = plan.constant
        self.dtype = plan.dtype
        groups, parity, _ = plan._on(torch.device("cpu"))
        self.parity = parity.to(device)
        self.groups = []
        weak_groups, weak_slots, weak_logs = [], [], []
        magnitude_type = np.clongdouble if self.dtype == torch.complex128 else np.longdouble
        for gid, (host, group) in enumerate(zip(plan._groups, groups)):
            _, targets, weights, coeffs, _ = host
            has_value = weights != 0
            self_hop = targets == np.arange(plan.max_width)
            diagonal = (has_value & self_hop).any(axis=2).all(axis=1)
            off_diagonal = has_value.any(axis=2).all(axis=1) & (has_value & ~self_hop).any(
                axis=(1, 2)
            )
            factor_bound = np.abs(weights.astype(magnitude_type)).max(axis=2)
            coefficient_bound = np.abs(coeffs.astype(magnitude_type))
            with np.errstate(divide="ignore"):
                log_bounds = np.log(coefficient_bound) + np.log(factor_bound).sum(axis=1)
            # Compare products to preserve the inclusive threshold at equality.
            with np.errstate(over="ignore", under="ignore"):
                bounds = coefficient_bound * np.prod(factor_bound, axis=1)
            strong = off_diagonal & (bounds >= threshold)
            weak = np.flatnonzero(off_diagonal & ~strong & np.isfinite(log_bounds))
            weak_groups.append(np.full(len(weak), gid, dtype=np.int64))
            weak_slots.append(weak)
            weak_logs.append(log_bounds[weak])
            self.groups.append(
                (
                    tuple(t.to(device) for t in group),
                    torch.as_tensor(np.flatnonzero(diagonal), device=device),
                    torch.as_tensor(np.flatnonzero(strong), device=device),
                )
            )
        logs = np.concatenate(weak_logs) if weak_logs else np.empty(0)
        group = np.concatenate(weak_groups) if weak_groups else np.empty(0, np.int64)
        slot = np.concatenate(weak_slots) if weak_slots else np.empty(0, np.int64)
        order = logs.argsort(kind="stable")
        self.weak_group, self.weak_slot, self.cdf = (
            torch.as_tensor(a, device=device)
            for a in (group[order], slot[order], static_cdf(logs[order]))
        )
        self.groups = tuple(self.groups)

    def _selected(self, x, group, row, slot):
        sites, targets, weights, coeffs, parity_sites = group
        site = sites[slot]
        bra = x[row[:, None], site]
        # Paired gathers access only the selected slots and the input at their active sites.
        axes = torch.arange(site.shape[1], device=x.device)
        ket = targets[slot[:, None], axes, bra]
        h = weights[slot[:, None], axes, bra].prod(1) * coeffs[slot]
        if parity_sites.shape[1]:
            parity_site = parity_sites[slot]
            h = h * self.parity[parity_site, x[row[:, None], parity_site]].prod(1)
        return site, ket, h, (ket != bra).any(1)

    def _diagonal(self, x, group, slots):
        sites, targets, weights, coeffs, parity_sites = group
        site = sites[slots]
        bra = x[:, site]
        axes = torch.arange(site.shape[1], device=x.device)
        ket = targets[slots[:, None], axes, bra]
        h = weights[slots[:, None], axes, bra].prod(-1) * coeffs[slots]
        if parity_sites.shape[1]:
            ps = parity_sites[slots]
            h = h * self.parity[ps, x[:, ps]].prod(-1)
        return torch.where((ket == bra).all(-1), h, 0).sum(1)

    def _off_diagonal(self, x, group, row, slot, log_p=None):
        site, ket, h, changed = self._selected(x, group, row, slot)
        keep = (changed & (h != 0)).nonzero().flatten()
        row = row[keep]
        states = x[row].scatter_(1, site[keep], ket[keep])
        return ConnectionEvents(row, states, h[keep], None if log_p is None else log_p[keep])

    @on_configurations
    def deterministic(self, x):
        """Evaluate the constant, potential self-connections, and strong paths."""
        diagonal = torch.full((len(x),), self.constant, dtype=self.dtype, device=x.device)
        events = []
        block = max(1, _SLOT_WORKSPACE // max(len(x), 1))
        for group, self_slots, strong in self.groups:
            if len(self_slots):
                for slots in self_slots.split(block):
                    diagonal += self._diagonal(x, group, slots)
            if len(strong):
                for slots in strong.split(block):
                    row = torch.arange(len(x), device=x.device).repeat_interleave(len(slots))
                    events.append(self._off_diagonal(x, group, row, slots.repeat(len(x))))
        return diagonal, self._combine(x, events)

    @on_configurations
    def draw(self, x, *, n_draws, generator):
        """Draw from the static weak slot distribution; inactive paths are null attempts."""
        if not len(self.cdf) or not len(x):
            return None
        if not n_draws:
            raise ValueError("n_draws must be positive when the proposal has a weak tail")
        row = torch.arange(len(x), device=x.device).repeat_interleave(n_draws)
        rng = torch.randint(RNG_STEPS, (len(row),), device=x.device, generator=generator)
        event, log_p = categorical(self.cdf, rng)
        groups, slots = self.weak_group[event], self.weak_slot[event]
        events = []
        for gid, (group, _, _) in enumerate(self.groups):
            selected = (groups == gid).nonzero().flatten()
            if len(selected):
                events.append(
                    self._off_diagonal(x, group, row[selected], slots[selected], log_p[selected])
                )
        return self._combine(x, events)

    def _combine(self, x, events):
        if not events:
            return ConnectionEvents(
                x.new_empty(0), x[:0], torch.empty(0, dtype=self.dtype, device=x.device)
            )
        row, states, values, log_p, _ = zip(*events)
        return ConnectionEvents(
            torch.cat(row),
            torch.cat(states),
            torch.cat(values),
            None if log_p[0] is None else torch.cat(log_p),
        )
