"""Independent proposals with a frozen table and full sector support."""

from math import log, log1p

import torch

from nqs_torch.hilbert._configuration import lookup_packed, pack_ids


class IndependentRule:
    """Propose a physical row from a fixed table mixed with the space proposal.

    Pass distinct legal configurations [N,L] and nonnegative weights [N].
    The table lives on the configuration device and never updates in a sweep.
    The sampler still targets its original distribution.
    """

    @torch.no_grad()
    def __init__(self, space, configurations, weights, *, table_probability=0.5):
        p = float(table_probability)
        if not 0 < p < 1:
            raise ValueError("table_probability must lie strictly between zero and one")
        rows = space.check(configurations)
        mass = torch.as_tensor(weights)
        if not len(rows) or mass.shape != (len(rows),) or mass.is_complex():
            raise ValueError("provide one real weight per row of a nonempty table")
        # Convert from the original object so a Python sequence never passes through FP32.
        mass = torch.as_tensor(weights, dtype=torch.float64, device=rows.device)
        peak = mass.max()
        if not (torch.isfinite(mass).all() & (mass >= 0).all() & (peak > 0)):
            raise ValueError("weights must be finite and nonnegative with positive total mass")
        self._space = space
        self._p = p
        self._bits = max(1, (max(space.dims) - 1).bit_length())
        keys = pack_ids(rows, self._bits)
        if keys.shape[1] == 1:
            codes, order = keys[:, 0].sort()
            if (codes[1:] == codes[:-1]).any():
                raise ValueError("table rows must be distinct")
            self._keys = codes[:, None]
            self._rows = rows[order]
            mass = mass[order]
        else:
            if len(keys.unique(dim=0)) != len(keys):
                raise ValueError("table rows must be distinct")
            self._keys = keys
            self._rows = rows.clone()
        scaled = mass / peak
        self._prob = scaled / scaled.sum()
        self._log_table = self._prob.log() + log(p)
        self._log_sector = log1p(-p)

    def _log_mass(self, rows, log_sector):
        pos = lookup_packed(pack_ids(rows, self._bits), self._keys)
        table = torch.where(pos >= 0, self._log_table[pos], -torch.inf)
        return torch.logaddexp(table, log_sector + self._log_sector)

    @torch.no_grad()
    def __call__(self, space, x, *, generator):
        if space is not self._space or x.device != self._rows.device:
            raise ValueError("the table and chains must use the same space and device")
        if not len(x):
            return x, x.new_empty(0, dtype=torch.float64)
        base = space.constrained_proposal
        other, log_other = base.sample(len(x), generator=generator)
        index = torch.multinomial(self._prob, len(x), replacement=True, generator=generator)
        gate = (
            torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator) < self._p
        )
        local = self._rows[index]
        y = torch.where(gate[:, None], local, other)
        # Both components can produce the same row. Use the full mixture in both directions.
        log_base_y = torch.where(gate, base.log_probability(local), log_other)
        return y, self._log_mass(x, base.log_probability(x)) - self._log_mass(y, log_base_y)
