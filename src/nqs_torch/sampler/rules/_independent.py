"""Independent proposals with a frozen table and full sector support."""

from hashlib import sha256
from math import log, log1p
from operator import index

import torch

from nqs_torch.hilbert._configuration import lookup_packed, pack_ids


class IndependentRule:
    """Propose a physical row from a fixed table mixed with the space proposal.

    Pass distinct legal configurations [N,L] and nonnegative weights [N].
    The table lives on the configuration device and never updates in a sweep.
    The sampler still targets its original distribution.
    """

    @classmethod
    @torch.no_grad()
    def from_model(cls, space, configurations, model, *, chunk_size=4096, table_probability=0.5):
        """Freeze a Born row proposal on a caller-supplied finite set.

        A callable returning log amplitudes [B] gives weights proportional to
        |psi|². With K columns [B,K], the weights are the diagonal of the
        projector onto their span. After normalization this is the marginal of
        one row in a Born determinant tuple restricted to the table. The MH
        target and the sector-wide part of the proposal remain unrestricted.
        """
        rows = space.check(configurations)
        size = index(chunk_size)
        if not len(rows) or size < 1:
            raise ValueError("provide a nonempty table and a positive chunk_size")
        parts = []
        for x in rows.split(size):
            values = model(x)
            if (
                not isinstance(values, torch.Tensor)
                or values.device != rows.device
                or values.ndim not in (1, 2)
                or len(values) != len(x)
                or not (values.is_floating_point() or values.is_complex())
            ):
                raise ValueError("expected log amplitudes [B] or [B,K] on the table device")
            columns = values.reshape(len(x), -1)
            if parts and columns.shape[1] != parts[0].shape[1]:
                raise ValueError("model column count changed across chunks")
            parts.append(columns)
        logs = torch.cat(parts)
        del parts
        logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
        if logs.is_complex() and not logs.imag.isfinite().all():
            raise ValueError("log amplitudes must have finite phases")
        peaks = logs.real.amax(0)
        if not peaks.numel() or not peaks.isfinite().all():
            raise ValueError("each column needs a finite maximum log amplitude")
        # One scale per column across *all* chunks. Rows at nodes have zero mass.
        if len(peaks) == 1:
            weights = (2 * (logs.real[:, 0] - peaks[0])).exp()
        else:
            amplitudes = (logs - peaks).exp()
            if len(rows) < len(peaks) or not amplitudes.isfinite().all():
                raise ValueError("the table must contain K independent finite rows")
            u, s, _ = torch.linalg.svd(amplitudes, full_matrices=False)
            if s[-1] <= torch.finfo(s.dtype).eps * max(amplitudes.shape) * s[0]:
                raise ValueError("the table must have full column rank for a Born tuple")
            weights = u.abs().square().sum(1)
        return cls(space, rows, weights, table_probability=table_probability)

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

    def storage_tensors(self):
        """Expose the frozen table to the state memory planner."""
        return self._rows, self._keys, self._prob, self._log_table

    def fingerprint(self) -> str:
        """Hash the canonical proposal rows, normalized weights and mixture probability."""
        digest = sha256(repr((self._p, tuple(self._rows.shape))).encode())
        for value in (self._rows, self._prob):
            digest.update(value.detach().cpu().contiguous().numpy().data)
        return digest.hexdigest()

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
