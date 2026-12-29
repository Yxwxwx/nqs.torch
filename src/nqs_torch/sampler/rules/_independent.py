"""Independent proposals with a frozen table and full sector support."""

from hashlib import sha256
from math import log, log1p
from operator import index
from typing import Self

import torch
from numpy.typing import ArrayLike

from nqs_torch.hamiltonian._proposal import RNG_STEPS
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import lookup_packed, pack_ids

from .._born import _born_svd, _scaled_born_logs
from .._state import _Wavefunction


class IndependentRule:
    """Propose a physical row from a fixed table mixed with the space proposal.

    Pass distinct legal configurations [N,L] and nonnegative weights [N].
    The table lives on the configuration device and never updates in a sweep.
    With retry_occupied=True, Born NES tries up to four table indices to
    avoid proposing rows already in the tuple. The Hastings ratio includes
    the probability of retries. Other sampling modes use the original rule.
    """

    @classmethod
    @torch.no_grad()
    def from_reference(
        cls,
        space: Space,
        reference: torch.Tensor | ArrayLike,
        model: _Wavefunction,
        *,
        chunk_size: int = 4096,
        table_probability: float = 0.5,
        max_rows: int = 65536,
    ) -> Self:
        """Freeze a proposal on a determinant and its in-sector single excitations.

        The reference is a local occupation vector [L] on the model device.
        Limit candidate rows before filtering extra charges. The independent
        sector component keeps support outside the table.
        """
        ref = torch.as_tensor(reference)
        if ref.ndim != 1:
            raise ValueError("expected one reference configuration [L]")
        ref = space.check(ref[None])[0]
        bits, _, ms2 = space.fermion_layout
        modes = torch.arange(len(ref) * bits, device=ref.device)
        occupied = ((ref[modes // bits] >> (modes % bits)) & 1).bool()
        # Without fixed spin projection, include spin-changing singles too.
        channels = 1 if ms2 is None else 2
        pairs = []
        count = 1
        for s in range(channels):
            ids = modes[s::channels]
            filled = occupied[s::channels]
            src, dst = ids[filled], ids[~filled]
            count += len(src) * len(dst)
            pairs.append((src, dst))
        if count > index(max_rows):
            raise MemoryError(f"reference and singles require {count} rows before sector filtering")
        rows = ref.expand(count, -1).clone()
        start = 1
        for src, dst in pairs:
            stop = start + len(src) * len(dst)
            row = torch.arange(start, stop, device=ref.device)
            i, j = src.repeat_interleave(len(dst)), dst.repeat(len(src))
            rows[row, i // bits] ^= 1 << (i % bits)
            rows[row, j // bits] ^= 1 << (j % bits)
            start = stop
        return cls.from_model(
            space,
            rows[space.contains(rows)],
            model,
            chunk_size=chunk_size,
            table_probability=table_probability,
        )

    @classmethod
    @torch.no_grad()
    def from_model(
        cls,
        space: Space,
        configurations: torch.Tensor,
        model: _Wavefunction,
        *,
        chunk_size: int = 4096,
        table_probability: float = 0.5,
        retry_occupied: bool = False,
    ) -> Self:
        """Freeze a Born row proposal on a caller-supplied finite set.

        A callable returning log amplitudes [B] gives weights proportional to
        |psi|². With K columns [B,K], the weights are the diagonal of the
        projector onto their span. After normalization this is the marginal of
        one row in a Born determinant tuple restricted to the table. The MH
        target and the sector-wide part of the proposal remain unrestricted.
        """
        rows = space.check(configurations)
        scaled = _scaled_born_logs(model, rows, chunk_size)
        if scaled.shape[1] == 1:
            weights = (2 * scaled.real[:, 0]).exp()
        else:
            u, _, _ = _born_svd(scaled)
            weights = u.abs().square().sum(1)
        rule = cls(
            space, rows, weights, table_probability=table_probability, retry_occupied=retry_occupied
        )
        # This diagnostic concerns the physical Born law before RNG quantization.
        rule._born_inclusion = weights if scaled.shape[1] > 1 else weights / weights.sum()
        return rule

    @torch.no_grad()
    def __init__(
        self,
        space: Space,
        configurations: torch.Tensor,
        weights: torch.Tensor | ArrayLike,
        *,
        table_probability: float = 0.5,
        retry_occupied: bool = False,
    ) -> None:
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
        self._born_inclusion: torch.Tensor | None = None
        if not isinstance(retry_occupied, bool):
            raise TypeError("retry_occupied must be a boolean")
        self._retry_occupied = retry_occupied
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
        # CUDA replacement multinomial can use FP32 uniforms even for FP64
        # weights. Use the same integer intervals for sampling and Hastings.
        # Quantize before the scan. Parallel floating-point prefix sums can
        # otherwise lose monotonicity in a long tail of nearly zero weights.
        scaled = mass / peak
        widths = (scaled / scaled.sum() * RNG_STEPS).round().to(torch.int64)
        widths = torch.maximum(widths, (mass > 0).long())
        largest = mass.argmax().reshape(1)
        widths.scatter_add_(0, largest, (RNG_STEPS - widths.sum()).reshape(1))
        if widths.gather(0, largest).item() <= 0:
            raise ArithmeticError("table exceeds the proposal RNG resolution")
        self._cdf = widths.cumsum(0)
        self._prob = widths.to(torch.float64) / RNG_STEPS
        self._log_table = self._prob.log() + log(p)
        self._log_sector = log1p(-p)

    def storage_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose the frozen table to the state memory planner."""
        tensors = self._rows, self._keys, self._prob, self._log_table, self._cdf
        return tensors if self._born_inclusion is None else (*tensors, self._born_inclusion)

    def _draw_table(self, count, generator):
        levels = torch.randint(RNG_STEPS, (count,), device=self._rows.device, generator=generator)
        return torch.searchsorted(self._cdf, levels, right=True)

    def expected_distinct_rows(self, n_tuples: int) -> float:
        """Expected distinct rows across independent Born tuples restricted to this table.

        Only available for from_model. This uses the frozen column space, without
        the full-sector proposal component or any Markov-chain autocorrelation.
        """
        if self._born_inclusion is None:
            raise ValueError("expected_distinct_rows requires a table built with from_model")
        n = index(n_tuples)
        if n < 1:
            raise ValueError("n_tuples must be positive")
        inclusion = self._born_inclusion.clamp_max(1)
        return float((-torch.expm1(n * torch.log1p(-inclusion))).sum())

    def fingerprint(self) -> str:
        """Hash the table, mixture probability and Born retry policy."""
        digest = sha256(repr((self._p, tuple(self._rows.shape))).encode())
        if self._retry_occupied:
            digest.update(b"born-retry-4")
        digest.update(b"integer-cdf")
        for value in (self._rows, self._cdf):
            digest.update(value.detach().cpu().contiguous().numpy().data)
        return digest.hexdigest()

    def _positions(self, rows):
        return lookup_packed(pack_ids(rows, self._bits), self._keys)

    def _log_mass(self, rows, log_sector):
        return self._mixture(self._positions(rows), log_sector, 0.0)

    def _mixture(self, pos, log_sector, boost):
        table = torch.where(pos >= 0, self._log_table[pos] + boost, -torch.inf)
        return torch.logaddexp(table, log_sector + self._log_sector)

    @torch.no_grad()
    def propose_born(
        self, space: Space, x: torch.Tensor, tuples: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retry occupied table entries before evaluating one Born replacement."""
        if not self._retry_occupied or not len(x):
            return self(space, x, generator=generator)
        if space is not self._space or x.device != self._rows.device:
            raise ValueError("the table and chains must use the same space and device")
        base = space.constrained_proposal
        other, _ = base.sample(len(x), generator=generator)
        occupied = self._positions(tuples.flatten(0, 1)).view(len(x), -1)
        picks = self._draw_table(4 * len(x), generator).view(len(x), 4)
        free = (picks[:, :, None] != occupied[:, None, :]).all(-1)
        first = free.int().argmax(1, keepdim=True)
        local = self._rows[picks.gather(1, first).squeeze(1)]
        local = torch.where(free.any(1, keepdim=True), local, x)
        gate = (
            torch.rand(len(x), 1, dtype=torch.float64, device=x.device, generator=generator)
            < self._p
        )
        y = torch.where(gate, local, other)
        # A sector draw can also collide. Repeated rows are exact Born nodes.
        collision = (y[:, None, :] == tuples).all(-1).any(-1)
        y = torch.where(collision[:, None], x, y)
        old, new = self._positions(torch.cat((x, y))).chunk(2)

        def mass(pos):
            return torch.where(pos >= 0, self._prob[pos], 0.0)

        # All rows of a nonzero Born tuple are distinct. The reverse tuple
        # differs by one row. Each available entry gets 1+c+c²+c³ times
        # its table probability, while the sector component is unchanged.
        def boost(c):
            return torch.log1p(c) + torch.log1p(c.square())

        c = mass(occupied).sum(1)
        reverse = c - mass(old) + mass(new)
        log_x, log_y = base.log_probability(torch.cat((x, y))).chunk(2)
        return y, self._mixture(old, log_x, boost(reverse)) - self._mixture(new, log_y, boost(c))

    @torch.no_grad()
    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if space is not self._space or x.device != self._rows.device:
            raise ValueError("the table and chains must use the same space and device")
        if not len(x):
            return x, x.new_empty(0, dtype=torch.float64)
        base = space.constrained_proposal
        other, log_other = base.sample(len(x), generator=generator)
        index = self._draw_table(len(x), generator)
        gate = (
            torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator) < self._p
        )
        local = self._rows[index]
        y = torch.where(gate[:, None], local, other)
        # Both components can produce the same row. Use the full mixture in both directions.
        log_base_y = torch.where(gate, base.log_probability(local), log_other)
        return y, self._log_mass(x, base.log_probability(x)) - self._log_mass(y, log_base_y)
