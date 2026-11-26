"""Triton execution for recognized real spinful Hubbard products (one 32-bit Fock word)."""

from collections import defaultdict

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._rows import Connections


@triton.jit
def _pack(x, codes, offsets, batch, sites: tl.constexpr, slots: tl.constexpr, local: tl.constexpr):
    modes: tl.constexpr = sites if local else 2 * sites
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    mode = tl.arange(0, triton.next_power_of_2(modes))
    occ = tl.load(
        x + rows[:, None] * modes + mode[None, :],
        (rows[:, None] < batch) & (mode[None, :] < modes),
        0,
    ).to(tl.uint32)
    code = tl.sum(occ << (mode[None, :] * (2 if local else 1)), 1)
    tl.store(codes + rows, code, rows < batch)
    tl.store(offsets + rows, rows.to(tl.int64) * slots, rows <= batch)


@triton.jit
def _rows(
    codes,
    flips,
    interior,
    hopping,
    out,
    values,
    batch,
    modes: tl.constexpr,
    slots: tl.constexpr,
    dense: tl.constexpr,
    block: tl.constexpr,
):
    # Flat row-slot tiles avoid padding a 65-slot row to 128 slots.
    idx = tl.program_id(0) * block + tl.arange(0, block)
    active = idx < batch * slots
    row, slot = idx // slots, idx % slots
    code = tl.load(codes + row, active, 0).to(tl.uint32)
    flip = tl.load(flips + slot).to(tl.uint32)
    between = tl.load(interior + slot).to(tl.uint32)
    hop = tl.load(hopping + slot)
    legal = (libdevice.popc((code & flip).to(tl.int32)) == 1) & (hop != 0)
    parity = libdevice.popc((code & between).to(tl.int32)) & 1
    both = libdevice.popc((code & (code >> 1) & 0x55555555).to(tl.int32))
    diagonal = both.to(tl.float64) * tl.load(hopping + slots) + tl.load(hopping + slots + 1)
    v = tl.where(slot == 0, diagonal, tl.where(legal, tl.where(parity == 0, hop, -hop), 0.0))
    ket = code ^ tl.where(legal, flip, 0)
    tl.store(values + idx, v, active)
    if dense:
        bit = tl.arange(0, triton.next_power_of_2(modes))
        out_ids = idx[:, None] * modes + bit[None, :]
        occ = (ket[:, None] >> bit[None, :]) & 1
        tl.store(out + out_ids, occ, active[:, None] & (bit[None, :] < modes))
    else:
        tl.store(out + idx, ket, active)


def lower_hubbard(h):
    """Match terms and local matrices before making any hardware-specific assumptions."""
    n = len(h.space.dims)
    if n < 2 or n > 16 or h.dtype != torch.float64 or h.space.dims != (4,) * n:
        return None
    if h._expression.odd != frozenset("cdCD"):
        return None
    a, b = np.zeros((4, 4)), np.zeros((4, 4))
    a[1, 0] = a[3, 2] = b[2, 0] = 1
    b[3, 1] = -1
    standard = {"c": a, "d": a.T, "C": b, "D": b.T, "N": np.diag([0, 0, 0, 1])}
    for ops, parity in zip(h._definition.operators, h._plan._parities):
        if not np.array_equal(parity, [1, -1, -1, 1]):
            return None
        if any(name not in ops or not np.array_equal(ops[name], m) for name, m in standard.items()):
            return None
    coefficient = defaultdict(float)
    onsite = [0.0] * n
    edges = set()
    for term, c in h._expression.original:
        if c == 0:
            continue
        if np.imag(c) != 0:
            return None
        if len(term) == 1 and term[0][1] == "N":
            onsite[term[0][0]] += float(np.real(c))
            continue
        if len(term) != 2:
            return None
        (i, a), (j, b) = term
        if i == j or (a, b) not in {("c", "d"), ("C", "D")}:
            return None
        coefficient[i, j, a] += float(np.real(c))
        edges.add((min(i, j), max(i, j)))
    if not edges or not all(u == onsite[0] for u in onsite):
        return None
    flip, interior, hops = [0], [0], [0.0]
    for i, j in sorted(edges):
        v = coefficient[i, j, "c"]
        if not all(
            v == coefficient[p, q, spin] for p, q in ((i, j), (j, i)) for spin in ("c", "C")
        ):
            return None
        for spin in range(2):
            p, q = 2 * i + spin, 2 * j + spin
            flip.append((1 << p) | (1 << q))
            interior.append((1 << q) - (1 << (p + 1)))
            hops.append(v)
    return HubbardRows(n, onsite[0], h._expression.constant, flip, interior, hops)


class HubbardRows:
    def __init__(self, sites, interaction, constant, flips, interior, hopping):
        self.sites = sites
        self.interaction = float(interaction)
        self.constant = float(np.real(constant))
        self.slots = len(flips)
        self._tables = (
            np.asarray(flips, dtype=np.uint32).view(np.int32),
            np.asarray(interior, dtype=np.uint32).view(np.int32),
            np.asarray([*hopping, self.interaction, self.constant], dtype=np.float64),
        )
        self._device_tables = {}

    def padded(self, x, *, dense):
        """Use one diagonal slot and two spin slots per edge, padding with bra states/zero weights."""
        n, device = len(x), x.device
        slots, modes = self.slots, 2 * self.sites
        total = n * slots
        if total * (modes if dense else 1) > torch.iinfo(torch.int32).max:
            raise MemoryError("padded Hubbard row output exceeds kernel indexing capacity")
        y = torch.empty(
            (total, modes) if dense else (total,),
            dtype=torch.uint8 if dense else torch.int32,
            device=device,
        )
        v = torch.empty(total, dtype=torch.float64, device=device)
        if not n:
            return y, v, torch.zeros(1, dtype=torch.int64, device=device)
        offsets = torch.empty(n + 1, dtype=torch.int64, device=device)
        code = torch.empty(n, dtype=torch.int32, device=device)
        if device not in self._device_tables:
            self._device_tables[device] = tuple(
                torch.as_tensor(t, device=device) for t in self._tables
            )
        x = x.contiguous()
        _pack[(triton.cdiv(n + 1, 32),)](x, code, offsets, n, self.sites, slots, not dense)
        block = 128
        _rows[(triton.cdiv(total, block),)](
            code,
            *self._device_tables[device],
            y,
            v,
            n,
            modes,
            slots,
            dense,
            block,
        )
        return y, v, offsets

    def compact(self, x):
        codes, values, _ = self.padded(x, dense=False)
        values = values.reshape(len(x), self.slots)
        diagonal = values[:, 0].contiguous()
        ids = torch.nonzero(values[:, 1:] != 0)
        rows, hops = ids.unbind(1)
        codes = codes[rows * self.slots + hops + 1]
        shifts = 2 * torch.arange(self.sites, device=x.device)
        states = (codes.to(torch.int64)[:, None] >> shifts) & 3
        counts = x.new_zeros(len(x) + 1)
        counts.index_add_(0, rows + 1, torch.ones_like(rows))
        return Connections(diagonal, counts.cumsum(0), states, values[rows, hops + 1])
