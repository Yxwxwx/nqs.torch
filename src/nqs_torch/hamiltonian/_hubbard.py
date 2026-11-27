"""Triton execution for recognized real spinful Hubbard products (one 32-bit Fock word)."""

from collections import defaultdict

import numpy as np
import torch

from ._packed import PaddedConnections, compact_cpu, compact_torch, pack_cpu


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

    def padded(self, x, *, dense, with_codes=False):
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
        offsets = torch.zeros(n + 1, dtype=torch.int64, device=device)
        code = torch.empty(n, dtype=torch.int32, device=device)
        result = y, v, offsets
        if with_codes:
            result += (code,)
        if not n:
            return result
        from .._kernels.triton.hamiltonian.hubbard import launch

        if device not in self._device_tables:
            self._device_tables[device] = tuple(
                torch.as_tensor(t, device=device) for t in self._tables
            )
        launch(x, code, offsets, y, v, self._device_tables[device], n, self.sites, slots, dense)
        return result

    def packed(self, x, nvidia, *, padded=False):
        if nvidia:
            keys, v, _, codes = self.padded(x, dense=False, with_codes=True)
            keys, v = keys.reshape(len(x), self.slots), v.reshape(len(x), self.slots)
            if padded:
                return codes, PaddedConnections(
                    v[:, 0].contiguous(), keys[:, 1:].reshape(-1), v[:, 1:].contiguous()
                )
            return codes, compact_torch(v[:, 0].contiguous(), keys[:, 1:], v[:, 1:])
        if x.device.type != "cpu" or not hasattr(np, "bitwise_count"):
            return None
        flip, interior, hopping = self._tables
        flip, interior = flip[1:].view(np.uint32), interior[1:].view(np.uint32)
        code = pack_cpu(x, 2)
        word = code[:, None]
        legal = np.bitwise_count(word & flip) == 1
        odd = (np.bitwise_count(word & interior) & 1) != 0
        w = np.where(legal, np.where(odd, -hopping[1 : self.slots], hopping[1 : self.slots]), 0)
        both = np.bitwise_count(code & (code >> np.uint32(1)) & np.uint32(0x55555555))
        return torch.from_numpy(code.view(np.int32)), compact_cpu(
            both * self.interaction + self.constant, word ^ flip, w
        )

    def compact(self, x):
        return self.packed(x, True)[1].unpack(self.sites, 2)
