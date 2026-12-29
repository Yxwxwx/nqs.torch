"""Packed rows for real spin-conserving hopping and uniform double occupancy."""

from collections import defaultdict
from functools import reduce
from typing import Literal, overload

import numpy as np
import torch

from ._packed import PaddedConnections, compact_cpu, compact_torch, pack_cpu


def lower_hubbard(h):
    """Match terms and local matrices before making any hardware-specific assumptions."""
    n = len(h.space.dims)
    if n < 2 or n > 16 or h.dtype != torch.float64 or h.space.dims != (4,) * n:
        return None
    if any(not np.array_equal(p, [1, -1, -1, 1]) for p in h._plan._parities):
        return None
    up, down = np.zeros((4, 4)), np.zeros((4, 4))
    up[1, 0] = up[3, 2] = down[2, 0] = 1
    down[3, 1] = -1
    double = np.diag([0, 0, 0, 1])
    operators = h._definition.operators
    coefficient = defaultdict(float)
    onsite = [0.0] * n
    for term, c in h._expression.original:
        if c == 0:
            continue
        if not term or np.imag(c) != 0:
            return None
        i = term[0][0]
        if all(site == i for site, _ in term):
            product = reduce(np.matmul, (operators[i][name] for _, name in term))
            if not np.array_equal(product, double):
                return None
            onsite[i] += float(np.real(c))
            continue
        if len(term) != 2:
            return None
        (i, a), (j, b) = term
        left, right = operators[i][a], operators[j][b]
        # RowPlan has already validated each matrix's declared fermion parity.
        for spin, creator in enumerate((up, down)):
            if np.array_equal(left, creator) and np.array_equal(right, creator.T):
                coefficient[i, j, spin] += c.real
                break
            if np.array_equal(left, creator.T) and np.array_equal(right, creator):
                coefficient[j, i, spin] -= c.real  # Anticommute across sites.
                break
        else:
            return None
    if not coefficient or not all(u == onsite[0] for u in onsite):
        return None
    flip, interior, hops = [0], [0], [0.0]
    edges = {(min(i, j), max(i, j)) for i, j, _ in coefficient}
    for i, j in sorted(edges):
        for spin in range(2):
            v = coefficient[i, j, spin]
            if v != coefficient[j, i, spin]:
                return None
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

    @overload
    def padded(
        self, x: torch.Tensor, *, dense: bool, with_codes: Literal[False] = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @overload
    def padded(
        self, x: torch.Tensor, *, dense: bool, with_codes: Literal[True]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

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
            result = self.padded(x, dense=False, with_codes=True)
            assert len(result) == 4
            keys, v, _, codes = result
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
