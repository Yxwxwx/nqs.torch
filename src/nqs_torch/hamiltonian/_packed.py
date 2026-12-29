"""Packed configuration rows, with the lowest bits assigned to the first site."""

from typing import NamedTuple

import numpy as np
import torch

from .._dispatch import use_nvidia_triton
from ._rows import Connections


class PackedConnections(NamedTuple):
    """Variable-width rows with off-diagonal destinations encoded as integer words."""

    diagonal: torch.Tensor
    row_offsets: torch.Tensor
    states: torch.Tensor
    values: torch.Tensor

    def unpack(self, sites: int, bits: int) -> Connections:
        return Connections(
            self.diagonal, self.row_offsets, unpack(self.states, sites, bits), self.values
        )


class PaddedConnections(NamedTuple):
    """Fixed-width [batch, slots] weights with zero padding and packed targets."""

    diagonal: torch.Tensor
    states: torch.Tensor
    values: torch.Tensor

    @property
    def row_offsets(self) -> None:
        return None


def pack_cpu(x, bits):
    word = np.uint32 if x.shape[1] * bits <= 32 else np.uint64
    a = x.numpy().astype(word, copy=False)
    shifts = bits * np.arange(a.shape[1], dtype=word)
    return np.bitwise_or.reduce(a << shifts, axis=1)


def unpack(codes, sites, bits):
    width = (1 << bits) - 1
    if codes.device.type == "cpu" and codes.ndim == 1:
        word = np.uint32 if codes.dtype == torch.int32 else np.uint64
        values = codes.numpy().view(word)
        shifts = bits * np.arange(sites, dtype=word)
        return torch.from_numpy(((values[:, None] >> shifts) & width).astype(np.int64))
    if (
        codes.dtype in (torch.int32, torch.int64)
        and bits in (1, 2)
        and use_nvidia_triton(codes.device)
    ):
        from .._kernels.triton.hamiltonian.packed import unpack_cuda

        words = 1 if codes.ndim == 1 else codes.shape[0]
        if 0 < bits * sites <= words * 8 * codes.element_size():
            return unpack_cuda(codes, sites, bits)
    if codes.ndim == 2:
        shifts = bits * torch.arange(64 // bits, device=codes.device)
        return ((codes.mT[:, :, None] >> shifts) & width).flatten(1)[:, :sites]
    shifts = bits * torch.arange(sites, device=codes.device, dtype=codes.dtype)
    return ((codes[:, None] >> shifts) & width).to(torch.int64)


def compact_cpu(diagonal, codes, values):
    """Diagonals are separate, and each nonzero off-diagonal slot is already unique."""
    active = values != 0
    offsets = np.empty(len(values) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(active.sum(1), out=offsets[1:])
    return PackedConnections(
        torch.from_numpy(diagonal),
        torch.from_numpy(offsets),
        torch.from_numpy(codes[active].view(np.int32 if codes.itemsize == 4 else np.int64)),
        torch.from_numpy(values[active]),
    )


def compact_torch(diagonal, codes, values):
    """Compact the nonzero slots once, keeping the destination codes packed."""
    batch, slots = values.shape
    values = values.contiguous().view(-1)
    index = values.nonzero().flatten()
    borders = torch.arange(batch + 1, device=values.device, dtype=torch.int64) * slots
    offsets = torch.searchsorted(index, borders)
    flat = codes.flatten(1) if codes.ndim == 3 else codes.flatten()
    targets = flat.index_select(-1, index)
    return PackedConnections(diagonal, offsets, targets, values[index])
