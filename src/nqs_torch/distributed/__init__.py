"""Explicit sample-parallel collectives with a single-process default."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import index
from typing import Protocol, SupportsIndex

import torch
import torch.distributed as dist

_gather_tensor = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor


class _Prepare(Protocol):
    def __call__[T](self, operation: Callable[[], T], /) -> T: ...


@dataclass(frozen=True)
class SampleParallel:
    """A process group owns global sample normalization and rank partitioning."""

    group: dist.ProcessGroup | None = None

    @property
    def rank(self) -> int:
        return 0 if self.group is None else dist.get_rank(self.group)

    @property
    def size(self) -> int:
        return 1 if self.group is None else dist.get_world_size(self.group)

    def partition(self, total: SupportsIndex) -> tuple[int, int]:
        """Return the rank's starting offset and count for a global integer budget."""
        total = index(total)
        if total < 0:
            raise ValueError("global partition size must be nonnegative")
        q, r = divmod(total, self.size)
        rank = self.rank
        return rank * q + min(r, rank), q + (rank < r)

    def _reduce(self, value, op, name):
        if self.group is not None:
            # Collective buffers are flat on the wire. A strided view must
            # have the same logical order on ranks with different layouts.
            dense = value.resolve_conj().resolve_neg().contiguous()
            storage = torch.view_as_real(dense) if dense.is_complex() else dense
            with torch.profiler.record_function(name):
                dist.all_reduce(storage, op=op, group=self.group)
            if dense is not value:
                value.copy_(dense)
        return value

    def sum_(self, value: torch.Tensor) -> torch.Tensor:
        """All-reduce a detached scalar or array in place."""
        return self._reduce(value, dist.ReduceOp.SUM, "vmc::communication")

    def max_(self, value: torch.Tensor) -> torch.Tensor:
        """Reduce a real diagnostics tensor to the maximum across ranks."""
        if value.is_complex():
            raise TypeError("max reduction requires real values")
        return self._reduce(value, dist.ReduceOp.MAX, "vmc::communication_max")

    def broadcast_object[T](self, value: T) -> T:
        """Broadcast small checkpoint metadata from the first process."""
        if self.group is not None:
            payload = [value]
            dist.broadcast_object_list(
                payload, src=dist.get_global_rank(self.group, 0), group=self.group
            )
            return payload[0]
        return value

    def row_counts(self, rows: int, device: torch.device | str) -> tuple[int, ...]:
        """Read the exact rank-local row counts once for a variable-size collective."""
        if self.group is None:
            return (rows,)
        tensor = torch.tensor([rows], device=device, dtype=torch.int64)
        gathered = torch.empty(self.size, device=device, dtype=torch.int64)
        with torch.profiler.record_function("vmc::communication"):
            dist.all_gather(list(gathered.split(1)), tensor, group=self.group)
        return tuple(gathered.tolist())

    def gather_vector(
        self, local: torch.Tensor, counts: Sequence[int], *, prepare: _Prepare | None = None
    ) -> torch.Tensor:
        """Gather small uneven scalar rows in rank order."""
        if self.group is None:
            return local
        if local.is_complex():
            parts = torch.view_as_real(local.resolve_conj()).flatten()
            across = self.gather_vector(
                parts, tuple(2 * count for count in counts), prepare=prepare
            )
            return torch.view_as_complex(across.view(-1, 2))
        width = max(counts)
        if width == 0:
            return local

        def buffers():
            padded = local.contiguous()
            if len(local) != width:
                padded = local.new_zeros(width)
                padded[: len(local)].copy_(local)
            return padded, local.new_empty(len(counts) * width)

        padded, gathered = buffers() if prepare is None else prepare(buffers)
        with torch.profiler.record_function("vmc::communication"):
            if dist.get_backend(self.group) == "nccl":
                _gather_tensor(gathered, padded, group=self.group)
            else:
                dist.all_gather(list(gathered.split(width)), padded, group=self.group)
        if all(count == width for count in counts):
            return gathered

        def compact():
            return torch.cat(
                [part[:count] for part, count in zip(gathered.split(width), counts, strict=True)]
            )

        return compact() if prepare is None else prepare(compact)

    def gather_rows(
        self, local: torch.Tensor, counts: Sequence[int], *, prepare: _Prepare | None = None
    ) -> torch.Tensor:
        """Gather an unevenly row-sharded matrix in rank order."""
        width = local.shape[1]
        vector = local.flatten() if prepare is None else prepare(local.flatten)
        values = self.gather_vector(vector, [n * width for n in counts], prepare=prepare)
        return values.reshape(sum(counts), width)

    def shard_columns(
        self, rows: torch.Tensor, counts: Sequence[int], *, prepare: _Prepare | None = None
    ) -> torch.Tensor:
        """Transpose distributed row ownership into parameter-column ownership."""
        if self.group is None:
            return rows
        q, r = divmod(rows.shape[1], self.size)
        widths = [q + (rank < r) for rank in range(self.size)]
        local_width = widths[self.rank]

        def buffers():
            n_rows = len(rows)
            if r == 0:
                send = rows.reshape(n_rows, len(widths), q).transpose(0, 1).contiguous().reshape(-1)
            else:
                send = rows.new_empty(rows.numel())
                col_off = 0
                buf_off = 0
                for width in widths:
                    span = n_rows * width
                    if span:
                        send[buf_off : buf_off + span].view(n_rows, width).copy_(
                            rows[:, col_off : col_off + width]
                        )
                    col_off += width
                    buf_off += span
            return send, rows.new_empty(sum(counts) * local_width)

        send, receive = buffers() if prepare is None else prepare(buffers)
        with torch.profiler.record_function("vmc::communication"):
            dist.all_to_all_single(
                receive,
                send,
                output_split_sizes=[count * local_width for count in counts],
                input_split_sizes=[len(rows) * width for width in widths],
                group=self.group,
            )
        return receive.reshape(sum(counts), local_width)
