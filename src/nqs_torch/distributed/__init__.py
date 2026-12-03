"""Explicit sample-parallel collectives with a single-process default."""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SampleParallel:
    """A process group owns global sample normalization and rank partitioning."""

    group: dist.ProcessGroup | None = None

    @property
    def rank(self):
        return 0 if self.group is None else dist.get_rank(self.group)

    @property
    def size(self):
        return 1 if self.group is None else dist.get_world_size(self.group)

    def partition(self, total):
        """Return the rank's starting offset and count for a global integer budget."""
        q, r = divmod(total, self.size)
        rank = self.rank
        return rank * q + min(r, rank), q + (rank < r)

    def sum_(self, value):
        """All-reduce a detached scalar or array in place."""
        if self.group is not None:
            # NCCL and Gloo differ in their native complex dtype support.
            storage = torch.view_as_real(value) if value.is_complex() else value
            with torch.profiler.record_function("vmc::communication"):
                dist.all_reduce(storage, group=self.group)
        return value

    def max_(self, value):
        """Reduce a real diagnostics tensor to the maximum across ranks."""
        if self.group is not None:
            if value.dtype == torch.float64 and dist.get_backend(self.group) == "mccl":
                # MCCL 2.11.4 returns ones for FP64 MAX. Gather the small diagnostics on device.
                from .._backend import device_scope

                data = value.contiguous()
                ranks = torch.empty((self.size, *data.shape), dtype=data.dtype, device=data.device)
                dist.all_gather(list(ranks.unbind()), data, group=self.group)
                with device_scope(value.device):
                    value.copy_(ranks.amax(0))
            else:
                dist.all_reduce(value, op=dist.ReduceOp.MAX, group=self.group)
        return value

    def broadcast_object(self, value):
        """Broadcast small checkpoint metadata from the first process."""
        if self.group is not None:
            payload = [value]
            dist.broadcast_object_list(
                payload, src=dist.get_global_rank(self.group, 0), group=self.group
            )
            return payload[0]
        return value

    def row_counts(self, rows, device):
        """Read the exact rank-local row counts once for a variable-size collective."""
        if self.group is None:
            return (rows,)
        tensor = torch.tensor([rows], device=device, dtype=torch.int64)
        gathered = torch.empty(self.size, device=device, dtype=torch.int64)
        with torch.profiler.record_function("vmc::communication"):
            dist.all_gather(list(gathered.split(1)), tensor, group=self.group)
        return tuple(gathered.tolist())

    def gather_vector(self, local, counts):
        """Gather small uneven scalar rows in rank order."""
        if self.group is None:
            return local
        if local.is_complex():
            parts = torch.view_as_real(local.resolve_conj()).flatten()
            across = self.gather_vector(parts, tuple(2 * count for count in counts))
            return torch.view_as_complex(across.view(-1, 2))
        width = max(counts)
        if not width:
            return local.new_empty(0)
        padded = local.new_zeros(width)
        padded[: len(local)].copy_(local)
        gathered = padded.new_empty(self.size * width)
        with torch.profiler.record_function("vmc::communication"):
            dist.all_gather(list(gathered.split(width)), padded, group=self.group)
        return torch.cat(
            [part[:count] for part, count in zip(gathered.split(width), counts, strict=True)]
        )

    def shard_columns(self, rows, counts):
        """Transpose distributed row ownership into parameter-column ownership."""
        if self.group is None:
            return rows
        q, r = divmod(rows.shape[1], self.size)
        widths = [q + (rank < r) for rank in range(self.size)]
        local_width = widths[self.rank]
        pieces = [col.reshape(-1) for col in rows.split(widths, dim=1)]
        send_counts = [len(rows) * width for width in widths]
        recv_counts = [count * local_width for count in counts]
        # MCCL 2.11.4 forwards zero-length P2P messages to mcclSend and aborts.
        # Counts and widths are global, so every sender and receiver agrees on padding.
        pad_empty = dist.get_backend(self.group) == "mccl" and (0 in counts or 0 in widths)
        if pad_empty:
            pieces = [part if part.numel() else rows.new_zeros(1) for part in pieces]
        send = torch.cat(pieces)
        ins = [max(1, n) for n in send_counts] if pad_empty else send_counts
        outs = [max(1, n) for n in recv_counts] if pad_empty else recv_counts
        receive = rows.new_empty(sum(outs))
        with torch.profiler.record_function("vmc::communication"):
            dist.all_to_all_single(
                receive, send, output_split_sizes=outs, input_split_sizes=ins, group=self.group
            )
        if pad_empty:
            receive = torch.cat(
                [part[:size] for part, size in zip(receive.split(outs), recv_counts, strict=True)]
            )
        return receive.reshape(sum(counts), local_width)
