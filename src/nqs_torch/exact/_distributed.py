"""Row distribution and collective linear algebra for a single ED solve."""

import torch
import torch.distributed as dist


class SectorShard:
    """Store a contiguous lexicographic row slice and replicate only the active block."""

    def __init__(self, group, dimension):
        if not dist.is_initialized():
            raise RuntimeError("initialize torch.distributed before passing process_group to ED")
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        if self.rank < 0 or self.world < 2:
            raise ValueError("process_group must contain this process and at least two ranks")
        self.dimension = dimension
        self.padded_rows = (dimension + self.world - 1) // self.world
        first = min(dimension, self.rank * self.padded_rows)
        self.rows = slice(first, min(dimension, first + self.padded_rows))
        self.size = self.rows.stop - self.rows.start
        self._gathered = None
        self._gloo = dist.get_backend(group) == "gloo"
        self._gather_tensor = (
            getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
        )

    def agree_resources(self, budget, prefer_binary, device):
        """Use the smallest available budget and only shared device capabilities."""
        agreed = torch.tensor([budget, int(prefer_binary)], dtype=torch.int64, device=device)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=self.group)
        limit, binary = agreed.tolist()
        return int(limit), bool(binary)

    def _sum(self, tensor):
        # NCCL transports complex tensors as consecutive real and imaginary components.
        target = torch.view_as_real(tensor) if tensor.is_complex() else tensor
        dist.all_reduce(target, group=self.group)
        return tensor

    def gram(self, x, y):
        return self._sum(x.mH @ y)

    def norms(self, x):
        return self._sum(x.norm(dim=0).square_()).sqrt_()

    def _gather(self, x, out):
        if x.is_complex():
            x, out = torch.view_as_real(x), torch.view_as_real(out)
        if self._gloo:
            dist.all_gather(list(out.chunk(self.world)), x, group=self.group)
        else:
            self._gather_tensor(out, x, group=self.group)

    def gather(self, x):
        """Gather a [local_rows, columns] active block to [D, columns] on each rank."""
        if self.size < self.padded_rows:
            piece = x.new_zeros((self.padded_rows, x.shape[1]))
            piece[: self.size] = x
        else:
            piece = x.contiguous()
        shape = (self.padded_rows * self.world, x.shape[1])
        if self._gathered is None or self._gathered.shape != shape:
            self._gathered = x.new_empty(shape)
        self._gather(piece, self._gathered)
        return self._gathered[: self.dimension]

    def rank_revealing_qr(self, x):
        """TSQR fallback for blocks with nearly dependent or empty local directions."""
        q, r = torch.linalg.qr(x, mode="reduced")
        width = x.shape[1]
        block = x.new_zeros((width, width))
        block[: len(r)] = r
        factors = x.new_empty((self.world * width, width))
        self._gather(block, factors)
        u, s, _ = torch.linalg.svd(factors, full_matrices=False)
        start = self.rank * width
        keep = s > torch.finfo(s.dtype).eps * 32 * width
        return q @ u[start : start + len(r), keep]
