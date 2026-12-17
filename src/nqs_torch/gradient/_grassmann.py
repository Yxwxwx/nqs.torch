"""Distributed thin factors and the horizontal Grassmann differential."""

import torch
import torch.distributed as dist


def herm(a):
    return (a + a.mH) * 0.5


def total(a, group=None):
    if group is not None:
        a = a.contiguous().clone()
        dist.all_reduce(a, group=group)
    return a


def cross(x, y, group=None):
    return total(x.mH @ y, group)


def thin_factor(x, group=None):
    """TSQR needs only a fixed-size factor per rank, even for empty shards."""
    r = torch.linalg.qr(x, mode="r").R
    if group is None:
        return r
    padded = x.new_zeros((x.shape[1], x.shape[1]))
    padded[: len(r)] = r
    pieces = [torch.empty_like(padded) for _ in range(dist.get_world_size(group))]
    dist.all_gather(pieces, padded, group=group)
    return torch.linalg.qr(torch.cat(pieces), mode="r").R


def whiten(x, *, rtol=1.0e-10, truncate=False, group=None):
    """Return a right whitening map and the spectrum of column-normalized rows."""
    if x.ndim != 2 or not x.shape[1] or x.dtype not in (torch.float64, torch.complex128):
        raise ValueError("expected nonempty FP64 or complex128 columns")
    r = thin_factor(x, group)
    if not torch.isfinite(r).all():
        raise ArithmeticError("nonfinite neural columns")
    norms = torch.linalg.vector_norm(r, dim=0)
    scale = torch.where(norms > 0, norms, 1.0)
    _, s, vh = torch.linalg.svd(r / scale, full_matrices=False)
    rank = int((s > rtol * s[:1]).sum())
    if not rank or (not truncate and rank < x.shape[1]):
        raise ArithmeticError(f"unresolved rank {rank}/{x.shape[1]}")
    return (vh[:rank].mH / scale[:, None]) / s[:rank], s


class Metric:
    """Apply the Grassmann differential and its adjoint with real parameters."""

    def __init__(self, base, *, project=True, group=None, whitening=None):
        self.group = group
        self.z = whitening
        if project and self.z is None:
            self.z = whiten(base, group=group)[0]
        elif not project and whitening is not None:
            raise ValueError("whitening requires projection")
        self.q = base @ self.z if self.z is not None else None

    def remove_vertical(self, d):
        if self.q is None:
            return d
        q = self.q
        return d - q @ cross(q, d, self.group)

    def push(self, d):
        return self.remove_vertical(d @ self.z) if self.z is not None else d

    def pull(self, g):
        return self.remove_vertical(g) @ self.z.mH if self.z is not None else g

    def matvec(self, d):
        return self.pull(self.push(d))
