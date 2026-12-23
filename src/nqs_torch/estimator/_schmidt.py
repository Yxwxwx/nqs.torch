"""Physical matrix geometry on bounded independent quadrature panels."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SchmidtFrame:
    """Weighted wavefunction U diag(s) V†, including all neural components."""

    left: torch.Tensor
    values: torch.Tensor
    right: torch.Tensor

    @classmethod
    def decompose(cls, psi):
        if psi.ndim != 2 or not psi.numel() or not torch.isfinite(psi).all():
            raise ValueError("expected a finite nonempty wavefunction panel")
        u, s, vh = torch.linalg.svd(psi, full_matrices=False)
        if not s[0] > 0:
            raise ValueError("zero wavefunction on the panel")
        return cls(u, s, vh.mH)

    def truncate(self, rtol):
        if not 0 <= rtol < 1:
            raise ValueError("invalid relative support threshold")
        rank = int((self.values > rtol * self.values[0]).sum())
        return SchmidtFrame(self.left[:, :rank], self.values[:rank], self.right[:, :rank])

    def blocks(self, r):
        """Return old-old, new-old, old-new and normal, without dense projectors."""
        old_right = (r @ self.right) @ self.right.mH
        rest = r - old_right
        both = self.left @ (self.left.mH @ old_right)
        old_left = self.left @ (self.left.mH @ rest)
        return both, old_right - both, old_left, rest - old_left

    def normal_products(self, a, b):
        """Compress projected products a b^T. Vibration factors have no implicit conjugation."""
        x = a - self.left @ (self.left.mH @ a)
        y = b - self.right.conj() @ (self.right.T @ b)
        u, left = torch.linalg.qr(x, mode="reduced")
        v, r = torch.linalg.qr(y, mode="reduced")
        p, s, vh = torch.linalg.svd(left @ r.T, full_matrices=False)
        return SchmidtFrame(u @ p, s, v.conj() @ vh.mH)


def weighted_pair(psi, image, we, wv):
    """Apply the physical row weights only after the action, then normalize."""
    if (
        psi.ndim != 2
        or image.shape != psi.shape
        or we.shape != (psi.shape[0],)
        or wv.shape != (psi.shape[1],)
        or (we < 0).any()
        or (wv < 0).any()
    ):
        raise ValueError("incompatible product quadrature")
    w = we.sqrt()[:, None] * wv.sqrt()
    q = psi * w
    norm = q.norm()
    if not (torch.isfinite(norm) and norm > 0 and torch.isfinite(image).all()):
        raise ValueError("invalid weighted state or action")
    q = q / norm
    h = image * w / norm
    energy = (q.conj() * h).sum().real
    return q, h - energy * q, energy
