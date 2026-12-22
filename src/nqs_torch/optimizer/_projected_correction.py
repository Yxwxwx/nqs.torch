"""Freeze a horizontal real-coordinate map before any finite-amplitude fit."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SignedStep:
    base: torch.Tensor
    displacement: torch.Tensor
    energy: torch.Tensor
    basis: torch.Tensor
    spectrum: torch.Tensor
    coefficients: torch.Tensor
    skew: torch.Tensor
    defect: torch.Tensor
    rhs: torch.Tensor

    def target(self, cap=0.15):
        return self.base + self.displacement * (cap / self.coefficients.norm()).clamp_max(1.0)


def signed_step(s, k, *, hermitian=False, rtol=1.0e-9, damping=1.0e-8, energy=None):
    if s.ndim != 2 or s.shape != k.shape or s.shape[0] != s.shape[1] or len(s) < 2:
        raise ValueError("expected matching square moment matrices")
    if s.dtype not in (torch.float64, torch.complex128) or k.dtype != s.dtype:
        raise ValueError("projected correction requires FP64 or complex128")
    if not (torch.isfinite(s).all() and torch.isfinite(k).all() and s[0, 0].real > 0):
        raise ArithmeticError("invalid moment estimate")
    if rtol < 0 or damping < 0:
        raise ValueError("negative tolerance")
    scale = s[0, 0].real.sqrt()
    e = (k[0, 0] / s[0, 0]).real if energy is None else s.real.new_tensor(energy)
    frame = torch.eye(len(s), dtype=s.dtype, device=s.device) / scale
    a = frame[:, 0]
    j = frame[:, 1:] - a[:, None] * (s[0, 1:] / s[0, 0])
    metric = (j.mH @ s @ j).real
    vals, u = torch.linalg.eigh(0.5 * (metric + metric.T))
    keep = vals > rtol * vals[-1].clamp_min(0)
    if not keep.any():
        raise ArithmeticError("no resolved horizontal direction")
    t = j @ (u[:, keep] * vals[keep].rsqrt()).to(j.dtype)
    z = k - e * s
    matrix = (t.mH @ z @ t).real
    rhs = -(t.mH @ (z @ a)).real
    sym = 0.5 * (matrix + matrix.T)
    if hermitian:
        eig, v = torch.linalg.eigh(sym)
        left, right, sigma = v.T, v, eig
    else:
        eig = torch.linalg.eigvalsh(sym)
        left_vectors, sigma, r = torch.linalg.svd(matrix, full_matrices=False)
        left, right = left_vectors.T, r.T
    den = sigma.square() + damping**2
    inverse = torch.where(den > 0, sigma / den, 0.0)
    coeff = right @ ((left @ rhs) * inverse)
    skew = (matrix - matrix.T).norm() / matrix.norm().clamp_min(1.0e-16)
    return SignedStep(
        a, t @ coeff.to(t.dtype), e, t, eig, coeff, skew, (matrix @ coeff - rhs).norm(), rhs
    )
