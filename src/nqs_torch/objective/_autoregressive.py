"""Sparse supervised initialization for normalized wavefunctions."""

from collections.abc import Callable

import torch

from nqs_torch._wavefunction import _require, wavefunction_values


def autoregressive_loss(
    model: Callable[[torch.Tensor], torch.Tensor],
    configurations: torch.Tensor,
    amplitudes: torch.Tensor,
) -> torch.Tensor:
    """Match distinct reference rows by Born KL and relative phase error in radians².

    Supply unnormalized real or complex coefficients in the model's basis. The
    teacher is fixed. Its largest coefficient sets the phase origin. Model
    probabilities retain their full-space normalization even on a sparse table.
    """
    x = configurations
    if x.ndim != 2 or x.dtype != torch.int64 or len(x) == 0:
        raise ValueError("expected nonempty int64 configurations [B,L]")
    if amplitudes.shape != (len(x),) or amplitudes.device != x.device:
        raise ValueError("amplitudes must have shape [B] on the configurations device")
    c = amplitudes.detach().to(torch.complex128)
    _require(torch.isfinite(c).all(), "teacher coefficients must be finite")
    peak = torch.view_as_real(c.resolve_conj()).abs().amax()
    if not bool(peak > 0):
        raise ValueError("teacher requires at least one nonzero coefficient")
    support = c != 0
    c = c[support]
    x = x[support]
    if len(torch.unique(x, dim=0)) != len(x):
        raise ValueError("teacher configurations with nonzero coefficients must be distinct")
    log_psi = wavefunction_values(model, x).to(torch.complex128)
    _require(torch.isfinite(log_psi).all(), "model must have support on every teacher row")
    # Scale before squaring so absolute normalization cannot overflow.
    mass = torch.complex(c.real / peak, c.imag / peak).abs().square()
    prob = mass / mass.sum()
    delta = log_psi.imag - c.angle()
    relative = delta - delta[mass.argmax()]
    angle = torch.atan2(relative.sin(), relative.cos())
    return (torch.special.xlogy(prob, prob) + prob * (angle.square() - 2 * log_psi.real)).sum()
