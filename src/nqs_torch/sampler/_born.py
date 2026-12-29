"""Born row probabilities restricted to a set of distinct configurations."""

from math import log
from operator import index

import torch

from ._state import _Wavefunction


def _scaled_born_logs(model, rows, chunk_size):
    size = index(chunk_size)
    if not len(rows) or size < 1:
        raise ValueError("provide a nonempty table and a positive chunk_size")
    parts = []
    for x in rows.split(size):
        values = model(x)
        if (
            not isinstance(values, torch.Tensor)
            or values.device != rows.device
            or values.ndim not in (1, 2)
            or len(values) != len(x)
            or not (values.is_floating_point() or values.is_complex())
        ):
            raise ValueError("expected log amplitudes [B] or [B,K] on the table device")
        columns = values[:, None] if values.ndim == 1 else values
        if parts and columns.shape[1] != parts[0].shape[1]:
            raise ValueError("model column count changed across chunks")
        parts.append(columns)
    logs = torch.cat(parts)
    del parts
    logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
    if logs.is_complex() and not logs.imag.isfinite().all():
        raise ValueError("log amplitudes must have finite phases")
    peaks = logs.real.amax(0)
    if not peaks.numel() or not peaks.isfinite().all():
        raise ValueError("each column needs a finite maximum log amplitude")
    return logs - peaks


def _born_svd(scaled):
    amplitudes = scaled.exp()
    if len(scaled) < scaled.shape[1] or not amplitudes.isfinite().all():
        raise ValueError("the table must contain K independent finite rows")
    u, s, vh = torch.linalg.svd(amplitudes, full_matrices=False)
    if s[-1] <= torch.finfo(s.dtype).eps * max(amplitudes.shape) * s[0]:
        raise ValueError("the table must have full column rank for a Born tuple")
    return u, s, vh


@torch.no_grad()
def born_log_marginal_bound(
    model: _Wavefunction, configurations: torch.Tensor, *, chunk_size: int = 4096
) -> torch.Tensor:
    """Bound the log Born probability of each observed physical row from above.

    Pass int64 rows [B,L] or determinant tuples [B,K,L] from one sector
    and a frozen callable returning log amplitudes [B] or [B,K]. Returns
    FP64 values of shape [B] or [B,K] in the original order. Duplicate
    rows enter the normalization only once. All K columns must be linearly
    independent on the observed rows.

    For ordered Born tuples, one slot has marginal leverage divided by K.
    Restricting the Gram sum to observed rows decreases the Gram matrix
    and increases its inverse. This diagnostic is local to the given panel
    and does not test equilibrium or reweight samples.
    """
    x = configurations
    if x.dtype != torch.int64 or x.ndim not in (2, 3) or not x.shape[-1]:
        raise ValueError("expected int64 configurations [B,L] or [B,K,L]")
    rows, inverse = x.reshape(-1, x.shape[-1]).unique(dim=0, return_inverse=True)
    scaled = _scaled_born_logs(model, rows, chunk_size)
    k = scaled.shape[1]
    if x.ndim == 3 and x.shape[1] != k:
        raise ValueError("tuple size must match the number of model columns")
    if k == 1:
        log_mass = 2 * scaled.real[:, 0]
        bound = log_mass - torch.logsumexp(log_mass, dim=0)
    else:
        _, singular, vh = _born_svd(scaled)
        # Reconstruct each row of U after its own log shift. Reading tiny
        # entries of the left singular vectors directly loses relative accuracy.
        shift = scaled.real.amax(dim=1)
        safe = torch.where(shift.isfinite(), shift, 0.0)
        projected = (scaled - safe[:, None]).exp() @ vh.mH / singular
        bound = 2 * (shift + torch.linalg.vector_norm(projected, dim=1).log()) - log(k)
    return bound[inverse].view(x.shape[:-1])
