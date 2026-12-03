"""FP64 polar determinant repair for exceptional vendor LU pivots."""

import torch


def repair_polar(source, flagged, phase, logabs):
    """Refactor only suspect matrices. Every pivot division uses a real component scale."""
    n = source.shape[-1]
    indices = flagged.reshape(-1).nonzero().flatten()
    if not len(indices):
        return
    work = source.reshape(-1, n, n)[indices].clone()
    rows = torch.arange(len(work), device=work.device)
    finite = torch.isfinite(work).all((-2, -1))
    sign = work.new_ones(len(rows))
    logs = sign.real.new_zeros(len(rows))
    for k in range(n):
        column = work[:, k:, k]
        height = (
            torch.maximum(column.real.abs(), column.imag.abs())
            if work.is_complex()
            else column.abs()
        )
        pivot = k + height.contiguous().view(torch.int64).argmax(-1)
        top = work[:, k].clone()
        work[:, k] = work[rows, pivot]
        work[rows, pivot] = top
        scale = height[rows, pivot - k]
        denominator = torch.where(scale == 0, 1, scale)
        # Scaling first keeps even the smallest representable nonzero pivot usable.
        scaled = work[:, k:, k] / denominator[:, None]
        unit = scaled[:, 0]
        size = unit.abs()
        norm = torch.where(size == 0, 1, size)
        sign = sign * (unit / norm) * torch.where(pivot == k, 1, -1)
        logs = logs + scale.log() + norm.log()
        if k + 1 < n:
            factor = scaled[:, 1:] * unit.conj().resolve_conj()[:, None] / norm.square()[:, None]
            work[:, k + 1 :, k + 1 :] -= factor.unsqueeze(-1) * work[:, k, k + 1 :].unsqueeze(-2)
    phase.reshape(-1)[indices] = torch.where(finite, sign, 0)
    logabs.reshape(-1)[indices] = torch.where(finite, logs, torch.nan)
