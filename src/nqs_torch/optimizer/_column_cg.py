"""FP64 block Nyström preconditioning for small coupled families of Gram matrices."""

from math import ceil, log

import torch

from .._dispatch import use_column_gram


def column_cg_operators(blocks):
    k, n, _ = blocks.shape
    if (
        not 1024 <= n <= 2048
        or n % 32
        or not blocks.is_contiguous()
        or blocks.data_ptr() % 16
        or not use_column_gram(blocks, n, k)
    ):
        return None
    from .._native import native_operator

    cg = native_operator(blocks.device, "column_cg_")
    panel = native_operator(blocks.device, "cholesky_panel_")
    return (cg, panel) if cg is not None and panel is not None else None


def _basis(blocks, diagonal, panel):
    # For selected rows U and principal submatrix C, approximate each B by U.T C^-1 U.
    # L L.T = U U.T + d C gives (B + d I)^-1 ~= (I - V.T V)/d with V = L^-1 U.
    k, n, _ = blocks.shape
    diag = blocks.diagonal(dim1=1, dim2=2)
    h = 128
    # For out-of-cache blocks a few extra panels pay off when the ridge is small.
    if blocks.nbytes > torch.cuda.get_device_properties(blocks.device).L2_cache_size:
        if (diag.mean(1) / diagonal).mean() > 8:
            h = 256
    indices = diag.topk(h, sorted=False).indices
    u = blocks.gather(1, indices[:, :, None].expand(-1, -1, n))
    c = u.gather(2, indices[:, None, :].expand(-1, h, -1))
    # Regularize duplicate landmarks in the preconditioner only.
    c.diagonal(dim1=1, dim2=2).add_(1e-5 * diagonal[:, None])
    c.mul_(diagonal[:, None, None])
    # Split the long contraction to fill the GPU even with very few heads.
    panels = u.view(k, h, 4, -1).transpose(1, 2).reshape(4 * k, h, -1)
    c.add_(torch.bmm(panels, panels.mT).view(k, 4, h, h).sum(1))
    # Append the right-hand sides below C so the existing 64-column panels solve L V = U.
    work = torch.cat((c.mT, u), dim=2).mT
    info = blocks.new_empty((h // 64, k), dtype=torch.int32)
    for start, status in zip(range(0, h, 64), info, strict=True):
        column = work[:, start:, start : start + 64]
        for block, flag in zip(column, status, strict=True):
            panel(block, flag)
        end = start + 64
        if end < h:
            tail = column[:, 64:]
            work[:, end:, end:].baddbmm_(tail, tail[:, : h - end].mT, alpha=-1.0)
    return work[:, h:].mT.contiguous(), info


def solve_columns(operators, blocks, scale, ridge, target, max_steps):
    """Iterate in FP64. Only the caller's original shifted equation can accept a solve."""
    if max_steps < 1:
        return None
    if scale != 1:
        blocks = blocks * scale
    k, n, _ = blocks.shape
    kernel, panel = operators
    basis, info = _basis(blocks, ridge.diagonal(), panel)
    # Carry x, residual, search direction, three scratch vectors and the last dot product.
    state = blocks.new_zeros((7, k, n))
    peak = target.abs().amax()
    state[1].copy_(target.T / torch.where(peak > 0, peak, 1))
    norm = torch.where(info.any(), 0, state[1].norm())
    cap = min(200, max_steps)
    threshold = 2e-14
    steps, chunk = 0, 28
    while steps < cap:
        count = min(chunk, cap - steps)
        kernel(blocks, basis, ridge, state, count)
        steps += count
        error = float(state[1].norm() / norm)
        if error <= threshold:
            return state[0].T * peak, steps
        if not error < 0.5:
            break
        # Extrapolate the next residual check, never the solution or its acceptance.
        estimate = ceil(steps * log(threshold) / log(error))
        if estimate > cap and error > 1e-3:
            break
        chunk = max(4, min(48, estimate - steps))
    return None
