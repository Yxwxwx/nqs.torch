"""Paired physical veto on frozen proposals. No optimizer or reference inputs."""

from __future__ import annotations

from math import sqrt

import torch
from _st_block import herm
from _st_readout import compact_core, deletions


def _frame(x, hx):
    # A batch of confirmation measures, including leave-block-out replicates.
    q, s, vh = torch.linalg.svd(x, full_matrices=False)
    if s.size(-1) != x.size(-1) or not (s[..., -1] > 1e-10 * s[..., 0]).all():
        raise ArithmeticError("unresolved confirmation rank")
    y = (hx @ vh.mH) / s.unsqueeze(-2)
    theta = herm(q.mH @ y)
    defect = y - q @ theta
    return q, torch.linalg.matrix_norm(defect, ord=2), torch.linalg.eigvalsh(theta)


def changes(x, hx):
    """Signed worst residual change and continuity on each paired quadrature."""
    if x.shape != hx.shape or x.shape[-1] % 2 or not x.shape[-1]:
        raise ValueError("expected matching old and new blocks")
    a, b = x.chunk(2, dim=-1)
    ha, hb = hx.chunk(2, dim=-1)
    old, r, _ = _frame(a, ha)
    new, s, _ = _frame(b, hb)
    weakest = torch.linalg.svdvals(old.mH @ new)[..., -1].square()
    return torch.stack([s - r, weakest], dim=-1)


def verdict(values, *, critical=4.0, continuity=0.90):
    """First entry is central, remaining entries are paired core-preserving deletions."""
    if values.shape[-2:] not in ((1, 2), (17, 2)) or not 0 <= continuity <= 1 or critical <= 0:
        raise ValueError("invalid confirmation design")
    center = values[..., 0, :]
    half = torch.zeros_like(center)
    if values.size(-2) > 1:
        half = critical * sqrt(15) * values[..., 1:, :].std(-2, correction=0)
    ok = (
        torch.isfinite(center + half).all(-1)
        & (center[..., 0] + half[..., 0] < -1e-12)
        & (center[..., 1] - half[..., 1] >= continuity)
        & (values[..., 1].amin(-1) >= continuity)
    )
    return ok, center, half


def confirm(data, core, old, new, *, guards=None, window=None):
    """A cluster contraction alone cannot certify ordinal identity.

    Measure fixed guards together with both blocks. Require a resolved
    separation from the guard energies on both sides. This check is only
    a veto, never evidence that the guards have the right quantum labels.
    """
    if old.shape != new.shape:
        raise ValueError("mismatched candidate blocks")
    maps = [old, new]
    if guards is not None:
        if len(guards) != 2 or any(g.size(1) == 0 for g in guards):
            raise ValueError("both guard blocks required")
        maps.extend(guards)
    cols, k = compact_core(data @ torch.cat(maps, 1), core)
    parts = torch.stack(
        [
            cols,
            *(
                torch.nn.functional.pad(d, (0, 0, 0, cols.size(1) - d.size(1)))
                for d in deletions(cols, k)
            ),
        ]
    )
    x, hx = parts.unbind(1)
    n = old.size(1)
    ok, delta, half = verdict(changes(x[..., : 2 * n], hx[..., : 2 * n]))
    status = "accepted" if ok else "physical_unresolved"
    checks = {}
    if guards is not None or window is not None:
        _, _, e = _frame(x[..., n : 2 * n], hx[..., n : 2 * n])
        gaps = []
        if window is not None:
            gaps.extend((e[..., 0] - window[0], window[1] - e[..., -1]))
        if guards is not None:
            j = 2 * n + guards[0].size(1)
            low_frame, _, a = _frame(x[..., 2 * n : j], hx[..., 2 * n : j])
            u, _, b = _frame(x[..., j:], hx[..., j:])
            q, _, _ = _frame(x[..., n : 2 * n], hx[..., n : 2 * n])
            s = torch.linalg.svdvals(torch.cat((low_frame, q, u), dim=-1))
            gaps.extend((e[..., 0] - a[..., -1], b[..., 0] - e[..., -1], s[..., -1] - 1e-8))
        g = torch.stack(gaps, -1)
        low = g[0] if k == cols.size(1) else g[0] - 4 * sqrt(15) * g[1:].std(0, correction=0)
        checks["lower_margins"] = low.tolist()
        if not (low > 0).all() or not (g > 0).all():
            status = "boundary_unresolved"
    return dict(status=status, change=delta.tolist(), radius=half.tolist(), **checks)
