"""Weighted stochastic second-order correction for real local energies."""

from dataclasses import dataclass
from math import isfinite

import torch

from nqs_torch.distributed import SampleParallel


@dataclass(frozen=True)
class PT2Estimate:
    """Second-order energy and optional projection correction."""

    reference: torch.Tensor
    correction: torch.Tensor
    derivative: torch.Tensor
    projected: torch.Tensor | None


@torch.no_grad()
def stochastic_pt2(
    local_energy: torch.Tensor,
    diagonal: torch.Tensor,
    weights: torch.Tensor,
    *,
    replica: torch.Tensor | None = None,
    reference: float | None = None,
    project: bool = False,
    parallel: SampleParallel = SampleParallel(),
) -> PT2Estimate:
    """Estimate PT2 on aligned rows with globally normalized sample weights.

    Supply an independent local-energy replica on the same rows when the
    action is stochastic. A fixed independent reference avoids plug-in bias.
    The derivative holds samples, weights and local energies fixed.
    """
    a = local_energy
    b = a if replica is None else replica
    invalid = a.ndim != 1 or any(
        x.shape != a.shape or x.device != a.device or x.dtype != torch.float64
        for x in (a, b, diagonal, weights)
    )
    if parallel.max_(torch.tensor(int(invalid), device=a.device)):
        raise ValueError("PT2 requires matching FP64 vectors")
    if parallel.max_(
        torch.tensor(int(reference is not None and not isfinite(reference)), device=a.device)
    ):
        raise ValueError("reference must be finite")
    keep = weights > 0
    a, b, d, w = (x[keep] for x in (a, b, diagonal, weights))
    avg = (a + b) * 0.5
    norm, total, bad = parallel.sum_(
        torch.stack((w.sum(), w @ avg, ((weights < 0) | ~weights.isfinite()).sum().double()))
    )
    if bad or not norm.isfinite() or norm <= 0:
        raise ValueError("PT2 requires nonnegative finite weights with positive global mass")
    e = total / norm if reference is None else a.new_tensor(reference)
    inv = (e - d).reciprocal().masked_fill(~d.isfinite(), torch.nan)
    term = (a - e) * (b - e) * inv
    deriv = (2 * (e - avg) - term) * inv
    values = torch.stack((term, deriv, (avg - e) * inv, inv))
    moments = parallel.sum_(values @ w) / norm
    if not moments.isfinite().all():
        raise ArithmeticError("singular denominator or nonfinite PT2 data")
    second, slope, linear, constant = moments
    if project and constant == 0:
        raise ArithmeticError("singular PT2 projection")
    return PT2Estimate(e, second, slope, second - linear.square() / constant if project else None)
