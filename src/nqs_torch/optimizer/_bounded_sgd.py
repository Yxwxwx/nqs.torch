"""Optional parameter-space displacement bound for plain SGD."""

from collections.abc import Callable
from math import hypot, isfinite
from typing import TYPE_CHECKING, overload

import torch
from torch.nn.utils import get_total_norm

from nqs_torch._precision.failure import NumericalSolverError

if TYPE_CHECKING:
    from torch.optim.optimizer import ParamsT


def _group_step_norm(gradients, rate: float) -> float:
    if rate == 0:
        return 0.0
    proposed = rate * float(get_total_norm(gradients))
    if proposed > 0 and isfinite(proposed):
        return proposed
    # Retain a representable displacement when the unscaled sum of squares overflowed.
    parts = [torch.view_as_real(g.resolve_conj()) if g.is_complex() else g for g in gradients]
    peak = float(get_total_norm(parts, norm_type=torch.inf))
    if peak == 0 or not isfinite(peak):
        return peak
    scaled_norms = (float(torch.linalg.vector_norm(g.to(torch.float64) / peak)) for g in parts)
    return (peak * rate) * hypot(*scaled_norms)


class BoundedSGD(torch.optim.Optimizer):
    """Plain SGD with one global L2 bound on its proposed parameter displacement.

    Each group contributes its own learning rate to the norm. The same scalar
    scales every learning rate for the step, leaving the supplied gradients
    untouched. The bound and last step statistics follow optimizer state_dict.
    """

    def __init__(self, params: "ParamsT", *, lr: float, max_displacement: float) -> None:
        if not isfinite(max_displacement) or max_displacement <= 0:
            raise ValueError("max_displacement must be finite and positive")
        super().__init__(params, {"lr": lr})
        self.param_groups[0]["max_displacement"] = float(max_displacement)

    @property
    def last_displacement(self) -> dict[str, float | int] | None:
        """Proposed and bounded displacement norms from the most recent step."""
        return self.param_groups[0].get("displacement")

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        cap = float(self.param_groups[0]["max_displacement"])
        if not isfinite(cap) or cap <= 0:
            raise ValueError("max_displacement must be finite and positive")
        steps, group_norms = [], []
        for group in self.param_groups:
            if any(
                group.get(key, False)
                for key in ("momentum", "weight_decay", "dampening", "maximize", "differentiable")
            ):
                raise ValueError("BoundedSGD requires plain SGD without momentum or weight decay")
            rate = float(group["lr"])
            if not isfinite(rate) or rate < 0:
                raise ValueError("learning rate must be finite and nonnegative")
            parameters = [
                (param, grad)
                for param in group["params"]
                if (grad := param.grad) is not None and grad.numel() > 0
            ]
            gradients = [
                grad.coalesce().values() if grad.is_sparse else grad for _, grad in parameters
            ]
            group_norms.append(_group_step_norm(gradients, rate))
            steps.append((rate, parameters))
        proposed = hypot(*group_norms)
        if not isfinite(proposed):
            raise NumericalSolverError("SGD proposed a nonfinite parameter displacement")
        scale = cap / proposed if proposed > cap else 1.0
        effective = [rate * scale for rate, _ in steps]
        if any(rate == 0 and norm > 0 for rate, norm in zip(effective, group_norms, strict=True)):
            raise NumericalSolverError(
                "SGD displacement bound requires an unrepresentable scale or learning rate"
            )
        for rate, (_, parameters) in zip(effective, steps, strict=True):
            for param, grad in parameters:
                param.add_(grad, alpha=-rate)
        previous = self.last_displacement
        self.param_groups[0]["displacement"] = {
            "proposed_norm": proposed,
            "bounded_norm": proposed * scale,
            "scale": scale,
            "clipped_steps": (0 if previous is None else previous["clipped_steps"])
            + int(scale < 1),
        }
        return loss
