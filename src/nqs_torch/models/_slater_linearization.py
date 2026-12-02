"""Fixed Slater differentials for repeated products at the current parameters."""

import torch
from torch.func import functional_call, jvp

from nqs_torch.wavefunction import LogLinearization


class _Differential(torch.nn.Module):
    def __init__(self, model, x, coefficients):
        super().__init__()
        self.model = model
        self.x = x
        self.coefficients = coefficients

    def forward(self):
        slaters, angle = self.model._slaters(self.x)
        magnitude = (slaters * self.coefficients).flatten(1).sum(1)
        return magnitude if angle is None else torch.complex(magnitude, angle)


def slater_products(model, x, coefficients):
    """Differentiate the local linear surrogate with the same trainable coordinates."""
    call = _Differential(model, x, coefficients)
    params = {k: p for k, p in call.named_parameters() if p.requires_grad}
    primal = {k: p.detach() for k, p in params.items()}
    sizes = [p.numel() for p in params.values()]

    def project(vector):
        tangent = {
            k: v.reshape_as(p).to(p.dtype)
            for (k, p), v in zip(params.items(), vector.split(sizes), strict=True)
        }
        return jvp(lambda p: functional_call(call, p, ()), (primal,), (tangent,))[1]

    @torch.enable_grad()
    def adjoint(target):
        values = call()
        if not values.requires_grad:
            # A user can freeze every active parameter while training an unused one.
            return coefficients.new_zeros(sum(sizes))
        gradients = torch.autograd.grad(
            values,
            tuple(params.values()),
            (target if values.is_complex() else target.real).to(values.dtype),
            allow_unused=True,
        )
        return torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params.values(), gradients, strict=True)
            ]
        )

    return LogLinearization(project, adjoint)
