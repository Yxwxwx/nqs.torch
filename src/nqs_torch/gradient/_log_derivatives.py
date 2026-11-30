"""PyTorch functional log derivatives on a frozen configuration batch."""

import torch
from torch.func import functional_call, jacrev, jvp, vmap

from nqs_torch._wavefunction import wavefunction_values

from . import trainable_parameters, vjp


def flatten(tensors):
    """Concatenate parameters or directions in module order."""
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def unflatten(vector, parameters):
    """View a flat real update as tensors with the parameter shapes and dtypes."""
    return tuple(
        part.reshape_as(p).to(p.dtype)
        for part, p in zip(vector.split([p.numel() for p in parameters]), parameters, strict=True)
    )


class LogDerivatives:
    """Chunk derivatives of log amplitude and phase with respect to real parameters."""

    def __init__(self, model, x, *, chunk_size):
        self.model = model
        self.x = x
        self.chunk_size = chunk_size
        named = [(key, p.detach()) for key, p in model.named_parameters() if p.requires_grad]
        self.names, self.parameters = map(tuple, zip(*named, strict=True))
        self.n_parameters = sum(p.numel() for p in self.parameters)
        self._coefficients = {}

    def _call(self, parameters, x, coefficients=None):
        state = dict(zip(self.names, parameters, strict=True))
        options = {} if coefficients is None else {"_log_derivative_coefficients": coefficients}
        return wavefunction_values(
            lambda states: functional_call(self.model, state, (states,), options), x
        )

    @torch.no_grad()
    def prepare(self, memory_budget_bytes):
        """Cache optional model-provided derivative coefficients within the budget."""
        prepare = getattr(self.model, "log_derivative_coefficients", None)
        if prepare is None or memory_budget_bytes <= 0:
            return
        for start in range(0, len(self.x), self.chunk_size):
            coefficients = prepare(self.x[start : start + self.chunk_size])
            if coefficients is None:
                continue
            memory_budget_bytes -= coefficients.numel() * coefficients.element_size()
            if memory_budget_bytes < 0:
                break
            self._coefficients[start] = coefficients

    def factors(self, width, components=1, *, retain_coefficients=True):
        """Collect low-rank row factors and optionally retain Slater differentials."""
        options = {"dtype": self.parameters[0].dtype, "device": self.x.device}
        blocks = [
            (
                torch.empty((len(self.x), i), **options),
                torch.empty((len(self.x) * components, o), **options),
                bias,
            )
            for i, o, bias in width
        ]
        for start in range(0, len(self.x), self.chunk_size):
            x = self.x[start : start + self.chunk_size]
            coefficients = self.model.log_derivative_coefficients(x)
            if coefficients is None:
                self._coefficients.clear()
                return None
            if retain_coefficients:
                self._coefficients[start] = coefficients
            factors = self.model.ntk_factors(x, coefficients)
            for (ac, dc, _), (a, d) in zip(blocks, factors, strict=True):
                ac[start : start + len(x)] = a
                dc[start * components : (start + len(x)) * components] = d.reshape(-1, dc.shape[1])
        return blocks

    def _single(self, parameters, x):
        value = self._call(parameters, x[None])[0]
        if value.is_complex():
            return torch.stack((value.real, value.imag))
        return torch.stack((value, torch.zeros_like(value)))

    def _jacobian_autograd(self, states, output):
        # User modules may use ordinary autograd operations without vmap rules.
        parameters = trainable_parameters(self.model)
        values = wavefunction_values(self.model, states)
        output.zero_()
        if not values.requires_grad:
            return
        components = (values.real, values.imag) if values.is_complex() else (values,)
        for part, target in zip(components, (output.real, output.imag)):
            for value, row in zip(part, target, strict=True):
                gradients = torch.autograd.grad(
                    value, parameters, retain_graph=True, allow_unused=True
                )
                row.copy_(
                    flatten(
                        g if g is not None else torch.zeros_like(p)
                        for g, p in zip(gradients, parameters, strict=True)
                    )
                )

    @torch.enable_grad()
    def jacobian(self):
        """Compute complex128 [B,P] with one log derivative per column."""
        jacobian = torch.empty(
            (len(self.x), self.n_parameters), device=self.x.device, dtype=torch.complex128
        )
        differentials = vmap(jacrev(self._single), in_dims=(None, 0))
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            rows = jacobian[start : start + len(states)]
            if differentials is not None:
                try:
                    components = differentials(self.parameters, states)
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError:
                    differentials = None
            if differentials is None:
                self._jacobian_autograd(states, rows)
                continue
            offset = 0
            for result, p in zip(components, self.parameters, strict=True):
                shaped = result.reshape(len(states), 2, p.numel())
                rows[:, offset : offset + p.numel()] = torch.complex(shaped[:, 0], shaped[:, 1])
                offset += p.numel()
        return jacobian

    @torch.enable_grad()
    def jvp(self, vector):
        """Apply the complex log derivative to a flat real parameter direction."""
        direction = unflatten(vector, self.parameters)
        output = torch.empty(len(self.x), device=self.x.device, dtype=torch.complex128)
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            coefficients = self._coefficients.get(start)
            _, deriv = jvp(
                lambda p: self._call(p, states, coefficients), (self.parameters,), (direction,)
            )
            output[start : start + len(states)] = deriv
        return output

    def adjoint(self, target):
        """Apply the real adjoint using the same prepared representation as the JVP."""
        parameters = trainable_parameters(self.model)
        if not self._coefficients:
            return vjp(self.model, parameters, self.x, target, chunk_size=self.chunk_size)
        result = tuple(torch.zeros_like(p) for p in parameters)
        for start, x in enumerate(self.x.split(self.chunk_size)):
            offset = start * self.chunk_size
            coefficients = self._coefficients.get(offset)
            call = self.model
            if coefficients is not None:
                from functools import partial

                call = partial(self.model, _log_derivative_coefficients=coefficients)
            parts = vjp(
                call, parameters, x, target[offset : offset + len(x)], chunk_size=self.chunk_size
            )
            for total, value in zip(result, parts, strict=True):
                total.add_(value)
        return result
