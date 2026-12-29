"""PyTorch functional log derivatives on a frozen configuration batch."""

from operator import index

import torch
from torch import Tensor
from torch.func import jacrev, jvp, vmap

from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch.wavefunction import FactorLayout, LogLinearization, linearize_log_wavefunction

from . import _check_cotangent, trainable_parameters, vjp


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

    def __init__(self, model: torch.nn.Module, x: Tensor, *, chunk_size: int) -> None:
        self.model = model
        self.x = x
        self.chunk_size: int = index(chunk_size)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        named = [(key, p) for key, p in model.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError("log derivatives require trainable parameters")
        self.names: tuple[str, ...] = tuple(key for key, _ in named)
        self.parameters: tuple[Tensor, ...] = tuple(p.detach() for _, p in named)
        self.n_parameters: int = sum(p.numel() for p in self.parameters)
        self._products: dict[int, LogLinearization] = {}
        self._products_identity = None

    def _cache_identity(self):
        return (
            precision_identity(),
            self.x._version,
            tuple((id(t), t._version) for t in (*self.model.parameters(), *self.model.buffers())),
        )

    def _check_products(self):
        if self._products and self._products_identity != self._cache_identity():
            self._products.clear()

    def _call(self, parameters, x):
        state = dict(zip(self.names, parameters, strict=True))
        return wavefunction_values(self.model, x, parameters=state)

    @torch.no_grad()
    def prepare(self, memory_budget_bytes: int) -> None:
        """Retain optional batch products within the shared workspace budget."""
        prepare = linearize_log_wavefunction.resolve(self.model)
        if prepare is None:
            return
        self._products.clear()
        self._products_identity = self._cache_identity()
        for start in range(0, len(self.x), self.chunk_size):
            if memory_budget_bytes <= 0:
                break
            result = prepare(
                self.x[start : start + self.chunk_size], memory_budget_bytes=memory_budget_bytes
            )
            if result is not None:
                products, size = result
                if not 0 <= size <= memory_budget_bytes:
                    raise ValueError("linearization exceeds the requested workspace budget")
                self._products[start] = products
                memory_budget_bytes -= size

    def factors(
        self, layout: FactorLayout, *, retain_products: bool
    ) -> list[tuple[Tensor, Tensor, int]] | None:
        """Collect row factors in batch order and retain requested derivative products."""
        components = layout.components
        self._products.clear()
        if retain_products:
            self._products_identity = self._cache_identity()
        options = {"dtype": self.parameters[0].dtype, "device": self.x.device}
        blocks = [
            (
                torch.empty((len(self.x), i), **options),
                torch.empty((len(self.x) * components, o), **options),
                bias,
            )
            for i, o, bias in layout.widths
        ]
        for start in range(0, len(self.x), self.chunk_size):
            x = self.x[start : start + self.chunk_size]
            result = layout.evaluate(x, retain_products=retain_products)
            if result is None:
                self._products.clear()
                return None
            factors, products = result
            if products is not None:
                self._products[start] = products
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
        targets = (output.real, output.imag) if output.is_complex() else (output,)
        for part, target in zip(components, targets):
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
    def jacobian(self, *, real_only: bool = False) -> Tensor:
        """Compute [B,P] log derivatives, optionally for a fixed phase."""
        jacobian = torch.empty(
            (len(self.x), self.n_parameters),
            device=self.x.device,
            dtype=torch.float64 if real_only else torch.complex128,
        )

        def magnitude(parameters, x):
            return self._call(parameters, x[None])[0].real

        differentials = vmap(jacrev(magnitude if real_only else self._single), in_dims=(None, 0))
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            rows = jacobian[start : start + len(states)]
            components = None
            if differentials is not None:
                try:
                    components = differentials(self.parameters, states)
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError:
                    differentials = None
            if components is None:
                self._jacobian_autograd(states, rows)
                continue
            offset = 0
            for result, p in zip(components, self.parameters, strict=True):
                if real_only:
                    rows[:, offset : offset + p.numel()] = result.reshape(len(states), p.numel())
                else:
                    shaped = result.reshape(len(states), 2, p.numel())
                    rows[:, offset : offset + p.numel()] = torch.complex(shaped[:, 0], shaped[:, 1])
                offset += p.numel()
        return jacobian

    @torch.enable_grad()
    def jvp(self, vector: Tensor) -> Tensor:
        """Apply the complex log derivative to a flat real parameter direction."""
        self._check_products()
        if (
            vector.shape != (self.n_parameters,)
            or vector.device != self.x.device
            or vector.is_complex()
        ):
            raise ValueError("JVP direction must be real [P] on the configuration device")
        direction = None
        output = torch.empty(len(self.x), device=self.x.device, dtype=torch.complex128)
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            products = self._products.get(start)
            if products is not None and products.jvp is not None:
                deriv = products.jvp(vector)
            else:
                if direction is None:
                    direction = unflatten(vector, self.parameters)
                deriv = jvp(lambda p: self._call(p, states), (self.parameters,), (direction,))[1]
            output[start : start + len(states)] = deriv
        return output

    def adjoint(self, target: Tensor) -> tuple[Tensor, ...]:
        """Apply the real adjoint using the same prepared representation as the JVP."""
        self._check_products()
        parameters = trainable_parameters(self.model)
        if not self._products:
            return vjp(self.model, parameters, self.x, target, chunk_size=self.chunk_size)
        _check_cotangent(self.x, target)
        result = None
        for offset in range(0, len(self.x), self.chunk_size):
            x = self.x[offset : offset + self.chunk_size]
            products = self._products.get(offset)
            batch = target[offset : offset + len(x)]
            if products is not None and products.vjp is not None:
                flat = products.vjp(batch)
            else:
                flat = flatten(vjp(self.model, parameters, x, batch, chunk_size=self.chunk_size))
            result = flat if result is None else result + flat
        return unflatten(result, parameters)
