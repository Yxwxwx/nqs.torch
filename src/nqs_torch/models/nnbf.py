"""Neural backflow determinants in the interleaved SZ or spin-orbital SGF basis."""

from collections.abc import Sequence
from math import prod
from typing import cast

import torch
from torch import nn
from torch.nn.modules import module as nn_module

from nqs_torch._backend import nvidia_arch
from nqs_torch._dispatch import (
    certified_projection_layout,
    occupied_slater_batch_limit,
    use_slater_differentials,
    use_triton_fp64_features,
    use_triton_nnbf_occupations,
    use_triton_occupied_slater,
    use_triton_slater_gather,
    use_triton_slater_logs,
)
from nqs_torch._module_guards import has_plain_forward, has_plain_tree
from nqs_torch._precision.runtime import (
    dense,
    dense_dtype,
    dense_parameter,
    uses_certified_projection,
    uses_precision,
)
from nqs_torch._wavefunction import frozen_scale
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._configuration import spin_exchange_invariant
from nqs_torch.linalg import slogdet
from nqs_torch.wavefunction import FactorLayout, LogLinearization, PreparedLogAdjoint

from ._ops._occupation import check_shape
from ._slater_linearization import slater_products

_FEATURE_FORWARDS = (nn.Sequential.forward, nn.Linear.forward, nn.GELU.forward)


class NNBF(nn.Module):
    """Trainable sum of Slater determinants and an optional continuous phase.

    Local IDs follow [empty, alpha, beta, double] in SZ and [empty, occupied]
    in SGF. Both use fixed total electron number and real trainable parameters.
    In a fixed zero-spin-projection SZ sector, spin_restricted shares spatial
    orbitals between alpha and beta and conditions them only on local charges.
    """

    amplitude_supports_row_scale = True
    spin_restricted: bool = False
    spin_resolved: bool
    n_electrons: int
    order: int
    orbitals: nn.Parameter
    backflow: nn.Linear | None
    phase: nn.Linear | None
    modes: torch.Tensor
    features: nn.Sequential

    def __init__(
        self,
        space: Space,
        hidden_sizes: Sequence[int] = (128, 128),
        n_determinants: int = 2,
        *,
        complex_phase: bool = False,
        spin_restricted: bool = False,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.space = space
        bits, self.n_electrons, ms2 = space.fermion_layout
        self.spin_resolved = bits == 2
        if spin_restricted and (not self.spin_resolved or ms2 != 0):
            raise ValueError("spin-restricted NNBF requires a fixed balanced SZ sector")
        if spin_restricted and not spin_exchange_invariant(space):
            raise ValueError("spin-restricted NNBF requires a sector invariant under spin exchange")
        self.spin_restricted = spin_restricted
        modes = len(space.dims) * (1 if spin_restricted else bits)
        self.order = self.n_electrons // 2 if spin_restricted else self.n_electrons
        if n_determinants < 1 or any(width < 1 for width in hidden_sizes):
            raise ValueError("determinant count and hidden widths must be positive")
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("NNBF uses real floating-point parameters")
        self.orbitals = nn.Parameter(
            torch.empty(n_determinants, modes, self.order, dtype=dtype, device=device)
        )
        for orbitals in self.orbitals.detach():
            nn.init.orthogonal_(orbitals)
        self.register_buffer("modes", torch.arange(modes, device=device), persistent=False)
        widths = (modes, *hidden_sizes)
        layers = []
        for fan_in, fan_out in zip(widths, widths[1:]):
            layers.extend((nn.Linear(fan_in, fan_out, dtype=dtype, device=device), nn.GELU()))
        self.features = nn.Sequential(*layers)
        self.backflow = (
            nn.Linear(widths[-1], prod(self.orbitals.shape), dtype=dtype, device=device)
            if self.n_electrons
            else None
        )
        if self.backflow is not None:
            with torch.no_grad():
                self.backflow.weight.mul_(0.05)
                self.backflow.bias.zero_()
        self.phase = (
            nn.Linear(widths[-1], 1, bias=False, dtype=dtype, device=device)
            if complex_phase
            else None
        )

    def _hidden_features(self, hidden):
        if (
            type(self) is not NNBF
            or not use_triton_fp64_features(hidden)
            or type(self.features) is not nn.Sequential
            or not len(self.features)
            or len(self.features) % 2
            or not has_plain_forward(self.features)
            or (nn.Sequential.forward, nn.Linear.forward, nn.GELU.forward) != _FEATURE_FORWARDS
        ):
            return self.features(hidden)
        layers = tuple(self.features)
        pairs = tuple(zip(layers[::2], layers[1::2], strict=True))
        for index, (layer, activation) in enumerate(pairs):
            width = hidden.shape[1] if index == 0 else 128
            if (
                type(layer) is not nn.Linear
                or type(activation) is not nn.GELU
                or activation.approximate != "none"
                or not has_plain_forward(layer)
                or not has_plain_forward(activation)
                or layer.weight.shape != (128, width)
                or layer.bias is None
                or layer.bias.shape != (128,)
                or not all(
                    t.device == hidden.device
                    and t.dtype == hidden.dtype
                    and t.is_contiguous()
                    and not t.is_neg()
                    for t in (layer.weight, layer.bias)
                )
            ):
                return self.features(hidden)

        from nqs_torch._kernels.triton.models.affine import fp64_linear_gelu

        for layer, _ in pairs:
            hidden = fp64_linear_gelu(hidden, layer.weight, layer.bias)
        return hidden

    def _slaters(self, x):
        # Restricted batches have an additional spin axis before the determinant axis.
        mixed = uses_precision(self)
        hidden, rows = self._features_and_rows(x, mixed)
        if mixed:
            layers = tuple(self.features)
            for i in range(0, len(layers), 2):
                following = layers[i + 2] if i + 2 < len(layers) else None
                hidden = dense(
                    cast(nn.Linear, layers[i]),
                    hidden,
                    activation=layers[i + 1],
                    next_layer=following,
                )
            angle = None if self.phase is None else dense(self.phase, hidden).squeeze(-1)
        else:
            hidden = self._hidden_features(hidden)
            angle = None if self.phase is None else self.phase(hidden).squeeze(-1)
        if mixed and angle is not None:
            angle = angle.to(self.orbitals.dtype)
        if self.backflow is None:
            spin_axis = (2,) if self.spin_restricted else ()
            return self.orbitals[:, :0, :].expand(len(x), *spin_axis, -1, -1, -1), angle
        differentiable = torch.is_grad_enabled()
        if (
            not mixed
            and not differentiable
            and not self.spin_restricted
            and type(self.backflow) is nn.Linear
            and nn.Linear.forward is _FEATURE_FORWARDS[1]
            and has_plain_forward(self.backflow)
            and use_triton_occupied_slater(
                hidden, self.backflow.weight, self.backflow.bias, self.orbitals
            )
        ):
            from nqs_torch._kernels.triton.models.slater import project_occupied

            return project_occupied(
                hidden, self.backflow.weight, self.backflow.bias, self.orbitals, rows[:, 0, :, 0]
            ), angle
        projected = dense(self.backflow, hidden) if mixed else self.backflow(hidden)
        projected = projected.reshape(len(x), *self.orbitals.shape)
        if (
            not self.spin_restricted
            and not differentiable
            and use_triton_slater_gather(projected, self.orbitals)
        ):
            from nqs_torch._kernels.triton.models.slater import add_gather

            return add_gather(projected, self.orbitals, rows[:, 0, :, 0]), angle
        if mixed:
            projected = projected.to(self.orbitals.dtype)
        # Inference can add the base orbitals in the projection's temporary buffer.
        slaters = self.orbitals + projected if differentiable else projected.add_(self.orbitals)
        if self.spin_restricted:
            slaters = slaters.unsqueeze(1).expand(-1, 2, -1, -1, -1)
        return slaters.gather(-2, rows), angle

    def _features_and_rows(self, x, mixed):
        if self.order and use_triton_nnbf_occupations(x, self.modes.numel(), mixed):
            from nqs_torch._kernels.triton.models.occupations import encode

            first = self.features[0] if len(self.features) else self.backflow
            dtype = dense_dtype(first) if mixed else "reference"
            if dtype == "reference":
                dtype = self.orbitals.dtype
            features, rows = encode(
                x, self.modes.numel(), self.order, self.spin_resolved, self.spin_restricted, dtype
            )
            return features, self._expand_rows(rows)
        occupied = self._occupations(x)
        return self._features_input(occupied), self._occupied_rows(occupied)

    def _occupations(self, x):
        if self.spin_restricted:
            return torch.stack((x & 1, x >> 1), dim=1)
        return torch.stack((x & 1, x >> 1), dim=-1).flatten(1) if self.spin_resolved else x

    def _features_input(self, occupied):
        if self.spin_restricted:
            return (occupied.sum(dim=1) - 1).to(self.orbitals.dtype)
        return 2 * occupied.to(self.orbitals.dtype) - 1

    def _occupied_rows(self, occupied):
        rows = torch.where(occupied != 0, self.modes, self.modes.numel())
        rows = rows.topk(self.order, dim=-1, largest=False).values
        return self._expand_rows(rows)

    def _expand_rows(self, rows):
        return rows[..., None, :, None].expand(
            *rows.shape[:-1], self.orbitals.shape[0], -1, self.order
        )

    def _spin_permutation(self, x):
        # Moving alpha rows before beta rows contributes one sign per inversion
        # relative to the interleaved Fock basis. Orbital columns are alpha-first.
        alpha, beta = x & 1, x >> 1
        return (alpha * (beta.cumsum(1) - beta)).sum(1) & 1

    def _term_logs(self, signs, logs):
        if self.spin_restricted:
            return signs.prod(1), logs.sum(1)
        return signs, logs

    def _term_weights(self, weights):
        if self.spin_restricted:
            weights = weights.unsqueeze(1)
        return weights[..., None, None]

    def _signed_log(self, x, peak, signed, angle):
        negative = signed < 0
        if self.spin_restricted:
            negative = negative ^ self._spin_permutation(x).bool()
        log_magnitude = peak + signed.abs().log()
        sign_phase = torch.pi * negative.to(log_magnitude.dtype)
        return torch.complex(log_magnitude, sign_phase if angle is None else sign_phase + angle)

    def _determinants(self, slaters):
        values = torch.linalg.det(slaters)
        return values.prod(1) if self.spin_restricted else values

    def inference_chunk_size(self, *, device: torch.device, chunk_size: int) -> int:
        """Cap the repeated CPU projection and LU working set for direct estimates."""
        if (
            type(self) is NNBF
            and device.type == "cpu"
            and self.phase is None
            and self.orbitals.dtype == torch.float64
        ):
            if self.spin_restricted and 12 <= self.order <= 32:
                return min(chunk_size, 1024)
            if not self.spin_restricted and self.orbitals.numel() >= 4096:
                return min(chunk_size, 512)
        return chunk_size

    def _memory_forward_chunk(self, device, cap):
        if uses_certified_projection(self, device) and cap >= 1024:
            return min(cap, 2048)
        # A larger tile would miss the measured occupied-row projection on Ada.
        head = self.backflow
        if (
            type(self) is NNBF
            and not self.spin_restricted
            and type(head) is nn.Linear
            and head.bias is not None
            and head.weight.dtype == torch.float64
            and self.orbitals.numel() >= 2048
            and nn.Linear.forward is _FEATURE_FORWARDS[1]
            and has_plain_forward(head)
            and not uses_precision(self)
            and nvidia_arch(device) == (8, 9)
        ):
            limit = occupied_slater_batch_limit(head.in_features, *self.orbitals.shape)
            if limit:
                return min(cap, limit)
        return cap

    def _memory_calibration_identity(self):
        if (
            type(self) is not NNBF
            or uses_precision(self)
            or not self._standard_derivatives()
            or not has_plain_tree(self)
        ):
            return None
        return tuple(
            (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)
            for tensor in (*self.parameters(), *self.buffers())
        )

    @property
    def real_amplitudes(self) -> bool:
        return self.phase is None and not self.orbitals.is_complex()

    def amplitude(self, x: torch.Tensor, *, log_scale: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Evaluate scaled amplitudes with a differentiable zero at nodes."""
        check_shape(x, len(self.space.dims))
        scale = frozen_scale(log_scale, x.device, self.orbitals.dtype)
        if scale.ndim and scale.shape != (len(x),):
            raise ValueError("log_scale must be a scalar or one value per configuration")
        slaters, angle = self._slaters(x)
        if self.n_electrons:
            # Distribute one row's scale across all occupied columns of both spin blocks.
            factor = (-scale / self.n_electrons).exp()
            if scale.ndim:
                factor = self._term_weights(factor[:, None])
            slaters = slaters * factor
        amplitude = self._determinants(slaters).sum(1)
        if not self.n_electrons:
            amplitude = amplitude * (-scale).exp()
        if self.spin_restricted:
            amplitude = amplitude * (1 - 2 * self._spin_permutation(x))
        return (
            amplitude if angle is None else amplitude * torch.polar(torch.ones_like(angle), angle)
        )

    @torch.no_grad()
    def prepare_log_adjoint(
        self, x: torch.Tensor, *, chunk_size: int | None, memory_budget_bytes: int
    ) -> PreparedLogAdjoint | None:
        """Reuse a bounded Slater factorization for logs and a subsequent VJP."""
        if type(self) is not NNBF:
            return None
        from ._slater_adjoint import SlaterAdjoint

        joint = SlaterAdjoint.create(self, x, chunk_size, memory_budget_bytes)
        if joint is None:
            return None
        logs, invalid = joint.prepare()
        return PreparedLogAdjoint(logs, joint.adjoint, invalid)

    @torch.no_grad()
    def log_derivative_coefficients(self, x: torch.Tensor) -> torch.Tensor | None:
        """Prepare ∂log|ψ|/∂A on nonsingular Slater blocks for repeated JVP/VJP."""
        if not self._standard_derivatives():
            return None
        slaters, _ = self._slaters(x)
        if use_slater_differentials(x.device):
            from ._slater_adjoint import slater_differentials

            columns = torch.arange(1, self.order + 1, device=x.device)
            identity = torch.eye(self.order, device=x.device, dtype=slaters.dtype)
            _, _, coeff, invalid = slater_differentials(self, slaters, columns, identity)
            return coeff if bool(~invalid & torch.isfinite(coeff).all()) else None
        signs, logs = self._term_logs(*slogdet(slaters))
        inverse, info = torch.linalg.inv_ex(slaters)
        if bool((info != 0).any()):
            return None
        signed = signs * (logs - logs.amax(1, keepdim=True)).exp()
        coefficient = self._term_weights(signed / signed.sum(1, keepdim=True)) * inverse.mT
        return coefficient if bool(torch.isfinite(coefficient).all()) else None

    def _standard_derivatives(self):
        # Analytical derivatives describe this forward and its unmodified layers.
        return (
            type(self) is NNBF
            and not any(
                (
                    nn_module._global_forward_hooks,
                    nn_module._global_forward_pre_hooks,
                    nn_module._global_backward_hooks,
                    nn_module._global_backward_pre_hooks,
                )
            )
            and type(self.backflow) is nn.Linear
            and type(self.features) is nn.Sequential
            and (nn.Sequential.forward, nn.Linear.forward, nn.GELU.forward) == _FEATURE_FORWARDS
            and not any(
                module._forward_hooks
                or module._forward_pre_hooks
                or module._backward_hooks
                or module._backward_pre_hooks
                or module._compiled_call_impl is not None
                or "forward" in vars(module)
                for module in self.modules()
            )
        )

    def precision_regions(self) -> dict[str, torch.dtype | bool] | None:
        """Declare real affine boundaries while protecting Slater and phase assembly."""
        if (
            not self._standard_derivatives()
            or len(self.features) % 2
            or any(
                type(layer) is not (nn.Linear if i % 2 == 0 else nn.GELU)
                for i, layer in enumerate(self.features)
            )
            or (self.phase is not None and type(self.phase) is not nn.Linear)
        ):
            return None
        # FP16 occupation embeddings can amplify error in near-singular Slaters.
        regions: dict[str, torch.dtype | bool] = {
            f"features.{i}": torch.float32
            for i, layer in enumerate(self.features)
            if type(layer) is nn.Linear
        }
        regions["backflow"] = torch.float32
        if self.phase is not None:
            regions["phase"] = False
        return regions

    def ntk_factor_widths(self) -> tuple[tuple[int, int, int], ...] | None:
        """Feature widths for the exact Kronecker-row log-derivative blocks."""
        if not self._standard_derivatives() or not all(p.requires_grad for p in self.parameters()):
            return None
        if self.phase is not None and (
            type(self.phase) is not nn.Linear or self.phase.out_features != 1
        ):
            return None
        layers = tuple(self.features)
        if len(layers) % 2 or any(
            type(layer) is not nn.Linear
            or type(activation) is not nn.GELU
            or activation.approximate != "none"
            for layer, activation in zip(layers[::2], layers[1::2], strict=True)
        ):
            return None
        blocks = self.ntk_parameter_blocks()
        return tuple(
            (0, biases[0].numel(), len(biases))
            if weight is None
            else (weight.shape[1], weight.shape[0], len(biases))
            for weight, biases in blocks
        )

    def ntk_parameter_blocks(
        self,
    ) -> tuple[tuple[torch.Tensor | None, tuple[torch.Tensor, ...]], ...]:
        """Map each factor block to its weight and any shared additive parameters."""
        assert self.backflow is not None
        heads = (self.backflow,) if self.phase is None else (self.backflow, self.phase)
        linears = (*heads, *reversed(cast(tuple[nn.Linear, ...], tuple(self.features)[::2])))
        split_orbitals = dense_dtype(self.backflow) != "reference"
        blocks = tuple(
            (
                layer.weight,
                tuple(
                    bias
                    for bias in (
                        layer.bias,
                        self.orbitals if j == 0 and not split_orbitals else None,
                    )
                    if bias is not None
                ),
            )
            for j, layer in enumerate(linears)
        )
        return (*blocks, (None, (self.orbitals,))) if split_orbitals else blocks

    def ntk_factor_components(self) -> int:
        """Complex logs have interleaved amplitude and phase rows in the real metric."""
        return 1 if self.phase is None else 2

    @torch.no_grad()
    def ntk_factors(
        self, x: torch.Tensor, coefficients: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each weight gradient is a row-wise outer product of activation and cotangent."""
        assert self.backflow is not None
        mixed = uses_precision(self)
        features, rows = self._features_and_rows(x, mixed)
        layers, activations = [], []
        network = tuple(self.features)
        for layer, gelu in zip(network[::2], network[1::2], strict=True):
            before = dense(cast(nn.Linear, layer), features) if mixed else layer(features)
            layers.append((layer, before))
            activations.append(features.to(before.dtype) if mixed else features)
            features = gelu(before)

        # The orbital differential is formed at determinant precision.
        spin_axis = (2,) if self.spin_restricted else ()
        delta = coefficients.new_zeros((len(x), *spin_axis, *self.orbitals.shape))
        delta.scatter_(-2, rows, coefficients)
        if self.spin_restricted:
            # Alpha and beta Slaters depend on the same spatial orbital parameters.
            delta = delta.sum(1)
        delta = delta.flatten(1)
        weight = (
            dense_parameter(self.backflow, self.backflow.weight) if mixed else self.backflow.weight
        )
        projection_delta = delta.to(weight.dtype)
        hidden_delta = (projection_delta @ weight).to(features.dtype)
        backflow_features = features.to(weight.dtype)
        orbital_factor = None
        if dense_dtype(self.backflow) != "reference":
            orbital_delta = (
                delta
                if self.phase is None
                else torch.stack((delta, torch.zeros_like(delta)), dim=1)
            )
            orbital_factor = (features[:, :0], orbital_delta)
        delta = projection_delta
        if self.phase is None:
            factors = [(backflow_features, delta)]
            delta = hidden_delta
        else:
            factors = [(backflow_features, torch.stack((delta, torch.zeros_like(delta)), dim=1))]
            phase_delta = delta.new_zeros((len(x), 2, 1))
            phase_delta[:, 1] = 1
            weight = dense_parameter(self.phase, self.phase.weight) if mixed else self.phase.weight
            factors.append((features.to(weight.dtype), phase_delta))
            delta = torch.stack(
                (hidden_delta, weight.to(features.dtype).expand_as(hidden_delta)), dim=1
            )
        for (layer, before), activation in zip(
            reversed(layers), reversed(activations), strict=True
        ):
            if self.phase is not None:
                before = before[:, None, :].expand_as(delta)
            delta = torch.ops.aten.gelu_backward(delta.to(before.dtype), before, approximate="none")
            factors.append((activation, delta))
            weight = dense_parameter(layer, layer.weight) if mixed else layer.weight
            delta = delta @ weight
        return factors if orbital_factor is None else [*factors, orbital_factor]

    def linearize_log_wavefunction(
        self, x: torch.Tensor, *, memory_budget_bytes: int
    ) -> tuple[LogLinearization, int] | None:
        """Cache only the determinant differentials within the remaining budget."""
        size = (
            len(x)
            * (2 if self.spin_restricted else 1)
            * self.orbitals.shape[0]
            * self.order**2
            * self.orbitals.element_size()
        )
        if size > memory_budget_bytes or not any(p.requires_grad for p in self.parameters()):
            return None
        coefficients = self.log_derivative_coefficients(x)
        return None if coefficients is None else (slater_products(self, x, coefficients), size)

    def log_derivative_factors(self) -> FactorLayout | None:
        """Describe the affine blocks before the solver admits their workspace."""
        widths = self.ntk_factor_widths()
        if widths is None:
            return None

        def evaluate(x, *, retain_products):
            coefficients = self.log_derivative_coefficients(x)
            if coefficients is None:
                return None
            products = slater_products(self, x, coefficients) if retain_products else None
            return self.ntk_factors(x, coefficients), products

        return FactorLayout(
            widths, self.ntk_parameter_blocks(), self.ntk_factor_components(), evaluate
        )

    def _supports_certified_projection(self):
        backflow = self.backflow
        return (
            self.phase is None
            and not self.spin_restricted
            and backflow is not None
            and self._standard_derivatives()
            and certified_projection_layout(backflow.weight, backflow.bias, self.orbitals)
        )

    def _prefer_certified_projection(self):
        # The dot kernel pads K to a power of two. Avoid doubling the
        # integer work on narrow tails, especially on consumer GPUs.
        return (
            self.backflow is not None
            and self.backflow.in_features in (128, 256)
            and self._supports_certified_projection()
        )

    def _certified_log(self, x):
        backflow = self.backflow
        if (
            backflow is None
            or not 1024 <= len(x) <= 2048
            or x.device != self.orbitals.device
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled()
            or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level >= 0
            or not self._supports_certified_projection()
        ):
            return None
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            from nqs_torch._kernels.triton.models.slater import certified_projection_log

            features, rows = self._features_and_rows(x, False)
            hidden = self._hidden_features(features)
            if hidden.dtype != torch.float64 or hidden.shape != (len(x), backflow.in_features):
                return None
            return certified_projection_log(
                hidden.contiguous(),
                backflow.weight,
                backflow.bias,
                self.orbitals,
                rows[:, 0, :, 0].contiguous(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return log magnitude plus the determinant sign and learned phase."""
        check_shape(x, len(self.space.dims))
        if uses_certified_projection(self, x.device):
            values = self._certified_log(x)
            if values is not None:
                return values
        slaters, angle = self._slaters(x)
        differentiable = torch.is_grad_enabled()
        terms = torch.linalg.slogdet(slaters.detach()) if differentiable else slogdet(slaters)
        signs, logabs = self._term_logs(*terms)
        if (
            not differentiable
            and not self.spin_restricted
            and angle is None
            and use_triton_slater_logs(signs, logabs)
        ):
            from nqs_torch._kernels.triton.models.slater import signed_logsum

            return signed_logsum(signs, logabs)
        scale = logabs.detach().amax(1, keepdim=True)
        scale = torch.where(scale == -torch.inf, 0.0, scale)
        if differentiable and self.n_electrons:
            # Determinants remain differentiable if one term vanishes while the sum is finite.
            scaled = slaters * self._term_weights((-scale / self.n_electrons).exp())
            signed = self._determinants(scaled).sum(1)
        else:
            signed = (signs * (logabs - scale).exp()).sum(1)
        return self._signed_log(x, scale.squeeze(1), signed, angle)
