"""Neural backflow determinants in the interleaved SZ or spin-orbital SGF basis."""

from math import prod

import torch
from torch import nn
from torch.nn.modules import module as nn_module

from nqs_torch._dispatch import use_triton_slater_gather
from nqs_torch.linalg import slogdet
from nqs_torch.wavefunction import FactorLayout, PreparedLogAdjoint

from ._slater_linearization import slater_products


class NNBF(nn.Module):
    """Trainable sum of Slater determinants and an optional continuous phase.

    Local IDs follow [empty, alpha, beta, double] in SZ and [empty, occupied]
    in SGF. Both use fixed total electron number and real trainable parameters.
    In a fixed zero-spin-projection SZ sector, spin_restricted shares spatial
    orbitals between alpha and beta and conditions them only on local charges.
    """

    spin_restricted = False

    def __init__(
        self,
        space,
        hidden_sizes=(128, 128),
        n_determinants=2,
        *,
        complex_phase=False,
        spin_restricted=False,
        dtype=torch.float64,
        device=None,
    ):
        super().__init__()
        bits, self.n_electrons, ms2 = space.fermion_layout
        self.spin_resolved = bits == 2
        if spin_restricted and (not self.spin_resolved or ms2 != 0):
            raise ValueError("spin-restricted NNBF requires a fixed balanced SZ sector")
        if spin_restricted and len(space.axes) > 2:
            # With a fixed spin projection, a spin exchange must preserve every extra charge.
            changes = [site[1] - site[2] for site in space.charges]
            if any(
                change.values[axis] != changes[0].values[axis]
                for change in changes[1:]
                for axis in space.axes[2:]
            ):
                raise ValueError(
                    "spin-restricted NNBF requires a sector invariant under spin exchange"
                )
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

    def _slaters(self, x):
        # Restricted batches have an additional spin axis before the determinant axis.
        occupied = self._occupations(x)
        hidden = self.features(self._features_input(occupied))
        angle = None if self.phase is None else self.phase(hidden).squeeze(-1)
        if self.backflow is None:
            spin_axis = (2,) if self.spin_restricted else ()
            return self.orbitals[:, :0, :].expand(len(x), *spin_axis, -1, -1, -1), angle
        projected = self.backflow(hidden).reshape(len(x), *self.orbitals.shape)
        rows = self._occupied_rows(occupied)
        differentiable = torch.is_grad_enabled()
        if (
            not self.spin_restricted
            and not differentiable
            and use_triton_slater_gather(projected, self.orbitals)
        ):
            from nqs_torch._kernels.triton.models.slater import add_gather

            return add_gather(projected, self.orbitals, rows[:, 0, :, 0]), angle
        # Inference can add the base orbitals in the projection's temporary buffer.
        slaters = self.orbitals + projected if differentiable else projected.add_(self.orbitals)
        if self.spin_restricted:
            slaters = slaters.unsqueeze(1).expand(-1, 2, -1, -1, -1)
        return slaters.gather(-2, rows), angle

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

    def inference_chunk_size(self, *, device, chunk_size):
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

    def amplitude(self, x, *, log_scale=0.0):
        """Evaluate scaled amplitudes with a differentiable zero at nodes."""
        slaters, angle = self._slaters(x)
        scale = torch.as_tensor(-log_scale, device=x.device, dtype=slaters.dtype)
        if self.n_electrons:
            slaters = slaters * (scale / self.n_electrons).exp()
        amplitude = self._determinants(slaters).sum(1)
        if not self.n_electrons:
            amplitude = amplitude * scale.exp()
        if self.spin_restricted:
            amplitude = amplitude * (1 - 2 * self._spin_permutation(x))
        return (
            amplitude if angle is None else amplitude * torch.polar(torch.ones_like(angle), angle)
        )

    @torch.no_grad()
    def prepare_log_adjoint(self, x, *, chunk_size, memory_budget_bytes):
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
    def log_derivative_coefficients(self, x):
        """Prepare ∂log|ψ|/∂A on nonsingular Slater blocks for repeated JVP/VJP."""
        if not self._standard_derivatives():
            return None
        slaters, _ = self._slaters(x)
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

    def ntk_factor_widths(self):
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
        return tuple(
            (weight.shape[1], weight.shape[0], len(biases))
            for weight, biases in self.ntk_parameter_blocks()
        )

    def ntk_parameter_blocks(self):
        """Map each factor block to its weight and any shared additive parameters."""
        heads = (self.backflow,) if self.phase is None else (self.backflow, self.phase)
        linears = (*heads, *reversed(self.features[::2]))
        return tuple(
            (
                layer.weight,
                tuple(
                    bias
                    for bias in (layer.bias, self.orbitals if j == 0 else None)
                    if bias is not None
                ),
            )
            for j, layer in enumerate(linears)
        )

    def ntk_factor_components(self):
        """Complex logs have interleaved amplitude and phase rows in the real metric."""
        return 1 if self.phase is None else 2

    @torch.no_grad()
    def ntk_factors(self, x, coefficients):
        """Each weight gradient is a row-wise outer product of activation and cotangent."""
        occupied = self._occupations(x)
        features = self._features_input(occupied)
        layers, activations = [], []
        for layer, gelu in zip(self.features[::2], self.features[1::2], strict=True):
            before = layer(features)
            layers.append((layer, before))
            activations.append(features)
            features = gelu(before)

        # The base orbitals and the last affine bias have identical derivatives.
        spin_axis = (2,) if self.spin_restricted else ()
        delta = coefficients.new_zeros((len(x), *spin_axis, *self.orbitals.shape))
        delta.scatter_(-2, self._occupied_rows(occupied), coefficients)
        if self.spin_restricted:
            # Alpha and beta Slaters depend on the same spatial orbital parameters.
            delta = delta.sum(1)
        delta = delta.flatten(1)
        hidden_delta = delta @ self.backflow.weight
        if self.phase is None:
            factors = [(features, delta)]
            delta = hidden_delta
        else:
            factors = [(features, torch.stack((delta, torch.zeros_like(delta)), dim=1))]
            phase_delta = delta.new_zeros((len(x), 2, 1))
            phase_delta[:, 1] = 1
            factors.append((features, phase_delta))
            delta = torch.stack((hidden_delta, self.phase.weight.expand_as(hidden_delta)), dim=1)
        for (layer, before), activation in zip(
            reversed(layers), reversed(activations), strict=True
        ):
            gelu_slope = 0.5 * (1 + torch.erf(before * 0.7071067811865476))
            gelu_slope += 0.3989422804014327 * before * (-0.5 * before.square()).exp()
            delta = delta * (gelu_slope if self.phase is None else gelu_slope[:, None, :])
            factors.append((activation, delta))
            delta = delta @ layer.weight
        return factors

    def linearize_log_wavefunction(self, x, *, memory_budget_bytes):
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

    def log_derivative_factors(self):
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

    def forward(self, x):
        """Return log magnitude plus the determinant sign and learned phase."""
        slaters, angle = self._slaters(x)
        differentiable = torch.is_grad_enabled()
        terms = torch.linalg.slogdet(slaters.detach()) if differentiable else slogdet(slaters)
        signs, logabs = self._term_logs(*terms)
        scale = logabs.detach().amax(1, keepdim=True)
        scale = torch.where(scale == -torch.inf, 0.0, scale)
        if differentiable and self.n_electrons:
            # Determinants remain differentiable if one term vanishes while the sum is finite.
            scaled = slaters * self._term_weights((-scale / self.n_electrons).exp())
            signed = self._determinants(scaled).sum(1)
        else:
            signed = (signs * (logabs - scale).exp()).sum(1)
        return self._signed_log(x, scale.squeeze(1), signed, angle)
