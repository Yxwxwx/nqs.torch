"""Bounded shared Slater LU for exact NNBF expectations and gradients."""

import torch

from nqs_torch._backend import is_nvidia
from nqs_torch._dispatch import slater_adjoint_chunk
from nqs_torch._precision.runtime import compute_operand_bytes
from nqs_torch._wavefunction_factors import _factor_adjoint, _parameter_layout


def slater_differentials(model, slaters, columns, identity):
    """Reuse pivoted LU for determinant logs and inverse-transpose differentials."""
    lu, pivots, info = torch.linalg.lu_factor_ex(slaters.mT)
    diagonal = lu.diagonal(dim1=-2, dim2=-1)
    parity = ((pivots != columns).sum(-1) + (diagonal < 0).sum(-1)) & 1
    signs, logs = model._term_logs(1 - 2 * parity, diagonal.abs().log().sum(-1))
    peak = logs.amax(1, keepdim=True)
    total = signs * (logs - peak).exp()
    signed = total.sum(1, keepdim=True)
    inverse = torch.linalg.lu_solve(lu, pivots, identity.expand_as(lu))
    coefficients = inverse * model._term_weights(total / signed)
    return peak.squeeze(1), signed.squeeze(1), coefficients, (info != 0).any()


class SlaterAdjoint:
    """Reuse one pivoted Slater factorization for log amplitudes and their adjoint."""

    @classmethod
    def create(cls, model, x, chunk_size, memory_budget_bytes):
        """Select the verified FP64 model layout and bound the coefficient workspace."""
        if not len(x) or (x.device.type != "cpu" and not is_nvidia(x.device)):
            return None
        widths = model.ntk_factor_widths()
        if widths is None or model.orbitals.dtype != torch.float64:
            return None
        automatic = chunk_size is None
        if automatic:
            chunk_size = 256
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        layout = _parameter_layout(model.parameters(), model.ntk_parameter_blocks(), widths)
        if layout is None:
            return None
        terms, _, order = model.orbitals.shape
        components = model.ntk_factor_components()
        slater = (2 if model.spin_restricted else 1) * terms * order**2
        features = sum(i + components * o for i, o, _ in widths)
        coefficients = len(x) * slater * model.orbitals.element_size()
        # Persistent coefficients plus one batch of LU/solve and gradient factors.
        per_row = 112 * slater + 64 * features + 48 * model.orbitals.numel() + 32 * x.shape[1]
        budget = memory_budget_bytes - compute_operand_bytes()
        spare = budget - coefficients - 16 * len(x) - 24 * n_parameters
        max_rows = spare // per_row
        if automatic:
            chunk_size = slater_adjoint_chunk(x.device, len(x), max_rows)
        if coefficients > 128 << 20 or min(len(x), chunk_size) > max_rows:
            return None
        return cls(model, x, chunk_size, layout, n_parameters, components)

    def __init__(self, model, x, chunk_size, layout, n_parameters, components):
        self.model = model
        self.x = x
        self.chunk_size = chunk_size
        self.layout = layout
        self.n_parameters = n_parameters
        self.components = components
        terms, _, order = model.orbitals.shape
        spin_axis = (2,) if model.spin_restricted else ()
        self.coefficients = model.orbitals.new_empty((len(x), *spin_axis, terms, order, order))
        self.logs = torch.empty(len(x), dtype=torch.complex128, device=x.device)
        self.columns = torch.arange(1, order + 1, device=x.device)
        self.identity = torch.eye(order, dtype=model.orbitals.dtype, device=x.device)

    @torch.no_grad()
    def prepare(self):
        """Return log amplitudes and a device flag for singular or invalid coefficients."""
        invalid = []
        for logs_out, coeff_out, states in zip(
            self.logs.split(self.chunk_size),
            self.coefficients.split(self.chunk_size),
            self.x.split(self.chunk_size),
            strict=True,
        ):
            slaters, angle = self.model._slaters(states)
            peak, signed, coeff, failed = slater_differentials(
                self.model, slaters, self.columns, self.identity
            )
            coeff_out.copy_(coeff)
            logs_out.copy_(self.model._signed_log(states, peak, signed, angle))
            valid = torch.isfinite(coeff_out).all() & torch.isfinite(logs_out).all()
            invalid.append(failed | ~valid)
        return self.logs, torch.stack(invalid).any().to(torch.int64)

    @torch.no_grad()
    def adjoint(self, target):
        """Apply the saved log-wavefunction adjoint to the current cotangent."""
        target = (
            torch.view_as_real(target.resolve_conj())
            if self.components == 2
            else target.real[:, None]
        )
        vector = target.new_zeros(self.n_parameters)
        for states, cotangent, coefficients in zip(
            self.x.split(self.chunk_size),
            target.split(self.chunk_size),
            self.coefficients.split(self.chunk_size),
            strict=True,
        ):
            factors = self.model.ntk_factors(states, coefficients)
            blocks = [
                (act, delta.reshape(len(states), self.components, delta.shape[-1]), weight, biases)
                for (act, delta), (weight, biases) in zip(factors, self.layout, strict=True)
            ]
            vector.add_(_factor_adjoint(blocks, cotangent, self.n_parameters))
        return vector
