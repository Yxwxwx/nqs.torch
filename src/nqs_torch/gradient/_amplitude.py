"""Method-neutral real-parameter layout, node-safe determinant calculus, and amplitude tangents."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable, Literal, overload

import torch
from torch.autograd import forward_ad
from torch.func import jvp as func_jvp

from nqs_torch._dispatch import use_native_parameter_jvp
from nqs_torch._precision.failure import NumericalFailure, NumericalValueError, before_collective
from nqs_torch._wavefunction import scale_amplitude
from nqs_torch.distributed import SampleParallel
from nqs_torch.linalg import repeated_rows

from . import trainable_parameters
from ._log_derivatives import flatten, unflatten

_AD_CAPABILITY_MARKERS = (
    "forward-mode",
    "forward mode",
    "forward ad",
    "dual tensor",
    "dual level",
    "jvp",
    "vmap",
    "functorch",
    "batchedtensor",
    "not implemented for",
    "is not supported",
    "cannot be called with",
    "data-dependent",
    "item() cannot be called",
    "mutating a directly",
    "inplace update",
    "in-place",
    "broadcast shape",
    "batching rule",
)


def _is_ad_capability_error(exc: Exception) -> bool:
    """Return True only for recognized missing forward-AD/vmap rules, never OOM or user errors."""
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError, NumericalFailure)):
        return False
    if isinstance(exc, NotImplementedError):
        return True
    if isinstance(exc, (RuntimeError, ValueError)):
        msg = str(exc).lower()
        return any(marker in msg for marker in _AD_CAPABILITY_MARKERS)
    return False


class RealParameterLayout:
    """Deduplicated real floating-point parameter layout in deterministic module order."""

    def __init__(
        self, model: torch.nn.Module, *, parameter_names: Iterable[str] | None = None
    ) -> None:
        self.model = model
        self._selected_names = None if parameter_names is None else frozenset(parameter_names)
        params: list[torch.nn.Parameter] = []
        names: list[str] = []
        seen: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or (
                self._selected_names is not None and name not in self._selected_names
            ):
                continue
            pid = id(param)
            if pid in seen:
                continue
            if not param.is_floating_point():
                raise TypeError("trainable parameters must be real floating-point tensors")
            seen.add(pid)
            names.append(name)
            params.append(param)
        self.names: tuple[str, ...] = tuple(names)
        self.parameters: tuple[torch.nn.Parameter, ...] = tuple(params)
        self.shapes: tuple[tuple[int, ...], ...] = tuple(tuple(p.shape) for p in params)
        self.dtypes: tuple[torch.dtype, ...] = tuple(p.dtype for p in params)
        self.sizes: tuple[int, ...] = tuple(p.numel() for p in params)
        self.n_parameters: int = sum(self.sizes)
        self._ids: tuple[int, ...] = tuple(id(p) for p in params)

    def flatten(self, tensors: Iterable[torch.Tensor]) -> torch.Tensor:
        """Concatenate parameter derivatives in the caller's layout order."""
        if not self.parameters:
            return torch.empty(0, dtype=torch.float64)
        return flatten(t.reshape(-1).to(torch.float64) for t in tensors)

    def unflatten(self, vector: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if not self.parameters:
            return ()
        return unflatten(vector, self.parameters)

    def pack_parameters(self) -> torch.Tensor:
        if not self.parameters:
            return torch.empty(0, dtype=torch.float64)
        return torch.cat([p.detach().reshape(-1).to(torch.float64) for p in self.parameters])

    def verify(self) -> None:
        if self._selected_names is None:
            current = tuple(id(p) for p in trainable_parameters(self.model))
        else:
            current = tuple(
                id(p)
                for name, p in self.model.named_parameters()
                if p.requires_grad and name in self._selected_names
            )
        if current != self._ids:
            raise RuntimeError("model active parameter set changed after layout construction")

    def version_signature(self) -> tuple[tuple[int, int], ...]:
        return tuple((id(t), t._version) for t in (*self.model.parameters(), *self.model.buffers()))


class FrozenSnapshot:
    """Method-neutral deep tensor snapshot for transactional rollback."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._params = tuple(p.detach().clone() for p in model.parameters())
        self._buffers = tuple(b.detach().clone() for b in model.buffers())

    @torch.no_grad()
    def displacement_norm(self) -> torch.Tensor:
        """L2 change of trainable parameters, reusing the rollback snapshot."""
        norms = [
            torch.linalg.vector_norm(param - saved, dtype=torch.float64)
            for param, saved in zip(self.model.parameters(), self._params, strict=True)
            if param.requires_grad
        ]
        return torch.linalg.vector_norm(torch.stack(norms))

    def restore(self) -> None:
        with torch.no_grad():
            for dst, src in zip(self.model.parameters(), self._params, strict=True):
                dst.copy_(src)
            for dst, src in zip(self.model.buffers(), self._buffers, strict=True):
                dst.copy_(src)


def _minor_det_and_cofactors(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the determinant and its signed minors, including singular matrices."""
    order = matrix.shape[-1]
    if order == 0:
        det = matrix.new_ones(matrix.shape[:-2])
        return det, torch.empty_like(matrix)
    if order == 1:
        return matrix[..., 0, 0], matrix.new_ones(matrix.shape)
    if order == 2:
        a = matrix[..., 0, 0]
        b = matrix[..., 0, 1]
        c = matrix[..., 1, 0]
        d = matrix[..., 1, 1]
        det = a * d - b * c
        row0 = torch.stack((d, -c), dim=-1)
        row1 = torch.stack((-b, a), dim=-1)
        return det, torch.stack((row0, row1), dim=-2)
    if order == 3:
        m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
        m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
        m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
        c00 = m11 * m22 - m12 * m21
        c01 = -(m10 * m22 - m12 * m20)
        c02 = m10 * m21 - m11 * m20
        c10 = -(m01 * m22 - m02 * m21)
        c11 = m00 * m22 - m02 * m20
        c12 = -(m00 * m21 - m01 * m20)
        c20 = m01 * m12 - m02 * m11
        c21 = -(m00 * m12 - m02 * m10)
        c22 = m00 * m11 - m01 * m10
        det = m00 * c00 + m01 * c01 + m02 * c02
        cof = torch.stack(
            (
                torch.stack((c00, c01, c02), dim=-1),
                torch.stack((c10, c11, c12), dim=-1),
                torch.stack((c20, c21, c22), dim=-1),
            ),
            dim=-2,
        )
        return det, cof

    indices = torch.arange(order, device=matrix.device)
    kept = (indices[:-1] + (indices[:-1] >= indices[:, None])).to(torch.int64)
    parity = 1 - 2 * ((indices[:, None] + indices) % 2)
    cof = (
        torch.stack(
            [
                torch.linalg.det(matrix[..., row, :][..., kept].transpose(-3, -2))
                for row in kept.unbind()
            ],
            dim=-2,
        )
        * parity
    )
    # Use the same LU log determinant as the sampler, while minors retain the nodal derivative.
    phase, logabs = torch.linalg.slogdet(matrix)
    return phase * logabs.exp(), cof


def _regular_cofactors(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (det, cofactor, used_singular_fallback) using LU on regular matrices and signed minors on suspect ones."""
    order = matrix.shape[-1]
    if order <= 3:
        det, cof = _minor_det_and_cofactors(matrix)
        return det, cof, torch.zeros(matrix.shape[:-2], dtype=torch.bool, device=matrix.device)

    flat = matrix.reshape(-1, order, order)
    lu, pivots, info = torch.linalg.lu_factor_ex(flat)
    diag = lu.diagonal(dim1=-2, dim2=-1)
    abs_diag = diag.abs()
    limits = torch.finfo(abs_diag.dtype)
    min_pivot = limits.tiny**0.5
    max_entry = lu.abs().amax(dim=(-1, -2))
    threshold = (limits.eps**0.5 * max_entry).clamp_min(min_pivot)
    regular = (
        (info == 0) & (abs_diag.amin(dim=-1) > threshold) & (abs_diag.amax(dim=-1) < 1 / min_pivot)
    )

    def _from_lu(lu_b, piv_b):
        d = lu_b.diagonal(dim1=-2, dim2=-1)
        swaps = (piv_b != torch.arange(1, order + 1, device=lu_b.device)).sum(dim=-1)
        sign = 1 - 2 * (swaps % 2)
        phase = sign * d.sgn().prod(-1)
        logabs = d.abs().log().sum(-1)
        eye = torch.eye(order, dtype=lu_b.dtype, device=lu_b.device).expand_as(lu_b)
        inv_t = torch.linalg.lu_solve(lu_b, piv_b, eye, adjoint=True).conj()
        cof_b = (
            phase[:, None, None] * inv_t.sgn() * (logabs[:, None, None] + inv_t.abs().log()).exp()
        )
        return phase * logabs.exp(), cof_b

    if bool(regular.all()):
        det_f, cof_f = _from_lu(lu, pivots)
        return (
            det_f.reshape(matrix.shape[:-2]),
            cof_f.reshape(matrix.shape),
            torch.zeros(matrix.shape[:-2], dtype=torch.bool, device=matrix.device),
        )
    det_f = torch.empty(len(flat), dtype=matrix.dtype, device=matrix.device)
    cof_f = torch.empty_like(flat)
    if bool(regular.any()):
        det_f[regular], cof_f[regular] = _from_lu(lu[regular], pivots[regular])
    suspect = ~regular
    det_f[suspect], cof_f[suspect] = _minor_det_and_cofactors(flat[suspect])
    return (
        det_f.reshape(matrix.shape[:-2]),
        cof_f.reshape(matrix.shape),
        suspect.reshape(matrix.shape[:-2]),
    )


def node_safe_det_and_cofactors(
    matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(det, cofactor, fallback_mask)`` with exact rank-(K-1) cofactors."""
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("node_safe_det_and_cofactors expects square matrices [..., K, K]")
    with torch.no_grad():
        det, cof, suspect = _regular_cofactors(matrix.detach())
        return det.masked_fill(repeated_rows(matrix, signed=True), 0), cof, suspect


def _log_cofactors(matrix):
    order = matrix.shape[-1]
    if order == 1:
        return torch.ones_like(matrix), torch.zeros_like(matrix.real)
    indices = torch.arange(order, device=matrix.device)
    kept = indices[:-1] + (indices[:-1] >= indices[:, None])
    parity = 1 - 2 * ((indices[:, None] + indices) % 2)
    factors = [
        torch.linalg.slogdet(matrix[..., row, :][..., kept].transpose(-3, -2))
        for row in kept.unbind()
    ]
    return torch.stack([part.sign for part in factors], -2) * parity, torch.stack(
        [part.logabsdet for part in factors], -2
    )


def scaled_det_and_action(phi, action, log_multiplier):
    """Apply a common scale before materializing the determinant and cofactor action."""
    phase, logs = torch.linalg.slogdet(phi)
    det = phase * (logs + log_multiplier).exp()
    signs, magnitudes = _log_cofactors(phi)
    term_logs = magnitudes + action.abs().log()
    if not bool((term_logs.isfinite() | term_logs.isneginf()).all()):
        raise NumericalValueError("NES logarithmic cofactor action is nonfinite")
    signs = signs * action.sgn()
    total = torch.zeros_like(det)
    total_peak = torch.full_like(log_multiplier, -torch.inf)
    # Sum nearby exponents before moving down, so cancellations expose weaker terms.
    while bool(term_logs.isfinite().any()):
        peak = term_logs.amax(dim=(-1, -2))
        safe_peak = peak.masked_fill(peak.isneginf(), 0)
        relative = term_logs - safe_peak[..., None, None]
        band = relative >= -16.0
        subtotal = (signs * relative.masked_fill(~band, -torch.inf).exp()).sum((-1, -2))
        term_logs = term_logs.masked_fill(band, -torch.inf)
        peak = peak.masked_fill(subtotal.eq(0), -torch.inf)
        combined = torch.maximum(total_peak, peak)
        safe_combined = combined.masked_fill(combined.isneginf(), 0)
        total = total * (total_peak - safe_combined).exp() + subtotal * (peak - safe_combined).exp()
        total_peak = combined.masked_fill(total.eq(0), -torch.inf)
    return det, scale_amplitude(total, total_peak + log_multiplier)


def _rotate_scaled(value, phase, log_multiplier):
    # A complex unit rotation can overflow even when both input components are finite.
    shrunk = scale_amplitude(value, log_multiplier.clamp_max(0))
    return scale_amplitude(shrunk * phase, log_multiplier.clamp_min(0))


class _NodeSafeDet(torch.autograd.Function):
    """Polynomial determinant with exact JVP and VJP at both regular and singular matrices.

    Forward JVP: d(det M) = sum_{i,a} cof_{ia}(M) dM_{ia}  (holomorphic, no conjugate).
    Backward VJP (PyTorch Wirtinger cotangent convention Re(v* d(det M))):
    grad_M = grad_out[..., None, None] * conj(cof(M)).
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(matrix: torch.Tensor, log_multiplier: torch.Tensor | None) -> torch.Tensor:
        if matrix.shape[-1] <= 3 and log_multiplier is None:
            det, _ = _minor_det_and_cofactors(matrix)
        else:
            phase, logabs = torch.linalg.slogdet(matrix)
            if log_multiplier is not None:
                logabs = logabs + log_multiplier
            det = phase * logabs.exp()
        return det.masked_fill(repeated_rows(matrix, signed=True), 0)

    @staticmethod
    def setup_context(ctx, inputs, output):
        matrix, log_multiplier = inputs
        ctx.save_for_backward(matrix, log_multiplier)
        ctx.save_for_forward(matrix, log_multiplier)

    @staticmethod
    def backward(ctx, grad_output):  # pyright: ignore[reportIncompatibleMethodOverride]
        matrix, log_multiplier = ctx.saved_tensors
        cot = grad_output[..., None, None]
        if log_multiplier is not None:
            phase, logs = _log_cofactors(matrix)
            return _rotate_scaled(cot, phase.conj(), logs + log_multiplier[..., None, None]), None
        if torch._C._are_functorch_transforms_active():
            _, cof = _minor_det_and_cofactors(matrix)
        else:
            _, cof, _ = _regular_cofactors(matrix)
        return cot * cof.conj(), None

    @staticmethod
    def jvp(ctx, d_matrix, _d_multiplier):  # pyright: ignore[reportIncompatibleMethodOverride]
        matrix, log_multiplier = ctx.saved_tensors
        if log_multiplier is not None:
            phase, logs = _log_cofactors(matrix)
            differential = _rotate_scaled(d_matrix, phase, logs + log_multiplier[..., None, None])
            return differential.sum(dim=(-1, -2))
        if torch._C._are_functorch_transforms_active():
            _, cof = _minor_det_and_cofactors(matrix)
        else:
            _, cof, _ = _regular_cofactors(matrix)
        return (cof * d_matrix).sum(dim=(-1, -2))


def node_safe_det(
    matrix: torch.Tensor, *, log_multiplier: torch.Tensor | None = None
) -> torch.Tensor:
    """Differentiable det(M) preserving polynomial JVP/VJP even when det(M) = 0."""
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("node_safe_det expects square matrices [..., K, K]")
    scale = None if log_multiplier is None else log_multiplier.detach()
    return _NodeSafeDet.apply(matrix, scale)


@overload
def det_action(
    phi: torch.Tensor, action: torch.Tensor, *, return_diagnostics: Literal[False] = False
) -> torch.Tensor: ...


@overload
def det_action(
    phi: torch.Tensor, action: torch.Tensor, *, return_diagnostics: Literal[True]
) -> tuple[torch.Tensor, dict[str, int]]: ...


def det_action(
    phi: torch.Tensor,
    action: torch.Tensor,
    *,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, int]]:
    """Compute (H_ext Omega)(X) = sum_{i,a} cof_{ia}(Phi) B_{ia} = sum_i det(Phi_{i <- B_i}).

    Orders up to three use signed minors directly. Larger matrices use LU
    with a minor fallback for suspect pivots. Diagnostics count those fallbacks
    and zero determinants separately, including zeros at small orders.
    """
    _, result, diagnostics = det_and_action(phi, action, return_diagnostics=return_diagnostics)
    return (result, diagnostics) if return_diagnostics else result


def det_and_action(
    phi, action, *, structural_nodes=None, return_diagnostics=False, matrix_action=False
):
    """Evaluate the determinant and its action from the same factorization."""
    if phi.shape != action.shape or phi.ndim < 2 or phi.shape[-1] != phi.shape[-2]:
        raise ValueError("det_and_action expects matching [..., M, M] tensors")
    dtype = torch.promote_types(phi.dtype, action.dtype)
    phi, action = phi.to(dtype), action.to(dtype)
    det, cof, suspect = node_safe_det_and_cofactors(phi)
    result = cof.mT @ action if matrix_action else (cof * action).sum(dim=(-1, -2))
    if structural_nodes is not None:
        det = det.masked_fill(structural_nodes, 0)
        mask = structural_nodes[..., None, None] if matrix_action else structural_nodes
        result = result.masked_fill(mask, 0)
    diagnostics = {}
    if return_diagnostics:
        diagnostics = {
            "n_singular_fallback": int(suspect.sum().item()),
            "n_zero_det": int((det == 0).sum().item()),
        }
    return det, result, diagnostics


def row_replacement_det_action(phi: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Independent reference: sum_i det(Phi with row i replaced by B_i)."""
    dtype = torch.promote_types(phi.dtype, action.dtype)
    phi_c = phi.to(dtype)
    act_c = action.to(dtype)
    order = phi_c.shape[-1]
    total = torch.zeros(phi_c.shape[:-2], dtype=dtype, device=phi_c.device)
    for i in range(order):
        replaced = phi_c.clone()
        replaced[..., i, :] = act_c[..., i, :]
        total = total + torch.linalg.det(replaced)
    return total


@dataclass(frozen=True)
class ColumnGram:
    """Independent column Grams mixed into sample-major rows by a small right factor."""

    blocks: torch.Tensor
    mixing: torch.Tensor
    scale: float
    dense: Callable[[], torch.Tensor]

    def diagonal(self):
        diagonals = self.blocks.diagonal(dim1=1, dim2=2)
        return (diagonals.T @ self.mixing.square()).flatten().mul_(self.scale)

    def trace(self):
        return self.diagonal().sum()


@dataclass(frozen=True)
class ReplicatedGram:
    """Build a Gram and an optional solve-local lift for global dual coefficients."""

    prepare: Callable

    def __call__(self, counts, budget):
        # A direct matrix query must not retain the builder's derivative buffers.
        result = self.prepare(counts, budget)
        matrix = None if result is None else result[0]
        return before_collective(matrix.dense) if isinstance(matrix, ColumnGram) else matrix


@dataclass
class AmplitudeTangentOperator:
    """Method-neutral real-parameter tangent operator A: R^P -> Euclidean residual space.

    Supplies consistent ``jvp(v)``, ``adjoint(r)``, ``matvec(v) = Re(A^H A v)``,
    and realified design matrix ``design_matrix()`` (FP64 [R_local, P]) such that
    globally ``X^T X = G`` and ``X^T y = g``.
    """

    layout: RealParameterLayout
    parallel: SampleParallel
    device: torch.device
    jvp_fn: Callable[[torch.Tensor], torch.Tensor]
    adjoint_fn: Callable[[torch.Tensor], torch.Tensor]
    design_fn: Callable[[], torch.Tensor]
    metric_scale: float = 1.0
    design_rows_local: int | None = None
    design_construction_peak_bytes: int | None = None
    replicated_gram_fn: Callable | None = None
    design_blocks_fn: Callable | None = None
    design_block_peak_bytes: int | None = None
    design_block_columns: int = 0
    design_block_min_columns: int = 0
    residual_shape: tuple[int, ...] | None = None
    complex_residual: bool = False
    _design_cache: torch.Tensor | None = None
    _revision: tuple[tuple[int, int], ...] = ()
    sample_rows_local: int | None = None  # Before compression, for relative damping.

    def __post_init__(self) -> None:
        self._revision = self.layout.version_signature()

    def _check_revision(self) -> None:
        if self.layout.version_signature() != self._revision:
            self._design_cache = None
            raise RuntimeError(
                "model parameters or buffers changed after AmplitudeTangentOperator was constructed; "
                "stale tangent operator and design cache cannot be reused"
            )

    @property
    def n_parameters(self) -> int:
        return self.layout.n_parameters

    def jvp(self, vector: torch.Tensor) -> torch.Tensor:
        self._check_revision()
        out = self.jvp_fn(vector)
        if self.metric_scale != 1.0:
            out = out * (self.metric_scale**0.5)
        return out

    def adjoint(self, residual: torch.Tensor) -> torch.Tensor:
        self._check_revision()
        out = self.adjoint_fn(residual)
        if self.metric_scale != 1.0:
            out = out * (self.metric_scale**0.5)
        return out

    def matvec(self, vector: torch.Tensor) -> torch.Tensor:
        self._check_revision()
        tangent = self.jvp_fn(vector)
        out = self.adjoint_fn(tangent)
        if self.metric_scale != 1.0:
            out = out * self.metric_scale
        return out

    def design_matrix(self) -> torch.Tensor:
        """Return realified FP64 [R_local, P] design matrix X with global X^T X = G."""
        self._check_revision()
        design = self._design_cache
        if design is not None:
            return design
        design = self.design_fn()
        if self.metric_scale != 1.0:
            design = design * (self.metric_scale**0.5)
        self._design_cache = design
        return design

    def release_cache(self) -> None:
        self._design_cache = None

    def adjoint_euclidean(self, vector: torch.Tensor) -> torch.Tensor:
        """Lift a realified cotangent with the same row order as the design."""
        if self.residual_shape is None:
            raise ValueError("tangent does not describe its realified residual")
        if self.complex_residual:
            half = vector.numel() // 2
            vector = torch.complex(vector[:half], vector[half:])
        return self.adjoint(vector.reshape(self.residual_shape))


def realify_residual(residual: torch.Tensor) -> torch.Tensor:
    """Flatten a real or complex residual tensor into a 1D FP64 real Euclidean vector."""
    flat = residual.reshape(-1)
    if flat.is_complex():
        return torch.cat((flat.real.to(torch.float64), flat.imag.to(torch.float64)))
    return flat.to(torch.float64)


@torch.enable_grad()
def parameter_vjp_from_output(
    output: torch.Tensor,
    layout: RealParameterLayout,
    cotangent: torch.Tensor,
    *,
    retain_graph: bool = False,
) -> torch.Tensor:
    """Compute Re(J^H cotangent) in flat FP64 real parameter coordinates via autograd."""
    params = layout.parameters
    if not params:
        return torch.empty(0, dtype=torch.float64, device=output.device)
    if not output.requires_grad:
        return torch.zeros(layout.n_parameters, dtype=torch.float64, device=output.device)
    target = cotangent if output.is_complex() else cotangent.real
    grads = torch.autograd.grad(
        output,
        params,
        grad_outputs=target.to(output.dtype),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    parts = [
        (
            g.detach().reshape(-1).to(torch.float64)
            if g is not None
            else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
        )
        for g, p in zip(grads, params, strict=True)
    ]
    return torch.cat(parts)


@torch.enable_grad()
def call_functional[T](
    model: torch.nn.Module,
    param_dict: dict[str, torch.Tensor],
    fn: Callable[[torch.nn.Module], T],
) -> T:
    """Invoke ``fn(model)`` with functionally bound parameters without mutating ``p._version``."""
    from torch.func import functional_call

    class _MethodWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self):
            return fn(self.inner)

    wrapper = _MethodWrapper(model)
    prefixed = {f"inner.{k}": v for k, v in param_dict.items()}
    return functional_call(wrapper, prefixed, ())


@torch.enable_grad()
def parameter_jvp_functional(
    eval_fn: Callable[[torch.nn.Module], torch.Tensor],
    layout: RealParameterLayout,
    vector: torch.Tensor,
) -> torch.Tensor:
    """Compute directional derivative (d eval_fn(model) / d theta) v without mutating parameters."""
    params = layout.parameters
    if not params:
        return eval_fn(layout.model).detach() * 0.0
    direction = layout.unflatten(vector)
    names = layout.names
    model = layout.model
    base = tuple(p.detach() for p in params)

    def evaluate(values):
        return call_functional(model, dict(zip(names, values, strict=True)), eval_fn)

    try:
        if use_native_parameter_jvp(vector) and all(t == torch.float64 for t in layout.dtypes):
            with forward_ad.dual_level():
                duals = (forward_ad.make_dual(p, t) for p, t in zip(base, direction, strict=True))
                value, tangent = forward_ad.unpack_dual(evaluate(duals))
                return torch.zeros_like(value) if tangent is None else tangent
        return func_jvp(evaluate, (base,), (direction,))[1]
    except Exception as exc:
        if not _is_ad_capability_error(exc):
            raise
        # Legitimate fallback only for modules lacking forward-mode AD rules (e.g. sparse symmray blocks)
        # compute exact reverse-mode rows and contract with vector.
        values = eval_fn(model)
        flat = values.reshape(-1)
        is_c = flat.is_complex()
        dtype = torch.complex128 if is_c else torch.float64
        out = torch.zeros(len(flat), dtype=dtype, device=flat.device)
        if not flat.requires_grad:
            return out.reshape_as(values)
        vec64 = vector.to(torch.float64)
        for idx in range(len(flat)):
            if is_c:
                g_r = torch.autograd.grad(
                    flat[idx].real, params, retain_graph=True, allow_unused=True
                )
                g_i = torch.autograd.grad(
                    flat[idx].imag, params, retain_graph=(idx < len(flat) - 1), allow_unused=True
                )
                vr = torch.cat(
                    [
                        g.detach().reshape(-1).to(torch.float64)
                        if g is not None
                        else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        for g, p in zip(g_r, params, strict=True)
                    ]
                )
                vi = torch.cat(
                    [
                        g.detach().reshape(-1).to(torch.float64)
                        if g is not None
                        else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        for g, p in zip(g_i, params, strict=True)
                    ]
                )
                out[idx] = torch.complex(torch.dot(vr, vec64), torch.dot(vi, vec64))
            else:
                g_r = torch.autograd.grad(
                    flat[idx], params, retain_graph=(idx < len(flat) - 1), allow_unused=True
                )
                vr = torch.cat(
                    [
                        g.detach().reshape(-1).to(torch.float64)
                        if g is not None
                        else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        for g, p in zip(g_r, params, strict=True)
                    ]
                )
                out[idx] = torch.dot(vr, vec64)
        return out.reshape_as(values)


@torch.enable_grad()
def parameter_jacobian_rows(
    eval_chunk: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    layout: RealParameterLayout,
    *,
    chunk_size: int = 256,
    functional_eval: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute complex128/float64 Jacobian [N_out, P] using batched vmap(jacrev) with autograd fallback.

    Works for arbitrary PyTorch modules (including TN, NNBF, SpinAdaptedNNBF, Transformer,
    and custom autograd.Functions with nodes). When ``functional_eval(model, single_input)``
    is provided, attempts vectorized ``vmap(jacrev(...))`` per chunk and transparently falls
    back to row-by-row autograd if the model lacks a vmap rule.
    """
    params = layout.parameters
    device = inputs.device
    if len(inputs) == 0:
        return torch.empty((0, layout.n_parameters), dtype=torch.complex128, device=device)

    differentials = None
    base_params = tuple(p.detach() for p in params)
    if functional_eval is not None and params:
        from torch.func import jacrev, vmap

        names = layout.names
        model = layout.model

        def _single_real_imag(p_tuple, single_x):
            val = call_functional(
                model,
                dict(zip(names, p_tuple, strict=True)),
                lambda m: functional_eval(m, single_x.unsqueeze(0)),
            ).reshape(-1)
            if val.is_complex():
                return torch.stack((val.real.to(torch.float64), val.imag.to(torch.float64)), dim=-1)
            return val.to(torch.float64).unsqueeze(-1)

        differentials = vmap(jacrev(_single_real_imag), in_dims=(None, 0))

    out: torch.Tensor | None = None
    row_pos = 0
    total_inputs = len(inputs)
    for start in range(0, total_inputs, chunk_size):
        batch = inputs[start : start + chunk_size]
        if differentials is not None:
            try:
                comps = differentials(base_params, batch)
                # comps[i] has shape [mb, out_per_item, 1 or 2, *p.shape]
                mb = len(batch)
                out_per = comps[0].shape[1]
                n_ri = comps[0].shape[2]
                is_c = n_ri == 2
                dtype = torch.complex128 if is_c else torch.float64
                if out is None:
                    out = torch.empty(
                        (total_inputs * out_per, layout.n_parameters), dtype=dtype, device=device
                    )
                jac_slice = out[row_pos : row_pos + mb * out_per]
                offset = 0
                for c, p in zip(comps, params, strict=True):
                    n_p = p.numel()
                    shaped = c.reshape(mb * out_per, n_ri, n_p)
                    if is_c:
                        jac_slice[:, offset : offset + n_p] = torch.complex(
                            shaped[:, 0], shaped[:, 1]
                        )
                    else:
                        jac_slice[:, offset : offset + n_p] = shaped[:, 0]
                    offset += n_p
                row_pos += mb * out_per
                continue
            except Exception as exc:
                if not _is_ad_capability_error(exc):
                    raise
                differentials = None

        values = eval_chunk(batch)
        flat = values.reshape(-1)
        is_c = flat.is_complex()
        dtype = torch.complex128 if is_c else torch.float64
        out_per = len(flat) // max(1, len(batch))
        if out is None:
            out = torch.zeros(
                (total_inputs * out_per, layout.n_parameters), dtype=dtype, device=device
            )
        elif out.dtype != dtype:
            out = out.to(torch.promote_types(out.dtype, dtype))
        jac_slice = out[row_pos : row_pos + len(flat)]
        if not flat.requires_grad or not params:
            jac_slice.zero_()
            row_pos += len(flat)
            continue
        if is_c:
            for idx in range(len(flat)):
                g_r = torch.autograd.grad(
                    flat[idx].real, params, retain_graph=True, allow_unused=True
                )
                g_i = torch.autograd.grad(
                    flat[idx].imag,
                    params,
                    retain_graph=(idx < len(flat) - 1),
                    allow_unused=True,
                )
                row_r = torch.cat(
                    [
                        (
                            g.detach().reshape(-1).to(torch.float64)
                            if g is not None
                            else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        )
                        for g, p in zip(g_r, params, strict=True)
                    ]
                )
                row_i = torch.cat(
                    [
                        (
                            g.detach().reshape(-1).to(torch.float64)
                            if g is not None
                            else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        )
                        for g, p in zip(g_i, params, strict=True)
                    ]
                )
                jac_slice[idx] = torch.complex(row_r, row_i)
        else:
            for idx in range(len(flat)):
                g_r = torch.autograd.grad(
                    flat[idx],
                    params,
                    retain_graph=(idx < len(flat) - 1),
                    allow_unused=True,
                )
                jac_slice[idx] = torch.cat(
                    [
                        (
                            g.detach().reshape(-1).to(torch.float64)
                            if g is not None
                            else torch.zeros(p.numel(), dtype=torch.float64, device=p.device)
                        )
                        for g, p in zip(g_r, params, strict=True)
                    ]
                )
        row_pos += len(flat)
    assert out is not None
    return out[:row_pos]
