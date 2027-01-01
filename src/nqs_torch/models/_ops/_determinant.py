"""Weighted Slater determinants with scaled values and nodal first derivatives."""

import torch

from nqs_torch.linalg import slogdet


def term_polar(matrices, coefficients, execution):
    """Detached determinant and weighted log magnitudes for [batch, terms, N, N]."""
    portable = execution == "torch" or torch._C._are_functorch_transforms_active()
    factor = torch.linalg.slogdet if portable else slogdet
    signs, logs = factor(matrices.detach())
    return signs, logs, logs + coefficients.detach().abs().log()


def _lu_polar(lu, pivots):
    diagonal = lu.diagonal(dim1=-2, dim2=-1)
    swaps = (pivots != torch.arange(1, lu.shape[-1] + 1, device=lu.device)).sum(-1)
    return (1 - 2 * (swaps % 2)) * diagonal.sgn().prod(-1), diagonal.abs().log().sum(-1)


def _consume_real_tile(matrix):
    """Overwrite a private contiguous real inference tile with its transposed LU."""
    # Like slogdet on row-major real inputs, factor the transpose. Supplying the
    # same column-major view as output avoids a second batch of dense matrices.
    lu = matrix.mT
    pivots = lu.new_empty(lu.shape[:-1], dtype=torch.int32)
    info = lu.new_empty(lu.shape[:-2], dtype=torch.int32)
    torch.linalg.lu_factor_ex(lu, out=(lu, pivots, info))
    return _lu_polar(lu, pivots)


def accumulate_terms(total, peak, matrix, weight, execution, *, overwrite=False):
    """Accumulate a new [B, terms] tile at the larger of its and the running scale."""
    if overwrite:
        return accumulate_polar(total, peak, *_consume_real_tile(matrix), weight)
    signs, _, weighted = term_polar(matrix, weight, execution)
    return _accumulate_weighted(total, peak, signs, weighted, weight)


def accumulate_polar(total, peak, signs, logs, weight):
    return _accumulate_weighted(total, peak, signs, logs + weight.detach().abs().log(), weight)


def _accumulate_weighted(total, peak, signs, logs, weight):
    next_peak = torch.maximum(peak, logs.amax(1, keepdim=True))
    safe = torch.where(next_peak.isneginf(), 0.0, next_peak)
    terms = signs * weight.sgn() * (logs - safe).exp()
    return total * (peak - safe).exp()[:, 0] + terms.sum(dim=1), next_peak


def finish_sum(total, peak, log_scale):
    """Return the scaled sum and the detached log scale used to compute it."""
    peak = torch.where(peak.isneginf(), 0.0, peak)
    if log_scale is not None:
        total = total.sgn() * (total.abs().log() + peak[:, 0] - log_scale).exp()
    return total, peak


def signed_log(value, scale):
    """Use phase zero at nodes and preserve the phase of nonzero amplitudes."""
    magnitude = value.abs()
    phase = value.angle() if value.is_complex() else (value < 0).to(value.dtype) * torch.pi
    return torch.complex(scale + magnitude.log(), torch.where(magnitude == 0, 0.0, phase))


def _cofactors(matrix, weight, scale, *, accelerator=None):
    """Return exp(-scale) * weight * d(det A)/dA, including rank N-1 cases."""
    order = matrix.shape[-1]
    if order == 0:
        return matrix
    if order == 1:
        return (weight.sgn() * (weight.abs().log() - scale).exp())[:, :, None, None]
    if order == 2:
        cofactor = matrix.flip((-2, -1)) * matrix.new_tensor(((1, -1), (-1, 1)))
        logabs = cofactor.abs().log() + (weight.abs().log() - scale)[..., None, None]
        return cofactor.sgn() * weight.sgn()[..., None, None] * logabs.exp()
    if accelerator is not None and not matrix.requires_grad:
        if not torch._C._are_functorch_transforms_active():
            return accelerator(matrix, weight, scale)
        if torch._C._functorch.is_batchedtensor(matrix):  # pyright: ignore[reportAttributeAccessIssue]
            return _VmapCofactors.apply(matrix, weight, scale.expand_as(weight), accelerator)
    if order >= 8 and matrix.device.type == "cpu" and not torch.compiler.is_compiling():
        if not torch._C._are_functorch_transforms_active():
            return _cpu_cofactors(matrix, weight, scale)
        # Preserve the SVD rounding path for transformed complex sums, where
        # cancellation between terms can amplify even small cofactor changes.
        if not matrix.is_complex() and torch._C._functorch.is_batchedtensor(matrix):  # pyright: ignore[reportAttributeAccessIssue]
            return _VmapCofactors.apply(matrix, weight, scale.expand_as(weight), _cpu_cofactors)
    return _svd_cofactors(matrix, weight, scale)


def _svd_cofactors(matrix, weight, scale):
    # For A=U diag(s) Vh, the cofactor is det(U Vh) times the conjugate of
    # U diag(product of all s except s_i) Vh. Exclusive products need no inverse
    # or epsilon perturbation when a singular value is zero.
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    log_s = s.log()
    zero = torch.zeros_like(log_s[..., :1])
    prefix = torch.cat((zero, log_s[..., :-1]), dim=-1).cumsum(-1)
    suffix = torch.cat((zero, log_s.flip((-1,))[..., :-1]), dim=-1).cumsum(-1).flip((-1,))
    product = (prefix + suffix + (weight.abs().log() - scale)[..., None]).exp()
    phase = torch.linalg.slogdet(u).sign * torch.linalg.slogdet(vh).sign * weight.sgn()
    return phase[..., None, None] * ((u.conj() * product[..., None, :]) @ vh.conj())


def _cofactors_from_lu(lu, pivots, weight, scale):
    order = lu.shape[-1]
    phase, logabs = _lu_polar(lu, pivots)
    phase = phase * weight.sgn()
    logabs = logabs + weight.abs().log() - scale
    identity = torch.eye(order, dtype=lu.dtype, device=lu.device).expand_as(lu)
    inverse_t = torch.linalg.lu_solve(lu, pivots, identity, adjoint=True).conj()
    return (
        phase[..., None, None]
        * inverse_t.sgn()
        * (logabs[..., None, None] + inverse_t.abs().log()).exp()
    )


def _cpu_cofactors(matrix, weight, scale):
    """Solve regular terms by LU; use exclusive SVD products for suspect pivots."""
    lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
    diagonal = lu.diagonal(dim1=-2, dim2=-1).abs()
    limits = torch.finfo(diagonal.dtype)
    min_pivot = limits.tiny**0.5
    threshold = (limits.eps**0.5 * lu.abs().amax((-1, -2))).clamp_min(min_pivot)
    regular = (info == 0) & (diagonal.amin(-1) > threshold) & (diagonal.amax(-1) < 1 / min_pivot)
    if regular.all():
        return _cofactors_from_lu(lu, pivots, weight, scale)
    # This variable-size partition needs explicit CPU batch dimensions.
    result = torch.empty_like(matrix)
    scales = scale.expand_as(weight)
    suspect = ~regular
    result[regular] = _cofactors_from_lu(
        lu[regular], pivots[regular], weight[regular], scales[regular]
    )
    result[suspect] = _svd_cofactors(matrix[suspect], weight[suspect], scales[suspect])
    return result


# PyTorch supplies one tangent or gradient per actual forward argument at runtime.
class _VmapCofactors(torch.autograd.Function):
    """Expose the mapped dimension to a cofactor implementation on physical tensors."""

    @staticmethod
    def forward(matrix, weight, scale, operation):
        return _svd_cofactors(matrix, weight, scale)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def vmap(info, in_dims, matrix, weight, scale, operation):  # pyright: ignore[reportIncompatibleMethodOverride]
        def batch_first(tensor, dim):
            if dim is None:
                return tensor.expand(info.batch_size, *tensor.shape)
            return tensor.movedim(dim, 0)

        matrix, weight, scale = (
            batch_first(tensor, dim)
            for tensor, dim in zip((matrix, weight, scale), in_dims[:3], strict=True)
        )
        # Outer transforms must see a differentiable, shape-preserving implementation.
        if any(
            torch._C._functorch.is_functorch_wrapped_tensor(tensor)  # pyright: ignore[reportAttributeAccessIssue]
            for tensor in (matrix, weight, scale)
        ):
            return _svd_cofactors(matrix, weight, scale), 0
        if matrix.requires_grad and operation is not _cpu_cofactors:
            return _svd_cofactors(matrix, weight, scale), 0
        return operation(matrix, weight, scale), 0


class _ScaledTerms(torch.autograd.Function):
    """Differentiate the determinant polynomial, rather than phase or logabs."""

    generate_vmap_rule = True

    @staticmethod
    def forward(matrix, weight, scale, signs, logs, weighted_logs, accelerator):
        return weight.sgn() * signs * (weighted_logs - scale).exp()

    @staticmethod
    def setup_context(ctx, inputs, output):
        matrix, weight, scale, signs, logs, _, ctx.accelerator = inputs
        ctx.save_for_backward(matrix, weight, scale, signs, logs)
        ctx.save_for_forward(matrix, weight, scale, signs, logs)

    @staticmethod
    def backward(ctx, grad):  # pyright: ignore[reportIncompatibleMethodOverride]
        matrix, weight, scale, signs, logs = ctx.saved_tensors
        grad_matrix = grad_weight = None
        if ctx.needs_input_grad[0]:
            if ctx.accelerator is not None and not torch.is_grad_enabled():
                matrix = matrix.detach()
            cofactor = _cofactors(matrix, weight, scale, accelerator=ctx.accelerator)
            grad_matrix = grad[..., None, None] * cofactor.conj()
        if ctx.needs_input_grad[1]:
            grad_weight = weight_derivative(signs.conj(), logs, scale, grad)
        return grad_matrix, grad_weight, None, None, None, None, None

    @staticmethod
    def jvp(ctx, d_matrix, d_weight, _d_scale, _d_signs, _d_logs, _d_weighted_logs, _d_accelerator):  # pyright: ignore[reportIncompatibleMethodOverride]
        matrix, weight, scale, signs, logs = ctx.saved_tensors
        cofactor = _cofactors(matrix, weight, scale, accelerator=ctx.accelerator)
        d_weight_term = weight_derivative(signs, logs, scale, d_weight)
        return (cofactor * d_matrix).sum(dim=(-1, -2)) + d_weight_term


def weight_derivative(signs, logs, scale, tangent):
    """Multiply a tangent or cotangent by a scaled determinant in polar form."""
    return signs * tangent.sgn() * (tangent.abs().log() + logs - scale).exp()


def tile_capacity(order, memory_budget_bytes):
    """Conservative cap on explicit LU/SVD, cofactor, and matrix tile tensors."""
    capacity = memory_budget_bytes // (16 * max(1, order**2) * 12)
    if capacity < 1:
        raise MemoryError("the determinant workspace cannot hold one matrix; increase the budget")
    return capacity


def determinant_sum(matrix, coefficients, *, log_scale=None, execution="auto", accelerator=None):
    """Evaluate [B] log amplitudes or amplitudes multiplied by exp(-log_scale)."""
    dtype = torch.promote_types(matrix.dtype, coefficients.dtype)
    matrix, coefficients = matrix.to(dtype), coefficients.to(dtype)
    polar = term_polar(matrix, coefficients, execution)
    if log_scale is not None:
        scale = torch.as_tensor(log_scale, dtype=matrix.real.dtype, device=matrix.device).detach()
        scale = scale.reshape(-1, 1)
    else:
        scale = polar[-1].amax(dim=1, keepdim=True)
        scale = torch.where(scale.isneginf(), 0.0, scale)
    weight = coefficients.expand(matrix.shape[:2])
    value = _ScaledTerms.apply(matrix, weight, scale, *polar, accelerator).sum(dim=1)
    return value if log_scale is not None else signed_log(value, scale[:, 0])
