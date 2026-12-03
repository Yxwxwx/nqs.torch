"""A graph boundary for MP22 determinant kernels and scoped FP64 decompositions."""

import torch


@torch.library.custom_op("nqs_torch::_musa_slogdet", mutates_args=())
def compiled_slogdet(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Inductor 2.11 lowers aten.slogdet to unsupported muDNN log kernels.
    from ...linalg import slogdet

    return tuple(slogdet(matrix))


@compiled_slogdet.register_fake
def _shape(matrix):
    torch._check(matrix.ndim >= 2)
    torch._check(matrix.shape[-2] == matrix.shape[-1])
    shape = matrix.shape[:-2]
    return matrix.new_empty(shape), matrix.real.new_empty(shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output[0])


def _backward(ctx, grad_phase, grad_log):
    matrix, phase = ctx.saved_tensors
    # d log(det A) = tr(A⁻¹ dA). PyTorch conjugates the complex real-loss gradient.
    weight = grad_log
    if matrix.is_complex():
        weight = torch.complex(grad_log, (grad_phase * phase.conj()).imag)
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=grad_log.dtype)
    rhs = weight[..., None, None] * eye
    return torch.linalg.solve_ex(matrix.mH, rhs, check_errors=False).result


compiled_slogdet.register_autograd(_backward, setup_context=_save)
