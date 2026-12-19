"""Isolated FP64 development controls for small-matrix affine block pullbacks."""

from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch


@cache
def _compile(device):
    with torch.cuda.device(device):
        compile_kernel = getattr(torch.cuda, "_compile_kernel")
        return compile_kernel(Path(__file__).with_name("st11_cofactor.cu").read_text(), "st11_pull")


def scaled_cofactors(matrix, weight, scale, reference, tally):
    """Compute w exp(-s) times the cofactor matrix, including at determinant nodes."""
    n = matrix.shape[-1]
    if (
        not matrix.is_cuda
        or not 1 <= n <= 16
        or matrix.shape[-2] != n
        or any(
            t.device != matrix.device or t.dtype != torch.float64 for t in (matrix, weight, scale)
        )
        or not hasattr(torch.cuda, "_compile_kernel")
    ):
        return reference(matrix, weight, scale)
    x = matrix.contiguous().view(-1, n, n)
    if not len(x):
        return torch.empty_like(matrix)
    w = weight.expand(matrix.shape[:-2]).contiguous().view(-1)
    s = scale.expand_as(weight).expand(matrix.shape[:-2]).contiguous().view(-1)
    result = torch.empty_like(x)
    retry = torch.empty(len(x), dtype=torch.int32, device=x.device)
    with torch.cuda.device(x.device):
        _compile(x.device)(
            grid=((len(x) + 7) // 8, 1, 1),
            block=(128, 1, 1),
            args=[x, w, s, result, retry, len(x), n],
        )
    ids = retry.nonzero().flatten()
    tally["matrices"] += len(x)
    tally["exceptional"] += len(ids)
    if len(ids):
        result[ids] = reference(x[ids], w[ids], s[ids])
    return result.view_as(matrix)


@contextmanager
def development_control(warp, wide):
    """Scope switches to this single-process research worker only."""
    from _st11_sampled import _SampledRows

    from nqs_torch._kernels.triton.models import cofactors as op

    base = op.cofactors
    tally = {"matrices": 0, "exceptional": 0}

    def fast(matrix, weight, scale, *, num_warps=4):
        def reference(x, w, s):
            return base(x, w, s, num_warps=num_warps)

        return scaled_cofactors(matrix, weight, scale, reference, tally)

    original = _SampledRows.prepare

    def prepare(self, *args, **kwargs):
        if self.plan and self.plan["solver_budget_bytes"] >= (8 << 30):
            self.chunk = max(self.chunk, 4096)
        return original(self, *args, **kwargs)

    with ExitStack() as stack:
        if warp:
            stack.enter_context(patch.object(op, "cofactors", fast))
        if wide:
            stack.enter_context(patch.object(_SampledRows, "prepare", prepare))
        yield tally
