"""Scoped FP64 and complex128 ATen decompositions for the MP22 vendor runtime."""

from ctypes import CDLL, c_int, c_void_p
from functools import cache
from math import log, prod

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode_stack

aten = torch.ops.aten
_DTYPES = (torch.float64, torch.complex128)
# These entries dispatch to the native multi-tensor kernels in torch_musa 2.11.
_UNARY = {
    getattr(aten, name).default: getattr(torch, "_foreach_" + name)
    for name in (
        "exp",
        "log",
        "log1p",
        "log2",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "erf",
        "sigmoid",
        "reciprocal",
        "round",
        "floor",
        "ceil",
    )
}
_INPLACE = {
    getattr(aten, name + "_").default: getattr(torch, "_foreach_" + name + "_")
    for name in ("exp", "log", "sqrt")
}
_BINARY = (aten.add.Tensor, aten.sub.Tensor, aten.mul.Tensor, aten.div.Tensor)
_BLAS = {
    "addbmm",
    "addmm",
    "addmv",
    "addr",
    "baddbmm",
    "bmm",
    "cholesky_inverse",
    "cholesky_solve",
    "geqrf",
    "linear",
    "matmul",
    "mm",
    "mv",
    "ormqr",
    "triangular_solve",
}
_WHERE = (aten.where.self, aten.where.ScalarSelf, aten.where.ScalarOther)
_ACTIVATIONS = (
    aten.silu.default,
    aten.silu_backward.default,
    aten.gelu.default,
    aten.gelu_backward.default,
    aten.native_layer_norm.default,
    aten.native_layer_norm_backward.default,
    aten._softmax.default,
    aten._softmax_backward_data.default,
    aten._log_softmax.default,
    aten.logsumexp.default,
    aten._log_softmax_backward_data.default,
)


@cache
def _set_blas_stream():
    setter = CDLL("libmublas.so.1").mublasSetStream
    setter.argtypes, setter.restype = (c_void_p, c_void_p), c_int
    return setter


def _bind_default_blas_stream(device):
    # SDK 5.2 treats a null stream as a no-op. musaStreamLegacy (driver_types.h)
    # addresses the same physical default stream even after a nondefault launch.
    runtime = torch.musa
    if runtime.current_stream(device).musa_stream:
        return
    if runtime.current_device() != device.index:
        with runtime.device(device):
            handle = runtime.current_blas_handle()
    else:
        handle = runtime.current_blas_handle()
    status = _set_blas_stream()(handle, 1)
    if status:
        raise RuntimeError(f"muBLAS could not bind the default stream (status {status})")


def where(mask, a, b):
    """Select the original IEEE bits. muDNN does not implement DOUBLE selection."""
    dtype = torch.result_type(a, b)
    a, b = (torch.as_tensor(v, dtype=dtype, device=mask.device) for v in (a, b))
    if dtype == torch.complex128:
        parts = where(
            mask.unsqueeze(-1),
            torch.view_as_real(a.resolve_conj()),
            torch.view_as_real(b.resolve_conj()),
        )
        return torch.view_as_complex(parts.contiguous())
    if dtype != torch.float64:
        return torch.where(mask, a, b)
    return torch.where(mask, a.view(torch.int64), b.view(torch.int64)).view(dtype)


def _prod(x, dim, keepdim):
    if dim is None:
        x, dim = x.reshape(-1), 0
    if not x.ndim:
        return x.clone()
    dim %= x.ndim
    y = x.movedim(dim, -1)
    while y.shape[-1] > 1:
        n = y.shape[-1] // 2 * 2
        paired = y[..., :n:2] * y[..., 1:n:2]
        y = torch.cat((paired, y[..., -1:]), -1) if n != y.shape[-1] else paired
    value = y[..., 0] if y.shape[-1] else y.new_ones(y.shape[:-1])
    return value.unsqueeze(dim) if keepdim else value


def _scan(x, dim):
    """Inclusive sum with logarithmically many same-device prefix steps."""
    if not x.ndim or x.shape[dim] < 2:
        return x.clone()
    size = x.shape[dim]
    step = 1
    while step < size:
        x = torch.cat(
            (
                x.narrow(dim, 0, step),
                x.narrow(dim, step, size - step) + x.narrow(dim, 0, size - step),
            ),
            dim,
        )
        step *= 2
    return x


def _extreme(x, dims, keepdim, maximum):
    # Signed integer keys order negative and positive IEEE values monotonically.
    bits = x.contiguous().view(torch.int64)
    keys = bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)
    limits = torch.iinfo(torch.int64)
    keys = torch.where(x.isnan(), limits.max if maximum else limits.min, keys)
    keys = (torch.amax if maximum else torch.amin)(keys, dims, keepdim)
    return (keys ^ ((keys >> 63) & 0x7FFFFFFFFFFFFFFF)).view(torch.float64)


def _qr(x):
    h, tau = torch.geqrf(x)
    m, n = x.shape[-2:]
    k = min(m, n)
    r = where(
        torch.arange(k, device=x.device)[:, None] <= torch.arange(n, device=x.device),
        h[..., :k, :],
        0,
    )
    return torch.linalg.householder_product(h[..., :, :k].contiguous(), tau), r


class MusaPrecision(TorchDispatchMode):
    """Intercept only strided scientific dtypes while an nqs calculation is active."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        tensors = [a for a in args if isinstance(a, torch.Tensor) and a.device.type == "musa"]
        x = next((a for a in tensors if a.dtype in _DTYPES and a.layout == torch.strided), None)
        if func is aten.topk.default and tensors and args[0].dtype == torch.int64 and args[0].ndim:
            # muDNN TopK rejects int64. Sorting the original keys preserves their high bits.
            values, k, *options = args
            dim = options[0] if options else -1
            descending = options[1] if len(options) > 1 else True
            return tuple(t.narrow(dim, 0, k) for t in values.sort(dim=dim, descending=descending))
        if func is aten.mul.Tensor and tensors and all(a.dtype == torch.bool for a in tensors):
            if len(tensors) == 2 or isinstance(args[1], bool):
                return torch.bitwise_and(*args)
        if x is None:
            return func(*args, **kw)
        op = func.overloadpacket.__name__
        if op in _BLAS or op.startswith(("_linalg_", "linalg_")):
            _bind_default_blas_stream(x.device)
        if func in _ACTIVATIONS and x.dtype == torch.float64:
            from torch._decomp import decomposition_table

            with self:
                return decomposition_table[func](*args, **kw)
        if func is aten.sum.dim_IntList and x.ndim and args[1]:
            dims = tuple(d % x.ndim for d in args[1])
            tail = tuple(range(x.ndim - len(dims), x.ndim))
            if dims != tail or not x.is_contiguous():
                # A strided vendor sum can leak adjacent values into an exactly zero fiber.
                keep = tuple(i for i in range(x.ndim) if i not in dims)
                shape = tuple(x.shape[i] for i in keep)
                packed = (
                    x.permute(*keep, *dims)
                    .contiguous()
                    .reshape(*shape, prod(x.shape[i] for i in dims))
                )
                reduced = torch.sum(packed, -1, **kw)
                if len(args) > 2 and args[2]:
                    return reduced.reshape(
                        tuple(1 if i in dims else n for i, n in enumerate(x.shape))
                    )
                return reduced
        if func is aten.rsqrt.default:
            with self:
                return torch.sqrt(x).reciprocal()
        if func in (aten.addcmul.default, aten.addcmul_.default):
            dest, a, b = args
            with self:
                term = a * b
                return (dest.add_ if func is aten.addcmul_.default else dest.add)(
                    term, alpha=kw.get("value", 1)
                )
        if func in (*_WHERE, *_BINARY) and any(
            isinstance(a, torch.Tensor)
            and a.device != x.device
            and (a.ndim or a.device.type != "cpu")
            for a in args
        ):
            raise RuntimeError("all tensor operands must be on the same device")
        if func in (aten._linalg_eigh.default, aten._linalg_svd.default):
            from ._musa_spectral import decompose

            with self:
                if func is aten._linalg_eigh.default:
                    return decompose(
                        x, hermitian=True, upper=len(args) > 1 and args[1].upper() == "U"
                    )
                if kw.get("driver") is not None:
                    raise ValueError("this MUSA runtime does not expose a selectable SVD driver")
                u, s, vh = decompose(x, full=len(args) > 1 and args[1])
                if len(args) > 2 and not args[2]:
                    empty = x.new_empty(0)
                    return empty, s, empty
                return u, s, vh
        if func is aten.linalg_slogdet.default:
            with self:
                return aten._linalg_slogdet.default(x)[:2]
        if func is aten._linalg_slogdet.default:
            # ATen's backward consumes these LU factors in the same orientation.
            with self:
                source = x.mT if x.is_contiguous() and not x.is_complex() else x
                lu, pivots, info = torch.linalg.lu_factor_ex(source.resolve_conj())
                if not x.numel():
                    phase = x.new_ones(x.shape[:-2])
                    return phase, phase.real.new_zeros(phase.shape), lu, pivots
                diag = lu.diagonal(dim1=-2, dim2=-1)
                swaps = (pivots != torch.arange(1, x.shape[-1] + 1, device=x.device)).sum(-1)
                sign = diag.sgn().prod(-1) * (1 - 2 * (swaps % 2)).to(x.dtype)
                magnitudes = diag.abs().log()
                logabs = magnitudes.sum(-1)
                # Vendor LU can lose a nonzero subnormal pivot. Recompute suspect rows
                # at their original scale, retaining ATen's LU/pivot orientation for AD.
                from ._musa_lu import repair_polar

                suspect = (
                    (info > 0) | ~logabs.isfinite() | (magnitudes.abs().amax(-1) > 450 * log(2))
                )
                repair_polar(x, suspect, sign, logabs)
                return sign, logabs, lu, pivots
        if func is aten.isfinite.default:
            parts = torch.view_as_real(x.resolve_conj()) if x.is_complex() else x
            exponent = 0x7FF0000000000000
            finite = (parts.contiguous().view(torch.int64) & exponent) != exponent
            return finite.all(-1) if x.is_complex() else finite
        if func is aten.isnan.default and x.is_complex():
            return x.real.isnan() | x.imag.isnan()
        if func is aten.tanh_backward.default:
            grad, output = args
            with self:
                deriv = torch.ones_like(output) - output * output
                return grad.resolve_conj() * deriv.conj().resolve_conj()
        if func is aten.pow.Tensor_Scalar and x.is_complex() and args[1] in (0, 1, 2):
            if args[1] == 0:
                return torch.ones_like(x)
            if args[1] == 1:
                return x.clone()
            value = x.resolve_conj()
            return value * value
        if func in _UNARY:
            return _UNARY[func]([x])[0]
        if func in _INPLACE:
            _INPLACE[func]([x])
            return x
        if func in _WHERE:
            return where(*args)
        if func in _BINARY:
            a, b = args[:2]
            dtype = torch.result_type(a, b)
            if (
                func is aten.div.Tensor
                and a.is_complex()
                and (
                    not b.is_complex()
                    if isinstance(b, torch.Tensor)
                    else not isinstance(b, complex)
                )
            ):
                # A complex reciprocal of a nonzero subnormal real scale can overflow.
                with self:
                    return torch.complex(a.real / b, a.imag / b)
            if func in (aten.mul.Tensor, aten.div.Tensor) and dtype == torch.float64:
                # The vendor binary path copies both FP64 operands to host.
                # Multi-tensor kernels require equal contiguous shapes for the fast route.
                op = torch._foreach_mul if func is aten.mul.Tensor else torch._foreach_div
                if isinstance(b, torch.Tensor):
                    left, right = torch.broadcast_tensors(
                        a.to(x.device, dtype), b.to(x.device, dtype)
                    )
                    return op([left.contiguous()], [right.contiguous()])[0]
                return op([a.to(dtype).contiguous()], b)[0]
            if (isinstance(b, complex) and not a.is_complex()) or (
                len(tensors) == 2 and a.dtype != b.dtype
            ):
                return func(
                    torch.as_tensor(a, device=x.device, dtype=dtype),
                    torch.as_tensor(b, device=x.device, dtype=dtype),
                    **kw,
                )
        if (
            func
            in (
                aten.masked_fill.Scalar,
                aten.masked_fill.Tensor,
                aten.masked_fill_.Scalar,
                aten.masked_fill_.Tensor,
            )
            and x.is_complex()
        ):
            dest, mask, value = args
            filled = where(mask, torch.as_tensor(value, dtype=dest.dtype, device=dest.device), dest)
            return (
                dest.copy_(filled)
                if func in (aten.masked_fill_.Scalar, aten.masked_fill_.Tensor)
                else filled
            )
        if func in (aten.maximum.default, aten.minimum.default):
            a, b = args
            pick = (a >= b if func is aten.maximum.default else a <= b) | a.isnan()
            return where(pick, a, b)
        if func in (
            aten.clamp_min.default,
            aten.clamp_max.default,
            aten.clamp_min.Tensor,
            aten.clamp_max.Tensor,
        ):
            a, limit = args
            limit = torch.as_tensor(limit, device=a.device, dtype=a.dtype)
            pick = (
                a < limit if func in (aten.clamp_min.default, aten.clamp_min.Tensor) else a > limit
            ) | limit.isnan()
            return where(pick, limit, a)
        if (
            func in (aten.amin.default, aten.amax.default, aten.max.default, aten.min.default)
            and not x.is_complex()
        ):
            return _extreme(
                x,
                args[1] if len(args) > 1 else (),
                args[2] if len(args) > 2 else False,
                func in (aten.amax.default, aten.max.default),
            )
        if func is aten.cumsum.default and kw.get("dtype", x.dtype) in _DTYPES:
            return _scan(x.to(kw.get("dtype") or x.dtype), args[1])
        if (
            func in (aten.prod.dim_int, aten.prod.default)
            and kw.get("dtype", x.dtype) == torch.complex128
        ):
            return _prod(
                x.to(torch.complex128),
                args[1] if len(args) > 1 else None,
                len(args) > 2 and args[2],
            )
        if (
            func in (aten.eq.Scalar, aten.eq.Tensor, aten.ne.Scalar, aten.ne.Tensor)
            and x.is_complex()
        ):
            a, b = (torch.as_tensor(v, dtype=torch.complex128, device=x.device) for v in args)
            same = (a.real == b.real) & (a.imag == b.imag)
            return same if func in (aten.eq.Scalar, aten.eq.Tensor) else ~same
        if func is aten.nonzero.default and x.is_complex():
            return ((x.real != 0) | (x.imag != 0)).nonzero()
        if func in (aten.index_add_.default, aten.index_add.default):
            dest, dim, indices, src = args
            inplace = func is aten.index_add_.default
            # The vendor scatter kernel interprets a strided destination as contiguous.
            storage = dest.resolve_conj().resolve_neg()
            source = src.resolve_conj().resolve_neg()
            if dest.is_complex():
                if isinstance(kw.get("alpha"), complex):
                    source = source * kw["alpha"]
                    kw = {}
                storage, source = torch.view_as_real(storage), torch.view_as_real(source)
            target = (
                storage
                if inplace and storage.is_contiguous()
                else storage.clone(memory_format=torch.contiguous_format)
            )
            target.index_add_(dim % dest.ndim, indices, source.contiguous(), **kw)
            value = torch.view_as_complex(target) if dest.is_complex() else target
            if inplace:
                if target is not storage or dest.is_conj() or dest.is_neg():
                    dest.copy_(value)
                return dest
            return value
        if func in (aten.norm.ScalarOpt_dim, aten.norm.Scalar):
            return torch.linalg.vector_norm(*args, **kw)
        if func in (aten.dot.default, aten.vdot.default):
            a, b = args
            if a.ndim != 1 or b.shape != a.shape or a.dtype != b.dtype:
                raise RuntimeError("dot requires equal-length vectors of the same dtype")
            with self:
                left = a.conj().resolve_conj() if func is aten.vdot.default else a
                return (left * b.resolve_conj()).sum()
        if func is aten.mv.default and args[0].layout == torch.strided:
            a, b = args
            return torch.mm(a.resolve_conj().contiguous(), b.resolve_conj().reshape(-1, 1))[:, 0]
        if func is aten.mm.default and all(a.layout == torch.strided for a in args):
            a, b = args
            if not a.numel() or not b.numel():
                return x.new_zeros((a.shape[0], b.shape[1]))
            if x.is_complex() or not (a.is_contiguous() and b.is_contiguous()):
                return torch.mm(a.resolve_conj().contiguous(), b.resolve_conj().contiguous())
        if func is aten.bmm.default:
            a, b = args
            if x.is_complex():
                return torch.bmm(a.resolve_conj().contiguous(), b.resolve_conj().contiguous())
            return torch.bmm(a.to(torch.complex128), b.to(torch.complex128)).real.contiguous()
        if func is aten.addmm.default and args[1].layout == torch.strided:
            bias, a, b = args
            alpha, beta = kw.get("alpha", 1), kw.get("beta", 1)
            out = torch.mm(a.resolve_conj().contiguous(), b.resolve_conj().contiguous())
            with self:
                if alpha != 1:
                    out = out * alpha
                if beta == 0:
                    return out
                return torch.add(out, bias, alpha=beta)
        if (
            func is aten.linalg_qr.default
            and x.is_complex()
            and (len(args) == 1 or args[1] == "reduced")
        ):
            return _qr(x)
        return func(*args, **kw)


def active():
    return any(isinstance(mode, MusaPrecision) for mode in _get_current_dispatch_mode_stack())
