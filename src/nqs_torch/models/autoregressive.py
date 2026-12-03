"""A normalized Born amplitude on an ordered space and an optional independent phase."""

import torch
from torch import nn
from torch.nn import functional as F

from nqs_torch._dispatch import use_nvidia_triton, validate_execution
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import _require


def _normalized(logits, allowed, *, sampling=False):
    if not logits.is_floating_point() or logits.is_complex():
        raise TypeError("conditional logits must be real floating point")
    logits = logits.to(torch.float64)
    masked = logits.masked_fill(~allowed, -torch.inf)
    valid = torch.isfinite(masked.amax(-1)).all() & ~(torch.isnan(logits) | logits.isposinf()).any()
    error = "invalid logits or no positive-probability legal successor"
    if (
        not torch.compiler.is_compiling()
        and precision_identity() is not None
        and not torch._C._are_functorch_transforms_active()
    ):
        if sampling:
            if not valid:
                raise NumericalValueError(error)
        else:
            # Center/neighbor evaluation checks invalid logs at the row boundary.
            masked = torch.where(valid, masked, torch.nan)
    else:
        _require(valid, error)
    return F.log_softmax(masked, dim=-1)


class Autoregressive(nn.Module):
    """Compose causal logits on right-shifted tokens and a real phase on complete rows."""

    def __init__(self, space, amplitude_model, phase_model=None, *, execution="auto"):
        super().__init__()
        validate_execution(execution)
        self.execution = execution
        self.space = space
        self.amplitude_model = amplitude_model
        self.phase_model = phase_model
        self.bos = max(space.dims)
        self.constraint = space.prefix_constraint

    def _tokens(self, prefix):
        return F.pad(prefix, (1, 0), value=self.bos)

    def _masks(self, x, *, last=False):
        if x.dtype != torch.int64 or x.ndim != 2:
            raise ValueError("expected int64 local IDs [batch, sites]")
        length = x.shape[1]
        if (
            self.space.axes
            and length >= 4
            and self.bos <= 32
            and x.is_cuda
            and not torch._C._are_functorch_transforms_active()
            and use_nvidia_triton(x.device, self.execution)
        ):
            from nqs_torch._kernels.triton.hilbert.prefix import prefix_masks

            width = self.space.dims[length] if last else self.bos
            return prefix_masks(x, self.constraint.packed_tables(x.device), width, last)
        tables = self.constraint.tables(x.device)
        if not self.space.axes:
            dims = self.constraint.widths(x.device)
            _require(((x >= 0) & (x < dims[:length])).all(), "invalid local state ID")
            return (
                torch.ones_like(tables[length], dtype=torch.bool)
                if last
                else torch.arange(self.bos, device=x.device) < dims[:, None]
            )
        node = self.constraint.initial(len(x), device=x.device)
        valid = torch.ones_like(node, dtype=torch.bool)
        masks = []
        for i, xi in enumerate(x.unbind(1)):
            table = tables[i]
            if not last:
                masks.append(F.pad(table[node] >= 0, (0, self.bos - table.shape[1])))
            safe = xi.clamp(0, table.shape[1] - 1)
            node = table[node, safe]
            valid = valid & (xi == safe) & (node >= 0)
            node = node.clamp_min(0)
        _require(valid.all(), "illegal local ID or prefix outside the selected charge sector")
        return tables[length][node] >= 0 if last else torch.stack(masks, dim=1)

    def _logits(self, tokens, **kwargs):
        logits = self.amplitude_model(tokens, **kwargs)
        if logits.shape != (*tokens.shape, self.bos) or logits.device != tokens.device:
            raise ValueError("amplitude_model must return logits [B,T,d_max] on the input device")
        return logits

    def conditional_log_probs(self, prefix, *, site):
        if not 0 <= site < len(self.space.dims) or prefix.ndim != 2 or prefix.shape[1] != site:
            raise ValueError("prefix width must equal the requested site")
        allowed = self._masks(prefix, last=True)
        logits = self._logits(self._tokens(prefix))[:, -1, : self.space.dims[site]]
        return _normalized(logits, allowed, sampling=True)

    def finalize_autoregressive(self, x, *, log_probability):
        logabs = log_probability * 0.5
        if self.phase_model is None:
            return logabs
        phase = self.phase_model(x)
        if phase.shape != logabs.shape or not phase.is_floating_point() or phase.device != x.device:
            raise ValueError("phase_model must return real phases [B] on the input device")
        _require(torch.isfinite(phase).all(), "invalid wavefunction phase")
        return torch.complex(logabs, phase.to(logabs.dtype))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.space.dims):
            raise ValueError("expected complete local configurations [B,L]")
        allowed = self._masks(x)
        logits = self._logits(self._tokens(x[:, :-1]))
        logs = _normalized(logits, allowed).gather(-1, x.unsqueeze(-1)).squeeze(-1)
        return self.finalize_autoregressive(x, log_probability=logs.sum(-1))
