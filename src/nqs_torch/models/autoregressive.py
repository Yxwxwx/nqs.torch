"""A normalized Born amplitude on an ordered space and an optional phase."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from operator import index
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nqs_torch._dispatch import use_nvidia_triton, validate_execution
from nqs_torch._module_guards import has_plain_forward, has_plain_tree
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._precision.runtime import precision_identity
from nqs_torch._wavefunction import _require
from nqs_torch.hilbert import Space
from nqs_torch.hilbert._prefix import PrefixConstraint, _PrefixSpace
from nqs_torch.wavefunction import _DecodeSession, prepare_recurrent

from ._ops._occupation import check_shape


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


class _CausalSpace(_PrefixSpace, Protocol):
    @property
    def prefix_constraint(self) -> PrefixConstraint: ...


class Autoregressive[D: Callable[..., Tensor], S: Space | _CausalSpace](nn.Module):
    """Compose causal logits on right-shifted tokens and a real phase on complete rows."""

    def __init__(
        self,
        space: S,
        amplitude_model: D,
        phase_model: Callable[[Tensor], Tensor] | None = None,
        *,
        execution: str = "auto",
    ) -> None:
        super().__init__()
        validate_execution(execution)
        self.execution: str = execution
        self.space: S = space
        self.amplitude_model = amplitude_model
        if isinstance(phase_model, nn.Module) and isinstance(amplitude_model, nn.Module):
            anchor = next(amplitude_model.parameters(), None)
            if anchor is not None:
                for tensor in (*phase_model.parameters(), *phase_model.buffers()):
                    if tensor.device != anchor.device:
                        raise ValueError(
                            f"phase_model resides on {tensor.device}, expected {anchor.device}"
                        )
        self.phase_model: Callable[[Tensor], Tensor] | None = phase_model
        self.bos: int = max(space.dims)
        self.constraint: PrefixConstraint = space.prefix_constraint

    def prepare_autoregressive(
        self, *, space: S, device: torch.device, cache: str, memory_budget_bytes: int
    ) -> _DecodeSession | None:
        if space is not self.space:
            raise ValueError("recurrent sampling requires the model's space")
        decoder = self.amplitude_model
        if (
            not isinstance(decoder, nn.Module)
            or not has_plain_tree(decoder)
            or getattr(self.conditional_log_probs, "__func__", None)
            is not Autoregressive.conditional_log_probs
            or getattr(self._logits, "__func__", None) is not Autoregressive._logits
            or not has_plain_forward(self)
        ):
            return None
        kernel = prepare_recurrent(decoder)
        if kernel is None:
            return None
        return _RecurrentSession(self, kernel, device, memory_budget_bytes, cache != "none")

    def _phase_workspace(self, sites):
        phase = self.phase_model
        workspace = getattr(phase, "_memory_forward_workspace", None)
        if workspace is not None:
            return index(workspace(sites))
        if not isinstance(phase, nn.Module):
            return 0
        return sum(
            3 * m.out_features * m.weight.element_size()
            for m in phase.modules()
            if type(m) is nn.Linear
        )

    def _recurrent_workspace(self, kernel, sites):
        return sites * (
            kernel.state_bytes + kernel.workspace_bytes + 128 * self.bos
        ) + self._phase_workspace(sites)

    def _memory_forward_workspace(self, sites):
        kernel = prepare_recurrent(self.amplitude_model)
        if kernel is None:
            return self._phase_workspace(sites)
        return self._recurrent_workspace(kernel, sites)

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

    def conditional_log_probs(self, prefix: Tensor, *, site: int) -> Tensor:
        if not 0 <= site < len(self.space.dims) or prefix.ndim != 2 or prefix.shape[1] != site:
            raise ValueError("prefix width must equal the requested site")
        allowed = self._masks(prefix, last=True)
        logits = self._logits(self._tokens(prefix))[:, -1, : self.space.dims[site]]
        return _normalized(logits, allowed, sampling=True)

    def finalize_autoregressive(self, x: Tensor, *, log_probability: Tensor) -> Tensor | None:
        logabs = log_probability * 0.5
        if self.phase_model is None:
            return logabs
        phase = self.phase_model(x)
        if phase.shape != logabs.shape or not phase.is_floating_point() or phase.device != x.device:
            raise ValueError("phase_model must return real phases [B] on the input device")
        _require(torch.isfinite(phase).all(), "invalid wavefunction phase")
        return torch.complex(logabs, phase.to(logabs.dtype))

    def _joint_log_psi(self, x, *, allow_nodes=False):
        """A shared causal decoder supplies logits and the complete selected phase."""
        check_shape(x, len(self.space.dims))
        allowed = self._masks(x)
        scores, angle = self.amplitude_model(self._tokens(x[:, :-1]), target=x)
        _require(torch.isfinite(angle).all(), "invalid wavefunction phase")
        if allow_nodes:
            # A prefix after an exact node is unreachable. Its conditional is undefined.
            chosen = scores.gather(-1, x[..., None]).squeeze(-1)
            dead = F.pad(chosen[:, :-1].isneginf().long().cumsum(1) > 0, (1, 0))
            scores = scores.masked_fill(dead[..., None], 0.0)
        selected = _normalized(scores, allowed).gather(-1, x[..., None])
        return torch.complex(0.5 * selected.squeeze(-1).sum(1), angle)

    def forward(self, x: Tensor) -> Tensor:
        check_shape(x, len(self.space.dims))
        allowed = self._masks(x)
        logits = self._logits(self._tokens(x[:, :-1]))
        logs = _normalized(logits, allowed).gather(-1, x.unsqueeze(-1)).squeeze(-1)
        result = self.finalize_autoregressive(x, log_probability=logs.sum(-1))
        if result is None:
            raise TypeError("joint phase models must implement their own forward")
        return result


class _RecurrentSession:
    """Keep only live hidden vectors and the constraint node for each branch."""

    def __init__(self, model, kernel, device, budget, cached):
        self.model = model
        self.kernel = kernel
        self.device = device
        self.cached = cached
        self.memory_budget_bytes = budget
        self.fixed_bytes = model.constraint.nbytes
        if self.fixed_bytes > budget:
            raise MemoryError("recurrent prefix tables exceed the sampling budget")
        self.tables: tuple[torch.Tensor, ...] = model.constraint.tables(device)
        self.peak_bytes = self.materialized_bytes = 0
        self.forward_row_bytes = model._recurrent_workspace(kernel, len(self.tables))

    def initial(self, batch_size):
        return (
            (torch.zeros(batch_size, dtype=torch.long, device=self.device),)
            if self.cached
            else None
        )

    def row_bytes(self, site):
        return self.kernel.state_bytes + 8 if self.cached else 0

    def workspace(self, site):
        if not self.cached:
            return self.forward_row_bytes
        return 128 * self.model.bos + self.kernel.state_bytes + self.kernel.workspace_bytes

    def step(self, prefix, *, site, cache):
        if not self.tables:
            raise RuntimeError("recurrent session is closed")
        if (
            prefix.device != self.device
            or prefix.dtype != torch.int64
            or prefix.ndim != 2
            or not 0 <= site < len(self.tables)
            or prefix.shape[1] != site
        ):
            raise ValueError("expected same-device int64 prefix with width equal to site")
        if (
            len(prefix) * self.workspace(site) + self.retained(cache) + self.fixed_bytes
            > self.memory_budget_bytes
        ):
            raise MemoryError("recurrent decode exceeds sampling workspace")
        if not self.cached:
            return self.model.conditional_log_probs(prefix, site=site), None
        node, *state = cache
        if site:
            token = prefix[:, -1]
            node = self.tables[site - 1][node, token]
        else:
            token = node.new_full(node.shape, self.model.bos)
        logits, hidden = self.kernel.step(token, tuple(state), site=site)
        table = self.tables[site]
        if logits.shape != (len(prefix), self.model.bos) or logits.device != self.device:
            raise ValueError("recurrent step must return same-device [B,D] logits")
        if not isinstance(hidden, tuple) or any(
            not isinstance(t, torch.Tensor)
            or not t.ndim
            or t.shape[0] != len(prefix)
            or t.device != self.device
            for t in hidden
        ):
            raise ValueError("recurrent state must be a tuple of same-device batch-first tensors")
        updated = (node, *hidden)
        held = self.retained(updated)
        if held > len(prefix) * self.row_bytes(site + 1):
            raise MemoryError("recurrent kernel retained more than its declared state budget")
        self.peak_bytes = max(self.peak_bytes, held)
        logits = logits[:, : table.shape[1]]
        if (
            table.shape[1] <= 32
            and logits.dtype == torch.float64
            and use_nvidia_triton(self.device, self.model.execution)
        ):
            from nqs_torch._kernels.triton.hilbert.prefix import conditional_logs

            return conditional_logs(logits, node, table), updated
        return _normalized(logits, table[node] >= 0, sampling=True), updated

    def branch(self, cache, parent):
        if cache is None:
            return None
        result = tuple(
            t.index_select(0, parent) if not isinstance(parent, slice) else t[parent].clone()
            for t in cache
        )
        self.materialized_bytes += sum(t.nbytes for t in result)
        return result

    @staticmethod
    def storage_tensors(cache):
        return cache or ()

    def retained(self, cache):
        return sum(t.untyped_storage().nbytes() for t in self.storage_tensors(cache))

    def close(self):
        self.tables = ()
        del self.model, self.kernel


class AutoregressiveMixture(nn.Module):
    """Positive wavefunction from a fixed mixture of normalized Born densities.

    Expert phases are discarded. Each expert must supply normalized conditional
    probabilities on every reachable legal prefix, including other experts' prefixes.
    """

    log_weights: torch.Tensor

    def __init__(
        self,
        space: Space,
        experts: Iterable[nn.Module],
        *,
        weights: Sequence[float] | Tensor | None = None,
    ) -> None:
        super().__init__()
        from nqs_torch.wavefunction import conditional_log_probs

        self.space: Space = space
        self.experts: nn.ModuleList = nn.ModuleList(experts)
        if not self.experts or any(
            getattr(m, "space", space) is not space or conditional_log_probs.resolve(m) is None
            for m in self.experts
        ):
            raise ValueError("expected normalized autoregressive experts on a common space")
        devices = {t.device for t in (*self.parameters(), *self.buffers())}
        if len(devices) > 1:
            raise ValueError("experts must share a device")
        device = next(iter(devices), None)
        if weights is None:
            weights = [1.0] * len(self.experts)
        complex_weights = (
            weights.is_complex() if isinstance(weights, Tensor) else np.iscomplexobj(weights)
        )
        if complex_weights:
            raise ValueError("expected real expert weights")
        w = torch.as_tensor(weights, device=device, dtype=torch.float64).detach()
        if w.shape != (len(self.experts),) or not (torch.isfinite(w) & (w > 0)).all():
            raise ValueError("expected a finite positive weight per expert")
        self.register_buffer("log_weights", w.log().log_softmax(0))

    def component_log_prob(self, x: Tensor) -> Tensor:
        """Return log Born probabilities with shape [batch, experts]."""
        return torch.stack([2 * m(x).real for m in self.experts], 1)

    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * (self.component_log_prob(x) + self.log_weights).logsumexp(1)

    def conditional_log_probs(self, prefix: Tensor, *, site: int) -> Tensor:
        from nqs_torch.wavefunction import conditional_log_probs

        if prefix.ndim != 2 or not 0 <= site < len(self.space.dims) or prefix.size(1) != site:
            raise ValueError("prefix width must equal the requested site")
        # Bayes update the component weights with the entire observed prefix.
        terms = []
        for model, prior in zip(self.experts, self.log_weights, strict=True):
            conditional = conditional_log_probs.resolve(model)
            if conditional is None:
                raise ValueError("expert has no conditional probabilities")
            posterior = prior
            for j in range(site):
                p = conditional(prefix[:, :j], site=j)
                posterior = posterior + p.gather(1, prefix[:, j : j + 1])
            terms.append(posterior + conditional(prefix, site=site))
        result = torch.stack(terms).logsumexp(0)
        return result - result.logsumexp(1, keepdim=True)

    def finalize_autoregressive(self, x: Tensor, *, log_probability: Tensor) -> Tensor | None:
        return log_probability * 0.5
