"""Deterministic and sample-weighted tangent maps and projection residuals."""

from __future__ import annotations

from functools import partial
from typing import Callable, Literal

import torch
from torch.func import jacrev, jvp, vmap

from nqs_torch._precision.failure import before_collective
from nqs_torch._wavefunction import check_wavefunction_values
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters, vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten, unflatten
from nqs_torch.optimizer._qgt import QGT
from nqs_torch.vqs._full_sum_state import FullSumEvaluation, FullSumState
from nqs_torch.vqs._mc_state import MCState, MonteCarloEstimate

from ._frozen import _FrozenBindGuard, _FrozenStageState


class FullSumTangentMap[S: FullSumState]:
    """Horizontal tangent operator A = B - z (zᴴ B) on a FullSumState.

    Operates directly in the Euclidean residual space C^{D_local}:
    ``jvp(v) = A v``, ``adjoint(r) = Re(Aᴴ r)``, ``metric_matvec(v) = adjoint(jvp(v))``.
    Uses node-safe amplitude derivatives ``model.amplitude(x, log_scale=s)`` whenever
    nodes exist (or when explicitly requested). When no nodes are present and
    ``use_amplitude="auto"``, uses the algebraically identical log-derivative path.
    """

    def __init__(
        self,
        state: S,
        evaluation: FullSumEvaluation,
        *,
        use_amplitude: Literal["auto", True, False] = "auto",
        snapshot_state: bool = True,
        retain_raw_metric: bool = False,
    ):
        self.state: S = state
        self.evaluation = evaluation
        self.model: torch.nn.Module = state.model
        self.x: torch.Tensor = evaluation.samples.configurations
        self.z: torch.Tensor = evaluation.state.to(torch.complex128)
        self._weights = self.z.abs().square()
        self.log_scale: torch.Tensor = evaluation.log_scale.detach()
        self.inv_sqrt_norm: torch.Tensor = evaluation.norm_sq.rsqrt().detach()
        self.parallel: SampleParallel = state.parallel
        self.chunk_size: int = state.chunk_size
        self.device: torch.device = self.x.device
        self._frozen_state = _FrozenStageState(
            self.model, state=state, snapshot_state=snapshot_state
        )
        self.names: tuple[str, ...] = self._frozen_state.active_names
        self._live_parameters = self._frozen_state._live_active
        self._frozen_parameters = (
            self._frozen_state._frozen_active
            if self._frozen_state._frozen_active is not None
            else tuple(p.detach() for p in self._live_parameters)
        )
        self.parameters: tuple[torch.Tensor, ...] = self._frozen_parameters
        self.n_parameters: int = sum(p.numel() for p in self._live_parameters)

        amplitude_fn = getattr(self.model, "amplitude", None)
        if evaluation.has_node or evaluation.amplitude_fallback:
            if amplitude_fn is None:
                raise ValueError("differentiation at a node requires model.amplitude")
            self.mode: Literal["amplitude", "log"] = "amplitude"
        elif use_amplitude is True:
            if amplitude_fn is None:
                raise ValueError("use_amplitude=True requires model.amplitude")
            self.mode = "amplitude"
        else:
            self.mode = "log"
        self._amplitude_fn = amplitude_fn
        self._log_derivs: LogDerivatives | None = (
            LogDerivatives(self.model, self.x, chunk_size=self.chunk_size)
            if self.mode == "log"
            else None
        )
        self._jacobian_cache: torch.Tensor | None = None
        self._design_cache: torch.Tensor | None = None
        self._metric_cache: torch.Tensor | None = None
        self._retain_raw_metric: bool = bool(retain_raw_metric)
        self._retained_raw_metric: torch.Tensor | None = None

    def frozen_context(self) -> _FrozenBindGuard:
        """Re-entrant context binding this stage's frozen active parameters and buffers."""
        return self._frozen_state.bind()

    def release_caches(self) -> None:
        """Drop materialized Jacobian/design caches while preserving O(P) state or budgeted G0."""
        self._jacobian_cache = None
        self._design_cache = None
        if (
            self._retain_raw_metric
            and self._metric_cache is not None
            and self.n_parameters**2 * 8 <= self.state.memory_budget_bytes
        ):
            self._retained_raw_metric = self._metric_cache.detach()
        else:
            self._retained_raw_metric = None
        self._metric_cache = None
        if self._log_derivs is not None:
            self._log_derivs._products.clear()

    def _amp_call(self, parameters, states):
        state_dict = dict(zip(self.names, parameters, strict=True))
        return _call_amplitude_functional(self.model, state_dict, states, self.log_scale)

    def _single_amp(self, parameters, state):
        val = self._amp_call(parameters, state[None])[0]
        if val.is_complex():
            return torch.stack((val.real, val.imag))
        return torch.stack((val, torch.zeros_like(val)))

    def _amp_jacobian_autograd(self, states, output):
        params = trainable_parameters(self.model)
        assert self._amplitude_fn is not None
        values = check_wavefunction_values(
            self._amplitude_fn(states, log_scale=self.log_scale), states
        )
        output.zero_()
        if not values.requires_grad:
            return
        components = (values.real, values.imag) if values.is_complex() else (values,)
        for part, target in zip(components, (output.real, output.imag)):
            for value, row in zip(part, target, strict=True):
                grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
                row.copy_(
                    flatten(
                        g if g is not None else torch.zeros_like(p)
                        for g, p in zip(grads, params, strict=True)
                    )
                )

    @torch.enable_grad()
    def _amplitude_raw_jacobian(self):
        """Compute B = (d a / d theta) / sqrt(N) as complex128 [D_local, P]."""
        jac = torch.empty(
            (len(self.x), self.n_parameters), device=self.device, dtype=torch.complex128
        )
        if not len(self.x):
            return jac
        differentials = vmap(jacrev(self._single_amp), in_dims=(None, 0))
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            rows = jac[start : start + len(states)]
            components = None
            if differentials is not None:
                try:
                    components = differentials(self._frozen_parameters, states)
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError:
                    differentials = None
            if components is None:
                self._amp_jacobian_autograd(states, rows)
                continue
            offset = 0
            for result, p in zip(components, self._frozen_parameters, strict=True):
                shaped = result.reshape(len(states), 2, p.numel())
                rows[:, offset : offset + p.numel()] = torch.complex(shaped[:, 0], shaped[:, 1])
                offset += p.numel()
        jac.mul_(self.inv_sqrt_norm)
        return jac

    def jacobian(self, *, memory_budget_bytes: int | None = None) -> torch.Tensor:
        """Materialize horizontal complex128 tangent A [D_local, P] within budget."""
        with self.frozen_context():
            if self._jacobian_cache is not None:
                return self._jacobian_cache
            budget = (
                self.state.memory_budget_bytes
                if memory_budget_bytes is None
                else min(memory_budget_bytes, self.state.memory_budget_bytes)
            )
            required = 16 * len(self.x) * self.n_parameters
            max_req = (
                required
                if self.parallel.group is None
                else int(
                    self.parallel.max_(
                        torch.tensor(required, device=self.device, dtype=torch.int64)
                    ).item()
                )
            )
            if max_req > budget:
                raise MemoryError(
                    f"FullSum dense tangent Jacobian requires about {max_req} bytes; limit {budget}"
                )
            if self.mode == "amplitude":
                B = before_collective(self._amplitude_raw_jacobian)
                self._frozen_state.assert_unmutated()
                overlap = self.parallel.sum_(self.z.conj() @ B)
                A = B - self.z[:, None] * overlap[None, :]
            else:
                assert self._log_derivs is not None
                log_jac = before_collective(self._log_derivs.jacobian)
                self._frozen_state.assert_unmutated()
                mean = self.parallel.sum_((self._weights[:, None] * log_jac).sum(0))
                A = (log_jac - mean[None, :]) * self.z[:, None]
            self._jacobian_cache = A
            return A

    def design(self, *, memory_budget_bytes: int | None = None) -> torch.Tensor:
        """Realified [2*D_local, P] design matrix X = [Re(A); Im(A)]."""
        with self.frozen_context():
            if self._design_cache is None:
                A = self.jacobian(memory_budget_bytes=memory_budget_bytes)
                self._design_cache = torch.cat((A.real, A.imag), dim=0)
            return self._design_cache

    def realify(self, target: torch.Tensor) -> torch.Tensor:
        """Realify complex Euclidean target u [D_local] into [Re(u); Im(u)]."""
        u = target.to(torch.complex128)
        return torch.cat((u.real, u.imag), dim=0)

    @torch.enable_grad()
    def _jvp_inner(self, velocity: torch.Tensor) -> torch.Tensor:
        if self._jacobian_cache is not None:
            return self._jacobian_cache @ velocity.to(torch.complex128)
        if self.mode == "log":
            assert self._log_derivs is not None
            ov = before_collective(self._log_derivs.jvp, velocity)
            self._frozen_state.assert_unmutated()
            mean = self.parallel.sum_((self._weights * ov).sum())
            return (ov - mean) * self.z
        direction = unflatten(velocity, self._frozen_parameters)
        bv = torch.empty(len(self.x), device=self.device, dtype=torch.complex128)
        for start in range(0, len(self.x), self.chunk_size):
            states = self.x[start : start + self.chunk_size]
            try:
                deriv = jvp(
                    lambda p: self._amp_call(p, states),
                    (self._frozen_parameters,),
                    (direction,),
                )[1]
            except RuntimeError:
                chunk_jac = torch.empty(
                    (len(states), self.n_parameters),
                    device=self.device,
                    dtype=torch.complex128,
                )
                self._amp_jacobian_autograd(states, chunk_jac)
                deriv = chunk_jac @ velocity.to(torch.complex128)
            bv[start : start + len(states)] = deriv
        self._frozen_state.assert_unmutated()
        bv.mul_(self.inv_sqrt_norm)
        overlap = self.parallel.sum_(torch.vdot(self.z, bv))
        return bv - overlap * self.z

    def jvp(self, velocity: torch.Tensor) -> torch.Tensor:
        """Apply horizontal tangent A v = B v - z (zᴴ B v) at frozen stage parameters."""
        if self._frozen_state._depth > 0:
            return self._jvp_inner(velocity)
        with self.frozen_context():
            return self._jvp_inner(velocity)

    def _adjoint_inner(self, u: torch.Tensor) -> torch.Tensor:
        if self._design_cache is not None:
            q = self.realify(u)
            return self.parallel.sum_(self._design_cache.T @ q)
        if self._jacobian_cache is not None:
            return self.parallel.sum_((self._jacobian_cache.conj().T @ u).real.contiguous())
        overlap = self.parallel.sum_(torch.vdot(self.z, u))
        u_perp = u - overlap * self.z
        if self.mode == "log":
            assert self._log_derivs is not None
            cotangent = self.z.conj() * u_perp
            grads = before_collective(self._log_derivs.adjoint, cotangent)
            self._frozen_state.assert_unmutated()
            return self.parallel.sum_(flatten(grads))
        assert self._amplitude_fn is not None
        call = partial(self._amplitude_fn, log_scale=self.log_scale)
        params = trainable_parameters(self.model)
        grads = before_collective(
            vjp, call, params, self.x, u_perp * self.inv_sqrt_norm, chunk_size=self.chunk_size
        )
        self._frozen_state.assert_unmutated()
        return self.parallel.sum_(flatten(grads))

    def adjoint(self, target: torch.Tensor) -> torch.Tensor:
        """Compute Re(Aᴴ target) globally across ranks at frozen stage parameters."""
        u = target.to(torch.complex128)
        if self._frozen_state._depth > 0:
            return self._adjoint_inner(u)
        with self.frozen_context():
            return self._adjoint_inner(u)

    def _metric_matvec_inner(self, velocity: torch.Tensor) -> torch.Tensor:
        if self._retained_raw_metric is not None:
            return self._retained_raw_metric @ velocity
        if self._metric_cache is not None:
            return self._metric_cache @ velocity
        if self._design_cache is not None:
            X = self._design_cache
            return self.parallel.sum_(X.T @ (X @ velocity))
        if self.mode == "log" and self._jacobian_cache is None:
            # Exact algebraic identity: z.conj() * ((ov - mean) * z) == |z|^2 * (ov - mean),
            # which already satisfies <z, A v> == 0 and avoids a redundant complex projection & all_reduce.
            assert self._log_derivs is not None
            ov = before_collective(self._log_derivs.jvp, velocity)
            self._frozen_state.assert_unmutated()
            mean = self.parallel.sum_((self._weights * ov).sum())
            cotangent = self._weights * (ov - mean)
            grads = before_collective(self._log_derivs.adjoint, cotangent)
            self._frozen_state.assert_unmutated()
            return self.parallel.sum_(flatten(grads))
        return self._adjoint_inner(self._jvp_inner(velocity))

    def metric_matvec(self, velocity: torch.Tensor) -> torch.Tensor:
        """Apply unregularized real metric G v = Re(Aᴴ A v) at frozen stage parameters."""
        if self._frozen_state._depth > 0:
            return self._metric_matvec_inner(velocity)
        with self.frozen_context():
            return self._metric_matvec_inner(velocity)

    def dense_metric(self, *, memory_budget_bytes: int | None = None) -> torch.Tensor:
        """Materialize G = Re(Aᴴ A) within memory budget."""
        if self._metric_cache is not None:
            return self._metric_cache
        budget = (
            self.state.memory_budget_bytes
            if memory_budget_bytes is None
            else min(memory_budget_bytes, self.state.memory_budget_bytes)
        )
        if self.n_parameters**2 * 8 > budget:
            raise MemoryError("dense FullSum metric exceeds the parameter-space memory budget")
        X = self.design(memory_budget_bytes=budget - self.n_parameters**2 * 8)
        G = self.parallel.sum_(X.T @ X)
        self._metric_cache = G
        return G

    def diagonal(self, *, memory_budget_bytes: int | None = None) -> torch.Tensor:
        """Return diag(G) from the realified horizontal tangent."""
        X = self.design(memory_budget_bytes=memory_budget_bytes)
        return self.parallel.sum_(X.square().sum(0))

    @torch.enable_grad()
    def diagonal_chunked(self, *, memory_budget_bytes: int) -> torch.Tensor | None:
        """Stream diag(G) in O(chunk * P) workspace without materializing full [2*D, P]."""
        with self.frozen_context():
            if self._metric_cache is not None:
                return self._metric_cache.diagonal().clone()
            if self._design_cache is not None:
                return self.parallel.sum_(self._design_cache.square().sum(0))
            p = self.n_parameters
            if p == 0:
                return torch.empty(0, dtype=torch.float64, device=self.device)
            if self.mode != "log" or self._log_derivs is None:
                return None
            max_chunk = memory_budget_bytes // max(1, 32 * p)
            if max_chunk < 1:
                return None
            chunk = min(self.chunk_size, max_chunk, max(1, len(self.x)))
            sum_o = torch.zeros(p, dtype=torch.complex128, device=self.device)
            sum_o2 = torch.zeros(p, dtype=torch.float64, device=self.device)
            if len(self.x):
                ld = self._log_derivs
                differentials = vmap(jacrev(ld._single), in_dims=(None, 0))
                for start in range(0, len(self.x), chunk):
                    states = self.x[start : start + chunk]
                    w = self._weights[start : start + len(states)]
                    block = torch.empty(
                        (len(states), p), device=self.device, dtype=torch.complex128
                    )
                    components = None
                    if differentials is not None:
                        try:
                            components = differentials(ld.parameters, states)
                        except torch.OutOfMemoryError:
                            raise
                        except RuntimeError:
                            differentials = None
                    if components is None:
                        ld._jacobian_autograd(states, block)
                    else:
                        offset = 0
                        for result, param in zip(components, ld.parameters, strict=True):
                            shaped = result.reshape(len(states), 2, param.numel())
                            block[:, offset : offset + param.numel()] = torch.complex(
                                shaped[:, 0], shaped[:, 1]
                            )
                            offset += param.numel()
                    sum_o.add_((w[:, None] * block).sum(0))
                    sum_o2.add_((w[:, None] * (block.real.square() + block.imag.square())).sum(0))
            self._frozen_state.assert_unmutated()
            mean_o = self.parallel.sum_(sum_o)
            total_o2 = self.parallel.sum_(sum_o2)
            return (total_o2 - mean_o.abs().square()).clamp_min(0.0)


def _call_amplitude_functional(model, param_dict, states, log_scale):
    """Evaluate model.amplitude(states, log_scale=log_scale) with functional parameter binding."""

    class _AmplitudeWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner.amplitude(x, log_scale=log_scale)

    from torch.func import functional_call

    wrapper = _AmplitudeWrapper(model)
    prefixed = {f"inner.{k}": v for k, v in param_dict.items()}
    return functional_call(wrapper, prefixed, (states,))


class MCTangentMap[S: MCState]:
    """Weighted centered log-derivative tangent map for MCState in Euclidean residual space.

    Both ``jvp`` and ``adjoint`` operate in the same Euclidean residual space C^{B_local}:
    - ``jvp(v) = sqrt(W) (O v - <O v>_w)``
    - ``adjoint(r) = Re(Oᴴ (sqrt(W) r - W <sqrt(W), r>))`` (no division by sqrt(W); safe at w=0)
    - ``metric_matvec(v) = adjoint(jvp(v)) = Re(Dᴴ W D) v``
    """

    def __init__(
        self,
        state: S,
        raw_estimate: MonteCarloEstimate,
        deriv_estimate: MonteCarloEstimate,
        *,
        chunk_size: int,
        snapshot_state: bool = True,
    ):
        self.state: S = state
        self.model: torch.nn.Module = state.model
        self.raw_estimate = raw_estimate
        self.deriv_estimate = deriv_estimate
        self.parallel: SampleParallel = state.parallel
        self.chunk_size: int = chunk_size
        self.device: torch.device = deriv_estimate.samples.configurations.device
        self._frozen_state = _FrozenStageState(
            self.model, state=state, snapshot_state=snapshot_state
        )
        self._live_parameters = self._frozen_state._live_active
        self._frozen_parameters = (
            self._frozen_state._frozen_active
            if self._frozen_state._frozen_active is not None
            else tuple(p.detach() for p in self._live_parameters)
        )
        self.derivatives: LogDerivatives = LogDerivatives(
            self.model, deriv_estimate.samples.configurations, chunk_size=chunk_size
        )
        self.n_parameters: int = self.derivatives.n_parameters
        self._qgt_cache: QGT | None = None
        self._raw_jacobian_cache: torch.Tensor | None = None

    def frozen_context(self) -> _FrozenBindGuard:
        """Re-entrant context binding this stage's frozen active parameters and buffers."""
        return self._frozen_state.bind()

    def release_caches(self) -> None:
        """Drop materialized QGT / Jacobian / linearization caches while keeping O(P) frozen state."""
        self._qgt_cache = None
        self._raw_jacobian_cache = None
        self.derivatives._products.clear()

    def qgt(self, *, memory_budget_bytes: int = 1 << 28) -> QGT:
        """Materialize centered realified QGT on deriv_estimate within budget."""
        with self.frozen_context():
            if self._qgt_cache is not None:
                return self._qgt_cache
            b, p = len(self.derivatives.x), self.n_parameters
            req = 64 * b * p + 24 * p * p
            max_req = (
                req
                if self.parallel.group is None
                else int(
                    self.parallel.max_(
                        torch.tensor(req, device=self.device, dtype=torch.int64)
                    ).item()
                )
            )
            if max_req > memory_budget_bytes:
                raise MemoryError(
                    f"dense MC log derivatives require about {max_req} bytes; limit {memory_budget_bytes}"
                )
            jac = before_collective(self.derivatives.jacobian)
            self._frozen_state.assert_unmutated()
            self._qgt_cache = QGT(jac, self.deriv_estimate.weights, parallel=self.parallel)
            return self._qgt_cache

    def design(self, *, memory_budget_bytes: int = 1 << 28) -> torch.Tensor:
        """Realified centered design matrix X = [Re(sqrt(W) D); Im(sqrt(W) D)]."""
        return self.qgt(memory_budget_bytes=memory_budget_bytes).design

    def realify(self, target: torch.Tensor) -> torch.Tensor:
        """Realify a Euclidean residual vector r [B_local] into [Re(r); Im(r)]."""
        r = target.to(torch.complex128)
        return torch.cat((r.real, r.imag), dim=0)

    def raw_jacobian(self, *, memory_budget_bytes: int = 1 << 28) -> torch.Tensor:
        """Compute log-derivative Jacobian on the raw (unmerged) estimate rows for SNR."""
        with self.frozen_context():
            if self._raw_jacobian_cache is not None:
                return self._raw_jacobian_cache
            raw_x = self.raw_estimate.samples.configurations
            b, p = len(raw_x), self.n_parameters
            req = 64 * b * p
            max_req = (
                req
                if self.parallel.group is None
                else int(
                    self.parallel.max_(
                        torch.tensor(req, device=self.device, dtype=torch.int64)
                    ).item()
                )
            )
            if max_req > memory_budget_bytes:
                raise MemoryError(
                    f"SNR raw Jacobian requires about {max_req} bytes; limit {memory_budget_bytes}"
                )
            raw_derivs = LogDerivatives(self.model, raw_x, chunk_size=self.chunk_size)
            self._raw_jacobian_cache = before_collective(raw_derivs.jacobian)
            self._frozen_state.assert_unmutated()
            return self._raw_jacobian_cache

    def jvp(self, velocity: torch.Tensor) -> torch.Tensor:
        """Apply sqrt(W) D v in the Euclidean residual space at frozen stage parameters."""
        with self.frozen_context():
            projected = before_collective(self.derivatives.jvp, velocity)
            self._frozen_state.assert_unmutated()
            w = self.deriv_estimate.weights
            mean = self.parallel.sum_((w * projected).sum())
            return w.sqrt() * (projected - mean)

    def adjoint(self, target: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean adjoint Re((sqrt(W) D)ᴴ r) globally (zero-weight safe)."""
        w = self.deriv_estimate.weights
        r = target.to(torch.complex128 if target.is_complex() else torch.float64)
        root_w = w.sqrt()
        alpha = self.parallel.sum_((root_w * r).sum())
        cotangent = root_w * r - w * alpha
        with self.frozen_context():
            grads = before_collective(self.derivatives.adjoint, cotangent)
            self._frozen_state.assert_unmutated()
            return self.parallel.sum_(flatten(grads))

    def metric_matvec(self, velocity: torch.Tensor) -> torch.Tensor:
        """Apply unregularized real metric G v = Re(Dᴴ W D v) at frozen stage parameters."""
        with self.frozen_context():
            if self._qgt_cache is not None:
                return self._qgt_cache.matvec(velocity, diag_shift=0.0)
            return self.adjoint(self.jvp(velocity))

    @torch.enable_grad()
    def diagonal_chunked(self, *, memory_budget_bytes: int) -> torch.Tensor | None:
        """Stream diag(G) in O(chunk * P) workspace without materializing full [2*B, P]."""
        with self.frozen_context():
            if self._qgt_cache is not None:
                return self._qgt_cache.diagonal()
            p = self.n_parameters
            if p == 0:
                return torch.empty(0, dtype=torch.float64, device=self.device)
            max_chunk = memory_budget_bytes // max(1, 32 * p)
            if max_chunk < 1:
                return None
            x = self.derivatives.x
            weights = self.deriv_estimate.weights
            chunk = min(self.chunk_size, max_chunk, max(1, len(x)))
            sum_o = torch.zeros(p, dtype=torch.complex128, device=self.device)
            sum_o2 = torch.zeros(p, dtype=torch.float64, device=self.device)
            if len(x):
                ld = self.derivatives
                differentials = vmap(jacrev(ld._single), in_dims=(None, 0))
                for start in range(0, len(x), chunk):
                    states = x[start : start + chunk]
                    w = weights[start : start + len(states)]
                    block = torch.empty(
                        (len(states), p), device=self.device, dtype=torch.complex128
                    )
                    components = None
                    if differentials is not None:
                        try:
                            components = differentials(ld.parameters, states)
                        except torch.OutOfMemoryError:
                            raise
                        except RuntimeError:
                            differentials = None
                    if components is None:
                        ld._jacobian_autograd(states, block)
                    else:
                        offset = 0
                        for result, param in zip(components, ld.parameters, strict=True):
                            shaped = result.reshape(len(states), 2, param.numel())
                            block[:, offset : offset + param.numel()] = torch.complex(
                                shaped[:, 0], shaped[:, 1]
                            )
                            offset += param.numel()
                    sum_o.add_((w[:, None] * block).sum(0))
                    sum_o2.add_((w[:, None] * (block.real.square() + block.imag.square())).sum(0))
            self._frozen_state.assert_unmutated()
            mean_o = self.parallel.sum_(sum_o)
            total_o2 = self.parallel.sum_(sum_o2)
            return (total_o2 - mean_o.abs().square()).clamp_min(0.0)


def compute_mc_raw_variance(
    raw_estimate: MonteCarloEstimate, parallel: SampleParallel
) -> torch.Tensor:
    """Compute exact unmerged sample variance Var(H) = sum w |delta E|^2 (+ m2_abs)."""
    delta = raw_estimate.centered_values
    w = raw_estimate.weights
    var = (w * delta.abs().square()).sum()
    if raw_estimate.m2_abs is not None:
        count = raw_estimate.samples.counts
        per_draw = w if count is None else w / count.clamp_min(1)
        var = var + (per_draw * raw_estimate.m2_abs).sum()
    return parallel.sum_(var).real


def projection_residual_tensor(
    variance: torch.Tensor,
    velocity: torch.Tensor,
    rhs_raw: torch.Tensor,
    gv: torch.Tensor,
) -> torch.Tensor:
    """Compute physical projection residual r = sqrt(Var(H) + vᵀ G v - 2 vᵀ b) on-device."""
    var = variance.real.to(torch.float64)
    quad = velocity.dot(gv)
    lin = velocity.dot(rhs_raw)
    r2 = var + quad - 2.0 * lin
    floor = -1e-10 * torch.maximum(torch.ones_like(var), torch.maximum(var.abs(), quad.abs()))
    r2 = torch.where((r2 < 0.0) & (r2 > floor), torch.zeros_like(r2), r2)
    return r2.clamp_min(0.0).sqrt()


def projection_residual(
    variance: torch.Tensor,
    velocity: torch.Tensor,
    rhs_raw: torch.Tensor,
    metric_matvec: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    """Compute physical projection residual r = sqrt(Var(H) + vᵀ G v - 2 vᵀ b).

    Always uses the full formula with unregularized G and b, valid after regularization.
    """
    gv = metric_matvec(velocity)
    return float(projection_residual_tensor(variance, velocity, rhs_raw, gv).item())
