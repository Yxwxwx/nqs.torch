"""FullSum amplitude/log tangent maps, MC tangent maps, and McLachlan TDVP RHS."""

from functools import partial
from time import perf_counter
from typing import Any, Literal

import torch
from torch.func import jacrev, jvp, vmap

from nqs_torch._precision.failure import NumericalSolverError, before_collective
from nqs_torch._wavefunction import check_wavefunction_values
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters, vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten, unflatten
from nqs_torch.optimizer._qgt import QGT
from nqs_torch.vqs._full_sum_state import FullSumEvaluation, FullSumState
from nqs_torch.vqs._mc_state import MCState, MonteCarloEstimate

from ._protocols import RHSResult, TangentProblem, TDVPContractError


class _FrozenBindGuard:
    """Lightweight non-generator context manager for re-entrant frozen stage binding."""

    __slots__ = (
        "_exp_active_v",
        "_exp_buf_v",
        "_needs_swap",
        "_outer",
        "_saved_active",
        "_saved_buffers",
        "_state",
    )

    def __init__(self, state: "_FrozenStageState"):
        self._state = state
        self._outer = False
        self._needs_swap = False
        self._saved_active = None
        self._saved_buffers = None
        self._exp_active_v: tuple[int, ...] = ()
        self._exp_buf_v: tuple[int, ...] = ()

    def __enter__(self):
        st = self._state
        if st._depth > 0:
            st._depth += 1
            return self
        self._outer = True
        st.context_entries += 1
        st.verify_structure_and_immutable()

        live_a = st._live_active
        live_b = st._live_buffers
        needs_swap = False
        for p, v in zip(live_a, st._active_versions, strict=True):
            if p._version != v:
                needs_swap = True
                break
        if not needs_swap and live_b:
            for b, v in zip(live_b, st._buffer_versions, strict=True):
                if b._version != v:
                    needs_swap = True
                    break

        self._needs_swap = needs_swap
        if needs_swap:
            if st._frozen_active is None:
                raise TDVPContractError(
                    "stage tangent was constructed without a retained cross-stage snapshot"
                )
            st.bind_count += 1
            self._saved_active = tuple(p.detach().clone() for p in live_a)
            self._saved_buffers = tuple(b.detach().clone() for b in live_b) if live_b else ()
            with torch.no_grad():
                for p, f in zip(live_a, st._frozen_active, strict=True):
                    p.copy_(f)
                for b, fb in zip(live_b, st._frozen_buffers, strict=True):
                    b.copy_(fb)
            st._invalidate_precision()
            exp_a = tuple(p._version for p in live_a)
            exp_b = tuple(b._version for b in live_b) if live_b else ()
        else:
            exp_a = st._active_versions
            exp_b = st._buffer_versions

        self._exp_active_v = exp_a
        self._exp_buf_v = exp_b
        st._bound_versions = (exp_a, exp_b)
        st._depth = 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        st = self._state
        if not self._outer:
            st._depth -= 1
            return False

        st._depth = 0
        st._bound_versions = None
        live_a = st._live_active
        live_b = st._live_buffers
        mutated_act = any(p._version != v for p, v in zip(live_a, self._exp_active_v, strict=True))
        mutated_buf = bool(live_b) and any(
            b._version != v for b, v in zip(live_b, self._exp_buf_v, strict=True)
        )
        mutated_frz = bool(st._live_nonactive) and any(
            (id(p), p._version) != sig
            for p, sig in zip(st._live_nonactive, st._nonactive_sig, strict=True)
        )
        if self._needs_swap:
            assert self._saved_active is not None and self._saved_buffers is not None
            with torch.no_grad():
                for p, s in zip(live_a, self._saved_active, strict=True):
                    p.copy_(s)
                for b, sb in zip(live_b, self._saved_buffers, strict=True):
                    b.copy_(sb)
            st._invalidate_precision()
        elif mutated_act or mutated_buf:
            with torch.no_grad():
                if mutated_act and st._frozen_active is not None:
                    for p, f in zip(live_a, st._frozen_active, strict=True):
                        p.copy_(f)
                if mutated_buf:
                    for b, fb in zip(live_b, st._frozen_buffers, strict=True):
                        b.copy_(fb)
            st._invalidate_precision()
            st._active_versions = tuple(p._version for p in live_a)
            st._buffer_versions = tuple(b._version for b in live_b) if live_b else ()
        if exc_type is None and (mutated_buf or mutated_act or mutated_frz):
            raise TDVPContractError(
                "model mutated parameters or buffers during stage derivative evaluation, "
                "violating the fixed-operator stage contract"
            )
        return False


class _FrozenStageState:
    """Re-entrant O(1) frozen-state manager for one TDVP stage.

    - Active parameters (``requires_grad=True``) are snapshotted when ``snapshot_state=True``.
    - Registered buffers are snapshotted at construction and verified unmutated during
      derivative evaluation so iterative solvers (e.g. CG) always see a fixed operator.
    - Frozen parameters (``requires_grad=False``) are shared without copying large
      backbones; their object identity and ``_version`` are checked at outermost entry
      and any mutation after stage construction raises ``TDVPContractError``.
    - Binding uses tensor ``_version`` integers (zero ``torch.equal``, zero GPU sync)
      and executes at most one swap/restore per outermost ``solve()`` or ``metric_matvec()``.
    """

    def __init__(self, model: torch.nn.Module, *, state=None, snapshot_state: bool = True):
        self.model = model
        self._state = state
        active_names = []
        live_active = []
        active_ids = []
        active_versions = []
        live_nonactive = []
        nonactive_sig = []
        for k, p in model.named_parameters():
            if p.requires_grad:
                active_names.append(k)
                live_active.append(p)
                active_ids.append(id(p))
                active_versions.append(p._version)
            else:
                live_nonactive.append(p)
                nonactive_sig.append((id(p), p._version))

        self.active_names = tuple(active_names)
        self._live_active = tuple(live_active)
        self._active_ids = tuple(active_ids)
        self._frozen_active: tuple[torch.Tensor, ...] | None = (
            tuple(p.detach().clone() for p in self._live_active) if snapshot_state else None
        )
        self._active_versions = tuple(active_versions)

        self._live_nonactive = tuple(live_nonactive)
        self._nonactive_sig = tuple(nonactive_sig)

        live_buffers = tuple(model.buffers())
        self._live_buffers = live_buffers
        if live_buffers:
            self._buffer_ids = tuple(id(b) for b in live_buffers)
            self._frozen_buffers = tuple(b.detach().clone() for b in live_buffers)
            self._buffer_versions = tuple(b._version for b in live_buffers)
        else:
            self._buffer_ids = ()
            self._frozen_buffers = ()
            self._buffer_versions = ()

        self._depth = 0
        self._bound_versions: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self.bind_count = 0
        self.context_entries = 0

    def _invalidate_precision(self) -> None:
        if self._state is not None:
            exec_ctx = getattr(self._state, "_precision_execution", None)
            if exec_ctx is not None:
                exec_ctx.invalidate()

    def verify_structure_and_immutable(self) -> None:
        """Verify model structure and confirm frozen (requires_grad=False) weights did not mutate."""
        active_ids = self._active_ids
        nonactive_sig = self._nonactive_sig
        ai = 0
        ni = 0
        n_a = len(active_ids)
        n_n = len(nonactive_sig)
        for p in self.model.parameters():
            if p.requires_grad:
                if ai >= n_a or id(p) != active_ids[ai]:
                    raise TDVPContractError(
                        "active parameters changed after stage tangent construction"
                    )
                ai += 1
            else:
                if ni >= n_n or (id(p), p._version) != nonactive_sig[ni]:
                    raise TDVPContractError(
                        "frozen parameter (requires_grad=False) was modified or replaced after "
                        "stage tangent construction"
                    )
                ni += 1
        if ai != n_a:
            raise TDVPContractError("active parameters changed after stage tangent construction")
        if ni != n_n:
            raise TDVPContractError(
                "frozen parameter (requires_grad=False) was modified or replaced after "
                "stage tangent construction"
            )
        buf_ids = self._buffer_ids
        bi = 0
        n_b = len(buf_ids)
        for b in self.model.buffers():
            if bi >= n_b or id(b) != buf_ids[bi]:
                raise TDVPContractError("model buffers changed after stage tangent construction")
            bi += 1
        if bi != n_b:
            raise TDVPContractError("model buffers changed after stage tangent construction")

    def assert_unmutated(self) -> None:
        """Reject models whose forward/derivative pass mutates parameters or buffers in-place."""
        bound = self._bound_versions
        if bound is None:
            return
        exp_active_v, exp_buf_v = bound
        if self._live_buffers:
            for b, v in zip(self._live_buffers, exp_buf_v, strict=True):
                if b._version != v:
                    raise TDVPContractError(
                        "model mutated registered buffers during stage derivative evaluation, "
                        "violating the fixed-operator stage contract"
                    )
        for p, v in zip(self._live_active, exp_active_v, strict=True):
            if p._version != v:
                raise TDVPContractError(
                    "model mutated active parameters during stage derivative evaluation, "
                    "violating the fixed-operator stage contract"
                )
        if self._live_nonactive:
            for p, sig in zip(self._live_nonactive, self._nonactive_sig, strict=True):
                if (id(p), p._version) != sig:
                    raise TDVPContractError(
                        "model mutated frozen parameters during stage derivative evaluation, "
                        "violating the fixed-operator stage contract"
                    )

    def bind(self) -> _FrozenBindGuard:
        """Re-entrantly bind frozen stage parameters and buffers for O(1) outermost cost."""
        return _FrozenBindGuard(self)


class FullSumTangentMap:
    """Horizontal tangent operator A = B - z (zᴴ B) on a FullSumState.

    Operates directly in the Euclidean residual space C^{D_local}:
    ``jvp(v) = A v``, ``adjoint(r) = Re(Aᴴ r)``, ``metric_matvec(v) = adjoint(jvp(v))``.
    Uses node-safe amplitude derivatives ``model.amplitude(x, log_scale=s)`` whenever
    nodes exist (or when explicitly requested). When no nodes are present and
    ``use_amplitude="auto"``, uses the algebraically identical log-derivative path.
    """

    def __init__(
        self,
        state: FullSumState,
        evaluation: FullSumEvaluation,
        *,
        use_amplitude: Literal["auto", True, False] = "auto",
        snapshot_state: bool = True,
        retain_raw_metric: bool = False,
    ):
        self.state = state
        self.evaluation = evaluation
        self.model = state.model
        self.x = evaluation.samples.configurations
        self.z = evaluation.state.to(torch.complex128)
        self._weights = self.z.abs().square()
        self.log_scale = evaluation.log_scale.detach()
        self.inv_sqrt_norm = evaluation.norm_sq.rsqrt().detach()
        self.parallel: SampleParallel = state.parallel
        self.chunk_size = state.chunk_size
        self.device = self.x.device
        self._frozen_state = _FrozenStageState(
            self.model, state=state, snapshot_state=snapshot_state
        )
        self.names = self._frozen_state.active_names
        self._live_parameters = self._frozen_state._live_active
        self._frozen_parameters = (
            self._frozen_state._frozen_active
            if self._frozen_state._frozen_active is not None
            else tuple(p.detach() for p in self._live_parameters)
        )
        self.parameters = self._frozen_parameters
        self.n_parameters = sum(p.numel() for p in self._live_parameters)

        amplitude_fn = getattr(self.model, "amplitude", None)
        if evaluation.has_node:
            if amplitude_fn is None:
                raise ValueError("differentiation at a node requires model.amplitude")
            self.mode = "amplitude"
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

    def frozen_context(self):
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


class MCTangentMap:
    """Weighted centered log-derivative tangent map for MCState in Euclidean residual space.

    Both ``jvp`` and ``adjoint`` operate in the same Euclidean residual space C^{B_local}:
    - ``jvp(v) = sqrt(W) (O v - <O v>_w)``
    - ``adjoint(r) = Re(Oᴴ (sqrt(W) r - W <sqrt(W), r>))`` (no division by sqrt(W); safe at w=0)
    - ``metric_matvec(v) = adjoint(jvp(v)) = Re(Dᴴ W D) v``
    """

    def __init__(
        self,
        state: MCState,
        raw_estimate: MonteCarloEstimate,
        deriv_estimate: MonteCarloEstimate,
        *,
        chunk_size: int,
        snapshot_state: bool = True,
    ):
        self.state = state
        self.model = state.model
        self.raw_estimate = raw_estimate
        self.deriv_estimate = deriv_estimate
        self.parallel: SampleParallel = state.parallel
        self.chunk_size = chunk_size
        self.device = deriv_estimate.samples.configurations.device
        self._frozen_state = _FrozenStageState(
            self.model, state=state, snapshot_state=snapshot_state
        )
        self._live_parameters = self._frozen_state._live_active
        self._frozen_parameters = (
            self._frozen_state._frozen_active
            if self._frozen_state._frozen_active is not None
            else tuple(p.detach() for p in self._live_parameters)
        )
        self.derivatives = LogDerivatives(
            self.model, deriv_estimate.samples.configurations, chunk_size=chunk_size
        )
        self.n_parameters = self.derivatives.n_parameters
        self._qgt_cache: QGT | None = None
        self._raw_jacobian_cache: torch.Tensor | None = None

    def frozen_context(self):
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
    metric_matvec,
) -> float:
    """Compute physical projection residual r = sqrt(Var(H) + vᵀ G v - 2 vᵀ b).

    Always uses the full formula with unregularized G and b, valid after regularization.
    """
    gv = metric_matvec(velocity)
    return float(projection_residual_tensor(variance, velocity, rhs_raw, gv).item())


class McLachlanRHS:
    """Standard projective McLachlan TDVP RHS for FullSumState and MCState."""

    def __init__(
        self,
        state: FullSumState | MCState,
        operator_schedule,
        *,
        propagation: Literal["real", "imag"] = "real",
        solver,
        estimator=None,
        sampling_policy=None,
        stage_observables: dict[str, Any] | None = None,
        use_amplitude: Literal["auto", True, False] = "auto",
    ):
        if propagation not in ("real", "imag"):
            raise ValueError("propagation must be 'real' or 'imag'")
        self.state = state
        self.operator_schedule = operator_schedule
        self.propagation: Literal["real", "imag"] = propagation
        self.solver = solver
        self.estimator = estimator
        self.sampling_policy = sampling_policy
        self.stage_observables = stage_observables or {}
        self.use_amplitude: Literal["auto", True, False] = use_amplitude
        self._fullsum_graph = None

    def graph_report(self) -> dict[str, Any] | None:
        """Return FullSum CUDA Graph execution statistics if initialized, else None."""
        return None if self._fullsum_graph is None else self._fullsum_graph.report()

    def evaluate(
        self,
        time: float,
        parameters: torch.Tensor,
        context: dict[str, Any],
    ) -> RHSResult:
        layout = context["layout"]
        layout.bind(parameters)
        segment_index = context.get("segment_index")
        H = before_collective(self.operator_schedule.operator_at, time, segment_index=segment_index)
        timings = context.setdefault("stage_timings", {})

        if isinstance(self.state, FullSumState):
            return self._evaluate_full_sum(H, context, timings)
        if isinstance(self.state, MCState):
            return self._evaluate_mc(H, context, timings)
        raise TypeError(f"unsupported variational state for TDVP: {type(self.state).__name__}")

    def _evaluate_full_sum(self, H, context, timings) -> RHSResult:
        state = self.state
        assert isinstance(state, FullSumState)
        keep_metric = bool(context.get("retain_stage0_metric", False))

        # Optional bounded pure-tensor CUDA Graph fast path for single-rank Dense FullSum stages.
        if (
            self.use_amplitude is not True
            and not self.stage_observables
            and hasattr(self.solver, "_solve_fullsum_deferred")
            and state.parallel.group is None
        ):
            t_g = perf_counter()
            if self._fullsum_graph is None:
                from ._fullsum_graph import FullSumStageGraphCache

                self._fullsum_graph = FullSumStageGraphCache()
            captured = self._fullsum_graph.run_dense_stage(
                state=state,
                H=H,
                solver=self.solver,
                propagation=self.propagation,
                keep_metric=keep_metric,
            )
            if captured is not None:
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t_g)
                return captured

        t0 = perf_counter()
        evaluation = state.rayleigh_data(H)
        timings["local_energy"] = timings.get("local_energy", 0.0) + (perf_counter() - t0)

        t1 = perf_counter()
        tangent = FullSumTangentMap(
            state,
            evaluation,
            use_amplitude=self.use_amplitude,
            snapshot_state=keep_metric,
            retain_raw_metric=keep_metric,
        )
        delta_psi = evaluation.applied - evaluation.energy * evaluation.state
        target = (-1j * delta_psi) if self.propagation == "real" else (-delta_psi)
        timings["derivatives"] = timings.get("derivatives", 0.0) + (perf_counter() - t1)

        attempt_state = context.get("attempt_state")
        warm_guess = None
        if isinstance(attempt_state, dict) and "last_velocity" in attempt_state:
            warm_guess = attempt_state["last_velocity"]
        elif "prev_accepted_velocity" in context:
            warm_guess = context["prev_accepted_velocity"]

        problem = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=self.propagation,
            energy=evaluation.energy,
            variance=evaluation.variance,
            metadata={
                "backend": "full_sum",
                "has_node": evaluation.has_node,
                "tangent_mode": tangent.mode,
                "n_parameters": tangent.n_parameters,
                "warm_start_velocity": warm_guess,
            },
        )
        e_imag_t = (
            evaluation.energy.imag
            if evaluation.energy.is_complex()
            else torch.zeros_like(evaluation.energy.real)
        )
        max_w_t = (
            evaluation.state.abs().square().max()
            if len(evaluation.state)
            else evaluation.variance.new_zeros(())
        )

        with tangent.frozen_context():
            t2 = perf_counter()
            if hasattr(self.solver, "_solve_fullsum_deferred"):
                sol, rhs_raw, gv_raw, lin_res_t, info_t = self.solver._solve_fullsum_deferred(
                    problem
                )
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t2)
                proj_res_t = projection_residual_tensor(evaluation.variance, sol, rhs_raw, gv_raw)
                vel_bad_t = ~torch.isfinite(sol).all()
                (
                    info_val,
                    vel_bad_val,
                    lin_res_val,
                    proj_res_val,
                    e_re_val,
                    e_im_val,
                    var_val,
                    max_w_val,
                ) = torch.stack(
                    (
                        info_t.to(torch.float64),
                        vel_bad_t.to(torch.float64),
                        lin_res_t,
                        proj_res_t,
                        evaluation.energy.real,
                        e_imag_t,
                        evaluation.variance.real,
                        max_w_t,
                    )
                ).tolist()
                if int(info_val) != 0:
                    raise NumericalSolverError(f"QGT factorization failed at pivot {int(info_val)}")
                velocity = sol.to(torch.float64)
                solver_iters = 1
                eff_rank = None
                cond_num = None
            else:
                solve_res, rhs_raw = self.solver.solve(problem)
                timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t2)
                gv_raw = tangent.metric_matvec(solve_res.direction)
                proj_res_t = projection_residual_tensor(
                    evaluation.variance, solve_res.direction, rhs_raw, gv_raw
                )
                vel_bad_t = ~torch.isfinite(solve_res.direction).all()
                (
                    vel_bad_val,
                    proj_res_val,
                    e_re_val,
                    e_im_val,
                    var_val,
                    max_w_val,
                ) = torch.stack(
                    (
                        vel_bad_t.to(torch.float64),
                        proj_res_t,
                        evaluation.energy.real,
                        e_imag_t,
                        evaluation.variance.real,
                        max_w_t,
                    )
                ).tolist()
                velocity = solve_res.direction.to(torch.float64)
                lin_res_val = float(solve_res.residual)
                solver_iters = int(solve_res.iterations)
                eff_rank = solve_res.effective_rank
                cond_num = solve_res.condition_number
        # Release materialized Jacobian/design caches immediately; keep budgeted raw G0 if requested.
        tangent.release_caches()

        stage_obs = {}
        if self.stage_observables:
            for name, op in self.stage_observables.items():
                if callable(op) and not hasattr(op, "connections"):
                    stage_obs[name] = op(state)
                else:
                    stage_obs[name] = state.expect(op).item()

        diagnostics = {
            "energy": float(e_re_val),
            "energy_imag": float(e_im_val),
            "variance": float(var_val),
            "projection_residual": float(proj_res_val),
            "linear_residual": float(lin_res_val),
            "solver_iterations": solver_iters,
            "effective_rank": eff_rank,
            "condition_number": cond_num,
            "has_node": evaluation.has_node,
            "tangent_mode": tangent.mode,
            "ess_fraction": 1.0,
            "max_weight": float(max_w_val),
        }
        if isinstance(attempt_state, dict):
            attempt_state["last_velocity"] = velocity.detach()
        return RHSResult(
            velocity=velocity,
            diagnostics=diagnostics,
            raw_metric_matvec=tangent.metric_matvec if keep_metric else None,
            stage_observables=stage_obs if stage_obs else None,
            velocity_finite=not bool(vel_bad_val),
        )

    def _evaluate_mc(self, H, context, timings) -> RHSResult:
        state = self.state
        assert isinstance(state, MCState)
        sampling_policy = self.sampling_policy
        assert sampling_policy is not None
        state.reset(chains=False)
        t0 = perf_counter()
        samples, sample_meta = sampling_policy.stage_samples(
            state, context=context, estimator=self.estimator
        )
        timings["sampling"] = timings.get("sampling", 0.0) + (perf_counter() - t0)

        t1 = perf_counter()
        raw_estimate = state.estimate(H, estimator=self.estimator, samples=samples)
        timings["local_energy"] = timings.get("local_energy", 0.0) + (perf_counter() - t1)

        raw_variance = compute_mc_raw_variance(raw_estimate, state.parallel)
        deriv_estimate = raw_estimate.for_derivatives

        keep_metric = (
            bool(context.get("retain_stage0_metric", False)) and context.get("stage_index", 0) == 0
        )
        t2 = perf_counter()
        tangent = MCTangentMap(
            state,
            raw_estimate,
            deriv_estimate,
            chunk_size=state.chunk_size,
            snapshot_state=keep_metric,
        )
        delta_e = deriv_estimate.centered_values
        sample_target = (-1j * delta_e) if self.propagation == "real" else (-delta_e)
        # Unified Euclidean residual target r = sqrt(W) y (zero-weight safe, matches tangent.jvp/adjoint)
        target = deriv_estimate.weights.sqrt() * sample_target
        timings["derivatives"] = timings.get("derivatives", 0.0) + (perf_counter() - t2)

        attempt_state = context.get("attempt_state")
        warm_guess = None
        if isinstance(attempt_state, dict) and "last_velocity" in attempt_state:
            warm_guess = attempt_state["last_velocity"]
        elif "prev_accepted_velocity" in context:
            warm_guess = context["prev_accepted_velocity"]

        problem = TangentProblem(
            tangent=tangent,
            target=target,
            propagation=self.propagation,
            energy=raw_estimate.mean,
            variance=raw_variance,
            metadata={
                "backend": "mc",
                "sample_meta": sample_meta,
                "n_parameters": tangent.n_parameters,
                "sampler": state.sampler,
                "warm_start_velocity": warm_guess,
            },
        )
        with tangent.frozen_context():
            t3 = perf_counter()
            solve_res, rhs_raw = self.solver.solve(problem)
            timings["solve"] = timings.get("solve", 0.0) + (perf_counter() - t3)

            proj_res = projection_residual(
                raw_variance, solve_res.direction, rhs_raw, tangent.metric_matvec
            )
        # Release materialized QGT/Jacobian/linearization caches immediately after stage solve.
        tangent.release_caches()

        stage_obs = {}
        if self.stage_observables:
            for name, op in self.stage_observables.items():
                if callable(op) and not hasattr(op, "connections"):
                    stage_obs[name] = op(state, samples)
                else:
                    est = state.estimate(op, estimator=self.estimator, samples=samples)
                    stage_obs[name] = est.mean.item()

        local_max_w = (
            raw_estimate.weights.max()
            if len(raw_estimate.weights)
            else raw_estimate.weights.new_zeros(())
        )
        global_max_w = float(state.parallel.max_(local_max_w.clone()).item())
        diagnostics = {
            "energy": float(raw_estimate.mean.real.item()),
            "energy_imag": float(raw_estimate.mean.imag.item())
            if raw_estimate.mean.is_complex()
            else 0.0,
            "variance": float(raw_variance.real.item()),
            "projection_residual": proj_res,
            "sampled_residual": proj_res,
            "linear_residual": float(solve_res.residual),
            "solver_iterations": int(solve_res.iterations),
            "effective_rank": solve_res.effective_rank,
            "condition_number": solve_res.condition_number,
            "ess_fraction": sample_meta.get("ess_fraction", 1.0),
            "max_weight": global_max_w,
        }
        vel_mc = solve_res.direction.to(torch.float64)
        if isinstance(attempt_state, dict):
            attempt_state["last_velocity"] = vel_mc.detach()
        return RHSResult(
            velocity=vel_mc,
            diagnostics=diagnostics,
            raw_metric_matvec=tangent.metric_matvec if keep_metric else None,
            stage_observables=stage_obs if stage_obs else None,
        )
