"""Bounded CUDA Graph capture for pure-tensor FullSum TDVP stages."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.func import functional_call, jacrev, vmap
from torch.nn.modules import module as nn_module

from nqs_torch._dispatch import use_fullsum_rhs_graph
from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch._wavefunction import check_wavefunction_values
from nqs_torch.vqs._full_sum_operator import apply_csr
from nqs_torch.vqs._full_sum_state import FullSumState

from ._protocols import RHSResult, TDVPContractError


def _has_hooks_or_compiled(model: torch.nn.Module) -> bool:
    if (
        nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks
        or nn_module._global_backward_pre_hooks
    ):
        return True
    for mod in model.modules():
        if (
            mod._forward_hooks
            or mod._forward_pre_hooks
            or mod._backward_hooks
            or mod._backward_pre_hooks
            or mod._compiled_call_impl is not None
        ):
            return True
    return False


def _model_signature(model: torch.nn.Module, device: torch.device):
    if _has_hooks_or_compiled(model):
        return None
    tensors = (*model.parameters(), *model.buffers())
    if any(t.device != device or torch.is_inference(t) for t in tensors):
        return None
    active_flags = tuple(p.requires_grad for p in model.parameters())
    if not any(active_flags):
        return None
    modules_sig = tuple(
        (
            name,
            id(layer),
            type(layer).forward,
            tuple((k, v) for k, v in vars(layer).items() if type(v) in (bool, int, float, str)),
        )
        for name, layer in model.named_modules()
    )
    tensors_sig = tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors)
    return active_flags, modules_sig, tensors_sig


@dataclass
class _FullSumGraphEntry:
    key: tuple
    graph: torch.cuda.CUDAGraph
    out_sol: torch.Tensor
    out_G: torch.Tensor
    out_scalars: torch.Tensor
    estimated_bytes: int


@dataclass
class FullSumStageGraphCache:
    """Bounded LRU CUDA Graph cache for single-rank pure-tensor FullSum Dense TDVP stages."""

    max_entries: int = 2
    entries: OrderedDict = field(default_factory=OrderedDict)
    _pools: dict = field(default_factory=dict)
    captures: int = 0
    replays: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    reserved_growth_bytes: int = 0
    invalidations: dict[str, int] = field(default_factory=dict)
    last_decision: dict[str, Any] | None = None

    def clear(self) -> None:
        self.entries.clear()
        self._pools.clear()
        self.reserved_growth_bytes = 0

    def _note_decline(self, reason: str, **extra) -> None:
        self.invalidations[reason] = self.invalidations.get(reason, 0) + 1
        self.last_decision = {"path": "eager", "reason": reason, **extra}

    def _pool_for(self, stream):
        pool = self._pools.get(stream)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._pools[stream] = pool
        return pool

    def report(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "max_entries": self.max_entries,
            "captures": self.captures,
            "replays": self.replays,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "reserved_growth_bytes": self.reserved_growth_bytes,
            "invalidations": dict(self.invalidations),
            "last_decision": self.last_decision,
        }

    def run_dense_stage(
        self,
        *,
        state: FullSumState,
        H,
        solver,
        propagation: str,
        keep_metric: bool,
    ) -> RHSResult | None:
        model = state.model
        if (
            type(state) is not FullSumState
            or state.parallel.group is not None
            or state.execution != "auto"
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
        ):
            self._note_decline("ineligible_state_or_mode")
            return None

        live_active = tuple(p for p in model.parameters() if p.requires_grad)
        if not live_active:
            return None
        device = live_active[0].device
        if device.type != "cuda" or not use_fullsum_rhs_graph(device):
            self._note_decline("unsupported_device_or_runtime")
            return None

        model_sig = _model_signature(model, device)
        if model_sig is None:
            self._note_decline("ineligible_model_or_hooks")
            return None

        x = state._configurations(device)
        if not len(x):
            self._note_decline("empty_sector")
            return None

        csr, csr_bytes = state._matrix(H, device)
        if not isinstance(csr, torch.Tensor):
            self._note_decline("no_compiled_csr")
            return None

        n_params = sum(p.numel() for p in live_active)
        budget = min(state.memory_budget_bytes, solver.memory_budget_bytes)
        est_bytes = 16 * len(x) * n_params + 24 * n_params * n_params + int(csr_bytes)
        if est_bytes > budget:
            self._note_decline("budget_exceeded", required_bytes=est_bytes, budget_bytes=budget)
            return None

        diag_reg = solver.diag_regularization
        if diag_reg is not None:
            reg_t = torch.as_tensor(diag_reg, dtype=torch.float64, device=device)
            if reg_t.shape != (n_params,):
                self._note_decline("invalid_diag_regularization")
                return None
            reg_sig = (id(reg_t), reg_t.data_ptr(), reg_t.shape, reg_t.dtype, reg_t._version)
        else:
            reg_t = None
            reg_sig = None

        current = torch.cuda.current_stream(device)
        key = (
            current,
            id(model),
            model_sig,
            id(x),
            x.data_ptr(),
            tuple(x.shape),
            state.chunk_size,
            id(csr),
            csr.crow_indices().data_ptr(),
            csr.col_indices().data_ptr(),
            csr.values().data_ptr(),
            getattr(H, "revision", None),
            propagation,
            float(solver.diag_shift),
            float(solver.diag_scale),
            reg_sig,
        )

        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            names = tuple(k for k, p in model.named_parameters() if p.requires_grad)
            live_detached = tuple(p.detach() for p in live_active)
            chunk_size = state.chunk_size
            shift = float(solver.diag_shift)
            scale_diag = float(solver.diag_scale)
            is_real_prop = propagation == "real"

            def single(p_tuple, state_row):
                sd = dict(zip(names, p_tuple, strict=True))
                val = functional_call(model, sd, (state_row[None],))[0]
                if val.is_complex():
                    return torch.stack((val.real, val.imag))
                return torch.stack((val, torch.zeros_like(val)))

            differentials = vmap(jacrev(single), in_dims=(None, 0))

            def stage_kernel():
                sd = dict(zip(names, live_detached, strict=True))
                if len(x) <= chunk_size:
                    logs = check_wavefunction_values(functional_call(model, sd, (x,)), x)
                else:
                    logs = torch.cat(
                        [
                            check_wavefunction_values(functional_call(model, sd, (b,)), b)
                            for b in x.split(chunk_size)
                        ]
                    )
                logs = logs.to(torch.complex128 if logs.is_complex() else torch.float64)
                nonzero = logs.real != -torch.inf
                bad_real = logs.real.isnan() | logs.real.isposinf()
                if logs.is_complex():
                    bad_imag = ~logs.imag.isfinite() & nonzero
                    bad = (bad_real | bad_imag).any()
                    safe_imag = torch.where(nonzero, logs.imag, torch.zeros_like(logs.imag))
                    safe_logs = torch.complex(logs.real, safe_imag)
                else:
                    bad = bad_real.any()
                    safe_logs = logs
                has_node = (~nonzero).any()
                scale = logs.real.max()
                scale_bad = ~scale.isfinite()
                amp = (safe_logs - scale).exp()
                applied = apply_csr(csr, amp)
                norm = amp.abs().square().sum()
                energy = torch.vdot(amp.to(applied.dtype), applied) / norm.real
                inv_sqrt = norm.real.rsqrt()
                z = (amp * inv_sqrt).to(torch.complex128)
                hz = (applied * inv_sqrt).to(torch.complex128)
                delta = hz - energy * z
                var = delta.abs().square().sum().real
                weights = z.abs().square()

                if len(x) <= chunk_size:
                    comps = differentials(live_detached, x)
                    jac_re = torch.cat(
                        [
                            r.reshape(len(x), 2, p.numel())[:, 0]
                            for r, p in zip(comps, live_detached, strict=True)
                        ],
                        dim=1,
                    )
                    jac_im = torch.cat(
                        [
                            r.reshape(len(x), 2, p.numel())[:, 1]
                            for r, p in zip(comps, live_detached, strict=True)
                        ],
                        dim=1,
                    )
                    log_jac = torch.complex(jac_re, jac_im)
                else:
                    log_jac = torch.empty((len(x), n_params), device=device, dtype=torch.complex128)
                    for start in range(0, len(x), chunk_size):
                        st_chunk = x[start : start + chunk_size]
                        comps = differentials(live_detached, st_chunk)
                        rows = log_jac[start : start + len(st_chunk)]
                        offset = 0
                        for res, p in zip(comps, live_detached, strict=True):
                            sh = res.reshape(len(st_chunk), 2, p.numel())
                            rows[:, offset : offset + p.numel()] = torch.complex(sh[:, 0], sh[:, 1])
                            offset += p.numel()

                mean = (weights[:, None] * log_jac).sum(0)
                A = (log_jac - mean[None, :]) * z[:, None]
                X = torch.cat((A.real, A.imag), dim=0)
                G = X.T @ X
                target = (-1j * delta) if is_real_prop else (-delta)
                q = torch.cat((target.real, target.imag), dim=0)
                rhs = X.T @ q

                G_reg = G.clone()
                if scale_diag == 0.0 and reg_t is None:
                    G_reg.diagonal().add_(shift)
                    reg_bad = norm.new_zeros((), dtype=torch.bool)
                    reg_vec = None
                else:
                    reg_vec = torch.full((n_params,), shift, dtype=torch.float64, device=device)
                    if scale_diag > 0.0:
                        reg_vec.add_(G.diagonal(), alpha=scale_diag)
                    if reg_t is not None:
                        reg_bad = (~torch.isfinite(reg_t) | (reg_t < 0)).any()
                        reg_vec.add_(reg_t)
                    else:
                        reg_bad = norm.new_zeros((), dtype=torch.bool)
                    reg_bad = reg_bad | (~(reg_vec > 0).all())
                    G_reg.diagonal().add_(reg_vec)

                factor, info = torch.linalg.cholesky_ex(G_reg)
                sol = torch.cholesky_solve(rhs[:, None], factor)[:, 0]
                gv = G @ sol
                gv_reg = (gv + shift * sol) if reg_vec is None else (gv + reg_vec * sol)
                rhs_norm = rhs.norm()
                lin_res = (gv_reg - rhs).norm() / torch.where(rhs_norm == 0, 1.0, rhs_norm)
                quad = sol.dot(gv)
                lin = sol.dot(rhs)
                r2 = var + quad - 2.0 * lin
                tol_floor = -1e-10 * torch.maximum(
                    torch.ones_like(var), torch.maximum(var.abs(), quad.abs())
                )
                r2 = torch.where((r2 < 0.0) & (r2 > tol_floor), torch.zeros_like(r2), r2)
                proj_res = r2.clamp_min(0.0).sqrt()
                max_w = weights.max()
                vel_bad = ~torch.isfinite(sol).all()
                e_imag = energy.imag if energy.is_complex() else torch.zeros_like(energy.real)
                scalars = torch.stack(
                    (
                        bad.to(torch.float64),
                        has_node.to(torch.float64),
                        scale_bad.to(torch.float64),
                        reg_bad.to(torch.float64),
                        info.to(torch.float64),
                        vel_bad.to(torch.float64),
                        lin_res,
                        proj_res,
                        energy.real,
                        e_imag,
                        var,
                        max_w,
                    )
                )
                return sol, G, scalars

            # Warmup on side stream and verify fixed-operator contract (no param/buffer mutation).
            all_tensors = (*model.parameters(), *model.buffers())
            before_versions = tuple(t._version for t in all_tensors)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(current)
            try:
                with torch.enable_grad(), torch.cuda.stream(side):
                    warm_sol, _, warm_sc = stage_kernel()
                current.wait_stream(side)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                self._note_decline("warmup_failed", error=str(exc))
                return None

            after_versions = tuple(t._version for t in all_tensors)
            if after_versions != before_versions:
                self._note_decline("stateful_forward_mutation")
                return None

            w_bad, w_node, w_scale_bad, w_reg_bad, w_info = warm_sc[:5].tolist()
            if w_bad or w_node or w_scale_bad or w_reg_bad or int(w_info) != 0:
                self._note_decline("warmup_nonstandard_state")
                return None

            while len(self.entries) >= self.max_entries:
                self.entries.popitem(last=False)
                self.evictions += 1

            before_res = torch.cuda.memory_reserved(device)
            graph = torch.cuda.CUDAGraph()
            pool = self._pool_for(current)
            try:
                with (
                    torch.enable_grad(),
                    torch.cuda.device(device),
                    torch.cuda.graph(
                        graph, pool=pool, stream=side, capture_error_mode="thread_local"
                    ),
                ):
                    out_sol, out_G, out_scalars = stage_kernel()
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                self._note_decline("capture_failed", error=str(exc))
                return None
            after_res = torch.cuda.memory_reserved(device)
            self.reserved_growth_bytes += max(0, after_res - before_res)

            entry = _FullSumGraphEntry(
                key=key,
                graph=graph,
                out_sol=out_sol,
                out_G=out_G,
                out_scalars=out_scalars,
                estimated_bytes=est_bytes,
            )
            self.entries[key] = entry
            self.captures += 1
        else:
            self.hits += 1
            self.entries.move_to_end(key)

        entry.graph.replay()
        self.replays += 1
        (
            bad_f,
            has_node_f,
            scale_bad_f,
            reg_bad_f,
            info_f,
            vel_bad_f,
            lin_res_f,
            proj_res_f,
            e_re_f,
            e_im_f,
            var_f,
            max_w_f,
        ) = entry.out_scalars.tolist()

        if bad_f or has_node_f or scale_bad_f:
            # Delegate nodes or nonfinite wavefunctions to exact eager / model.amplitude handling.
            self._note_decline("runtime_node_or_nonfinite")
            return None
        if reg_bad_f:
            raise TDVPContractError(
                "Dense Cholesky solver requires strictly positive diagonal regularization"
            )
        if int(info_f) != 0:
            raise NumericalSolverError(f"QGT factorization failed at pivot {int(info_f)}")

        self.last_decision = {
            "path": "fullsum_dense_cuda_graph",
            "chunk_size": state.chunk_size,
            "n_states": len(x),
            "n_parameters": n_params,
        }

        raw_metric_fn = None
        if keep_metric:
            g0 = entry.out_G.detach().clone()

            def raw_metric_fn(v: torch.Tensor, _g0: torch.Tensor = g0) -> torch.Tensor:
                return _g0 @ v

        diagnostics = {
            "energy": float(e_re_f),
            "energy_imag": float(e_im_f),
            "variance": float(var_f),
            "projection_residual": float(proj_res_f),
            "linear_residual": float(lin_res_f),
            "solver_iterations": 1,
            "effective_rank": None,
            "condition_number": None,
            "has_node": False,
            "tangent_mode": "log",
            "ess_fraction": 1.0,
            "max_weight": float(max_w_f),
        }
        return RHSResult(
            velocity=entry.out_sol.detach().clone().to(torch.float64),
            diagnostics=diagnostics,
            raw_metric_matvec=raw_metric_fn,
            stage_observables=None,
            velocity_finite=not bool(vel_bad_f),
        )
