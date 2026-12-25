"""Two regularized SR solves with Adam moments of the first direction."""

from dataclasses import asdict, replace
from math import isfinite

import torch

from nqs_torch._precision.failure import NumericalSolverError, before_collective
from nqs_torch.gradient._log_derivatives import flatten, unflatten

from . import QGT, SR, MinSR, _derivatives, _require_workspace
from .solver import SolveResult


class AdamSR(torch.optim.Optimizer):
    """Real single-state AdamSR. Pass the same object as optimizer and preconditioner."""

    def __init__(
        self,
        params,
        *,
        lr=1.0,
        betas=(0.95, 0.995),
        eps=1e-8,
        max_norm=1.0,
        norm_decay_steps=None,
        norm_delay=0,
        vanilla=None,
        correction=None,
        rhs_scale=2.0,
    ):
        self.vanilla = MinSR(1e-3) if vanilla is None else vanilla
        self.correction = MinSR(0.1, damping_mode="relative") if correction is None else correction
        self.rhs_scale = rhs_scale
        for solver in (self.vanilla, self.correction):
            if (
                not isinstance(solver, (SR, MinSR))
                or solver.phase_scale != 1
                or solver.memory_budget_bytes == "auto"
            ):
                raise ValueError(
                    "AdamSR requires SR or MinSR with explicit memory budgets and phase_scale=1"
                )
        if getattr(self.vanilla, "layer_groups", None) != getattr(
            self.correction, "layer_groups", None
        ):
            raise ValueError("AdamSR solvers require identical layer_groups")
        if not isfinite(rhs_scale) or rhs_scale <= 0:
            raise ValueError("rhs_scale must be positive and finite")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                max_norm=max_norm,
                norm_decay_steps=norm_decay_steps,
                norm_delay=norm_delay,
                update_step=0,
            ),
        )
        self._params = tuple(p for p in self.param_groups[0]["params"] if p.requires_grad)
        if not self._params or any(
            not p.is_floating_point()
            or p.device != self._params[0].device
            or p.dtype != self._params[0].dtype
            for p in self._params
        ):
            raise ValueError(
                "AdamSR requires trainable real parameters with common dtype and device"
            )
        self._pending = None
        self._validate()

    def add_param_group(self, param_group):
        if self.param_groups:
            raise ValueError("AdamSR requires one parameter group")
        super().add_param_group(param_group)

    def _validate(self):
        g = self.param_groups[0]
        if not isfinite(g["lr"]) or g["lr"] < 0:
            raise ValueError("AdamSR requires a finite nonnegative lr")
        if len(g["betas"]) != 2 or any(not 0 <= b < 1 for b in g["betas"]):
            raise ValueError("invalid AdamSR betas")
        for key in ("eps", "max_norm", "norm_decay_steps"):
            if key == "norm_decay_steps" and g[key] is None:
                continue
            if not isfinite(g[key]) or g[key] <= 0:
                raise ValueError(f"invalid AdamSR {key}")
        for key in ("norm_delay", "update_step"):
            if type(g[key]) is not int or g[key] < 0:
                raise ValueError(f"invalid AdamSR {key}")

    def checkpoint_metadata(self):
        return dict(
            rhs_scale=self.rhs_scale,
            **{
                name: (type(s).__name__, asdict(s))
                for name, s in (("vanilla", self.vanilla), ("correction", self.correction))
            },
        )

    def zero_grad(self, set_to_none=True):
        self._pending = None
        super().zero_grad(set_to_none=set_to_none)

    def load_state_dict(self, state_dict):
        self._pending = None
        super().load_state_dict(state_dict)
        self._validate()
        if self.param_groups[0]["update_step"]:
            for p in self._params:
                for key in ("exp_avg", "exp_avg_sq"):
                    v = self.state.get(p, {}).get(key)
                    if (
                        v is None
                        or v.shape != p.shape
                        or not v.isfinite().all()
                        or (key == "exp_avg_sq" and (v < 0).any())
                    ):
                        raise ValueError("invalid AdamSR moment checkpoint")

    def _solve(self, solver, qgt, target, correction=None):
        x = qgt.design
        budget = solver.memory_budget_bytes - 8 * (x.numel() + 16 * x.shape[1] + 6 * len(x))
        if qgt.parallel.group is not None:
            budget = -int(qgt.parallel.max_(x.new_tensor(-budget, dtype=torch.int64)))
        _require_workspace(0, budget, x.device, qgt.parallel)
        if getattr(solver, "layer_groups", None) is not None:
            rhs = qgt.rhs_euclidean(target) if correction is None else x.new_empty(x.shape[1])
            return solver._solve_groups(
                qgt,
                tuple(p.numel() for p in self._params),
                len(x),
                rhs,
                target,
                budget,
                correction=correction,
            )
        if correction is not None:
            mhat, scale = correction
            target = target - x @ mhat
            qgt = QGT.from_design(x * scale, parallel=qgt.parallel, complex_rows=False)
        if isinstance(solver, MinSR):
            return replace(solver, memory_budget_bytes=budget).solve_target(
                qgt, target, euclidean=True
            )
        if solver.solver == "lsmr":
            return solver._least_squares(qgt, target, budget, solver._shift(qgt))
        _require_workspace(24 * x.shape[1] ** 2 + x.numel() * 8, budget, x.device, qgt.parallel)
        return qgt.solve(
            qgt.rhs_euclidean(target), diag_shift=solver._shift(qgt), memory_budget_bytes=budget
        )

    def _moments(self, direction):
        g = self.param_groups[0]
        a, b = g["betas"]
        step = g["update_step"] + 1
        proposed = {}
        means = []
        scales = []
        for p, d in zip(self._params, unflatten(direction, self._params), strict=True):
            old = self.state.get(p, {})
            m = (1 - a) * d + a * old.get("exp_avg", 0.0)
            v = (1 - b) * d.square() + b * old.get("exp_avg_sq", 0.0)
            proposed[p] = dict(exp_avg=m, exp_avg_sq=v)
            means.append(m / (1 - a**step))
            scales.append(((v / (1 - b**step)).sqrt().sqrt() + g["eps"]).reciprocal())
        mean, scale = flatten(means).double(), flatten(scales).double()
        if not (mean.isfinite() & scale.isfinite() & (scale > 0)).all():
            raise NumericalSolverError("invalid AdamSR moments")
        return proposed, mean, scale

    @torch.no_grad()
    def direction(self, model, estimate, gradient, *, chunk_size, parallel):
        self._pending = None
        self._validate()
        if tuple(id(p) for p in model.parameters() if p.requires_grad) != tuple(
            map(id, self._params)
        ):
            raise ValueError("AdamSR trainable parameter order differs from model")
        derivatives = _derivatives(model, estimate, chunk_size)
        weights = estimate.weights
        energy = estimate.centered_values
        budget = min(self.vanilla.memory_budget_bytes, self.correction.memory_budget_bytes)
        _require_workspace(
            64 * len(weights) * derivatives.n_parameters + 128 * derivatives.n_parameters,
            budget,
            weights.device,
            parallel,
        )
        jac = before_collective(derivatives.jacobian)
        complex_input = jac.imag.any()
        if energy.is_complex():
            complex_input |= energy.imag.any()
        if parallel.max_(complex_input.int()):
            raise ValueError("AdamSR requires real log derivatives and energies")
        qgt = QGT(jac.real, weights, parallel=parallel)
        del jac
        target = qgt.realify(self.rhs_scale * energy.real)
        first = self._solve(self.vanilla, qgt, target)
        proposed, mean, scale = before_collective(self._moments, first.direction)
        second = self._solve(self.correction, qgt, target, (mean, scale))
        direction = mean + scale * second.direction
        if not direction.isfinite().all():
            raise NumericalSolverError("nonfinite AdamSR direction")
        self._pending = (proposed, tuple(p._version for p in self._params), direction.clone())
        return SolveResult(
            direction, max(first.residual, second.residual), first.iterations + second.iterations
        )

    @torch.no_grad()
    def step(self, closure=None):
        pending, self._pending = self._pending, None
        if pending is None or closure is not None:
            raise RuntimeError("AdamSR.step requires a fresh solve and no closure")
        proposed, updates = before_collective(self._prepare_update, pending)
        for p, value in zip(self._params, updates, strict=True):
            p.copy_(value)
            self.state[p].update(proposed[p])
        self.param_groups[0]["update_step"] += 1

    def _prepare_update(self, pending):
        proposed, versions, direction = pending
        self._validate()
        g = self.param_groups[0]
        grads, checks = [], []
        for p, version, expected in zip(
            self._params, versions, unflatten(direction, self._params), strict=True
        ):
            if p._version != version or p.grad is None:
                raise RuntimeError("stale AdamSR direction")
            checks.append((p.grad == expected).all())
            grads.append(p.grad)
        if not torch.stack(checks).all():
            raise RuntimeError("stale AdamSR direction")
        norm = float(torch.stack([v.norm() for v in grads]).norm())
        if not isfinite(norm):
            raise NumericalSolverError("nonfinite AdamSR update norm")
        step = g["update_step"] + 1
        bound = g["max_norm"]
        if g["norm_decay_steps"] is not None:
            bound /= 1 + max(step - g["norm_delay"], 0) / g["norm_decay_steps"]
        rate = g["lr"] * (bound / norm if norm > bound else 1.0)
        updates = [p.add(v, alpha=-rate) for p, v in zip(self._params, grads, strict=True)]
        if not torch.stack([p.isfinite().all() for p in updates]).all():
            raise NumericalSolverError("nonfinite AdamSR parameters")
        return proposed, updates
