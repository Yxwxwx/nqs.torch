"""Single-process, stateless SGD trials inside the ExcitedVMC atomic update."""

from __future__ import annotations

from copy import copy
from time import perf_counter

import torch

from nqs_torch._precision.failure import NumericalSolverError
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.estimator._shifted import shifted_rows
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.optimizer.solver import SolveResult, positive_definite, relative_residual
from nqs_torch.sampler import GuidedMixture


class ObservedShift:
    """Save the exact measure used to obtain the direction, including its order."""

    def __init__(self, target: ShiftedTarget):
        self.target = target
        self.residual_channels = target.residual_channels
        self.batch = None
        self.initial = None

    def checkpoint_metadata(self):
        return self.target.checkpoint_metadata()

    def evaluate(self, h, state, *, need_tangent=False):
        value = self.target.evaluate(h, state, need_tangent=need_tangent)
        self.batch = value.measure
        self.initial = value.loss
        return value


def ratios(h, state, target):
    """Leave-block-out quotients under a common IID measure, never reweight the draws."""
    data = shifted_rows(h, state, target.omega, target.eta)
    n = len(data.f)
    if n < 32 or n % 16 or data.batch.counts is not None or data.batch.chain_ids is not None:
        raise ValueError("paired validation requires ordered uncompressed IID blocks")
    num = (data.f.conj() * data.a).real.reshape(16, -1).sum(1)
    den = (data.a.abs().square() + target.eta**2 * data.f.abs().square()).reshape(16, -1).sum(1)
    if (den.sum() - den <= 0).any():
        raise ArithmeticError("unresolved paired block")
    return data.z.real / data.d, (num.sum() - num) / (den.sum() - den)


class MonotoneSGD(torch.optim.SGD):
    """Validation policy for deterministic models with no forward-mutated buffers.

    Only the enclosing atomic driver may call step. Rejected probes never call
    optimizer.step a second time. The trial log survives rollback for accounting.
    """

    def __init__(self, h, state, objective: ObservedShift, lr, *, adaptive=False):
        if state.parallel.size != 1:
            raise ValueError("single-process study only")
        self.iid = isinstance(state.sampling, GuidedMixture)
        if self.iid and state.sampling.mode != "importance":
            raise ValueError("only IID importance sampling supports paired probes")
        if not self.iid and not getattr(state.sampling, "is_exact_sum", False):
            raise ValueError("expected ExactSum or IID importance")
        super().__init__(state.model.parameters(), lr=lr)
        self.h = h
        self.state_ref = state
        self.objective = objective
        self.history = []
        self.adaptive = adaptive
        self.base_lr = lr
        if self.iid and adaptive:
            raise ValueError("adaptive probes require exact sampling")

    @torch.no_grad()
    def step(self, closure=None):
        group = self.param_groups[0]
        if (
            closure is not None
            or group["momentum"]
            or group["weight_decay"]
            or len(self.param_groups) != 1
        ):
            raise ValueError("requires plain SGD")
        params = group["params"]
        base = [p.detach().clone() for p in params]
        target = self.objective.target
        current = self.objective.initial
        if current is None:
            raise RuntimeError("no frozen training measure")
        state = copy(self.state_ref)
        if self.iid:
            state.set_fixed_batch(self.objective.batch)
        old = float(current)
        tol = 64 * torch.finfo(torch.float64).eps * max(1.0, abs(old))
        trials = []
        self.history.append(trials)
        tic = perf_counter()
        paired = None
        if self.iid:
            baseline, paired = ratios(self.h, state, target)
            torch.testing.assert_close(baseline, current, atol=1e-12, rtol=1e-11)
        if self.adaptive:
            # Omega has units 1/E. Far from the target, the final near-pole
            # step is unnecessarily small. Grow only from accepted steps.
            ceiling = max(self.base_lr, 0.18 / max(abs(old), 1e-12))
            growth = 32 if "accepted_lr" not in group else 2
            group["lr"] = min(ceiling, growth * group["lr"])
        super().step()
        delta = [p - b for p, b in zip(params, base, strict=True)]
        for halves in range(13):
            if halves:
                for p, b, dp in zip(params, base, delta, strict=True):
                    p.copy_(b + dp * (0.5**halves))
            se = 0.0
            if paired is None:
                candidate = estimate_shifted_target(
                    self.h, state, omega=target.omega, eta=target.eta
                ).loss
            else:
                loss, blocks = ratios(self.h, state, target)
                diff = blocks - paired
                se = float(((15 / 16) * (diff - diff.mean()).square().sum()).sqrt())
                candidate = float(loss)
            upper = candidate - old + 2.13145 * se
            accepted = upper <= tol
            trials.append(
                dict(
                    before=old,
                    lr=group["lr"] * (0.5**halves),
                    loss=candidate,
                    se=se,
                    upper=upper,
                    halves=halves,
                    accepted=accepted,
                    seconds=perf_counter() - tic,
                )
            )
            if accepted:
                if self.adaptive:
                    group["lr"] *= 0.5**halves
                    group["accepted_lr"] = group["lr"]
                return None
            tic = perf_counter()
        raise ArithmeticError(
            "paired change unresolved" if self.iid else "step rejected after 12 halvings"
        )


def guarded_window(prior, k):
    """Resolve a nearby upper neighbour without shifting closer than the residual scale."""
    levels = prior["levels"]
    gap = prior["gap"]
    distance = gap / 2
    if k + 1 < len(levels):
        above = levels[k + 1] - levels[k]
        distance = min(distance, max(above / 2, 2 * prior["residual_norms"][1]))
    if distance <= 1e-8:
        raise ValueError("unresolved upper cluster")
    return levels[k] - distance, distance


class RefinedMinSR(MinSR):
    """Bounded FP64 residual correction for a small, single-rank explicit design."""

    def solve_target(
        self, qgt, target, *, counts=None, diag_scale=0.0, diag_regularization=None, euclidean=False
    ):
        if diag_scale or diag_regularization is not None:
            raise ValueError("refinement requires scalar regularization")
        if qgt.parallel.size != 1 or not euclidean or qgt.design.dtype != torch.float64:
            raise ValueError("expected single-rank realified FP64 design")
        try:
            return super().solve_target(qgt, target, counts=counts, euclidean=True)
        except NumericalSolverError:
            pass
        x = qgt.design
        if (
            self.memory_budget_bytes == "auto"
            or 24 * (len(x) ** 2 + x.numel()) + 96 * x.shape[1] > self.memory_budget_bytes
        ):
            raise MemoryError("refinement exceeds the explicit design budget")
        rhs = x.T @ target
        gram = x @ x.T
        gram.diagonal().add_(self.diag_shift)
        vector = x.T @ positive_definite(gram, target)
        del gram

        def apply(v):
            return qgt.matvec(v, diag_shift=self.diag_shift)

        # Solve the residual equation with a short CG correction. Check the
        # actual direction each time, independently of the CG recurrence.
        residual = rhs - apply(vector)
        p = residual.clone()
        for i in range(17):
            value = relative_residual(apply, vector, rhs)
            if value <= min(self.tolerance, 1e-6):
                return SolveResult(vector, value, 2 + i, residual_check_reason="primal refinement")
            if i == 16:
                break
            ap = apply(p)
            rr = residual.dot(residual)
            alpha = rr / p.dot(ap)
            vector = vector + alpha * p
            residual = residual - alpha * ap
            p = residual + (residual.dot(residual) / rr) * p
        raise NumericalSolverError("MinSR residual refinement failed")
