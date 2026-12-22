"""Single-state continuation with exact-neighbor certification and trial rollback."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import torch

from nqs_torch.estimator._conditional import conditional_forms
from nqs_torch.estimator._product_forms import joint_forms, pool_forms, row_action
from nqs_torch.estimator._product_guard import observe, residual_pilot, weighted_distance
from nqs_torch.gradient._product_fit import retract
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler._marginal import spectator_guide
from nqs_torch.sampler.vibronic import PilotMixture
from nqs_torch.vqs import MultiState

from ._ipi_transport import IPIResult


def _signature(*objects):
    digest = sha256()
    for obj in objects:
        digest.update(type(obj).__qualname__.encode())
        for name, value in sorted(vars(obj).items()):
            if name.startswith("_") or name == "training":
                continue
            digest.update(name.encode())
            if isinstance(value, torch.Tensor):
                digest.update(str((value.shape, value.dtype)).encode())
                digest.update(value.detach().contiguous().cpu().numpy().tobytes())
            elif isinstance(value, (float, int, bool, str, type(None))):
                digest.update(repr(value).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class VibronicPath:
    """Bind the physical endpoint and a fingerprint for a linear coupling path."""

    final: Any
    tag: str = ""

    @property
    def fingerprint(self):
        return _signature(self.final) + self.tag

    def driver(self, model, sampling, *, solver=None):
        """Compose one state and a signed projected solve. No extra optimizer update."""
        from ._excited_vmc import ExcitedVMC

        state = MultiState(
            self.final.space,
            model=model,
            sampling=sampling,
            n_samples=sampling.count,
            seed=sampling.seed,
        )
        return ExcitedVMC(
            self.final,
            state=state,
            objective=BlockIPI(),
            optimizer=torch.optim.SGD(model.parameters(), lr=1.0),
            preconditioner=IPISolver(rcond=1.0e-9) if solver is None else solver,
        )


@dataclass(frozen=True)
class ProductPolicy:
    """Optionally sum one zero-based vibrational mode in the joint projected solve."""

    tolerance: float
    backend: str = "joint"
    increment: float = 1 / 32
    max_segments: int = 180
    corrections: int = 12
    minimum_ess: int = 32
    width: int | None = None
    sum_mode: int | None = None

    def __post_init__(self):
        if self.sum_mode is not None and (
            self.backend != "joint" or type(self.sum_mode) is not int or self.sum_mode < 0
        ):
            raise ValueError("sum_mode requires a nonnegative mode index and the joint backend")
        if (
            self.backend not in ("joint", "pools")
            or not 0 < self.tolerance < 1
            or not 0 < self.increment <= 1
        ):
            raise ValueError("invalid product policy")
        if (self.width is not None and self.width < 1) or min(
            self.max_segments, self.corrections, self.minimum_ess
        ) < 1:
            raise ValueError("positive work limits required")


class Rejected(ArithmeticError):
    pass


def _solve(op, chart, panels, tau, backend, sum_mode=None):
    if sum_mode is not None:
        # A pilot may have selected several occupations of the same spectator.
        # Marginalize the actual proposal, then restore it for fitting and approval.
        guide = panels.vibration
        try:
            panels.vibration = spectator_guide(guide, sum_mode)
            rows, log_prob = panels.joint()
        finally:
            panels.vibration = guide
        site = rows.shape[1] - op.modes + sum_mode
        return conditional_forms(
            lambda x: row_action(op, x, chart, tau), rows, log_prob, site, op.levels, chunk=128
        )
    if backend == "joint":
        return joint_forms(op, chart, *panels.joint(), tau=tau)
    return pool_forms(op, chart.left, chart.right, chart.mix, *panels.pools(), tau=tau)


def _advance(driver, tau, policy, events, deadline):
    op = driver.H
    model = driver.state.model.state_view(0)
    panels = driver.state.sampling
    old = model.theta.detach().clone()

    def acceptable(info):
        return (
            info["upper"] <= policy.tolerance
            and info["norm_ess"] >= policy.minimum_ess
            and (info["residual_ess"] >= policy.minimum_ess or info["upper"] < 1.0e-11)
        )

    for it in range(policy.corrections):
        if perf_counter() > deadline:
            raise TimeoutError("deadline")
        event: dict[str, Any] = dict(tau=tau, it=it, cursor=panels.cursor)
        events.append(event)
        e, v = panels.electronic, panels.vibration
        rows, mass, chart = residual_pilot(op, model, tau, panels, width=policy.width)
        event["directions"] = chart.indices.tolist()
        event["pilot_mass"] = float(mass.mean())
        event["pilot_rows"] = len(rows)
        try:
            if mass.sum() > 1.0e-24:
                split = model.n_electronic
                if e is not None:
                    panels.electronic = PilotMixture(e, rows[:, :split], mass)
                panels.vibration = PilotMixture(v, rows[:, split:], mass)
            s, k = _solve(op, chart, panels, tau, policy.backend, policy.sum_mode)
            step = driver.preconditioner.solve_moments(s, k)
            event.update(
                rank=len(step.spectrum),
                negative=int((step.spectrum < 0).sum()),
                energy=float(step.energy),
                skew=float(step.skew),
                defect=float(step.defect),
                norm=float(step.coefficients.norm()),
            )
            coeff = step.target()
            event["tangent_norm"] = float(coeff[1:].norm())
            event["base_coefficient"] = float(coeff[0])
            fit, test = panels.joint(), panels.joint()
            err, size = retract(model, chart, coeff, fit, test)
            event.update(
                fit=err,
                realized_target_distance=size,
                parameter_step=float((model.theta - chart.theta).norm()),
            )
            if not isfinite(err) or not isfinite(size) or err > 0.10:
                raise Rejected("retraction_limited")
            check = observe(op, model, tau, panels)
            event["screen"] = check
            if acceptable(check):
                # Approval includes two untouched batches and a third for overlap.
                final = observe(op, model, tau, panels)
                _, overlap = weighted_distance(model, old, model.theta, panels)
                event.update(approval=final, overlap=overlap)
                if not overlap >= 0.9:
                    raise Rejected("transport_limited")
                if acceptable(final):
                    return final
        finally:
            panels.electronic = e
            panels.vibration = v
    raise Rejected("residual_unresolved")


@torch.no_grad()
def product_transport(
    driver,
    *,
    path,
    target,
    policy,
    checkpoint,
    max_seconds,
    resume,
    max_attempts,
    callback,
    initial_seconds,
):
    if (
        not isinstance(driver.objective, BlockIPI)
        or driver.objective.shift != "ritz"
        or not driver.atomic_step
        or driver.max_retries
        or any(g["lr"] != 1 for g in driver.optimizer.param_groups)
    ):
        raise ValueError("product transport requires atomic Ritz IPI with unit SGD")
    driver._validate_pair()
    if driver.state.n_states != 1 or len(target) != 1 or driver.state.parallel.size != 1:
        raise ValueError("single-state product transport requires one target and a single process")
    if not isinstance(target[0], int) or target[0] < 0:
        raise ValueError("expected a nonnegative branch label")
    model = driver.state.model.state_view(0)
    panels = driver.state.sampling
    if driver.H is not path.final or not isinstance(path.fingerprint, str) or not path.fingerprint:
        raise ValueError("expected a bound path with a stable fingerprint")
    if (
        not isfinite(initial_seconds)
        or not isfinite(max_seconds)
        or initial_seconds < 0
        or max_seconds <= 0
        or (max_attempts is not None and max_attempts <= 0)
    ):
        raise ValueError("invalid runtime limit")
    if resume and checkpoint is None:
        raise ValueError("resume requires a product transport checkpoint")
    if panels.count < 8 or panels.count % 8 or driver.state.n_samples != panels.count:
        raise ValueError("sample count must match the state and support eight equal groups")
    if policy.backend == "pools" and panels.electronic is None:
        raise ValueError("factor pools require separate electronic and vibrational proposals")
    if policy.sum_mode is not None:
        if getattr(driver.H, "total", None) is not None:
            raise ValueError("sum_mode requires independent local cutoffs")
        if policy.sum_mode >= driver.H.modes or panels.vibration.tables.shape[1:] != (
            driver.H.modes,
            driver.H.levels,
        ):
            raise ValueError("sum_mode or proposal does not match the oscillator layout")
    start = perf_counter()
    # Preserve the original configuration for version 3 checkpoints.
    settings = asdict(policy)
    if policy.sum_mode is None:
        settings.pop("sum_mode")
    config = dict(
        version=3,
        model=_signature(*model.modules()),
        buffers=_signature(SimpleNamespace(**dict(model.named_buffers()))),
        solver=driver.preconditioner.checkpoint_metadata(),
        anchor_tangent=model.anchor_tangent,
        guide=_signature(panels.electronic, panels.vibration)
        if panels.electronic is not None
        else _signature(panels.vibration),
        path=path.fingerprint,
        target=target,
        policy=settings,
        seed=panels.seed,
        count=panels.count,
        device=str(model.theta.device),
        linear=model.linear,
        rank=len(model.theta) + 1,
    )
    stats = {}
    tau = 0.0
    delta = policy.increment
    attempts = accepted = 0
    elapsed = initial_seconds
    if resume:
        saved = torch.load(checkpoint, weights_only=True, map_location=model.theta.device)
        if saved["config"] != config:
            raise ValueError("product transport checkpoint mismatch")
        model.load_state_dict(saved["model"])
        panels.cursor = saved["cursor"]
        tau, delta, attempts, accepted, stats = saved["progress"]
        driver.iteration = attempts
        elapsed += saved["elapsed"]
    else:
        stats = observe(driver.H, model, 0.0, panels)
        if not (stats["upper"] <= policy.tolerance and stats["norm_ess"] >= policy.minimum_ess):
            raise ArithmeticError("anchor_unresolved")
    stop = attempts + max_attempts if max_attempts else policy.max_segments
    deadline = start + max_seconds - elapsed
    reason = "budget"

    def save():
        if checkpoint is not None:
            destination = Path(checkpoint)
            tmp = destination.with_name(destination.name + ".tmp")
            torch.save(
                dict(
                    model=model.state_dict(),
                    config=config,
                    cursor=panels.cursor,
                    progress=(tau, delta, attempts, accepted, stats),
                    elapsed=elapsed + perf_counter() - start,
                ),
                tmp,
            )
            os.replace(tmp, destination)

    save()
    while attempts < min(stop, policy.max_segments) and tau < 1.0 and delta >= 1 / 32768:
        if perf_counter() >= deadline:
            reason = "timeout"
            break
        base = model.theta.clone()
        end = min(tau + delta, 1.0)
        mid = (tau + end) / 2
        attempts += 1
        event = dict(
            attempt=attempts, start=tau, end=end, cursor=panels.cursor, accepted=False, events=[]
        )
        tick = perf_counter()
        try:
            _advance(driver, end, policy, event["events"], deadline)
            coarse = model.theta.clone()
            model.theta.copy_(base)
            _advance(driver, mid, policy, event["events"], deadline)
            midpoint = model.theta.clone()
            final = _advance(driver, end, policy, event["events"], deadline)
            distance, _ = weighted_distance(model, coarse, model.theta, panels)
            _, overlap = weighted_distance(model, base, model.theta, panels)
            event.update(distance=distance, overlap=overlap)
            if not (distance <= 0.01 and overlap >= 0.9):
                raise Rejected("coarse_fine_mismatch")
            if perf_counter() > deadline:
                raise TimeoutError("deadline")
            tau = end
            stats = final
            accepted += 1
            reason = "budget"
            event.update(
                accepted=True, midpoint=midpoint.cpu().tolist(), params=model.theta.cpu().tolist()
            )
            delta = min(0.125, delta * 2)
        except (ArithmeticError, TimeoutError) as exc:
            model.theta.copy_(base)
            reason = "timeout" if isinstance(exc, TimeoutError) else str(exc)
            event["reason"] = reason
            if reason != "timeout":
                delta *= 0.5
        except BaseException:
            model.theta.copy_(base)
            raise
        event.update(seconds=perf_counter() - tick, next_cursor=panels.cursor)
        driver.iteration = attempts
        save()
        if callback is not None:
            callback(event)
        if reason == "timeout":
            break
    status = "candidate" if tau == 1.0 else "incomplete"
    if tau == 1.0:
        reason = "requires_independent_judge"
    elif attempts == stop and stop < policy.max_segments:
        reason = "paused"
    return IPIResult(
        status,
        reason,
        tuple(target),
        tau,
        attempts,
        accepted,
        elapsed + perf_counter() - start,
        stats,
        None,
        model,
        dict(cursor=panels.cursor),
    )
