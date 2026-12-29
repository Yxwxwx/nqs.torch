"""Unified explicit Runge-Kutta engine, tableaus, and adaptive step controllers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Any, Callable, Literal

import torch

from nqs_torch.distributed import SampleParallel

from ._protocols import EvolutionRHS, StepRejectedError


@dataclass(frozen=True)
class RKTableau:
    """Explicit Runge-Kutta Butcher tableau with optional embedded error weights."""

    name: str
    c: tuple[float, ...]
    a: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    order: int
    b_low: tuple[float, ...] | None = None
    err_order: int | None = None
    is_fsal: bool = False

    @property
    def stages(self) -> int:
        return len(self.c)

    @property
    def is_embedded(self) -> bool:
        return self.b_low is not None and self.err_order is not None


EULER_TABLEAU = RKTableau(
    name="euler",
    c=(0.0,),
    a=((),),
    b=(1.0,),
    order=1,
)

HEUN_TABLEAU = RKTableau(
    name="heun",
    c=(0.0, 1.0),
    a=((), (1.0,)),
    b=(0.5, 0.5),
    order=2,
)

RK4_TABLEAU = RKTableau(
    name="rk4",
    c=(0.0, 0.5, 0.5, 1.0),
    a=(
        (),
        (0.5,),
        (0.0, 0.5),
        (0.0, 0.0, 1.0),
    ),
    b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
    order=4,
)

# Bogacki-Shampine 3(2) pair (matches SciPy RK23 / NetKet RK23)
RK23_TABLEAU = RKTableau(
    name="rk23_bogacki_shampine",
    c=(0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0),
    a=(
        (),
        (1.0 / 2.0,),
        (0.0, 3.0 / 4.0),
        (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0),
    ),
    b=(2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0),
    order=3,
    b_low=(7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0),
    err_order=3,
    is_fsal=True,
)

# Dormand-Prince 5(4) pair (matches SciPy RK45 / jVMC 2.0 RK45)
RK45_TABLEAU = RKTableau(
    name="rk45_dormand_prince",
    c=(0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0),
    a=(
        (),
        (1.0 / 5.0,),
        (3.0 / 40.0, 9.0 / 40.0),
        (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
        (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
        (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
        (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0),
    ),
    b=(35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0),
    order=5,
    b_low=(
        5179.0 / 57600.0,
        0.0,
        7571.0 / 16695.0,
        393.0 / 640.0,
        -92097.0 / 339200.0,
        187.0 / 2100.0,
        1.0 / 40.0,
    ),
    err_order=5,
    is_fsal=True,
)


def phase_aligned_ray_distance(
    z_a: torch.Tensor, z_b: torch.Tensor, parallel: SampleParallel
) -> float:
    """Compute min_phi ||z_a - e^{i phi} z_b||_2 without catastrophic cancellation."""
    za = z_a.to(torch.complex128)
    zb = z_b.to(torch.complex128)
    overlap = parallel.sum_(torch.vdot(za, zb))
    mag = overlap.abs()
    # Avoid a device synchronization to handle orthogonal states.
    phase = torch.where(mag > 0, overlap.conj(), 1) / torch.where(mag > 0, mag, 1)
    diff = za - phase * zb
    dist_sq = parallel.sum_(diff.abs().square().sum()).real
    return float(dist_sq.clamp_min(0.0).sqrt().item())


def _validate_velocity(velocity: Any, expected: torch.Tensor, stage: int) -> torch.Tensor:
    """Validate RHS velocity shape, real floating dtype, and device before RK updates."""
    if not isinstance(velocity, torch.Tensor):
        raise TypeError(
            f"RHS velocity at stage {stage} must be a torch.Tensor, got {type(velocity).__name__}"
        )
    if velocity.shape != expected.shape:
        raise ValueError(
            f"RHS velocity at stage {stage} has shape {tuple(velocity.shape)}; "
            f"expected {tuple(expected.shape)}"
        )
    if velocity.device != expected.device:
        raise ValueError(
            f"RHS velocity at stage {stage} is on device {velocity.device}; "
            f"expected {expected.device}"
        )
    if not velocity.is_floating_point() or velocity.dtype != expected.dtype:
        raise TypeError(
            f"RHS velocity at stage {stage} must have real dtype {expected.dtype}, "
            f"got {velocity.dtype}"
        )
    return velocity


@dataclass(frozen=True)
class RKAttemptResult:
    """Outcome of a single RK step attempt before commit or rollback."""

    accepted: bool
    theta_next: torch.Tensor
    dt_used: float
    dt_next: float
    error_ratio: float | None
    rhs_evals: int
    stage_diagnostics: tuple[dict[str, Any], ...]
    stage0_velocity: torch.Tensor | None
    stage_average_observables: dict[str, Any] | None
    last_velocity: torch.Tensor | None = None
    fsal_next: tuple[Any, ...] | None = None
    stage0_cache: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class ExplicitRK:
    """Unified explicit Runge-Kutta stepper with optional deterministic adaptive control."""

    tableau: RKTableau
    dt: float = 1e-3
    adaptive: bool = False
    atol: float = 1e-6
    rtol: float = 0.0
    norm: Literal["state", "qgt", "parameter"] | Callable[..., float] = "state"
    min_dt: float = 1e-8
    max_dt: float = 1.0
    max_rejections: int = 20
    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 5.0
    fsal: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self.fsal and not self.tableau.is_fsal:
            raise ValueError(f"tableau {self.tableau.name!r} does not support FSAL")
        if self.adaptive:
            if not self.tableau.is_embedded:
                raise ValueError(f"tableau {self.tableau.name!r} has no embedded error estimate")
            if not (
                isfinite(self.atol) and self.atol >= 0 and isfinite(self.rtol) and self.rtol >= 0
            ):
                raise ValueError("atol and rtol must be finite and nonnegative")
            if self.atol == 0.0 and self.rtol == 0.0:
                raise ValueError("at least one of atol or rtol must be positive when adaptive=True")
            if not (isfinite(self.min_dt) and self.min_dt > 0):
                raise ValueError("min_dt must be finite and positive")
            if not (isfinite(self.max_dt) and self.max_dt >= self.min_dt):
                raise ValueError("max_dt must be finite and >= min_dt")
            if index(self.max_rejections) < 1:
                raise ValueError("max_rejections must be positive")
            if not (0 < self.safety < 1):
                raise ValueError("safety must be in (0, 1)")
            if not (0 < self.min_factor < 1 < self.max_factor and isfinite(self.max_factor)):
                raise ValueError("require 0 < min_factor < 1 < max_factor")
            if not callable(self.norm) and self.norm not in ("state", "qgt", "parameter"):
                raise ValueError("norm must be 'state', 'qgt', 'parameter', or a callable")

    @property
    def live_parameter_vectors(self) -> int:
        """Number of flat parameter vectors held concurrently during one RK step."""
        # accepted + trial + stage slopes + optional low-order estimate
        return 2 + self.tableau.stages + (1 if self.adaptive else 0)

    def attempt(
        self,
        rhs: EvolutionRHS,
        time: float,
        theta: torch.Tensor,
        dt: float,
        context: dict[str, Any],
    ) -> RKAttemptResult:
        """Evaluate all tableau stages from accepted theta without mutating theta."""
        tab = self.tableau
        # Pre-allocate owned O(stages * P) slope storage so aliasing or buffer reuse in RHS
        # can never overwrite previously saved stage slopes.
        slopes = torch.empty((tab.stages, *theta.shape), dtype=theta.dtype, device=theta.device)
        stage_diags: list[dict[str, Any]] = []
        stage_obs_list: list[dict[str, Any] | None] = []
        stage0_metric_matvec = None
        need_stage0_metric = self.adaptive and (self.norm == "qgt" or callable(self.norm))
        fsal_stage0 = context.get("fsal_stage0")
        capture_fsal_next = (
            bool(context.get("capture_fsal_next", False)) and self.fsal and tab.is_fsal
        )
        trial = torch.empty_like(theta)
        attempt_state: dict[str, Any] = {}
        eval_count = 0
        stage0_payload = None
        fsal_next_payload = None

        for i in range(tab.stages):
            if i == 0 and fsal_stage0 is not None:
                cached_vel, cached_diag, cached_metric, cached_obs = fsal_stage0
                vel = _validate_velocity(cached_vel, theta, 0)
                slopes[0].copy_(vel.detach())
                stage_diags.append(dict(cached_diag) if cached_diag is not None else {})
                stage_obs_list.append(cached_obs)
                if need_stage0_metric:
                    stage0_metric_matvec = cached_metric
                stage0_payload = fsal_stage0
                attempt_state["last_velocity"] = slopes[0].detach()
                continue

            t_i = time + tab.c[i] * dt
            # Always construct stage parameters from accepted theta_n
            trial.copy_(theta)
            for j, a_ij in enumerate(tab.a[i]):
                if a_ij != 0.0:
                    trial.add_(slopes[j], alpha=dt * a_ij)
            stage_ctx = dict(context)
            stage_ctx["stage_index"] = i
            stage_ctx["stage_time"] = t_i
            stage_ctx["stage_dt"] = dt
            stage_ctx["attempt_state"] = attempt_state
            is_fsal_last = capture_fsal_next and i == tab.stages - 1
            stage_ctx["retain_stage0_metric"] = need_stage0_metric and (i == 0 or is_fsal_last)
            res = rhs.evaluate(t_i, trial, stage_ctx)
            eval_count += 1
            vel = _validate_velocity(res.velocity, theta, i)
            vel_finite = (
                res.velocity_finite
                if res.velocity_finite is not None
                else bool(torch.isfinite(vel).all())
            )
            if not vel_finite:
                if not self.adaptive:
                    raise StepRejectedError(
                        f"nonfinite RHS velocity at stage {i} (t={t_i:.6g}, dt={dt:.3e})"
                    )
                return RKAttemptResult(
                    accepted=False,
                    theta_next=theta,
                    dt_used=dt,
                    dt_next=max(self.min_dt, dt * self.min_factor),
                    error_ratio=float("inf"),
                    rhs_evals=eval_count,
                    stage_diagnostics=tuple(stage_diags),
                    stage0_velocity=slopes[0].clone() if i > 0 else None,
                    stage_average_observables=None,
                    stage0_cache=stage0_payload,
                )
            slopes[i].copy_(vel.detach())
            diag_copy = dict(res.diagnostics) if res.diagnostics is not None else {}
            stage_diags.append(diag_copy)
            stage_obs_list.append(res.stage_observables)
            if i == 0:
                if need_stage0_metric:
                    stage0_metric_matvec = res.raw_metric_matvec
                if capture_fsal_next:
                    stage0_payload = (
                        slopes[0].clone(),
                        diag_copy,
                        stage0_metric_matvec,
                        res.stage_observables,
                    )
            if is_fsal_last:
                fsal_next_payload = (
                    slopes[i].clone(),
                    diag_copy,
                    res.raw_metric_matvec if need_stage0_metric else None,
                    res.stage_observables,
                )
            # Drop res immediately so no stage tangent/state caches remain referenced.
            del res, vel

        theta_high = theta.clone()
        for i, b_i in enumerate(tab.b):
            if b_i != 0.0:
                theta_high.add_(slopes[i], alpha=dt * b_i)

        stage_avg = _combine_stage_observables(stage_obs_list, tab.b)
        # Clone stage-0 and last slopes independently so returning them does not pin the full (stages, P) buffer.
        stage0_vel = slopes[0].clone() if tab.stages > 0 else None
        last_vel = slopes[tab.stages - 1].clone() if tab.stages > 0 else None

        if not self.adaptive:
            return RKAttemptResult(
                accepted=True,
                theta_next=theta_high,
                dt_used=dt,
                dt_next=dt,
                error_ratio=None,
                rhs_evals=eval_count,
                stage_diagnostics=tuple(stage_diags),
                stage0_velocity=stage0_vel,
                stage_average_observables=stage_avg,
                last_velocity=last_vel,
                fsal_next=fsal_next_payload,
                stage0_cache=stage0_payload,
            )

        assert tab.b_low is not None and tab.err_order is not None
        theta_low = theta.clone()
        for i, b_i in enumerate(tab.b_low):
            if b_i != 0.0:
                theta_low.add_(slopes[i], alpha=dt * b_i)

        err_vec = theta_high - theta_low
        error_ratio = self._error_ratio(
            err_vec,
            theta=theta,
            theta_high=theta_high,
            theta_low=theta_low,
            raw_metric_matvec=stage0_metric_matvec,
            context=context,
        )
        # Drop stage-0 metric reference after error evaluation
        stage0_metric_matvec = None
        if error_ratio < 0:
            raise ValueError("adaptive error norm must be nonnegative")
        if not isfinite(error_ratio):
            return RKAttemptResult(
                accepted=False,
                theta_next=theta,
                dt_used=dt,
                dt_next=max(self.min_dt, dt * self.min_factor),
                error_ratio=error_ratio,
                rhs_evals=eval_count,
                stage_diagnostics=tuple(stage_diags),
                stage0_velocity=stage0_vel,
                stage_average_observables=None,
                stage0_cache=stage0_payload,
            )
        accepted = error_ratio <= 1.0
        if error_ratio == 0.0:
            factor = self.max_factor
        else:
            raw_factor = self.safety * (error_ratio ** (-1.0 / tab.err_order))
            upper = self.max_factor if accepted else min(0.9, self.max_factor)
            factor = max(self.min_factor, min(upper, raw_factor))
        dt_next = max(self.min_dt, min(self.max_dt, dt * factor))
        return RKAttemptResult(
            accepted=accepted,
            theta_next=theta_high if accepted else theta,
            dt_used=dt,
            dt_next=dt_next,
            error_ratio=error_ratio,
            rhs_evals=eval_count,
            stage_diagnostics=tuple(stage_diags),
            stage0_velocity=stage0_vel,
            stage_average_observables=stage_avg if accepted else None,
            last_velocity=last_vel if accepted else None,
            fsal_next=fsal_next_payload if accepted else None,
            stage0_cache=stage0_payload if not accepted else None,
        )

    def _error_ratio(
        self,
        err_vec: torch.Tensor,
        *,
        theta: torch.Tensor,
        theta_high: torch.Tensor,
        theta_low: torch.Tensor,
        raw_metric_matvec,
        context: dict[str, Any],
    ) -> float:
        tol = self.atol + self.rtol
        if callable(self.norm):
            return float(
                self.norm(
                    err_vec,
                    {
                        "theta": theta,
                        "theta_high": theta_high,
                        "theta_low": theta_low,
                        "raw_metric_matvec": raw_metric_matvec,
                        "state": context.get("state"),
                        "layout": context.get("layout"),
                        "atol": self.atol,
                        "rtol": self.rtol,
                    },
                )
            )
        if self.norm == "parameter":
            scale = self.atol + self.rtol * torch.maximum(theta_high.abs(), theta_low.abs())
            # With purely relative tolerance both endpoints may be exactly
            # zero in a coordinate. A zero error then contributes zero.
            scale = torch.where((scale == 0) & (err_vec == 0), 1, scale)
            return float((err_vec / scale).square().mean().sqrt().item())
        if self.norm == "qgt":
            if raw_metric_matvec is None:
                raise RuntimeError("QGT error norm requires raw_metric_matvec from stage 0")
            qgt_sq = float(err_vec.dot(raw_metric_matvec(err_vec)).item())
            return float(max(qgt_sq, 0.0) ** 0.5) / tol
        if self.norm == "state":
            state = context["state"]
            layout = context["layout"]
            layout.bind(theta_high)
            _, z_high, _, _ = state.normalized_state()
            layout.bind(theta_low)
            _, z_low, _, _ = state.normalized_state()
            dist = phase_aligned_ray_distance(z_high, z_low, state.parallel)
            return dist / tol
        raise ValueError(f"unknown adaptive norm {self.norm!r}")

    def manifest(self) -> dict[str, Any]:
        return {
            "tableau": self.tableau.name,
            "order": self.tableau.order,
            "stages": self.tableau.stages,
            "dt": self.dt,
            "adaptive": self.adaptive,
            "atol": self.atol if self.adaptive else None,
            "rtol": self.rtol if self.adaptive else None,
            "norm": self.norm
            if isinstance(self.norm, str)
            else getattr(self.norm, "__name__", "custom"),
            "min_dt": self.min_dt if self.adaptive else None,
            "max_dt": self.max_dt if self.adaptive else None,
            "max_rejections": self.max_rejections if self.adaptive else None,
            "safety": self.safety if self.adaptive else None,
            "fsal": bool(self.fsal and self.tableau.is_fsal),
        }


def _combine_stage_observables(
    stage_obs_list: list[dict[str, Any] | None], weights: tuple[float, ...]
):
    if not stage_obs_list or stage_obs_list[0] is None:
        return None
    keys = stage_obs_list[0].keys()
    combined = {}
    for key in keys:
        acc = 0.0
        for obs, b_i in zip(stage_obs_list, weights, strict=True):
            if b_i != 0.0 and obs is not None:
                acc = acc + b_i * obs[key]
        combined[key] = acc
    return combined


def Euler(*, dt: float = 1e-3) -> ExplicitRK:
    """First-order explicit Euler integrator."""
    return ExplicitRK(tableau=EULER_TABLEAU, dt=dt, adaptive=False)


def Heun(*, dt: float = 1e-3) -> ExplicitRK:
    """Second-order explicit trapezoid (Heun) integrator."""
    return ExplicitRK(tableau=HEUN_TABLEAU, dt=dt, adaptive=False)


def RK4(*, dt: float = 1e-3) -> ExplicitRK:
    """Classical fourth-order four-stage Runge-Kutta integrator."""
    return ExplicitRK(tableau=RK4_TABLEAU, dt=dt, adaptive=False)


def RK23(
    *,
    dt: float = 1e-2,
    adaptive: bool = True,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    norm: Literal["state", "qgt", "parameter"] | Callable[..., float] = "state",
    min_dt: float = 1e-8,
    max_dt: float = 1.0,
    max_rejections: int = 20,
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 5.0,
    fsal: bool = True,
) -> ExplicitRK:
    """Bogacki-Shampine 3(2) explicit Runge-Kutta integrator."""
    return ExplicitRK(
        tableau=RK23_TABLEAU,
        dt=dt,
        adaptive=adaptive,
        atol=atol,
        rtol=rtol,
        norm=norm,
        min_dt=min_dt,
        max_dt=max_dt,
        max_rejections=max_rejections,
        safety=safety,
        min_factor=min_factor,
        max_factor=max_factor,
        fsal=fsal,
    )


def RK45(
    *,
    dt: float = 1e-3,
    adaptive: bool = True,
    atol: float = 1e-6,
    rtol: float = 0.0,
    norm: Literal["state", "qgt", "parameter"] | Callable[..., float] = "state",
    min_dt: float = 1e-8,
    max_dt: float = 1.0,
    max_rejections: int = 20,
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 5.0,
    fsal: bool = True,
) -> ExplicitRK:
    """Dormand-Prince 5(4) explicit Runge-Kutta integrator."""
    return ExplicitRK(
        tableau=RK45_TABLEAU,
        dt=dt,
        adaptive=adaptive,
        atol=atol,
        rtol=rtol,
        norm=norm,
        min_dt=min_dt,
        max_dt=max_dt,
        max_rejections=max_rejections,
        safety=safety,
        min_factor=min_factor,
        max_factor=max_factor,
        fsal=fsal,
    )


__all__ = [
    "EULER_TABLEAU",
    "HEUN_TABLEAU",
    "RK23_TABLEAU",
    "RK45_TABLEAU",
    "RK4_TABLEAU",
    "Euler",
    "ExplicitRK",
    "Heun",
    "RK23",
    "RK4",
    "RK45",
    "RKAttemptResult",
    "RKTableau",
    "phase_aligned_ray_distance",
]
