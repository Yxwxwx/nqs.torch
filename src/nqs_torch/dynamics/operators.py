"""Static, time-dependent, and piecewise-quench operator schedules for TDVP."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Sequence, TypeGuard, cast
from weakref import ref

from nqs_torch.hamiltonian._providers import _ActionOperator


def _observable_callback(op: object) -> TypeGuard[Callable[..., object]]:
    return callable(op) and not hasattr(op, "connections")


def _operator_ref(op) -> Callable[[], Any]:
    # A released operator's address may already belong to a different Hamiltonian.
    try:
        return ref(op)
    except TypeError:
        return lambda: op


@dataclass(frozen=True)
class QuenchSegment:
    """One smooth Hamiltonian segment on [t_start, t_end] with explicit endpoints."""

    t_start: float
    t_end: float
    operator: Any
    label: str | None = None

    def __post_init__(self) -> None:
        if not (isfinite(self.t_start) and isfinite(self.t_end)):
            raise ValueError("segment endpoints must be finite")
        if self.t_end <= self.t_start:
            raise ValueError("segment must satisfy t_end > t_start")


class StaticOperator:
    """Constant Hamiltonian schedule with fixed cache identity."""

    def __init__(self, operator: _ActionOperator, *, manifest: dict[str, Any] | None = None):
        self.operator: _ActionOperator = operator
        self._manifest = manifest

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return ()

    @property
    def segment_count(self) -> int:
        return 1

    def segment_for_time(self, t: float, *, side: str = "right") -> int:
        return 0

    def operator_at(self, t: float, *, segment_index: int | None = None) -> _ActionOperator:
        return self.operator

    def _operator_snapshot(self, segment_index):
        return _operator_ref(self.operator), getattr(self.operator, "revision", None)

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": "static",
            "revision": getattr(self.operator, "revision", None),
            "details": self._manifest,
        }


class TimeDependentOperator:
    """Pure callable H(t) schedule that rejects unversioned in-place mutation."""

    def __init__(
        self,
        fn: Callable[[float], Any],
        *,
        manifest: dict[str, Any] | None = None,
        revision_fn: Callable[[Any], Any] | None = None,
    ):
        if not callable(fn):
            raise TypeError("TimeDependentOperator requires a callable H(t)")
        self.fn = fn
        self._manifest = manifest
        self._revision_fn = revision_fn
        self._last_t: float | None = None
        self._last_ref: Callable[[], Any] | None = None
        self._last_rev: Any = None

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return ()

    @property
    def segment_count(self) -> int:
        return 1

    def segment_for_time(self, t: float, *, side: str = "right") -> int:
        return 0

    def operator_at(self, t: float, *, segment_index: int | None = None) -> _ActionOperator:
        t = float(t)
        op = self.fn(t)
        rev = (
            self._revision_fn(op)
            if self._revision_fn is not None
            else getattr(op, "revision", None)
        )
        if self._last_ref is not None and t != self._last_t and op is self._last_ref():
            if rev is None or rev == self._last_rev:
                raise ValueError(
                    "time-dependent operator returned the same object at a different time "
                    "without updating its .revision attribute; return a fresh immutable operator "
                    "or expose a monotonic .revision token"
                )
        self._last_t = t
        self._last_ref = _operator_ref(op)
        self._last_rev = rev
        return op

    def _operator_snapshot(self, segment_index):
        assert self._last_ref is not None
        return self._last_ref, self._last_rev

    def reset_tracking(self) -> None:
        self._last_t = None
        self._last_ref = None
        self._last_rev = None

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": "time_dependent",
            "callable": f"{getattr(self.fn, '__module__', '')}.{getattr(self.fn, '__qualname__', type(self.fn).__qualname__)}",
            "details": self._manifest,
        }


class PiecewiseOperator:
    """Contiguous quench schedule with explicit breakpoints and left/right limits."""

    def __init__(
        self,
        segments: Sequence[QuenchSegment],
        *,
        manifest: dict[str, Any] | None = None,
    ):
        if not segments:
            raise ValueError("PiecewiseOperator requires at least one QuenchSegment")
        segs = tuple(segments)
        for idx, seg in enumerate(segs):
            if not isinstance(seg, QuenchSegment):
                raise TypeError("segments must contain QuenchSegment instances")
            if idx > 0 and abs(seg.t_start - segs[idx - 1].t_end) > 1e-12:
                raise ValueError(
                    f"quench segments must be contiguous: segment {idx - 1} ends at "
                    f"{segs[idx - 1].t_end}, segment {idx} starts at {seg.t_start}"
                )
        self.segments = segs
        self._schedules = tuple(as_operator_schedule(seg.operator) for seg in segs)
        self._breakpoints = tuple(seg.t_end for seg in segs[:-1])
        self._manifest = manifest

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return self._breakpoints

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    def segment_for_time(self, t: float, *, side: str = "right") -> int:
        """Select segment index for t: side='right' uses H(t+), side='left' uses H(t-)."""
        tol = 1e-12
        if t < self.segments[0].t_start - tol or t > self.segments[-1].t_end + tol:
            raise ValueError(
                f"time {t} lies outside piecewise schedule "
                f"[{self.segments[0].t_start}, {self.segments[-1].t_end}]"
            )
        if side == "right":
            for i, seg in enumerate(self.segments):
                if t < seg.t_end - tol or i == len(self.segments) - 1:
                    return i
        elif side == "left":
            for i, seg in enumerate(self.segments):
                if t <= seg.t_end + tol:
                    return i
        else:
            raise ValueError("side must be 'left' or 'right'")
        return len(self.segments) - 1

    def operator_at(self, t: float, *, segment_index: int | None = None) -> _ActionOperator:
        idx = self.segment_for_time(t, side="right") if segment_index is None else segment_index
        if not 0 <= idx < len(self.segments):
            raise IndexError(f"invalid segment_index {idx}")
        return self._schedules[idx].operator_at(t, segment_index=0)

    def _operator_snapshot(self, segment_index):
        return self._schedules[segment_index]._operator_snapshot(0)

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": "piecewise",
            "breakpoints": list(self._breakpoints),
            "segments": [
                {
                    "t_start": seg.t_start,
                    "t_end": seg.t_end,
                    "label": seg.label,
                    "schedule": sched.manifest(),
                }
                for seg, sched in zip(self.segments, self._schedules, strict=True)
            ],
            "details": self._manifest,
        }


type _Schedule = StaticOperator | TimeDependentOperator | PiecewiseOperator
type _Operator = (
    _Schedule
    | _ActionOperator
    | Callable[[float], _ActionOperator]
    | list[QuenchSegment]
    | tuple[QuenchSegment, ...]
)


def as_operator_schedule(operator: _Operator) -> _Schedule:
    """Normalize a static Hamiltonian, callable H(t), segment list, or schedule."""
    if isinstance(operator, (StaticOperator, TimeDependentOperator, PiecewiseOperator)):
        return operator
    if isinstance(operator, (list, tuple)) and operator and isinstance(operator[0], QuenchSegment):
        return PiecewiseOperator(operator)
    if callable(operator):
        return TimeDependentOperator(operator)
    # Named tuples can also supply Hamiltonian rows.
    return StaticOperator(cast(_ActionOperator, operator))


__all__ = [
    "PiecewiseOperator",
    "QuenchSegment",
    "StaticOperator",
    "TimeDependentOperator",
    "as_operator_schedule",
]
