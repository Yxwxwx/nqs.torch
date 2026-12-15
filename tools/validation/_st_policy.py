"""Pure shift decisions. Root identity is an external input, never inferred from variance."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt


def conditional_bound(energy_lo, sigma_hi, anchor_floor, overlap_floor):
    a, b = anchor_floor, overlap_floor
    if not (
        0 <= a <= 1 and 0 <= b <= 1 and sigma_hi >= 0 and isfinite(energy_lo) and isfinite(sigma_hi)
    ):
        raise ValueError("invalid independent bounds")
    p = max(0.0, sqrt(a * b) - sqrt((1 - a) * (1 - b))) ** 2
    return energy_lo - sigma_hi * sqrt((1 - p) / p) if p > 0 else None


@dataclass(frozen=True)
class Guard:
    below_upper: float
    target_lower: float
    pad: float
    evidence: str = "empirical"

    def interval(self):
        if (
            self.evidence not in {"rigorous", "statistical", "empirical"}
            or not all(map(isfinite, (self.below_upper, self.target_lower, self.pad)))
            or self.pad <= 0
        ):
            raise ValueError("invalid guard")
        left, right = self.below_upper + self.pad, self.target_lower - self.pad
        return (left, right) if left < right else None


@dataclass(frozen=True)
class ShiftDecision:
    action: str
    reason: str
    omega: float | None = None


def decide(
    omega,
    guard,
    *,
    accepted,
    attempts,
    last_change,
    consecutive,
    identity,
    energy,
    sigma_hi,
    radius,
    gap,
    healthy=True,
):
    if (
        not healthy
        or not all(map(isfinite, (energy, omega, sigma_hi, radius, gap)))
        or min(sigma_hi, radius) < 0
    ):
        return ShiftDecision("hold", "statistics_unresolved")
    if identity == "confirmed_wrong":
        return ShiftDecision("relocate", "rollback_before_rebuilding")
    if identity != "consistent":
        return ShiftDecision("hold", "suspect_identity")
    interval = guard.interval()
    if not interval or not interval[0] <= omega <= interval[1]:
        return ShiftDecision("expand", "unresolved_window")
    if attempts >= 2 or accepted < 10 or accepted - last_change < 5 or consecutive < 2:
        return ShiftDecision("hold", "cadence")
    if sigma_hi > 0.25 * gap or radius > 0.05 * gap or gap <= 1e-8:
        return ShiftDecision("hold", "broad")
    left, right = interval
    width = right - left
    target = energy - max(0.35 * gap, 2 * radius, 0.5 * sigma_hi, guard.pad)
    if not left <= target <= right:
        return ShiftDecision("hold", "outside_guard")
    movement = min(0.2 * width, max(-0.2 * width, 0.25 * (target - omega)))
    if abs(movement) < 0.05 * width:
        return ShiftDecision("hold", "small")
    return ShiftDecision("trial", "guarded", omega + movement)


def schedule(arm, step, initial, energy, sigma, gap):
    if arm == "D2":
        return energy - 0.35 * gap
    if arm != "D3":
        raise ValueError("unprotected diagnostics only")
    alpha = min(1.0, max(0.0, (30 - step) / 20))
    return alpha * initial + (1 - alpha) * (energy - sigma)
