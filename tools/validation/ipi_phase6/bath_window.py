"""Independent ordered root intervals for a finite, positive-parity vibrational bath."""

from typing import TypedDict

import numpy as np
from scipy.linalg import eigvalsh

from .bath_angle import _envelope, _tables
from .bath_ci import local
from .bath_isolation import _low_strings


class RootInterval(TypedDict):
    index: int
    low: float | None
    high: float | None


class SpectralWindow(TypedDict):
    derivative: float
    eta: float
    span: float
    coupling: float
    intervals: list[RootInterval]


def spectral_window(
    modes, levels, tau, *, energy, window, passive, low_count, first, last
) -> SpectralWindow:
    """Bound each ordered root minus energy, in eV, for indices first through last.

    The retained basis contains every odd active occupation on the selected
    passive words. The omitted block must stay positive on the whole window.
    A missing lower or upper bound means that side is outside the window.
    Bounds are conditional on floating-point accuracy, as in bath_angle.
    """
    rows = np.asarray(passive)
    if not (
        2 <= modes <= 24
        and 2 <= levels <= 256
        and 0 <= tau <= 1
        and np.isfinite([energy, window]).all()
        and window > 0
        and rows.ndim == 2
        and rows.shape[1] == modes - 1
        and np.issubdtype(rows.dtype, np.integer)
        and (rows >= 0).all()
        and (rows < levels).all()
        and 0 < low_count <= len(rows)
        and 0 <= first <= last < len(rows) * (levels // 2)
        and len(np.unique(rows, axis=0)) == len(rows)
    ):
        raise ValueError("invalid window, passive basis or root indices")
    h, v, _ = local(modes, levels)
    low, floor = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), low_count, 0)
    if not set(map(tuple, low)) <= set(map(tuple, rows)):
        raise ValueError("passive basis misses part of the low prefix")
    table, info = _tables(h, rows, energy + window, energy - window, 32)

    # -S'(E) = I + T* T for the Schur complement and exterior lift T.
    # This is largest at the upper cut, where the exterior inverse is
    # largest. The omitted lower-surface lift has squared norm at most
    # span / floor. The upper-surface lift acts on the whole lower one.
    lower, upper, eta, _, coupling = _envelope(h, v, tau, rows, floor, energy + window, table, info)
    upper -= lower
    del lower
    top = len(upper) - 1
    span = float(eigvalsh(upper, subset_by_index=[top, top])[0]) + 1e-10
    del upper
    slope = (1 + span / eta) * (1 + coupling**2)
    if not (np.isfinite(slope) and slope >= 1 and eta > 0 and span > 0):
        raise ArithmeticError("inconsistent Schur derivative bound")

    lower, upper, *_ = _envelope(h, v, tau, rows, floor, energy, table, info)
    lo = eigvalsh(lower, subset_by_index=[first, last]) - 1e-10
    hi = eigvalsh(upper, subset_by_index=[first, last]) + 1e-10
    if not np.all(lo <= hi):
        raise ArithmeticError("inconsistent ordered root intervals")
    # Each ordered eigenvalue decreases at a rate in [1, slope]. Inertia
    # identifies its zero with the same ordered eigenvalue of the full H.
    # Never extrapolate a one-sided exclusion beyond the checked window.
    intervals: list[RootInterval] = []
    for index, (a, b) in enumerate(zip(lo, hi, strict=True), first):
        left, right = min(a, a / slope), max(b, b / slope)
        intervals.append(
            RootInterval(
                index=index,
                low=float(min(window, left)) if left >= -window else None,
                high=float(max(-window, right)) if right <= window else None,
            )
        )
    return SpectralWindow(
        derivative=slope, eta=eta, span=span, coupling=coupling, intervals=intervals
    )
