"""Bound vibrational parent weight independently of the energy ordering.

All inputs refer to the same finite physical Hilbert space. A lower
bound on the fidelity of a trial vector with an isolated eigenstate
can be combined with its overlap with any normalized product. This
does not assign a path or certify that a measured line is bright.
"""

from math import isfinite, sqrt


def overlap_floor(a: float, b: float) -> float:
    """Lower bound for |<u,w>|² given bounds a,b on |<u,v>|², |<v,w>|²."""
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("expected squared overlaps in [0, 1]")
    return max(0.0, sqrt(a * b) - sqrt((1 - a) * (1 - b))) ** 2


def parent_floor(amplitude: complex, norm2_upper: float, fidelity_lower: float) -> float:
    """Bound parent weight of a root using one unnormalized trial coefficient.

    The amplitude must be in an orthonormal basis with the chosen parent
    as one vector. Supply an upper bound on the full squared norm in the
    same gauge, including the exterior of any selected configurations.
    """
    if not isfinite(norm2_upper) or norm2_upper <= 0:
        raise ValueError("need a positive finite bound on the squared norm")
    return overlap_floor((abs(amplitude) / sqrt(norm2_upper)) ** 2, fidelity_lower)
