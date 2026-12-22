"""Independent lower bounds on ordered positive-parity finite-bath spectra.

Keep the full first surface and the active ladder. Replace only the passive
local terms on the second surface by their minima. This decreases H in the
Loewner order. The resulting active matrices are ordered by the first-surface
passive energy. The first k passive strings suffice for the k smallest roots.
No tensor product of all mode bases is formed.
"""

from heapq import heappop, heappush

import numpy as np
from scipy.linalg import eigvalsh

from .bath_ci import local


def lower_spectrum(modes, levels, tau, count):
    if not (modes >= 2 and 2 <= levels and 0 <= tau <= 1 and count >= 1):
        raise ValueError("invalid finite bath or bound")
    h, flip, _ = local(modes, levels)
    first = h[0, 0, 1::2, 1::2]
    second = h[1, 0, ::2, ::2]
    cross = tau * flip[1::2, ::2]
    a, b = np.linalg.eigvalsh(h[:, 1:])
    second = second + np.eye(len(second)) * (0.46165 + b[:, 0].sum())
    origin = (0,) * (modes - 1)
    heap = [(float(a[:, 0].sum()), origin)]
    seen = {origin}
    energies = []
    for _ in range(count):
        if not heap:
            break
        energy, x = heappop(heap)
        block = first + np.eye(len(first)) * (energy - 0.46165)
        energies.extend(eigvalsh(np.block([[block, cross], [cross.T, second]])))
        for j, k in enumerate(x):
            if k + 1 < levels:
                y = (*x[:j], k + 1, *x[j + 1 :])
                if y not in seen:
                    seen.add(y)
                    heappush(heap, (energy + (a[j, k + 1] - a[j, k]), y))
    if count > len(energies):
        raise ValueError("too few eigenvalues")
    return np.sort(energies)[:count]


def ground_bounds(modes, levels, tau, *, energy_upper, rho_upper):
    """Conditional on E ≤ energy_upper and ||(H-E)ψ|| ≤ rho_upper in eV.

    The gap and Temple bounds apply to the positive-parity ground state only.
    Floating point diagonalization and MC confidence limits are not rigorous
    interval arithmetic. Use an independent energy upper estimate.
    """
    if not (np.isfinite(energy_upper) and np.isfinite(rho_upper) and rho_upper >= 0):
        raise ValueError("invalid energy or residual bound")
    second = float(lower_spectrum(modes, levels, tau, 2)[1])
    gap = second - energy_upper
    if gap <= 0:
        raise ArithmeticError("ground state not isolated by the comparison operator")
    return dict(
        second_lower_eV=second,
        separation_eV=gap,
        infidelity_upper=(rho_upper / gap) ** 2,
        energy_bias_upper_eV=rho_upper**2 / gap,
    )
