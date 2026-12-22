"""Small dense oracle for complex amplitudes with real parameter increments."""

import numpy as np
from numpy.linalg import norm


def projected_step(psi, j, h, rtol=1e-10):
    """Return the physical signed displacement after eliminating norm, phase and gauge."""
    if not np.isfinite(norm(psi)) or norm(psi) == 0:
        raise ValueError("invalid state norm")
    q = psi / norm(psi)
    e = np.vdot(q, h @ q).real
    r = h @ q - e * q
    horizontal = (j - np.outer(q, q.conj() @ j)) / norm(psi)
    real = np.vstack((horizontal.real, horizontal.imag))
    u, s, _ = np.linalg.svd(real, full_matrices=False)
    u = u[:, s > rtol * s.max(initial=0)]
    basis = u[: len(q)] + 1j * u[len(q) :]
    signed = (basis.conj().T @ (h @ basis - e * basis)).real
    rhs = -(basis.conj().T @ r).real
    return basis @ np.linalg.lstsq(signed, rhs, rcond=rtol)[0]
