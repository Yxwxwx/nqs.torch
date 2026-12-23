"""Training-side parameters in eV. No reference paths or spectral data."""

from math import sqrt

import torch

from nqs_torch.hamiltonian.vibronic import PeierlsChain, TwoSurface


def bedt(negative=False, device=None):
    sign = -1 if negative else 1
    return TwoSurface(
        [1478 / 8065.543937, 505 / 8065.543937],
        [[0, 0], [0, 0]],
        [0.14, 0.07],
        [0.37 * sign, -0.37 * sign],
        slope=[-0.07 * sign, 0.07 * sign],
        levels=24,
        zero_point=False,
        device=device,
    )


# Occupations in the displaced S1 normal modes (10a, 6a, 1, 9a).
# On the positive joint parity branch the 10a occupation must be odd.
PYRA_BANDS = {
    "plus0": (1, 0, 0, 0),
    "nu6a": (1, 1, 0, 0),
    "nu1": (1, 0, 1, 0),
    "nu6a_nu1": (1, 1, 1, 0),
}


def pyrazine_label(target: str, modes: int) -> tuple[int, ...]:
    """Specify a free product, without prescribing its final spectral order."""
    if target not in PYRA_BANDS or not 4 <= modes <= 24:
        raise ValueError("unknown pyrazine band or unsupported bath size")
    return PYRA_BANDS[target] + (0,) * (modes - 4)


def pyrazine(n, levels, *, shifted=False, device=None):
    # Heidelberg pyrmod.op linear bath in file order. S1 first.
    freq = [
        0.09357,
        0.074,
        0.1273,
        0.1568,
        0.040,
        0.0589,
        0.0778,
        0.0968,
        0.1157,
        0.1347,
        0.1536,
        0.1726,
        0.1915,
        0.2105,
        0.2294,
        0.2484,
        0.2673,
        0.2863,
        0.3052,
        0.3242,
        0.3431,
        0.3621,
        0.381,
        0.4,
    ]
    bath = [
        0.0069,
        0.0112,
        0.0102,
        0.0188,
        0.0261,
        0.0308,
        0.021,
        0.0265,
        0.0196,
        0.0281,
        0.0284,
        0.0361,
        0.056,
        0.0433,
        0.0625,
        0.0717,
        0.0782,
        0.078,
        0.0269,
        0.0306,
    ]
    if not 4 <= n <= 24 or shifted and n != 4:
        raise ValueError("invalid linear-bath truncation")
    w = torch.tensor(freq[:n], dtype=torch.float64)
    lin = torch.tensor(
        [[0, -0.0964, 0.047, 0.1594] + bath, [0, 0.1194, 0.2012, 0.0484] + [-a for a in bath]],
        dtype=w.dtype,
    )[:, :n]
    offsets = torch.tensor([-0.46165, 0.46165], dtype=w.dtype)
    if shifted:
        d = -lin[0] / (sqrt(2) * w)
        offsets += w @ d.square() + sqrt(2) * (lin @ d)
        lin = lin - lin[:1]
    return TwoSurface(
        w,
        lin,
        [0.1825] + [0.0] * (n - 1),
        offsets,
        levels=levels,
        total=levels - 1 if shifted else None,
        device=device,
    )


def operator(family, n, levels, target, device):
    if family == "ppp":
        return PeierlsChain(n, nmax=levels - 1, device=device)
    if family == "bedt":
        return bedt(target != "gs", device)
    if family == "pyra":
        return pyrazine(n, levels, shifted=n == 4 and levels == 17, device=device)
    raise ValueError(family)
