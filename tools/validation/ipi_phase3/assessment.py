"""Independent physical endpoint statistics on disjoint quadratures."""

import torch
from scipy.stats import t

from nqs_torch.driver._ipi_trial import physical_frame


def crossfit(fit, test, constant, spin):
    """Use only fit rows for the Ritz map and measure the full residual on test rows."""
    x, hx, _ = fit
    q = physical_frame(x, hx, constant)
    x, hx, sx = test
    v = x @ q.rotation
    h = hx @ q.rotation
    r = h - v * (q.energies - constant)
    mass = v.abs().square()
    square = r.abs().square()
    s = sx @ q.rotation - spin * v
    return dict(
        energies=q.energies,
        gaps=q.energies[1:] - q.energies[0],
        residual=square.sum(0).sqrt(),
        block=r.norm().view(1),
        spin_error=s.norm(dim=0),
        norm=mass.sum(0),
        node_square=square[(x == 0).all(1)].sum(0),
        rank_ratio=(q.singular[-1] / q.singular[0]).view(1),
    )


def _pool(panels):
    return torch.cat(panels, dim=1) / len(panels) ** 0.5


def _both(pairs, constant, spin):
    a, b = map(_pool, zip(*pairs, strict=True))
    forward = crossfit(a, b, constant, spin)
    reverse = crossfit(b, a, constant, spin)
    return {k: (v + reverse[k]) / 2 for k, v in forward.items()}, forward, reverse


def summarize(pairs, constant, spin):
    """Paired delete-one jackknife, repeating normalization, diagonalization and both swaps."""
    n = len(pairs)
    if n < 4:
        raise ValueError("at least four independent pairs required")
    estimate, ab, ba = _both(pairs, constant, spin)
    leave = [_both(pairs[:i] + pairs[i + 1 :], constant, spin)[0] for i in range(n)]
    width = sum(v.numel() for v in estimate.values())
    critical = float(t.ppf(1 - 0.025 / width, n - 1))
    values = {}
    for name, value in estimate.items():
        rows = torch.stack([sample[name] for sample in leave])
        se = ((n - 1) * (rows - rows.mean(0)).square().mean(0)).sqrt()
        values[name] = dict(
            point=value,
            se=se,
            lower=value - critical * se,
            upper=value + critical * se,
            ab=ab[name],
            ba=ba[name],
            drift=(ab[name] - ba[name]).abs(),
        )
    return dict(
        pairs=n,
        critical=critical,
        statistics=values,
        interval="nominal simultaneous 95% Bonferroni t with paired jackknife SE",
    )
