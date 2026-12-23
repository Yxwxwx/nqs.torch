"""Check single-phonon pilot fits without using a reflected Gram reference."""

import pytest
import torch

from tools.validation.ipi_phase6.phonon_fit import PhononFit, charge_lags


def test_streamed_fit_matches_direct_reflected_rows():
    gen = torch.Generator().manual_seed(364)
    p = torch.tensor([1, 0, 2, 4, 3])
    sign = torch.tensor([-1, -1, 1, 1, 1], dtype=torch.double)
    shifts = torch.tensor([1.0, 2.0, 2.0, 1.0], dtype=torch.double)
    x, h = torch.randn(2, 69, len(p), generator=gen, dtype=torch.double)
    r = torch.randn(len(x), 4, generator=gen, dtype=torch.double)
    r[:, [0, 3]] = 0
    fit = PhononFit(p, sign, shifts)
    for batch in torch.arange(len(x)).split(10):
        fit.add(x[batch], h[batch], r[batch])
    beta, stats = fit.solve()
    assert stats[0] == (1.0, 0, 0.0) and stats[1][1] == len(p)
    for j, shift in enumerate(shifts):
        a = h + shift * x
        system = torch.cat((a, a[:, p] * sign))
        target = torch.cat((-r[:, j], r[:, -1 - j]))
        solution = torch.linalg.lstsq(system, target).solution
        torch.testing.assert_close(beta[:, j], solution, rtol=1e-11, atol=1e-13)
        if target.norm() > 0:
            err = (system @ solution - target).norm() / target.norm()
            assert stats[1][2] == pytest.approx(float(err), abs=1e-13)
    torch.testing.assert_close(beta, -sign[:, None] * beta[p].flip(1))
    with pytest.raises(ValueError):
        PhononFit(p, sign, shifts[:-1])


def test_lag_features_and_singular_pilot():
    d = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 1, 0, 1, 0, 0], [1, 0, 0, 0, 1, 1]])
    y = torch.tensor([[1.0, -2.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.double)
    direct = torch.zeros(len(d), 2, 3, dtype=torch.double)
    z = d[:, :3] + d[:, 3:] - 1
    for k in range(3):
        for j in range(3 - k):
            direct[:, :, k] += y * (z[:, j] * z[:, j + k])[:, None] / (3 - k) ** 0.5
    torch.testing.assert_close(charge_lags(d, y), direct.flatten(1))
    torch.testing.assert_close(
        charge_lags(d.view(-1, 2, 3).flip(2).flatten(1), y), direct.flatten(1)
    )
    fit = PhononFit(
        torch.arange(2), torch.ones(2, dtype=torch.double), torch.ones(2, dtype=torch.double)
    )
    x = y[:, :1].expand(-1, 2)
    target = torch.cat((x[:, :1], -x[:, :1]), 1)
    fit.add(x, x, -target)
    c, stats = fit.solve()
    assert stats[0][1] == 1
    torch.testing.assert_close(2 * x @ c, target)
