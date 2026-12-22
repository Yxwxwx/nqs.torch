"""Direct finite-bath check of the independent projected overlap enclosure."""

from itertools import product

import numpy as np
import pytest

from tools.validation.ipi_phase6 import bath_angle


def _fixture():
    modes, levels = 4, 4
    number = np.arange(levels)
    x = np.diag(np.sqrt(number[1:] / 2), 1)
    x += x.T.copy()
    diag = np.array([0.13, 0.091, 0.15, 0.17])[:, None, None] * np.diag(number + 0.5)
    h = np.stack((diag, diag + np.array([0.0, 0.037, -0.061, 0.044])[:, None, None] * x))
    flip = 0.1825 * x
    tau = 0.55
    words = np.array(list(product(range(levels), repeat=modes)))
    side = 1 - words[:, 0] % 2
    matrix = np.diag(np.where(side, 0.46165, -0.46165))
    for j in range(modes):
        keep = words[:, None, :] == words[None, :, :]
        keep[:, :, j] = True
        a = h[side[:, None], j, words[:, None, j], words[None, :, j]]
        if j == 0:
            a += tau * flip[words[:, None, 0], words[None, :, 0]]
        matrix += a * keep.all(2)
    return h, flip, tau, matrix


def test_conditional_angle_bounds_complex_mixture_and_external_amplitudes(monkeypatch):
    h, flip, tau, H = _fixture()
    monkeypatch.setattr(bath_angle, "local", lambda n, levels: (h, flip, None))
    rows, _ = bath_angle._low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    ev, v = np.linalg.eigh(H)
    ids = np.ravel_multi_index(rows.T, (4, 4, 4))
    for k in [0, 2]:
        E = ev[k] + 1e-5
        for state in [v[:, k], v[:, k] + 0.015j * v[:, k + 1]]:
            state = state / np.linalg.norm(state)
            lower = state.reshape(4, -1)[1::2, ids].T
            assert np.linalg.norm(lower) < 1.0
            args = dict(
                index=k,
                energy=E,
                residual_upper=np.linalg.norm(H @ state - E * state),
                passive=rows,
                low_count=32,
                window=0.002,
            )
            result = bath_angle.enclose(4, 4, tau, lower=lower, **args)
            assert result["lo"] <= ev[k] - E <= result["hi"]
            assert 0.95 < result["conditional_F"] <= abs(v[:, k] @ state) ** 2 + 1e-12
            other = bath_angle.enclose(4, 4, tau, lower=(-3 + 2j) * lower, **args)
            assert abs(other["conditional_F"] - result["conditional_F"]) < 1e-8


def test_ambiguous_or_missing_support_cannot_certify(monkeypatch):
    h, flip, tau, H = _fixture()
    monkeypatch.setattr(bath_angle, "local", lambda n, levels: (h, flip, None))
    rows, _ = bath_angle._low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    ev, v = np.linalg.eigh(H)
    ids = np.ravel_multi_index(rows.T, (4, 4, 4))
    lower = v[:, 2].reshape(4, -1)[1::2, ids].T

    def attempt(words, energy):
        bath_angle.enclose(
            4,
            4,
            tau,
            index=2,
            energy=energy,
            residual_upper=0.001,
            passive=words,
            lower=lower,
            low_count=32,
            window=0.0005,
        )

    with pytest.raises(ArithmeticError, match="escapes"):
        attempt(rows, ev[0])
    corrupted = rows.copy()
    corrupted[0] = 3
    with pytest.raises(ValueError, match="prefix"):
        attempt(corrupted, ev[2])
    with pytest.raises(ValueError, match="support"):
        attempt(rows * 0, ev[2])


def test_fixed_shift_audit_counts_nodes_and_repeats_at_actual_coupling():
    import torch

    from tools.validation.ipi_phase6.bath_track import _panel, _summary

    psi = torch.tensor([[1j, 0.0], [0.0, 2.0]], dtype=torch.complex128)
    image = torch.tensor([[1j, 3.0], [2j, -2.0]], dtype=torch.complex128)
    tau = 0.375

    class Toy:
        def ladder(self, x, source, shift, readout, at):
            assert source == at == tau
            return psi[x[:, 1]], image[x[:, 1]]

    class Draws:
        def draw(self, count, rng):
            assert count == 4
            return torch.tensor([[0, 1], [0, 0], [0, 1], [0, 1]])

        def log_prob(self, x):
            return torch.tensor([0.25, 0.75], dtype=torch.float64)[x[:, 1]].log()

    row = _panel(Toy(), (tau, 0, None), Draws(), 0.75, 1, 4)
    assert row["residual"] == pytest.approx(float((image - 0.75 * psi).abs().square().sum()))
    assert row["norm"] == pytest.approx(float(psi.abs().square().sum()))
    report = _summary([row] * 32)
    assert report["upper"] == pytest.approx((row["residual"] / row["norm"]) ** 0.5)
    assert not report["stats_ok"]
