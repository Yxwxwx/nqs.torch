"""Direct finite-bath check of the independent projected overlap enclosure."""

from itertools import product

import numpy as np
import pytest
import torch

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


@torch.no_grad()
def test_additive_response_matches_original_coordinates_and_rejects_invalid_sources():
    from nqs_torch.estimator._product_forms import row_action
    from tools.validation.ipi_phase6.bath_residual import FrozenBath
    from tools.validation.ipi_phase6.bath_response import BathResponse
    from tools.validation.ipi_phase6.systems import pyrazine

    op = pyrazine(4, 4)
    cfg = dict(free_index=0, seed=307, poles=3, relaxed=False, enriched=False)
    bath = BathResponse(op, 0, poles=3)
    rng = torch.Generator().manual_seed(339)

    def draw(*shape):
        return 0.04 * torch.randn(*shape, generator=rng, dtype=torch.float64)

    n = len(bath.protected)
    strings = torch.tensor([[0, 0, 1, 0], [0, 1, 0, 0]])
    coeff = torch.zeros(n + len(strings) * len(bath.indices), 3, dtype=torch.float64)
    coeff[n:, 1:] = draw(len(coeff) - n, 2)
    patch = dict(strings=strings, theta=draw(2), coeff=coeff)
    # Include a sparse correction whose image extends beyond its own support.
    sparse = dict(
        patch, coeff=coeff[: n + len(bath.indices)], profiles=draw(len(strings), len(bath.indices))
    )
    item = dict(
        frame=draw(bath.width, 4),
        theta=draw(3),
        center=bath.energy - 0.012,
        tau=0.71,
        patches=[patch, dict(patch, theta=draw(2)), sparse],
    )
    frozen = FrozenBath(op, cfg, item)
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    rotation = torch.ones(1, 1, dtype=torch.float64)
    for u in bath.frame.rotation:
        rotation = torch.kron(rotation, u.contiguous())
    pos = {tuple(z): i for i, z in enumerate(x.tolist())}
    q, h = frozen.ladder(x, *frozen.state, 0.83)
    i = torch.arange(len(x)), x[:, bath.site]
    psi = rotation @ q[i]
    _, image = row_action(op, x, lambda y: psi[[pos[tuple(z)] for z in y.tolist()], None], 0.83)
    torch.testing.assert_close(h[i], rotation.T @ image[:, 0], rtol=1e-11, atol=3e-13)
    plain = FrozenBath(op, cfg, dict(item, patches=[]))
    assert (q - plain.ladder(x, *plain.state, 0.83)[0]).norm() > 1e-8
    with pytest.raises(ValueError, match="positive gap"):
        FrozenBath(op, cfg, dict(item, center=float(bath.upper_floor) + 0.1))
    with pytest.raises(ValueError, match="passive string"):
        FrozenBath(op, cfg, dict(item, patches=[dict(patch, strings=strings + 1)]))
    with pytest.raises(ValueError, match="duplicate passive"):
        FrozenBath(
            op, cfg, dict(item, patches=[dict(sparse, strings=strings[:1].expand_as(strings))])
        )
    with pytest.raises(ValueError, match="duplicate anchor"):
        FrozenBath(op, cfg, dict(item, patches=[dict(patch, coeff=coeff + 1)]))


def test_schur_window_matches_ordered_roots_and_clips_one_sided_bounds(monkeypatch):
    from tools.validation.ipi_phase6 import bath_window

    h, flip, tau, matrix = _fixture()
    monkeypatch.setattr(bath_window, "local", lambda modes, levels: (h, flip, None))
    rows, _ = bath_angle._low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    exact = np.linalg.eigvalsh(matrix)
    window = 0.005

    def measure(words, energy):
        return bath_window.spectral_window(
            4, 4, tau, passive=words, low_count=32, energy=energy, window=window, first=0, last=4
        )

    for offset in (-0.001, 0.001):
        energy = exact[2] + offset
        result = measure(rows, energy)
        assert result["derivative"] >= 1
        bounds = result["intervals"]
        assert [r["index"] for r in bounds] == list(range(5))
        for i, record in enumerate(bounds):
            a, b = record["low"], record["high"]
            if a is not None:
                assert -window <= a <= window and a <= exact[i] - energy
            if b is not None:
                assert -window <= b <= window and b >= exact[i] - energy
        left, right = bounds[2]["low"], bounds[2]["high"]
        assert left is not None and right is not None
        assert left <= -offset <= right and left * right > 0
        assert (bounds[0]["low"], bounds[0]["high"]) == (None, -window)
        assert (bounds[4]["low"], bounds[4]["high"]) == (window, None)
    with pytest.raises(ValueError, match="invalid"):
        measure(rows * 0, exact[2])
