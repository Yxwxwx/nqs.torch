"""Compare the offline ragged-space judge with independent dense elimination."""

from itertools import product

import numpy as np
import pytest

from tools.validation.ipi_phase6.bath_enclosure import bracket_pair, enclose, form, table
from tools.validation.ipi_phase6.bath_isolation import _low_strings


def _finite_bath():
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


def test_ranked_occupations_and_exterior_bounds():
    device = "cpu"
    h, v, tau, H = _finite_bath()
    rows, _ = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    row12, _ = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 12, 0)
    rows = np.array(list(dict.fromkeys(map(tuple, np.vstack((row12, rows))))))
    ev, y = np.linalg.eigh(H)
    for counts in ([32, 32], [32, 12]):
        keep = np.concatenate(
            [
                np.ravel_multi_index(rows[:n].T, (4, 4, 4)) + 64 * (2 * i + 1)
                for i, n in enumerate(counts)
            ]
        )
        rem = np.setdiff1d(np.arange(len(H)), keep)
        E = ev[2] + 1e-5
        args = (h, v, tau, rows, counts, counts)
        law, exterior, eps = table(h, rows, E, 0.001, device)
        outside = np.asarray(sorted(set(product(range(4), repeat=3)) - set(map(tuple, rows)))[:21])
        a, b, *_ = form(*args, E, law, exterior, eps, outside)
        shifted = H - E * np.eye(len(H))
        S = shifted[np.ix_(keep, keep)] - H[np.ix_(keep, rem)] @ np.linalg.solve(
            shifted[np.ix_(rem, rem)], H[np.ix_(rem, keep)]
        )
        assert (
            np.linalg.eigvalsh(S - a.cpu().numpy()).min() > 0
            and np.linalg.eigvalsh(b.cpu().numpy() - S).min() > 0
        )
        state = y[:, 2] + 0.015 * y[:, 3]
        state /= np.linalg.norm(state)
        result = enclose(
            *args,
            E,
            np.linalg.norm((H - E * np.eye(len(H))) @ state),
            state[keep],
            2,
            device,
            outside,
        )
        assert 0.95 < result["conditional_F"] <= abs(state @ y[:, 2]) ** 2 + 1e-12

        with pytest.raises(ValueError):
            enclose(*args, E, 0.0, state[keep], 2, device, rows[:1])
        with pytest.raises(ValueError):
            enclose(*args, E, -1.0, state[keep], 2, device, outside)


def test_gap_against_dense_and_unresolved_pair():
    h, v, tau, H = _finite_bath()
    rows, _ = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    eig = np.linalg.eigvalsh(H)
    j = int(np.diff(eig[:6]).argmin())
    center = float(eig[j : j + 2].mean())
    args = (h, v, tau, rows, [32, 32], [32, 32])
    report = bracket_pair(*args, center, j, "cpu", window=0.05)
    for root, (lo, hi) in zip(eig[j : j + 2], report["roots"], strict=True):
        assert lo <= root <= hi
    assert report["gap"][0] <= eig[j + 1] - eig[j] <= report["gap"][1]
    # Equal first two passive frequencies produce an exact doublet at zero coupling.
    h[0, 2] = h[0, 1]
    rows, _ = _low_strings(np.diagonal(h[0, 1:], axis1=1, axis2=2), 32, 0)
    odd = h[0, 0].diagonal()[1::2]
    diag = np.diagonal(h[0, 1:], axis1=1, axis2=2)
    center = float(odd[0] + diag[:, 0].sum() + diag[0, 1] - diag[0, 0] - 0.46165)
    report = bracket_pair(h, v, 0.0, rows, [32, 32], [32, 32], center, 1, "cpu")
    assert report["gap"][0] == 0 and report["gap"][1] < 1e-6
    with pytest.raises(ValueError):
        bracket_pair(h, v + np.eye(len(v)), tau, rows, [32, 32], [32, 32], center, 1, "cpu")
