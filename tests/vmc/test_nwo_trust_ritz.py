"""Compensated-source tests independent of a training trajectory."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.linalg import eigh

from tests.vmc.test_nwo_born_audit import _system
from tools.validation.nwo_phase3_repair.balanced_ritz import assemble, assess
from tools.validation.nwo_phase3_repair.born_audit import Independence
from tools.validation.nwo_phase3_repair.trust import (
    head_metric,
    model_increment,
    paired_trace,
    ritz_rotation,
    trusted_step,
)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_mixed_heads_and_finite_trial(dtype):
    gen = torch.Generator().manual_seed(71)

    def rand(n, m):
        return torch.randn(n, m, generator=gen, dtype=dtype)

    w = rand(3, 3)
    w[2] = 0
    d = torch.linspace(-1, 1, 13, dtype=torch.float64)
    e = d[[1, 5, 12]]
    s = d[[7, 9, 11]]
    perm = [2, 0, 1]
    m = head_metric(d, e, s, w, 0.05, 0.1)
    torch.testing.assert_close(m, head_metric(d, e[perm], s[perm], w[:, perm], 0.05, 0.1))
    assert (m[:, 2] == 0).all()
    assert (m[:, :2] > 0).all()
    h = rand(13, 13)
    h = (h + h.mH) / 2
    x, origin, y = rand(13, 3), rand(13, 3), rand(13, 3)

    def obj(a):
        return ((a.conj() * (h @ a - a * e)).real + s * (a - origin).abs().square()).sum() / 2

    lin, q, norm2 = model_increment(x, h @ x, y, h @ y, origin, torch.ones_like(d), e, s)
    torch.testing.assert_close(lin + q / 2, obj(y) - obj(x))
    torch.testing.assert_close(norm2, (y - x).abs().square().sum())
    ev, r, cond = ritz_rotation(x.mH @ x, x.mH @ h @ x)
    assert cond >= 1
    torch.testing.assert_close((x @ r).mH @ (x @ r), torch.eye(3, dtype=dtype))
    torch.testing.assert_close((x @ r).mH @ h @ (x @ r), torch.diag(ev).to(dtype))
    with pytest.raises(ValueError):
        ritz_rotation(w @ w.mH, torch.eye(3, dtype=dtype))


def test_paired_whole_group_jackknife():
    g = torch.eye(2, dtype=torch.float64)
    x = torch.stack([torch.stack([g, i * g]) for i in (1.0, 2.0, 8.0, 4.0)])
    y = x.clone()
    y[:, 1] -= 0.01 * g
    z = paired_trace(x, y)
    assert z["delta_mEh"] == pytest.approx(-20.0)
    assert z["se_mEh"] < 1e-9


def test_balanced_moments_with_unknown_normalization():
    rng = np.random.default_rng(8)
    p, m = 4, 2
    h = rng.normal(size=(17, 17))
    h = (h + h.T) / 2
    t = np.eye(17)[:, :p]
    z, f = rng.normal(size=(2, 17, m))
    z[:p] = 0
    f[:p] = 0
    v = np.column_stack((t, z, f))
    s = v.T @ v
    k = v.T @ h @ v
    blocks = dict(A=k[:p, :p], S_ZZ=z.T @ z, S_ZF=z.T @ f, K_ZZ=z.T @ h @ z, K_TD=k[:p, p:])
    r = f - z @ np.linalg.solve(z.T @ z, z.T @ f)
    d = np.column_stack((z, r))
    mass = 22.4
    g = d.T @ d / mass
    c = -1.6
    b = d.T @ (h @ d - c * d) / mass
    # Z^T HF is deliberately corrupted. Only (HZ)^T R should be used.
    b[:m, m:] += 1e3
    gs, ks, rot, a = assemble(blocks, g, b, c)
    assert a == pytest.approx(1 / mass)
    np.testing.assert_allclose(gs, rot.T @ s @ rot, atol=1e-11)
    np.testing.assert_allclose(ks, rot.T @ k @ rot, atol=1e-11)
    v, report = assess(blocks, np.stack([g] * 6), np.stack([b] * 6), c, "full")
    assert report["span_cos2"] == pytest.approx(1.0)
    gain = 1000 * (eigh(k[:-m, :-m], s[:-m, :-m])[0][:m] - eigh(k, s)[0][:m]).sum()
    assert gain > 0
    for split in report["cross_fits"]:
        assert split["held_gain_over_anchor_mEh"] == pytest.approx(gain)
        assert np.all(
            (np.array(split["independent_neural_fraction"]) >= 0)
            & (np.array(split["independent_neural_fraction"]) <= 1)
        )
    np.testing.assert_allclose(v.T @ k @ v, np.diag(eigh(k, s)[0][:m]), atol=1e-11)
    with pytest.raises(ValueError):
        assemble(blocks, 0 * g, b, c)


def test_pilot_proposal_deduplicated_and_normalized():
    idx, prop = _system()
    z = SimpleNamespace(keys=torch.tensor([2, 3, 8]), values=torch.ones(3, 2, dtype=torch.float64))

    def amp(x):
        return (idx.rank(x) + 1).double()[:, None]

    p = Independence(prop.ref, z, amplitudes=amp, extra_keys=torch.tensor([5, 5, 6, 2]))
    prob = p.log_prob(idx.unrank(torch.arange(9))).exp()
    assert (prob > 0).all()
    assert prob.sum() == pytest.approx(1)
    assert prob[5] > prob[1]
    assert prob[5] < prob[6]


def test_failed_trial_restores_parameters():
    x = torch.tensor([3.0], dtype=torch.float64)

    def restore(saved):
        x.copy_(saved[0])

    t = SimpleNamespace(
        _snapshot_params=lambda: [x.clone()],
        _restore_params=restore,
        reference=SimpleNamespace(is_core_mask=lambda y: torch.zeros(1, dtype=torch.bool)),
    )

    def rows(*_):
        if float(x) != 3.0:
            raise RuntimeError("injected")
        return x[None], torch.ones_like(x), x[None]

    pilot = SimpleNamespace(
        t=t,
        propose=lambda i: ([x.clone()], {}),
        panels=lambda *_: [SimpleNamespace(configurations=x)] * 2,
        groups=2,
        rows=rows,
        a=torch.eye(1, dtype=torch.float64),
        m=1,
        c=0.0,
        _eval_frozen_f=lambda *_: x[None],
    )
    with pytest.raises(RuntimeError, match="injected"):
        trusted_step(pilot, 1)
    assert float(x) == 3.0
