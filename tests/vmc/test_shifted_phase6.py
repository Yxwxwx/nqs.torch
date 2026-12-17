"""Independent references for conditional fusion on frozen weighted rows."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t

R, C = t.float64, t.complex128


@pytest.fixture
def vi(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    with t.random.fork_rng(devices=[]):
        t.random.set_rng_state(t.Generator().manual_seed(661994).get_state())
        yield SimpleNamespace(
            **{s: import_module("_st_" + s) for s in ("fusion", "block", "readout", "correction")}
        )


def close(x, y, tol=1e-10):
    t.testing.assert_close(x, y, rtol=tol, atol=tol)


def test_shared_extraction_and_envelope(vi):
    for dtype in (R, C):
        n, p, k = 31, 7, 3
        a, b = -0.85, 0.65
        h = vi.block.herm(t.randn(n, n, dtype=dtype)) / n**0.5
        f = t.randn(n, p, dtype=dtype)
        f[0] = 0
        idx = t.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 17, 20])
        scale = t.linspace(0.3, 2.0, len(idx), dtype=R).sqrt()[:, None]
        x = f[idx] * scale
        y = (h @ f)[idx] * scale
        assert y[0].norm() > 0
        info = vi.fusion.fusion(x, y, (a, b), k, interior=True)
        assert info["skew"] > 0
        close(info["energy"], vi.block.extract(x, y).energy)
        folded, count = vi.block.inertia(x, y, (a, b))
        close(info["fold_values"], folded.flip(0) / (b - a) ** 2)
        assert count == info["count"] == info["st_count"] == int((info["bridge_values"] < 0).sum())
        floor, limits = vi.block.readout_limits(x, y, k, (a, b))
        assert limits is not None
        assert abs(limits["margin"] - float(info["st_margin"])) < 1.0e-10
        assert abs(floor - float(info["exterior"][-k])) < 1.0e-10
        d = a * x - y
        mid = (a + b) * 0.5 * x - y
        close(
            mid.mH @ mid - ((b - a) / 2) ** 2 * x.mH @ x,
            d.mH @ d + (b - a) * vi.block.herm(x.mH @ d),
        )
        value, g = vi.fusion.envelope(x, y, (a, b), k)
        c = info["st"]["coeff"].detach()
        data = t.stack([x, y]).requires_grad_()
        u = data[0] @ c
        v = (a * data[0] - data[1]) @ c
        loss = t.linalg.solve(v.mH @ v, vi.block.herm(u.mH @ v)).trace().real
        close(value, loss)
        close(g, t.autograd.grad(loss, data)[0], 1.0e-8)
        dx, dy = t.randn_like(x), t.randn_like(y)

        def minimum(step):
            return vi.fusion.fusion(x + step * dx, y + step * dy, (a, b), k)["st_values"][:k].sum()

        close(
            (minimum(1.0e-6) - minimum(-1.0e-6)) / 2.0e-6,
            (g.conj() * t.stack([dx, dy])).sum().real,
            1.0e-6,
        )
        change = t.linalg.qr(t.randn(p, p, dtype=dtype)).Q * t.linspace(0.6, 2.0, p, dtype=R)
        rotated = vi.fusion.fusion(x @ change, (y - 150 * x) @ change, (a - 150, b - 150), k)
        close(rotated["st_values"], info["st_values"])
        close(rotated["margin"], info["margin"])
        candidate, _ = vi.readout.trial(
            t.stack([x, y]), info["physical"][:, 1 : k + 1], mode="st", shift=a, metric="shifted"
        )
        if candidate is not None:
            assert vi.block.objective(x @ candidate, d @ candidate).value >= value - 1.0e-10


def test_window_count_is_not_identity(vi):
    f = vi.fusion
    eye = t.eye(5, dtype=R)
    y = t.diag(t.tensor([-4.0, -1.0, -0.9, -0.8, 1.0], dtype=R))
    bad = [1, 3]
    trial = f.fusion(eye[:, bad], y[:, bad], (-1.2, -0.7), 2)
    assert trial["status"] == "projected_count_matches" and trial["fold"]["sigma"] < 1.0e-14
    assert t.linalg.matrix_rank(eye[:, bad].mT @ eye[:, 1:3]) == 1
    full = f.fusion(eye, y, (-1.2, -0.7), 2)
    _, change = f.check_nested(trial, full)
    assert change == 1 and full["next_margin"] > 0
    assert f.fusion(eye, y, (-1.0, 0.0), 2)["status"] == "unresolved_pole"
    assert f.fusion(eye, y, (-1.1, -0.9), 2)["status"] == "unresolved_edge"
    with pytest.raises(ArithmeticError):
        f.fusion(eye[:, [1, 1]], y[:, [1, 1]], (-2, 0), 2)
    y[2, 2] = y[1, 1]
    with pytest.raises(ArithmeticError, match="cutoff"):
        f.envelope(eye, y, (-1.2, -0.7), 1)
    protected, _ = f.reserve(eye, eye[:, :1], eye[:, 1:3], 2)
    assert protected.size(1) == 1
    kept, _ = f.reserve(eye, eye[:, :1], eye[:, 1:3], 3)
    assert kept.size(1) == 3


def test_frozen_anchored_replay(vi):
    for dtype in (R, C):
        n, p, k = 41, 6, 3
        h = vi.block.herm(t.randn(n, n, dtype=dtype))
        bank = t.randn(n, p, dtype=dtype)
        m = t.randn(n, 2, dtype=dtype)
        m = t.cat([m, m[:, :1], bank[:, :1]], 1)
        all_rows = t.stack((bank, h @ bank))
        extras = t.stack((m, h @ m))
        a, b = all_rows[:, :26], extras[:, :26]
        c = t.linalg.qr(a[0]).R
        c = t.linalg.solve(c, t.eye(p, dtype=dtype)[:, :k])
        theta = vi.block.herm((a[0] @ c).mH @ (a[1] @ c))
        fit = vi.correction.fit_correction(a, b, c, theta, mu=0.03, radius=0.4)
        assert fit is not None and fit.step.shape == (2, k)
        z, hz = t.cat((a, b), -1) @ fit.direction
        close(z.mH @ z, t.eye(2, dtype=dtype))
        close(a[0].mH @ z, t.zeros(p, 2, dtype=dtype))
        r = a[1] @ c - (a[0] @ c) @ theta
        operator = t.kron(t.eye(k, dtype=dtype), hz.contiguous()) - t.kron(
            theta.mT.contiguous(), z.contiguous()
        )
        lhs = t.cat([operator, 0.03 * t.eye(2 * k, dtype=dtype)])
        target = t.cat([-r.mT.flatten(), t.zeros(2 * k, dtype=dtype)])
        exact = t.linalg.lstsq(lhs, target).solution.reshape(k, 2).mT
        exact *= min(1.0, 0.4 / float(t.linalg.matrix_norm(exact, ord=2)))
        close(fit.step, exact)
        close(
            vi.correction.anchored(
                r, z, hz + 17 * z, theta + 17 * t.eye(k, dtype=dtype), mu=0.03, radius=0.4
            ),
            exact,
        )
        trial = t.cat((all_rows, extras), -1) @ fit.readout(c)
        close(trial[1], h @ trial[0])
        gain, _ = vi.correction.fixed_gain(all_rows[:, 26:], extras[:, 26:], c, theta, fit)
        old = (h @ bank @ c - bank @ c @ theta)[26:]
        new = (h @ trial[0] - trial[0] @ theta)[26:]
        close(gain, 1 - (new.norm() / old.norm()) ** 2)
        assert vi.correction.fit_correction(a, a, c, theta) is None


def test_rectangular_correction_tangent(vi):
    response = import_module("_st_response")

    class Wave(t.nn.Module):
        def __init__(self, f):
            super().__init__()
            self.theta = t.nn.Parameter(t.ones(4, dtype=R))
            self.f = f

        def amplitude(self, x):
            return self.f[x[:, 0]] @ self.theta.to(self.f.dtype)

    for dtype in (R, C):
        s = t.tensor
        op = response.OneHop(
            t.arange(4),
            t.randn(4, dtype=R),
            s([0, 1, 1, 2, 3]),
            s([1, 4, 5, 0, 2]),
            t.randn(5, dtype=dtype),
            t.rand(6, dtype=R),
            s([0, 1, 0, 3, 2, 1]),
            t.arange(6)[:, None],
        )
        f = t.randn(6, 2, 4, dtype=dtype)
        f[0] = 0
        wave = Wave(f)
        x, hx = t.randn(2, 6, 2, dtype=dtype)
        theta = vi.block.herm(t.randn(3, 3, dtype=dtype))
        v = t.linalg.qr(t.randn(3, 2, dtype=dtype)).Q
        opj = vi.correction.ResidualTangent.neural(op, wave, (x, hx), theta, v, chunk=3)

        def explicit(direction):
            m, neg = op.apply(f @ direction.to(dtype))
            c = t.linalg.lstsq(x, m).solution
            return (-neg - hx @ c) @ v.mH - (m - x @ c) @ v.mH @ theta

        vec = t.randn(4, dtype=R)
        y = t.randn(6, 3, dtype=dtype)
        close(opj.push(vec), explicit(vec))
        close(vec @ opj.pull(y), (explicit(vec).conj() * y).real.sum())

        def flatten(z):
            return t.view_as_real(z).flatten() if z.is_complex() else z.flatten()

        jac = t.stack([flatten(explicit(i)) for i in t.eye(4, dtype=R)], 1)
        matrix = t.cat((jac, 0.03 * t.eye(4, dtype=R)))
        exact = t.linalg.lstsq(matrix, t.cat((-flatten(y), t.zeros(4, dtype=R)))).solution
        path = opj.solve(y, steps=4, mu=0.03)
        close(path[-1][0], exact, 1e-8)
        with t.no_grad():
            wave.theta.add_(1)
        with pytest.raises(RuntimeError, match="changed"):
            opj.push(vec)


def test_protected_expansion_and_veto(vi):
    cycle = import_module("_st_cycle")
    confirm = import_module("_st_confirm")
    for dtype in (R, C):
        x = t.eye(9, dtype=dtype)
        h = t.diag(t.arange(9, dtype=R).to(dtype))
        c = x[:, 1:3] + 0.05 * x[:, 5:7]
        a = t.cat((x[:, :1], c, x[:, 3:5]), 1)
        frame = cycle.Frame(a, c, (a[:, :1], x[:, 3:4]))
        data = t.stack((x, h))
        win = (0.6, 2.6)
        assert confirm.confirm(data, 9, c, c)["status"] != "accepted"
        repeated = data.repeat(1, 17, 1)
        assert confirm.confirm(repeated, 9, c, x[:, 1:3])["status"] == "accepted"
        seen = []

        def draw(role):
            assert role not in seen
            seen.append(role)
            return data, 9

        new, info = cycle.cycle(
            data,
            frame,
            win,
            draw,
            directions=x[:, 5:7],
            explore=x[:, 7:],
            mode="physical",
            limit=7,
            protect_fold=True,
        )
        assert info["status"] == "accepted"
        assert {"monitor", "confirm", "screen"}.issubset(seen)
        close(new.report @ new.report.mH, x[:, 1:3] @ x[:, 1:3].mH)
        close(new.active @ new.active.mH @ x[:, :4], x[:, :4])
        seen.clear()
        stop, info = cycle.cycle(data, new, win, draw, mode="st", limit=7)
        close(stop.report, new.report)
        assert stop.stalls == 1 and info["status"] != "accepted"


def test_spin_scalar_tree_probes(vi):
    from itertools import product

    tree = import_module("_st_discovery").CoupledHeads
    radial = import_module("_st_radial").SpinRadial
    rows = t.tensor(list(product(range(4), repeat=4)))
    center = t.tensor([[1, 2, 1, 2], [3, 3, 0, 0], [3, 3, 0, 0]])
    wave = tree(center, seed=3, transfers=[(), ((0, 2), (1, 3)), ((0, 3), (0, 3))])
    x = wave(rows)
    close(x.norm(dim=0), t.ones(3, dtype=R))
    # S+ acting independently at each beta single annihilates all singlets.
    up = t.zeros_like(x)
    for i in range(4):
        mask = rows[:, i] == 2
        index = t.where(mask)[0] - 4 ** (3 - i)
        up.index_add_(0, index, x[mask])
    close(up, t.zeros_like(up))
    mask = ((rows == 1).sum(1) == (rows == 2).sum(1)) & (((rows & 1) + (rows >> 1)).sum(1) == 4)
    y = radial(center, 0, rho=0)(rows[mask])
    close(y.norm(dim=0), t.ones(3, dtype=R))
    assert (y[:, 0] * y[:, 1]).abs().max() == 0


def test_immutable_growth_maps(vi):
    heads = import_module("_st_heads")
    x = t.randn(34, 3, dtype=C)
    h = vi.block.herm(t.randn(34, 34, dtype=C))
    hidden = []

    def features(_):
        z = t.randn(34, 7, dtype=C)
        hidden.append(z)
        return (lambda rows: z[rows]), z

    rows = t.arange(len(x))

    def measure(fn):
        values = fn(rows)
        return t.stack((values, h @ values))

    def initial(idx):
        return x[idx]

    model, block, history = heads.learn_columns(
        measure(initial),
        initial,
        None,
        features=features,
        measure=measure,
        diagonal=None,
        rounds=4,
        limit=3,
        save_maps=True,
        stop_before_growth=lambda k: k == 3,
    )
    bank = x
    after = None
    for j, (before, after) in enumerate(heads.growth_maps(history)):
        if j < len(hidden):
            bank = t.cat([bank, hidden[j] @ history[j]["hidden_map"]], 1)
        assert before.size(1) >= after.size(1)
        close((bank @ after).mH @ (bank @ after), t.eye(after.size(1), dtype=C))
    assert after is not None
    close(bank @ after, model(rows))
    close(block, measure(model))


def test_outer_driver_replays_and_rolls_back(vi):
    api = import_module("_st_subspace")
    rounds = import_module("_st_outer").FusionRounds
    levels = t.tensor([-1.0, 0.0, 0.0, 0.07, 0.6, 1.0, 1.2, 1.3], dtype=R)
    basis = t.eye(len(levels), dtype=C)
    h = t.diag(levels).to(C)
    seen = []

    def bank(n, fail=False):
        def measure(op, stream, index, multiplier):
            seen.append((stream, index, n))
            if fail and stream.endswith("/screen"):
                raise ArithmeticError("injected failure after fit")
            x = basis[:, :n]
            return api.Measurements(t.stack((x, op @ x)), len(x))

        return measure

    original = bank(6)

    def grow(old, batch, c, step, discover):
        assert old is original and batch.data.shape[-1] == 6
        assert c.shape == (6, 4)
        return bank(8, fail=step == 0), 7

    state = api.NeuralSpace(
        original, rank=5, pretrain=0, refine=2, expansions=0, outer=rounds(grow)
    )
    for target in (dict(roots=[1, 2]), dict(window=(-0.2, 0.05))):
        seen.clear()
        driver = api.STNQS(h, variational_state=state, **target)
        out = driver.run()
        assert out["role"] == "native_auto" and out["termination"] == "budget"
        assert out["steps"][0]["status"] == "numerical_rejection"
        assert out["steps"][1]["report_source"] == "locator"
        assert out["coeff"].size(0) == 8 and state.measure is original
        close(out["physical_ritz"], levels[1:3])
        assert ("fusion/0/screen", 0, 8) in seen and ("fusion/1/train", 0, 6) in seen
        assert len(set(seen)) == len(seen) and seen[-1] == ("endpoint", 0, 8)
