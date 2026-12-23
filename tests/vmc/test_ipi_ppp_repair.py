"""Small independent checks for single-state Peierls repair."""

from itertools import combinations, product

import pytest
import torch

from nqs_torch.estimator._schmidt import SchmidtFrame, weighted_pair
from nqs_torch.hamiltonian._peierls_path import Coupling
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from nqs_torch.models._factor_mixing import FactorMix
from nqs_torch.models._vibronic_response import OpenShellBonds, OrbitalResponse
from nqs_torch.optimizer._residual_selection import residual_order


def electrons(n):
    spin = [tuple(int(i in x) for i in range(n)) for x in combinations(range(n), n // 2)]
    return torch.tensor([a + b for a, b in product(spin, repeat=2)])


def test_open_shell_derivative():
    n = 4
    d = electrons(n)
    idx = {tuple(x): i for i, x in enumerate(d.tolist())}
    bond = torch.zeros(n - 1, len(d), len(d), dtype=torch.float64)
    for j, x in enumerate(d.tolist()):
        for site in range(n - 1):
            for spin in range(2):
                i = site + n * spin
                if x[i] != x[i + 1]:
                    y = x.copy()
                    y[i], y[i + 1] = x[i + 1], x[i]
                    bond[site, j, idx[tuple(y)]] = 1
    op = PeierlsChain(n)
    h = -op.t * bond.sum(0)
    ident = torch.eye(len(d), dtype=h.dtype)
    for optical in (False, True):
        anchor = OpenShellBonds(n, optical)
        q, t = anchor(d)
        torch.testing.assert_close(t, (bond @ q).T)
        torch.testing.assert_close(anchor(1 - d)[0], -q if optical else q)
        energy = q @ h @ q / (q @ q)
        torch.testing.assert_close(h @ q, q * energy)
        rhs = (torch.diff(ident[:n, :n], dim=0).T @ t.T).T * (op.g * op.t / 2)
        rhs -= q[:, None] * (q @ rhs) / (q @ q)
        predicted = (
            sum(OrbitalResponse(op.omega, op.t)(d, anchor).chunk(2, 1))
            * (-op.t * op.g / 2)
            / op.omega
        )
        predicted -= q[:, None] * (q @ predicted) / (q @ q)
        exact = torch.stack(
            [
                torch.linalg.solve(h + (w - energy) * ident, rhs[:, i])
                for i, w in enumerate(op.omega)
            ],
            1,
        )
        torch.testing.assert_close(predicted, exact, atol=2e-12, rtol=1e-10)


def test_factor_actions_and_decoupling():
    n = 4
    op = PeierlsChain(n, nmax=1)
    d = electrons(n)
    y = torch.tensor(list(product((0, 1), repeat=n)))
    x = torch.cat((d.repeat_interleave(len(y), 0), y.repeat(len(d), 1)), 1)

    def factor(z):
        t = z.double()
        return torch.polar(1 + t[:, 0], t @ torch.arange(z.shape[1], dtype=t.dtype))[:, None]

    a, b = factor(d), factor(y)
    frame = SchmidtFrame.decompose(a @ b.T).truncate(1e-9)
    for c in (0.0, 0.23):
        chain = Coupling(0.23, 0.23, c).apply(op)
        rows = chain.connections(x)
        if c:
            for actual, expected in zip(rows, op.connections(x, 0.23), strict=True):
                torch.testing.assert_close(actual, expected)

        def amp(z):
            return (factor(z[:, : 2 * n]) * factor(z[:, 2 * n :])).flatten()

        owners = torch.arange(len(x)).repeat_interleave(rows.row_offsets.diff())
        ref = (rows.diagonal * amp(x)).index_add_(0, owners, rows.values * amp(rows.states))
        h = torch.stack(
            [w * e @ v.T for w, e, v in chain.factor_actions(d, y, a, b, factor, factor)]
        ).sum(0)
        torch.testing.assert_close(h.flatten(), ref)
        normal = frame.blocks(h)[-1].norm()
        if not c:
            assert normal < 1e-10
        else:
            assert normal > 1e-3
    from tools.validation.ipi_ppp.charge_forms import charge_forms
    from tools.validation.ipi_ppp.ground_charge import ChargeEnvelope, direction

    class Source(torch.nn.Module):
        n_electronic = 2 * n
        theta = torch.zeros(1, dtype=torch.float64)

        def _columns(self, z, left, t):
            return torch.view_as_real(factor(z)).flatten(1)

        def amplitude(self, z):
            return (factor(z[:, : 2 * n]) * factor(z[:, 2 * n :]).conj()).real.flatten()

    model = ChargeEnvelope(Source())
    with torch.no_grad():
        model.weight.copy_(torch.arange(n, dtype=torch.float64) / 20)

    def columns(z):
        val = model(z)[:, None]
        return torch.cat((val, val * model.features(z[:, : 2 * n])), 1)

    psi = columns(x)
    hp = (rows.diagonal[:, None] * psi).index_add(
        0, owners, rows.values[:, None] * columns(rows.states)
    )
    we = torch.linspace(0.2, 1, len(d), dtype=torch.float64)
    wv = torch.linspace(1, 0.1, len(y), dtype=torch.float64)
    left = psi.T * torch.outer(we, wv).flatten()
    s, k = charge_forms(op, model, d, y, we, wv, 0.23, chunk=7)
    torch.testing.assert_close(s, left @ psi)
    torch.testing.assert_close(k, left @ hp)

    def gated(z):
        cols = columns(z)
        masks = torch.nn.functional.one_hot(z[:, 2 * n :].sum(1).clamp_max(2), 3)
        return torch.cat((cols[:, :1], (masks[:, :, None] * cols[:, None, 1:]).flatten(1)), 1)

    vec = gated(x)
    hv = (rows.diagonal[:, None] * vec).index_add(
        0, owners, rows.values[:, None] * gated(rows.states)
    )
    left = vec.T * torch.outer(we, wv).flatten()
    sg, kg = charge_forms(op, model, d, y, we, wv, 0.23, chunk=7, shells=3)
    torch.testing.assert_close(sg, left @ vec)
    torch.testing.assert_close(kg, left @ hv)
    lag = model.features(d)
    den = torch.ones(len(d), dtype=torch.double)
    delta, rec = direction(lag, lag[:, 0], den, 4.0)
    assert delta[0] < 0 and rec["distance"] <= 0.150000001
    with pytest.raises(ValueError):
        Coupling(0.2, -0.1, 0.0)


def test_weighted_schmidt():
    def random(n, k):
        return torch.randn(
            n, k, dtype=torch.complex128, generator=torch.Generator().manual_seed(82 + n)
        )

    u, v = random(9, 2), random(7, 2)
    u[0] = 0
    v[1] = v[2]
    a, b = random(9, 4), random(7, 4)
    we, wv = torch.arange(1, 10).double(), torch.arange(2, 9).double()
    psi = u @ v.T
    q, r, e = weighted_pair(psi, a @ b.T, we, wv)
    assert r[0].norm() > 0
    frame = SchmidtFrame.decompose(q).truncate(1e-10)
    parts = frame.blocks(r)
    torch.testing.assert_close(sum(parts), r)
    torch.testing.assert_close(sum(z.norm() ** 2 for z in parts), r.norm() ** 2)
    small = frame.normal_products(a * we.sqrt()[:, None], b * wv.sqrt()[:, None])
    norm = (psi * we.sqrt()[:, None] * wv.sqrt()).norm()
    torch.testing.assert_close((small.left * small.values) @ small.right.mH, parts[-1] * norm)
    torch.testing.assert_close(weighted_pair(psi, a @ b.T + 400 * psi, we, wv)[1], r)
    with pytest.raises(ValueError):
        weighted_pair(psi, a @ b.T, -we, wv)


def test_scores_and_zero_start():
    x = torch.eye(5, dtype=torch.complex128)
    q = x[:, 0]
    h = x[:, 1] + 0.5j * x[:, 2]
    a = torch.stack([x[:, 1], 2 * x[:, 1], 1j * x[:, 2], x[:, 2]], 1)
    order, gain = residual_order(q, h, a, a, 4)
    assert order == [0, 2] and gain == pytest.approx([1, 0.25])
    extra, remaining = residual_order(q, h, a, a, 4, existing=1)
    assert extra == [2] and remaining == pytest.approx([0.25])
    m = FactorMix(x[:, :2], x[:, 2:4])
    out = m(x, torch.ones((len(x), 1)))
    torch.testing.assert_close(out, x)
    out.real.sum().backward()
    torch.testing.assert_close(m.theta.grad, torch.ones_like(m.theta))


def test_local_layers():
    from nqs_torch.models._vibronic_layers import MirrorCharge, PairCreation

    charge = MirrorCharge(4)
    x = electrons(4)
    f = charge.features(x)
    torch.testing.assert_close(f, charge.features(1 - x))
    torch.testing.assert_close(f, charge.features(x.view(-1, 2, 4).flip(2).flatten(1)))
    alpha = torch.tensor([0.2, 0.0, -0.2], dtype=torch.float64)
    beta = torch.tensor([0.13, 0.13], dtype=torch.float64)
    model = PairCreation(alpha, beta, 2)
    words = torch.tensor(list(product(range(3), repeat=3)))
    y = model(words)
    torch.testing.assert_close(y, model(words.flip(1)) * (1 - 2 * words.sum(1).remainder(2)))
    b = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64).sqrt(), -1)
    eye = torch.eye(3, dtype=b.dtype)
    ops = [
        torch.kron(torch.kron(u, v), w) for u, v, w in ((b, eye, eye), (eye, b, eye), (eye, eye, b))
    ]
    gen = sum(a * op for a, op in zip(alpha, ops, strict=True))
    gen = gen + beta[0] * (ops[0] @ ops[1]) + beta[1] * (ops[1] @ ops[2])
    torch.testing.assert_close(y, torch.linalg.matrix_exp(gen)[:, 0])
    y.sum().backward()
    assert model.single.grad is not None and model.single.grad.isfinite().all()


def test_complex_creation_at_zero():
    from nqs_torch.models._vibronic_layers import PairCreation

    coeff = torch.zeros(2, dtype=torch.complex128)
    m = PairCreation(coeff, coeff[:1], 2)
    words = torch.tensor([[0, 0], [1, 0], [1, 1], [2, 1]])
    torch.testing.assert_close(m(words), coeff.new_tensor([1, 0, 0, 0]))
    m(words).imag.sum().backward()
    torch.testing.assert_close(m.single.grad, coeff.new_tensor([1j, 0]))
    torch.testing.assert_close(m.pair.grad, coeff.new_tensor([1j]))
    with pytest.raises((IndexError, RuntimeError)):
        m(torch.tensor([[-1, 0]]))
    with torch.no_grad():
        m.single.copy_(coeff.new_tensor([1j, 0.5]))
        m.pair.copy_(coeff.new_tensor([-0.25j]))
    torch.testing.assert_close(m(words), coeff.new_tensor([1, 1j, 0.25j, 0]))


def test_lifted_readout_checkpoint_and_reordered_columns(tmp_path, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from tools.validation.ipi_ppp.lift import WithHeads

    class Pair(torch.nn.Module):
        n_electronic = 2

        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([0.5, -0.25], dtype=torch.float64))

        def _columns(self, x, left, t):
            return x.double() * t if left else x.double()

        def chart(self, indices):
            mix = torch.cat(
                (self.theta[:, None], torch.eye(2, dtype=self.theta.dtype)[:, indices]), 1
            )
            return SimpleNamespace(mix=mix, left=lambda x: x.double(), right=lambda x: x.double())

    x = torch.tensor(list(product((0, 1), repeat=4)))
    u = torch.eye(2, dtype=torch.float64)
    m = WithHeads(Pair(), u, u.flip(1))
    assert list(dict(m.named_parameters())) == ["theta"]
    saved = deepcopy(m.state_dict())
    amp = m.amplitude(x).detach()
    torch.testing.assert_close(amp, (x[:, :2] * x[:, 2:]).double() @ m.anchor)
    with torch.no_grad():
        m.theta.add_(torch.tensor([0.1, -0.1, 0.05, -0.04], dtype=u.dtype))
    idx = torch.tensor([3, 1, 2, 0])
    view = m.chart(idx)
    jac = torch.func.jacfwd(lambda t: m.amplitude(x, t))(m.theta)
    torch.testing.assert_close(view(x)[:, 0], m.amplitude(x))
    torch.testing.assert_close(view(x)[:, 1:], jac[:, idx])
    torch.testing.assert_close(m.model.theta, m.anchor)
    assert torch.linalg.matrix_rank(jac) == 4
    m.load_state_dict(saved)
    torch.testing.assert_close(amp, m.amplitude(x))

    # A second pilot must leave the old coefficients live and its own template frozen.
    mapping = torch.eye(4, dtype=u.dtype)[:, :1]
    nested = WithHeads(m, mapping, mapping.roll(1, 0))
    with torch.no_grad():
        nested.theta.add_(0.02)
    chart = nested.chart()
    exact = torch.func.jacfwd(lambda t: nested.amplitude(x, t))(nested.theta)
    torch.testing.assert_close(chart(x)[:, 1:], exact)
    torch.testing.assert_close(chart(x)[:, 0], nested.amplitude(x))
    assert list(dict(nested.named_parameters())) == ["theta"]

    import json

    from tools.validation.ipi_phase6.seal import digest
    from tools.validation.ipi_ppp.lift import resume

    monkeypatch.chdir(tmp_path)
    origin = {"tau": 0.0}
    prior = origin
    for j, layer in enumerate((nested.model, nested), 1):
        folder = tmp_path / "runs/ipi_ppp_repair/validation" / str(j)
        folder.mkdir(parents=True)
        init = folder / "before.pt"
        start = torch.cat((layer.anchor, layer.theta.new_zeros(layer.left_map.shape[1])))
        torch.save(dict(theta=start, left=layer.left_map, right=layer.right_map), init)
        out = folder / "step0.pt"
        tau = j / 8
        torch.save(dict(theta=layer.theta.detach(), seed=2, cursor=j, delta=0.125, tau=tau), out)
        event = dict(checkpoint=digest(out), accepted=True, next_cursor=j, trial=tau)
        log = dict(job=str(j), origin=prior, initial=digest(init), events=[event], seed=2, end=tau)
        (folder / "log.json").write_text(json.dumps(log))
        prior = dict(parent=str(j), tau=tau, delta=0.125, sha=event["checkpoint"])
    with torch.no_grad():
        restored, state, info = resume(Pair(), origin, "2")
        assert info == prior and state["generation"] == 2
        torch.testing.assert_close(restored.amplitude(x), nested.amplitude(x))


def test_ground_direct_defaults_to_energy_sr():
    from tools.validation.ipi_ppp.split import protocol

    assert protocol("gs", "direct", None) == "sr"
    assert protocol("opt", "direct", None) == "ipi"
    assert protocol("gs", "direct", "ipi") == "ipi"
    with pytest.raises(ValueError):
        protocol("gs", "direct", "invalid")


def test_frozen_ground_line():
    from tools.validation.ipi_ppp.ground_line import held_fraction

    a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    b = torch.tensor([1.0, 1.0], dtype=torch.float64)
    frame = torch.tensor([[1.0, 0.25], [0.0, 0.75]], dtype=a.dtype)
    g = frame.T @ frame
    v = frame @ (a + (b - a) / 3)
    h = frame.T @ (-torch.outer(v, v)) @ frame
    skew = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=a.dtype)
    assert held_fraction(a, b, g, h + skew + 99 * g) == pytest.approx(1 / 3)
    assert held_fraction(a, b, g, torch.diag(b - a)) == 0.0
    assert held_fraction(a, b, g, -torch.diag(b - a)) == 1.0
    with pytest.raises(ArithmeticError):
        held_fraction(a, a, g, h)
