"""Independent oracles for the validation-only neural block solver."""

import math
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nqs_torch.estimator._shifted import shifted_rows
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.gradient._linear import LinearDerivatives
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

from .test_shifted_target import C, R, _close, _system


@pytest.fixture
def st(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools" / "validation"))
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(torch.Generator().manual_seed(45117).get_state())
        yield SimpleNamespace(**{k: import_module("_st_" + k) for k in ("response", "block")})


def test_unchanged_scalar_rows_and_tangents(st):
    h, model, state = _system()
    with pytest.raises(ValueError, match="one state"):
        shifted_rows(h, MultiState(h.space, model=[model, model], sampling=ExactSum()), 0.5, 0.0)
    reference = shifted_rows(h, state, 0.5, 0.0)
    x = reference.batch.configurations
    w = reference.batch.normalized_weights(state.parallel) * (-reference.batch.log_measure).exp()
    op = st.response.OneHop.build(h, x, w)
    actual = op.evaluate(lambda x: st.response.amplitudes(model, x), 0.5)
    _close(actual[:, :, 0], torch.stack([reference.f, reference.a]) * reference.scale.exp())
    lin = LinearDerivatives(reference.operator, reference.layout, reference.scale, C)
    v = torch.arange(reference.layout.n_parameters, dtype=R)
    _close(
        op.push(RealParameterLayout(model), v, 0.5)[:, :, 0], lin.push(v) * reference.scale.exp()
    )


def test_sparse_joint_node_weights_and_adjoint(st):
    h, _, _ = _system(size=8)

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.x = nn.Parameter(torch.arange(24, dtype=R).view(8, 3) / 10)
            with torch.no_grad():
                self.x[0].zero_()
            self.head = nn.Parameter(torch.arange(9, dtype=R).view(3, 3))

        def amplitude(self, x):
            b = torch.tanh(self.x[x[:, 0]])
            return torch.complex(b @ self.head, b)

    model = Shared()
    x = torch.tensor([[4], [0], [1], [4], [3]])
    w = torch.tensor([0.5, 1.0, 0.4, 0.3, 1.1], dtype=R)
    op = st.response.OneHop.build(h, x, w)
    f = model.amplitude(torch.arange(8)[:, None])
    direct = torch.stack([f, 0.25 * f - h._mat @ f])[:, x[:, 0]] * w.sqrt()[None, :, None]
    observed = op.evaluate(model.amplitude, 0.25, chunk=3)
    _close(observed, direct)
    fixed = st.response.FrozenRows
    assert fixed.prepare(h, x, w, tile=2, max_bytes=1) is None
    replay = fixed.prepare(h, x, w, tile=2, max_bytes=4096)
    assert replay is not None and replay.retained_bytes <= 4096
    seen = []

    def record(rows):
        assert rows.dtype == torch.long
        seen.extend(rows[:, 0].tolist())
        return model.amplitude(rows)

    _close(replay.evaluate(record, 0.25, chunk=3), direct)
    assert sorted(seen) == list(range(8))
    seen.clear()
    with torch.no_grad():
        _close(replay.evaluate(record, 0.25, chunk=3), direct)
        assert sorted(seen) == list(range(8))
        with pytest.raises(ValueError, match="inconsistent"):
            replay.evaluate(lambda rows: model.amplitude(rows)[:, : len(rows)], chunk=3)
    _close(replay.evaluate(lambda rows: -model.amplitude(rows), 0.25), -direct)
    # A sparse pilot has no support on the other four rows. Check coherent
    # complex propagation, including interference at those exterior nodes.
    rows = x[1:]
    pilot = torch.randn(4, 2, dtype=C)
    dense = pilot.new_zeros(8, 2)
    dense[rows[:, 0]] = pilot
    q = torch.linalg.qr(dense).Q
    action = h._mat @ q
    mass = (action - q @ (q.mH @ action)).abs().square().sum(1)
    for mix in (torch.eye(2, dtype=C), torch.tensor([[1j, 2], [0, -0.2]], dtype=C)):
        states, score = st.response.residual_mass(h, rows, pilot @ mix)
        _close(score, mass[states[:, 0]])
        _close(score.sum(), mass.sum())
    with pytest.raises(ValueError, match="repeated"):
        st.response.residual_mass(h, x, f[x[:, 0]])
    layout = RealParameterLayout(model)
    v = torch.randn(layout.n_parameters, dtype=R)
    g = torch.randn_like(observed)
    grad = torch.autograd.grad((g.conj() * direct).sum().real, layout.parameters)
    actual = op.pullback(layout, g, 0.25, chunk=3)
    _close(actual, layout.flatten(grad))
    # The fresh head can have a different output rank than the hidden bank.
    # Compare with the dense complex adjoint, including repeated rows.
    pair = torch.randn(2, len(x), 3, dtype=C)
    expected = direct.flatten(0, 1).mH @ pair.flatten(0, 1)
    _close(replay.project_heads(model.amplitude, pair, 0.25, chunk=3), expected)
    # An uncompressed cache produces physical ket cotangents even outside
    # the sampled bra set. Complex shifts require conjugation on the pull.
    shift = 0.25 + 0.2j
    identity = torch.eye(8, dtype=C)
    jac = torch.stack((identity, shift * identity - h._mat))[:, x[:, 0]] * w.sqrt()[None, :, None]
    dense_pull = jac.flatten(0, 1).mH @ pair.flatten(0, 1)
    _close(replay.pull(pair, shift), dense_pull[replay.keys])
    _close(op.pull(pair, shift), dense_pull[op.states[:, 0]])
    # Compare a real ST loss with the independent complex gradient of a
    # zero-initialized additive readout, without differentiating a QR.
    readout = torch.zeros(direct.size(2), 2, dtype=C, requires_grad=True)
    center, shifted = pair[:, :, :2] + direct.detach() @ readout
    loss = torch.linalg.solve(shifted.mH @ shifted, shifted.mH @ center).trace().real
    reference = torch.autograd.grad(loss, readout)[0]
    force = st.block.objective(*pair[:, :, :2]).cotangent
    _close(replay.project_heads(model.amplitude, force, 0.25, chunk=2), reference)
    with pytest.raises(ValueError, match="cotangent"):
        replay.project_heads(model.amplitude, pair[:, :-1])
    _close(actual @ v, (g.conj() * op.push(layout, v, 0.25, chunk=3)).sum().real)
    assert actual[:3].norm() > 0
    block = import_module("_st_tangent").Tangent(
        op, model, mode="fold", shift=0.25, metric="shifted", metric_shift=-0.1, chunk=3
    )
    _close(block.pull(block.push(v)) @ v, block.push(v).abs().square().sum())
    answer = block.solve(0.1)
    delta = answer.direction
    assert (
        block.pull(block.push(delta)) + 0.1 * delta + block.force
    ).norm() <= 1.0e-8 * block.force.norm()
    with torch.no_grad():
        model.head.add_(1)
    with pytest.raises(RuntimeError, match="model changed"):
        block.push(v)


def test_trace_cotangents_and_gauge(st):
    g = torch.Generator().manual_seed(365)

    def rnd(*shape):
        return torch.randn(shape, dtype=C, generator=g)

    x, y = rnd(2, 17, 3).requires_grad_().unbind()
    t = rnd(3, 3) + 3 * torch.eye(3)
    for mode in ("st", "fold", "physical"):
        o = st.block.objective(x, y, mode)
        _close(o.value, st.block.objective(x @ t, y @ t, mode).value)
        d, tgt = {
            "st": (y.mH @ y, x.mH @ y),
            "fold": (x.mH @ x, y.mH @ y),
            "physical": (x.mH @ x, x.mH @ y),
        }[mode]
        loss = torch.linalg.solve(d, tgt).trace().real
        _close(loss, o.value)
        _close(torch.stack(torch.autograd.grad(loss, (x, y))), o.cotangent)
        _close(st.block.objective(x[:, :1], y[:, :1], mode).value, (tgt[0, 0] / d[0, 0]).real)
        dx, dy = rnd(2, 17, 3).unbind()

        def value(t):
            return st.block.objective(x + dx * t, y + dy * t, mode).value

        eps = 1.0e-5
        fd = (value(eps) - value(-eps)) / (2 * eps)
        _close(fd, (torch.stack((dx, dy)) * o.cotangent.conj()).sum().real)
        if mode == "st":
            slope = import_module("_st_readout").energy_translation_slope
            _close(slope(x, y), -(x.conj() * o.cotangent[1]).sum().real)
            _close(slope(x @ t, y @ t), slope(x, y))
            upper = st.block.objective(x, y - eps * x).value
            lower = st.block.objective(x, y + eps * x).value
            _close(slope(x, y), (upper - lower) / (2 * eps))
    with pytest.raises(ArithmeticError):
        st.block.objective(x, y * 0)
    with pytest.raises(ArithmeticError):
        st.block.objective(x[:, [1, 1]], y[:, :2])


def test_horizontal_force_and_matrix_free_metric(st):
    x = torch.randn(16, 3, dtype=C)
    a = st.block.herm(torch.randn(16, 16, dtype=C))
    y = a @ x
    u = st.block.objective(x, y)
    v = st.block.objective(x, y, horizontal=True)
    _close(u.cotangent[0] + a @ u.cotangent[1], a @ v.cotangent[1])
    metric = st.block.Metric(y)
    j = torch.randn(8, 16, 3, dtype=C)
    b = torch.randn(8, dtype=R)
    direction = (j * b[:, None, None]).sum(0)
    design = torch.stack([metric.push(d).flatten() for d in j], dim=1)
    mv = (j.conj() * metric.matvec(direction)).sum((1, 2)).real
    _close(mv, (design.mH @ design).real @ b)
    target = 2 * metric.remove_vertical(x) @ metric.z
    _close((design.mH @ target.flatten()).real, (j.conj() * v.cotangent[1]).sum((1, 2)).real)
    p = torch.linalg.qr(x).Q
    e = torch.tensor([0.1, 0.1, 0.3], dtype=R)
    mix = torch.randn(3, 3, dtype=C)
    mix = mix @ torch.diag(torch.tensor([1.0, 0.2, 0.01], dtype=C))
    w = st.block.objective(p[:6] @ mix, (p[:6] * e) @ mix, horizontal=True)
    assert w.cotangent.norm() < 1.0e-9


def test_extraction_invariance_and_missing_direction(st):
    levels = torch.tensor([-1.0, 0.1, 0.1, 0.2, 0.4], dtype=R)
    x = torch.eye(5, dtype=C)
    h = x * levels
    mix = torch.randn(5, 5, dtype=C) + 5 * x
    for method in ("ritz", "ls"):
        result = st.block.extract(x @ mix, h @ mix, origin=-4.0, required=5, method=method)
        _close(result.energy.real, levels)
        assert result.usable
    _, lower = st.block.inertia(x[:, :3], h[:, :3], (0.0, 0.3))
    assert lower == 2
    assert st.block.inertia(x, h, (0.0, 0.3))[1] == 3
    assert st.block.inertia(x, h + x, (1.0, 1.3))[1] == 3
    bad = x[:, :2] @ torch.tensor([[0, 1], [-1, 0]], dtype=C)
    result = st.block.extract(x[:, :2], bad, method="ls")
    assert not result.usable and result.energy.imag.abs().min() > 0.9
    with pytest.raises(ArithmeticError):
        st.block.extract(x[:, [1, 1]], h[:, [1, 1]], required=2)


def test_exterior_proposal_on_an_enlarged_core(st):
    guide_type = import_module("_st_strata").TableCoreGuide
    rows = torch.tensor([[4], [0], [5]])
    core = torch.cat((rows, torch.tensor([[2]])))
    tail = torch.tensor([1, 3, 6, 7])
    weights = torch.arange(1, 5, dtype=R)
    for complex_h in (False, True):
        h, _, _ = _system(complex_h, size=8)
        prior = guide_type(h.space, core, tail, weights, uniform=0.02)
        fingerprint = prior.fingerprint()
        f = torch.randn(len(rows), 2, dtype=h._mat.dtype)
        field = h._mat[tail][:, rows[:, 0]] @ torch.linalg.qr(f).Q
        mass = field.abs().square().sum(1)
        sparse = mass.clone()
        sparse[mass.argsort()[:-2]] = 0
        expected = 0.25 * prior.mass + 0.75 * sparse / sparse.sum()
        mix = torch.tensor([[1, 1], [0, 2]], dtype=f.dtype)
        for phi in (f, f @ mix, torch.cat((f, f[:, :1]), dim=1)):
            result = prior.with_exterior(h, rows, phi, limit=2, max_bytes=4096, tile=1)
            assert result is not None
            updated, coverage = result
            _close(coverage, sparse.sum() / mass.sum())
            assert updated.uniform == prior.uniform and torch.equal(updated.ids, tail)
            _close(updated.mass, expected)
            draw = updated.draw(len(core) + 64, torch.Generator().manual_seed(17))
            ids = draw.configurations[len(core) :, 0]
            law = 0.02 / len(tail) + 0.98 * expected[torch.searchsorted(tail, ids.contiguous())]
            _close(draw.quadrature_weights()[len(core) :], 1 / (64 * law))
        assert prior.fingerprint() == fingerprint
        assert prior.with_exterior(h, rows, f, limit=2, max_bytes=1) is None
        with pytest.raises(ValueError, match="distinct"):
            prior.with_exterior(h, rows[[0, 0, 2]], f, limit=2, max_bytes=4096)
        with pytest.raises(ValueError, match="core"):
            prior.with_exterior(h, rows + 1, f, limit=2, max_bytes=4096)


def test_shift_independent_readout_floor(st):
    floors = st.block.residual_floors
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        for dtype in (R, C):
            # Three orthonormal features. The exterior has just two rows.
            x = torch.eye(5, 3, dtype=dtype, device=device)
            hx = x.clone()
            hx[3, 0], hx[4, 2] = 3, 2
            expected = x.real.new_tensor([0, 2, 3])
            mix = torch.randn(3, 3, dtype=dtype, device=device) + 5 * x[:3]
            _close(floors(x @ mix, (hx - 127 * x) @ mix), expected)
            # The lower bound is tight for columns 1 and 2.
            a, b = x[:, 1:], hx[:, 1:]
            _close(torch.linalg.matrix_norm(b - a @ (a.mH @ b), ord=2), expected[1])
            trial = torch.linalg.qr(mix[:, :2]).Q
            a, b = x @ trial, hx @ trial
            assert torch.linalg.matrix_norm(b - a @ (a.mH @ b), ord=2) >= expected[1] - 1.0e-10
            # Coincident centers with different actions invalidate truncation.
            with pytest.raises(ArithmeticError, match="rank"):
                floors(x[:, [0, 0, 2]], hx)


def test_radial_spin_projection_on_open_shells(st):
    from nqs_torch import HamiltonianDriver
    from nqs_torch.estimator import SpinSquaredOperator

    radial = import_module("_st_radial")
    cls = radial.SpinRadial
    charge = import_module("_st_charge")
    strata = import_module("_st_strata")
    occ = radial.occupations
    h1 = torch.randn(6, 6, dtype=R)
    h1 = h1 + h1.mT
    eri = torch.randn(231, dtype=R)
    for ne, ms in [(4, 0), (6, 2), (8, 0)]:
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(6, target=driver.Q(ne, ms))
        h = driver.get_qc_hamiltonian(h1e=h1.numpy(), g2e=eri.numpy(), ecore=0.3)
        space = h.space
        x = space.index.unrank(torch.arange(space.index.dimension))
        op = st.response.OneHop.build(SpinSquaredOperator(space), x, torch.ones(len(x), dtype=R))
        fn = cls(x[::9], ms)
        b, s = op.evaluate(fn, ms * (ms + 2) / 4)
        assert b.norm() > 0 and s.norm() < 1.0e-11

        centers = x[::9]
        cost = charge.ChargeEnergy(h1, eri, 0.3, ms)
        op = st.response.OneHop.build(h, x, torch.ones(len(x), dtype=R))
        mask = (occ(x)[:, None] == occ(centers)[None, :]).all(2)
        local = cls(centers, ms, rho=radial.response_decay(6, ne, 32))(x)
        assert ((local * ~mask).square().sum(0) <= 1 / 32).all()
        # The shared-width derivative is a ket function, including off
        # the sampled centers. Check both channels against full replay.
        layer = cls(centers, ms, rho=0.15)
        before = layer(x)
        tangent = op.evaluate(layer.log_decay_tangent, shift=0.3)
        assert not tangent[0][mask].any()
        assert tangent[0].norm() > 0
        eps = 1.0e-3
        plus, minus, far, back = (
            op.evaluate(cls(centers, ms, rho=0.15 * math.exp(t)), shift=0.3)
            for t in (eps, -eps, 2 * eps, -2 * eps)
        )
        _close(tangent, (8 * (plus - minus) - (far - back)) / (12 * eps))
        _close(layer(x), before)
        if torch.cuda.is_available():
            cuda_tangent = layer.cuda().log_decay_tangent(x.cuda())
            _close(cuda_tangent.cpu(), tangent[0])
        f, minus_hf = op.evaluate(
            lambda y, fn=fn, centers=centers: (
                fn(y) * (occ(y)[:, None] == occ(centers)[None, :]).all(2)
            ),
            0.0,
        )
        _close(f, b * mask)
        _close(f.norm(dim=0), torch.ones(len(centers), dtype=R))
        energy = cost.projected(centers)
        _close(-(f * minus_hf).sum(0), energy)
        # Count the cost of all spin partners even if few are in the sample.
        # Padding exercises keys longer than one machine word.
        padded = torch.nn.functional.pad(centers, (30, 10))
        mass = energy.square()
        representatives, score = charge.spin_group_priority(padded, mass, ms)
        patterns = occ(representatives[:, 30:36])
        matches = (patterns[:, None] == occ(centers)[None, :]).all(2)
        sizes = (patterns[:, None] == occ(x)[None, :]).all(2).sum(1)
        assert (matches.sum(0) == 1).all()
        _close(score * sizes, matches.to(R) @ mass)
        assert cost.projected(cost.descend(centers, projected=True))[0] <= energy.min() + 1e-12
        required = centers[:2]
        core = charge.spin_closed_core(centers, -energy, 32, ms, required=required)
        expected = (occ(x)[:, None] == occ(core)[None, :]).all(2).any(1)
        assert len(core) == int(expected.sum()) <= 32
        assert torch.isin(space.index.rank(required), space.index.rank(core)).all()
        with pytest.raises(ValueError, match="exceed"):
            charge.spin_closed_core(centers, -energy, 1, ms, required=centers)
        batch = strata.CoreGuide(space, core).draw(len(core) + 48, torch.Generator())
        w = batch.quadrature_weights()
        assert (w[: len(core)] == 1).all()
        _close(w.sum(), w.new_tensor(len(x)))
        prior = strata.TableCoreGuide(
            space, core, torch.arange(len(x)), torch.ones(len(x), dtype=R), uniform=0.02
        )
        ordered = x[prior.ranks]
        heads = torch.randn(len(core), 2, dtype=C)
        action = torch.randn_like(heads)
        data = torch.stack((heads, action))
        updated, details = charge.extend_quadrature(
            h, prior, cost, ordered, data, pilot_size=32, extra_rows=32
        )
        assert details["covered_after"] > details["covered_before"]
        assert torch.isin(prior.ranks, updated.ranks).all()
        assert not torch.isin(updated.ids, updated.ranks).any()
        assert len(updated.ids) + len(updated.ranks) == len(x)
        _close(updated.mass.sum(), w.new_tensor(1))
        phase = torch.exp(1j * torch.tensor([0.35, 1.2], dtype=R))
        rotated, _ = charge.extend_quadrature(
            h, prior, cost, ordered, data * phase, pilot_size=32, extra_rows=32
        )
        assert torch.equal(rotated.ranks, updated.ranks)
        _close(updated.mass, rotated.mass)
        coef = torch.randn(len(centers), 3, dtype=C)
        fused = radial.FrozenSpinReadout(
            [
                (centers[:3], coef[:3] * 0.25),
                (centers[:3], coef[:3] * 0.75),
                (centers[3:], coef[3:]),
            ],
            ms,
        )
        assert len(fused.weight) == len(centers)
        scale = 1 / (1 + cost(x).abs())
        _close(fused(x, scale), (b * scale[:, None]).to(C) @ coef)
        if torch.cuda.is_available():
            expected = fused(x, scale)
            device_fn = fused.cuda()
            _close(device_fn(x.cuda(), scale.cuda()).cpu(), expected)
            # Under torch.func the inner tensor may not expose storage to Triton.
            mapped = torch.vmap(device_fn)(x.cuda()[None], scale.cuda()[None])
            _close(mapped[0].cpu(), expected)
            fused.cpu()

        def channels(rows, weights, h=h, fused=fused):
            return st.response.OneHop.build(h, rows, weights).evaluate(fused)

        ordered = batch.configurations
        both = channels(ordered, w)
        cache = strata.FrozenCore(ordered[: len(core)], both[:, : len(core)], channels)
        _close(cache(batch), both)
        original = cache
        # A non-closed deterministic subset is valid with a fresh, full-support
        # complement. Deliberately insert new ranks between the stored rows.
        guide = prior
        for added in (7, 5):
            guide, detail = charge.extend_quadrature(
                h,
                guide,
                cost,
                cache.rows,
                cache.values,
                pilot_size=8,
                extra_rows=added,
                whole_orbits=False,
            )
            assert len(detail["added"]) == added
            assert not torch.isin(guide.ids, guide.ranks).any()
            assert len(guide.ids) + len(guide.ranks) == len(x)
            n = len(guide.ranks)
            fresh = guide.draw(n + 48, torch.Generator().manual_seed(n))
            enlarged, at = cache.extend(fresh, space.index)
            _close(enlarged, channels(fresh.configurations, fresh.quadrature_weights()))
            assert torch.equal(enlarged[:, at], cache.values)
            cache = strata.FrozenCore(fresh.configurations[:n], enlarged[:, :n], channels)
        with pytest.raises(ValueError, match="enlarged"):
            cache.extend(batch, space.index)
        cache = original
        cache.rows = cache.rows.flip(0)
        with pytest.raises(ValueError, match="ordering"):
            cache(batch)

    # On the unique highest-weight spin string for a given charge
    # distribution the trace average must reduce to the physical diagonal.
    closed = x[((x == 1) | (x == 2)).sum(1) == 0]
    _close(cost(closed), h.connections(closed).diagonal)


def test_readout_sr_and_confirmations(st):
    sr = import_module("_st_readout")
    gen = torch.Generator().manual_seed(3246)
    data = torch.randn(2, 37, 6, generator=gen, dtype=C)
    c = torch.randn(6, 2, generator=gen, dtype=C)
    x, h = data
    y = 0.15 * x - h
    dc = torch.randn(c.shape, generator=gen, dtype=C)
    for mode, metric in [("st", "shifted"), ("st", "physical"), ("fold", "center")]:
        d = sr.direction(data, c, mode=mode, metric=metric, shift=0.15, ridge=0.001, radius=1.0e6)
        gx, gy = st.block.objective(x @ c, y @ c, mode).cotangent
        b = x if metric == "physical" else y
        op = st.block.Metric(b @ c, project=metric != "center")
        mismatch = b.mH @ op.matvec(b @ d.delta) + 0.001 * d.delta + x.mH @ gx + y.mH @ gy
        _close(mismatch, torch.zeros_like(mismatch))
        assert sr.paired(data, 5, c, c, mode, 0.15)["status"] == "uncertain"
        assert sr.paired(data, 5, c, dc * 0, mode, 0.15)["status"] == "rank_loss"
    grams = torch.stack([p[0].mH @ p[0] for p in sr.deletions(data, 5)])
    _close(grams.mean(0), x.mH @ x)

    # A state with variance much larger than its squared shift distance.
    # Moving probability to the high eigenvalue improves ST but worsens both
    # physical diagnostics, at almost unchanged wavefunction overlap.
    x = torch.eye(2, dtype=R)
    hx = torch.diag(torch.tensor([-1.0, 2.0], dtype=R))
    start = torch.tensor([[0.65], [0.35]], dtype=R).sqrt()
    end = torch.tensor([[0.60], [0.40]], dtype=R).sqrt()
    check = sr.paired(torch.stack([x, hx]), 2, start, end, "st", 0.0)
    assert sr.energy_translation_slope(start, -hx @ start) < 0
    assert check["change"][0] < 0 and check["status"] == "physical_regression"
    assert check["change"][3] > 0 and check["change"][4] > 0

    # The raw energy can increase during a genuine removal of a lower root.
    mixed = torch.tensor([[0.03], [0.97]], dtype=R).sqrt()
    pure = x[:, 1:]
    check = sr.paired(torch.stack([x, hx]), 2, mixed, pure, "st", 0.0)
    assert sr.energy_translation_slope(mixed, -hx @ mixed) > 0
    assert check["status"] == "accepted"
    assert check["change"][3] < 0 < check["change"][4]

    # A separate broad column can mask regression of another state in
    # the largest singular value. The trace rises without a resolved gain.
    block = torch.stack((torch.eye(4, dtype=R), torch.diag(torch.tensor([-1, 2, -4, 5], dtype=R))))
    wide = torch.tensor([[0.5], [0.5]], dtype=R).sqrt()
    check = sr.paired(
        block, 4, torch.block_diag(start, wide), torch.block_diag(end, wide), "st", 0.0
    )
    assert check["status"] == "physical_unresolved"
    assert check["change"][0] < 0 < check["change"][4]


def test_paired_fixed_row_compression(st):
    sr = import_module("_st_readout")
    for dtype in (R, C):
        rows = torch.randn(2, 192, 9, dtype=dtype)
        c = torch.randn(9, 3, dtype=dtype)
        compressed, n = sr.compact_core(rows, 128)
        assert n == 18
        assert torch.equal(compressed[:, n:], rows[:, 128:])
        for left in range(2):
            for right in range(2):
                _close(
                    rows[left].mH @ rows[right],
                    compressed[left].mH @ compressed[right],
                )
        for mode in ("st", "physical", "fold"):
            same = sr.paired(rows[:, :128], 128, c, c, mode, 0.5)
            assert same["status"] == "uncertain" and same["change"][0] == 0
            a = sr.paired(rows, 128, c, c + 0.02 * c.roll(1, 0), mode, 0.5)
            b = sr.paired(compressed, n, c, c + 0.02 * c.roll(1, 0), mode, 0.5)
            assert a["status"] == b["status"]
            for field in ("change", "radius"):
                _close(torch.tensor(a[field], dtype=R), torch.tensor(b[field], dtype=R))


def test_probe_window_and_deletion_status(st):
    evidence = import_module("_st_evidence")
    levels = torch.tensor([-1.0, 0.0, 0.0, 0.07, 0.6, 1.0], dtype=R)
    x = torch.eye(6, dtype=R)
    both = torch.stack([x, x * levels])
    request = evidence.Request((1, 3))
    _, e = evidence.locate(request, both, [both, both], 6, probe=x)
    assert e["computed_roots"] == [1, 2, 3]
    assert e["readout_residual_floor"] == [0.0, 0.0]
    for report in e["shifted_readout_limits"]:
        assert report["margin"] < 0
        assert report["qth"] == pytest.approx(-1 / (0.07 - e["omega"]))
    assert e["lower_supported"] and e["count_lower"] == 3
    assert e["ordinal_status"] == "empirical" and e["count_status"] == "unresolved"
    _, e = evidence.locate(evidence.Request(window=(-0.2, 0.05)), both, [both, both], 6, probe=x)
    assert e["n_inside"] == [[2], [2]]
    assert e["ordinal_status"] == "unresolved"
    _, e = evidence.locate(evidence.Request((1, 3), (-0.2, 0.05)), both, [both, both], 6, probe=x)
    assert "request_conflict" in e["reasons"]
    _, e = evidence.locate(request, both, [both, both], 6, probe=x[:, [0, 1, 2, 4, 3, 5]])
    assert e["role"] == "native_probe"
    with pytest.raises(ValueError):
        evidence.Request((), (1.0, 1.0))

    api = import_module("_st_subspace")
    saved = []
    state = api.NeuralSpace(
        lambda *_: api.Measurements(both, len(x)),
        rank=5,
        pretrain=0,
        refine=0,
        expansions=0,
        save=lambda label, _: saved.append(label),
    )
    for labels in (dict(roots=[1, 2]), dict(window=(-0.2, 0.05))):
        result = api.STNQS(both[1], variational_state=state, **labels).run()
        assert result["role"] == "native_auto" and result["count_lower"] == 2
        _close(result["physical_ritz"], levels[1:3])
        assert saved[-2:] == ["sealed", "endpoint"]
    failed = api.STNQS(both[1], variational_state=state, roots=[4]).run()
    assert failed["coeff"] is None and failed["termination"] == "abstained"
    assert saved[-1] == "sealed"

    def missing_rotation(h, stream, i, scale):
        return api.Measurements(both * (stream != "rotation"), len(x))

    state.measure = missing_rotation
    failed = api.STNQS(both[1], variational_state=state, roots=[1, 2]).run()
    assert failed["coeff"] is None and failed["reasons"][0].startswith("rotation")
    assert saved[-1] == "sealed"

    # Learn a residual on one quadrature, then replay it at arbitrary kets.
    heads = import_module("_st_heads")
    start = torch.randn(6, 4, dtype=C)
    eye = x.to(C)

    def measure(fn):
        psi = fn(eye)
        return torch.stack((psi, levels[:, None] * psi))

    def initial(z):
        return z @ start

    model, block, history = heads.learn_columns(
        measure(initial),
        initial,
        evidence.Request((1, 2)),
        features=lambda priority: (lambda z: z, eye),
        measure=measure,
        diagonal=None,
        rounds=1,
        limit=6,
        core=len(eye),
    )
    assert history[0]["added"] == 2
    _close(measure(model), block)
    _close(model(eye[[2, 4, 2]]), block[0, [2, 4, 2]])
    frozen = model(eye).clone()
    weights = torch.linspace(0.25, 1.75, len(eye), dtype=R)
    replay, refreshed, _ = heads.learn_columns(
        block * weights[None, :, None],
        model,
        evidence.Request((1, 2)),
        features=lambda priority: (lambda z: z, eye),
        measure=measure,
        diagonal=None,
        rounds=0,
        limit=6,
    )
    assert len(replay.parts) == len(model.parts)
    _close(measure(replay) * weights[None, :, None], refreshed)
    _close(model(eye), frozen)

    # A ground-only fit can start from one column without an upper guard.
    # Two distinct eigenvalues make the first response exact.
    def single(z):
        return z @ (eye[:, :1] + 1j * eye[:, 1:2])

    ground, result, steps = heads.learn_columns(
        measure(single),
        single,
        None,
        features=lambda priority: (lambda z: z, eye),
        measure=measure,
        diagonal=None,
        rounds=1,
        limit=2,
        ridge=1 / 512,
    )
    assert steps[0]["rank"] == steps[0]["added"] == 1
    _close(measure(ground), result)
    _close(result[0, :, 0].abs(), x[:, 0])
    _close(steps[-1]["energy"][:1], levels[:1])

    # The same unit leverage is safe on an exact row and unsupported on
    # one Monte Carlo draw. Complex changes of tangent basis preserve this.
    mix = torch.linalg.qr(torch.randn(2, 2, dtype=C)).Q
    directions = eye[:, [1, 5]] @ mix
    fit = import_module("_st_radial").fit_readout
    incoming = eye[:, :1]
    action = eye[:, 1:2] + 2j * eye[:, 5:6]

    def extend(core):
        against, coeff, _ = fit(incoming, action, directions, eye[:1, :1], levels[:1], core=core)
        return incoming @ against + directions @ coeff

    _close(extend(5), eye[:, 1:2])
    _close(extend(6), action)
    with pytest.raises(ArithmeticError, match="supported"):
        extend(1)
    with pytest.raises(ValueError, match="core"):
        extend(7)

    pivots = heads.residual_pivots
    score = torch.arange(8, dtype=R)
    used = score >= 3
    assert pivots(score, used, 4).tolist() == [2, 1, 7, 6]
    assert pivots(score, score > 0, 4).tolist() == [0, 7, 6, 5]
    assert pivots(score, torch.ones_like(used), 4).tolist() == [7, 6, 5, 4]
    assert torch.equal(used, score >= 3)

    # Do not turn a numerically null complement into a large readout.
    with pytest.raises(ArithmeticError, match="no independent"):
        fit(start, levels[:, None] * start, start, eye[:4, :2], levels[:2])


def test_regularized_residual_fit(st):
    fit = import_module("_st_radial").fit_readout
    ridge = 1 / 512
    for dtype in (R, C):
        # The independent solve retains the unpenalized incumbent in the design.
        x = torch.randn(48, 4, dtype=dtype)
        hx = torch.randn_like(x)
        hidden = torch.randn(48, 13, dtype=dtype)
        hidden[:, -1] = hidden[:, 0] + hidden[:, 1]
        c = torch.randn(4, 2, dtype=dtype)
        e = torch.tensor([-1.4, 0.3], dtype=R)
        z = torch.randn(48, dtype=R)
        gap = e - z[:, None]
        y = (hx @ c - (x @ c) * e) * gap / (gap.square() + 0.02**2)
        # The response is tangent to the orthogonal complement. Remove
        # the component of the preconditioned label along the old heads.
        q = torch.linalg.qr(x).Q
        y = y - q @ (q.mH @ y)
        design = torch.cat((x, hidden), dim=1)
        penalty = torch.diag(hidden.norm(dim=0) * ridge**0.5).to(dtype)
        augmented = torch.cat((design, torch.nn.functional.pad(penalty, (4, 0))))
        direct = torch.linalg.lstsq(augmented, torch.nn.functional.pad(y, (0, 0, 0, 13))).solution
        a, b, err = fit(x, hx, hidden, c, e, diagonal=z, core=len(x), ridge=ridge)
        _close(torch.cat([a, b]), direct)
        _close(err, (design @ direct - y).norm(dim=0))
        # The only stochastic row may not supply an entire direction.
        a, b, _ = fit(x, hx, hidden, c, e, diagonal=z, core=len(x) - 1, ridge=ridge)
        _close((x @ a + hidden @ b)[-1], torch.zeros(2, dtype=dtype))
        with pytest.raises(ArithmeticError, match="no independent"):
            fit(x, hx, x, c, e, ridge=ridge)


def test_resonant_neural_response(st):
    heads = import_module("_st_heads")
    for dtype in (R, C):
        eye = torch.eye(3, dtype=dtype)
        start = eye[:, :1]
        h = torch.zeros_like(eye)
        h[0, 1] = torch.tensor(1j if dtype == C else 1.0, dtype=dtype)
        h[1, 0] = h[0, 1].conj()

        def measure(fn):
            psi = fn(eye)
            return torch.stack((psi, h @ psi))

        def solve(include_raw):
            def initial(z):
                return z @ start

            return heads.learn_columns(
                measure(initial),
                initial,
                None,
                features=lambda priority: (lambda z: z, eye),
                measure=measure,
                diagonal=h.diagonal().real,
                rounds=1,
                limit=3,
                include_raw=include_raw,
            )

        # Every preconditioned label vanishes, even though ||H psi|| = 1.
        net, block, history = solve(False)
        assert history[0]["added"] == 1
        _close(measure(net), block)
        _close(history[-1]["energy"], torch.tensor([-1.0, 1.0], dtype=R))

        # A nonresonant neighbor must retain its own signed damping.
        radial = import_module("_st_radial")
        damped = radial.response_labels(
            eye[:, 1:], torch.tensor([0.0, -1.0], dtype=R), h.diagonal().real, 0.5
        )
        _close(damped[:, 0], eye[:, 1])
        _close(damped[:, 1], -0.8 * eye[:, 2])

        # Only one component is resonant. The two channels span both
        # independent corrections and can be replayed without calling H.
        h[0, 2] = h[2, 0] = 0.5
        h[2, 2] = 2
        net, block, history = solve(True)
        assert history[0]["added"] == 2
        _close(measure(net), block)
        _close(history[-1]["energy"], torch.linalg.eigvalsh(h))
        _close(net(eye[[1, 0]]), block[0, [1, 0]])


def test_full_row_contour_bound_and_missing_source(st):
    circle = import_module("_st_contour").circle
    gen = torch.Generator().manual_seed(32433)
    a = torch.randn((12, 12), dtype=C, generator=gen)
    h = st.block.herm(a)
    e, v = torch.linalg.eigh(h)
    rhs = torch.randn((12, 3), dtype=C, generator=gen)
    for nodes in (4, 8, 16, 32):
        exact = v @ ((v.mH @ rhs) / (1 + ((e - 0.25) / 1.5) ** nodes)[:, None])
        for method in ("galerkin", "rows"):
            for x in (v, v[:, 1:9]):
                result = circle(torch.stack((x, h @ x)), rhs, (-1.25, 1.75), nodes, method=method)
                assert (
                    torch.linalg.matrix_norm(x @ result.coeff - exact, ord=2)
                    <= result.bound + 1.0e-10
                )
                if x is v:
                    _close(x @ result.coeff, exact)
                    assert result.bound < 1.0e-10
                else:
                    assert result.bound > 0.01
            y = circle(torch.stack((v, h @ v)), v[:, 2:3], (-1.25, 1.75), nodes, method=method)
            assert torch.linalg.matrix_rank(y.coeff) == 1

    cap = import_module("_st_endpoint").restricted_overlap_bound
    bank = torch.linalg.qr(rhs).Q
    reference = v[:, :2]
    exact = torch.linalg.svdvals(bank.mH @ reference)[-1].square().item()
    ceilings = [cap(bank[:n].numpy(), reference[:n].numpy()) for n in (3, 7, 12)]
    assert ceilings[0] == pytest.approx(1)
    assert ceilings[0] >= ceilings[1] >= ceilings[2]
    assert ceilings[2] == pytest.approx(exact, abs=1e-12)
    # Arbitrary missing rows cannot repair the mismatch on known rows.
    altered = bank.clone()
    altered[7:] = 3 * rhs[7:]
    overlap = torch.linalg.svdvals(torch.linalg.qr(altered).Q.mH @ reference)[-1]
    assert overlap.square() <= ceilings[1] + 1e-12
    with pytest.raises(ValueError, match="orthonormal"):
        cap(bank.numpy(), (reference * 2).numpy())


def test_orthogonal_orbital_coordinates(st):
    from nqs_torch import HamiltonianDriver

    orbital = import_module("_st_orbitals")
    n = 5
    k = n * (n + 1) // 2
    h = torch.randn(n, n, dtype=R)
    h = h + h.mT
    g = torch.randn(k * (k + 1) // 2, dtype=R)
    rotation = orbital.SpatialOrbitals(h, g, 0.4)
    u = torch.linalg.qr(torch.randn(n, n, dtype=R)).Q
    h1, g1 = rotation.transform(u)
    back = orbital.SpatialOrbitals(h1, g1, 0.4).transform(u.mT)
    _close(back[0], h)
    _close(back[1], g)
    with pytest.raises(ValueError, match="orthogonal"):
        rotation.transform(2 * u)
    for codes, ms in [([1, 1, 2, 2, 0], 0), ([3, 1, 1, 0, 0], 2), ([3, 3, 1, 2, 0], 0)]:
        x = torch.tensor(codes)
        ne = int(((x & 1) + (x >> 1)).sum())
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(n, target=driver.Q(ne, ms))
        original = driver.get_qc_hamiltonian(h1e=h.numpy(), g2e=g.numpy(), ecore=0.4)
        rotated = driver.get_qc_hamiltonian(h1e=h1.numpy(), g2e=g1.numpy(), ecore=0.4)
        size = original.space.index.dimension
        rows = original.space.index.unrank(torch.arange(size))
        # The exterior power in the interleaved spin-orbital convention
        # independently checks every signed matrix element, including ecore.
        occupied = torch.stack(((rows & 1) > 0, rows > 1), dim=2)
        indices = occupied.flatten(1).nonzero()[:, 1].reshape(size, ne)
        orbitals = torch.kron(u.contiguous(), torch.eye(2, dtype=R))
        transport = torch.linalg.det(orbitals[indices[:, None, :, None], indices[None, :, None, :]])

        def action(op, f, rows=rows, size=size):
            hop = st.response.OneHop.build(op, rows, torch.ones(size, dtype=R))
            return -hop.evaluate(lambda y: f[op.space.index.rank(y)])[1]

        _close(action(original, transport), transport @ action(rotated, torch.eye(size, dtype=R)))
        fit = rotation.fit(x, steps=3)
        assert fit.energy < fit.evaluations[0][0]
        _close(fit.rotation.mT @ fit.rotation, rotation.eye)
        canonical = rotation.semicanonical(fit.rotation, x)
        charge = import_module("_st_charge").ChargeEnergy(*rotation.transform(canonical), 0.4, ms)
        assert charge.projected(x[None]).item() == pytest.approx(fit.energy, abs=1e-11)

    prototypes = torch.tensor([[3, 1, 2, 0, 0], [1, 2, 0, 3, 0]])
    with torch.no_grad():
        shared = rotation.fit(prototypes, steps=4)
    assert shared.energy < shared.evaluations[0][0]
    charge = import_module("_st_charge").ChargeEnergy(*rotation.transform(shared.rotation), 0.4, 0)
    assert charge.projected(prototypes).mean().item() == pytest.approx(shared.energy, abs=1e-11)
    with pytest.raises(ValueError, match="distinct"):
        rotation.fit(torch.tensor([[3, 1, 2, 0, 0], [3, 2, 1, 0, 0]]), steps=1)
    with pytest.raises(ValueError, match="sector"):
        rotation.fit(torch.tensor([[3, 1, 2, 0, 0], [1, 1, 0, 3, 0]]), steps=1)
    if torch.cuda.is_available():
        device = orbital.SpatialOrbitals(h.cuda(), g.cuda(), 0.4)
        a, b = device.transform(u.cuda())
        _close(a.cpu(), h1)
        _close(b.cpu(), g1)
        result = device.fit(prototypes.cuda(), steps=4)
        assert result.energy == pytest.approx(shared.energy, abs=1e-9)
        fixed = device.semicanonical(u.cuda(), prototypes[0].cuda())
        # Real eigenvectors can have independent signs across backends.
        _close(fixed.cpu().abs(), rotation.semicanonical(u, prototypes[0]).abs())


def test_singlet_inversion_replay(st):
    from nqs_torch import HamiltonianDriver

    spin = import_module("_st_singlet")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    h1 = torch.randn(4, 4, dtype=R)
    h = driver.get_qc_hamiltonian(
        h1e=(h1 + h1.T).numpy(), g2e=torch.randn(55, dtype=R).numpy(), ecore=0.8
    )
    rows = torch.tensor(
        [
            [2, 1, 3, 0],
            [1, 2, 3, 0],
            [3, 3, 0, 0],
            [2, 2, 1, 1],
            [1, 1, 2, 2],
            [2, 1, 3, 0],
            [2, 3, 0, 1],
        ]
    )
    weight = torch.tensor([0.2, 0.0, 0.3, 1.0, 0.9, 2.0, 0.4], dtype=R)

    # Signed pair on two open shells, a closed shell, and a complex
    # linear combination. H has nonzero action at sampled nodes.
    def fn(z):
        a = (z == rows[0].to(z.device)).all(1).double() - (z == rows[1].to(z.device)).all(
            1
        ).double()
        b = (z == rows[2].to(z.device)).all(1).double()
        return torch.stack((a + 1j * b, b - 2j * a), 1)

    expected = st.response.OneHop.build(h, rows, weight).evaluate(fn, -0.17)
    assert expected[1, 3].abs().sum() > 0 and not expected[0, 3].any()
    prepare = st.response.FrozenRows.prepare_singlet
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        x, w = rows.to(device), weight.to(device)
        reps, inv, sign = spin.singlet_orbits(x)
        assert len(reps) == 4 and sign.tolist() == [-1, 1, 1, 1, 1, -1, 1]
        _close(fn(x), fn(x[reps])[inv] * sign[:, None])
        cached = prepare(h, x, w, tile=2, max_bytes=1 << 20)
        assert cached is not None and len(cached.blocks) == 2
        _close(cached.evaluate(fn, -0.17, chunk=3).cpu(), expected)
        pair = torch.randn(2, len(x), 3, dtype=C)
        projected = cached.project_heads(fn, pair.to(device), -0.17, chunk=3)
        _close(projected.cpu(), expected.flatten(0, 1).mH @ pair.flatten(0, 1))
        assert prepare(h, x, w, tile=2, max_bytes=cached.retained_bytes - 1) is None
        used = torch.arange(len(x), device=device) == 0
        selected = spin.singlet_pivots(x, w, used, 4)
        assert inv[selected].unique().numel() == 4
        assert inv[0] not in inv[selected[:2]]
        assert spin.singlet_pivots(x, w, used, 6).unique().numel() == 6
        assert used.sum() == 1
        padded = torch.nn.functional.pad(x, (27, 7))
        r, i, s = spin.singlet_orbits(padded)
        assert torch.equal(padded[r[i]], padded[reps[inv]]) and torch.equal(s, sign)
    with pytest.raises(ValueError, match="Ms=0"):
        spin.singlet_orbits(torch.tensor([[1, 1]]))
    with pytest.raises(ValueError, match="weight"):
        prepare(h, rows, -weight, tile=1, max_bytes=1024)


def test_block_variational_bound_and_fixed_batch_slope(st):
    sr = import_module("_st_readout")
    h = st.block.herm(torch.randn(9, 9, dtype=C))
    energies, states = torch.linalg.eigh(h)
    shift = (energies[2] + energies[3]) / 2
    lo = (shift - energies[3:5]).reciprocal().sum()
    a = shift * torch.eye(9, dtype=C) - h
    target = states[:, 3:5] @ torch.tensor([[1, 1j], [1j, 2]], dtype=C)
    _close(st.block.objective(target, a @ target).value, lo)
    x = torch.randn(9, 2, dtype=C)
    assert st.block.objective(x, a @ x).value >= lo

    # Restricting rows is not a Ritz compression of the inverse. For H
    # exchanging two configurations and psi=(2,1), one row beats the bound.
    x = torch.tensor([[2.0], [1.0]], dtype=R)
    y = -x.flip(0)
    assert st.block.objective(x, y).value >= -1
    assert st.block.objective(x[:1], y[:1]).value < -1

    # A symmetric 3x3 operator restricted to two rows. The horizontal
    # force points uphill even though it is exact on the full three rows.
    a = torch.tensor([[0, 1, 3], [1, 0, 0], [3, 0, 0]], dtype=C)
    x = torch.tensor([[1, 0], [0, -2], [0, 1]], dtype=C)
    data = torch.stack([x, -a @ x])[:, :2]
    c = torch.eye(2, dtype=C)[:, :1].requires_grad_()
    u, h = data @ c
    loss = torch.linalg.solve(h.mH @ h, -h.mH @ u).trace().real
    grad = torch.autograd.grad(loss, c)[0]
    opts = dict(mode="st", shift=0.0, metric="shifted", horizontal=True)
    step = sr.direction(data, c.detach(), ridge=0.01, radius=0.1, **opts)
    actual = (grad.conj() * step.delta).sum().real
    assert step.predicted == pytest.approx(float(actual)) and actual > 0
    assert sr.trial(data, c.detach(), **opts)[0] is None


def test_block_gauge_is_not_an_improvement(st):
    sr = import_module("_st_readout")
    x = torch.randn(64, 6, dtype=C)
    h = st.block.herm(torch.randn(64, 64, dtype=C))
    data = torch.stack((x, h @ x))
    c = torch.randn(6, 2, dtype=C)
    rotated = c @ torch.tensor([[1j, 2], [1, 3j]], dtype=C)
    for mode in ("physical", "fold", "st"):
        for core in (32, 64):
            decision = sr.paired(data, core, c, rotated, mode, 0.3)
            assert decision["status"] == "uncertain"
            assert decision["change"][0] == 0
    # Same center amplitudes, different one-hop action on sampled rows.
    x = torch.tensor([[1, 1], [0, 0]], dtype=R)
    hx = torch.tensor([[1, 1], [2, 1]], dtype=R)
    c = torch.eye(2, dtype=R)
    assert sr.paired(torch.stack([x, hx]), 2, c[:, :1], c[:, 1:], "st", 0.0)["status"] == "accepted"


def test_joint_inertia_veto_and_prefix(st):
    api = import_module("_st_evidence")
    x = torch.eye(5, dtype=R)
    basis = x[:, [0, 1, 3, 2]]
    probe = basis.to(C)
    basis[:, 3] += x[:, 4]
    probe[:, 3] -= x[:, 4]
    probe[:, 1] *= 1j
    for missing, failure in [
        (0.1, "additional_lower_direction"),
        (1.2, "extra_negative_direction"),
        (3.7, None),
    ]:
        h = torch.diag(torch.tensor([0, 1, missing, 4, 10], dtype=R))
        d = torch.stack((x, h))
        # Sixteen identical deletion blocks reproduce the same inner products.
        d = d.repeat(1, 16, 1) / 4
        _, status = api.locate(api.Request((1,)), d, [d, d], 0, basis=basis, probe=probe)
        assert all(set(rep) == {1} for rep in status["negative"])
        if failure:
            assert failure in status["reasons"] and status["role"] == "native_probe"
        else:
            assert status["role"] == "native_auto"
        for counts in status["bank_counts"]:
            assert counts["inside"] == [1 + int(missing == 1.2)] * 17
            assert counts["below_lower"] == [1 + int(missing == 0.1)] * 17
        if missing == 0.1:
            _, interval = api.locate(
                api.Request(window=(0.5, 2.5)), d, [d, d], 0, basis=basis, probe=probe
            )
            assert interval["role"] == "native_auto"


def test_sealed_columns_and_endpoint_ritz_are_distinct(st):
    api = import_module("_st_subspace")
    levels = torch.tensor([-2, 0, 0.2, 2, 3, 5], dtype=R)
    eye = torch.eye(6, dtype=R)
    d = torch.zeros_like(eye)
    d[1, 2] = d[2, 1] = 0.1
    # The same Hermitian H and features on two quadratures. H is block
    # diagonal with blocks diag(E) +/- d. The endpoint samples them unevenly.
    x = eye.repeat(2, 1)
    hx = torch.cat((eye * levels + d, eye * levels - d))
    rows = torch.stack((x, hx)) / math.sqrt(2)
    end = rows.clone()
    end[:, :6] *= math.sqrt(1.5)
    end[:, 6:] *= math.sqrt(0.5)
    sealed = []

    def measure(h, stream, index, multiplier):
        return api.Measurements(end if stream == "endpoint" else rows, 12)

    def save(tag, record):
        if tag == "sealed":
            sealed.append(record["coeff"].clone())

    state = api.NeuralSpace(measure, rank=5, pretrain=0, refine=0, expansions=0, save=save)
    result = api.STNQS(
        torch.block_diag(eye * levels + d, eye * levels - d), variational_state=state, roots=[1, 2]
    ).run()
    _close(result["frozen_energy"], levels[1:3])
    projected = torch.diag(levels[1:3]) + 0.5 * d[1:3, 1:3]
    _close(result["physical_ritz"], torch.linalg.eigvalsh(projected))
    assert torch.equal(result["coeff"], sealed[0])


def test_stationary_span_with_missing_root(st):
    heads = import_module("_st_heads")
    shared = import_module("_st_expand")
    request = import_module("_st_evidence").Request((1,))
    for dtype in (R, C):
        eye = torch.eye(9, dtype=dtype)
        v = torch.linalg.qr(torch.randn(9, 9, dtype=dtype)).Q
        levels = torch.arange(9, dtype=R)
        h = (v * levels) @ v.mH
        start = v[:, [0, 2, 3]]
        # The span is exactly invariant, but its first excited state is wrong.
        _close(h @ start, start * levels[[0, 2, 3]])
        for offset in (0.0, -150.0):
            data = torch.stack((eye, h + offset * eye))
            c, history = shared.expand(data, start, request, diagonal=None, rounds=1, limit=4)
            assert history[0]["added"] == 1
            _close(history[0]["competitor_gaps"], levels[[1, 4, 5, 6, 7, 8]] - 3)
            _close(history[-1]["energy"], levels[:4] + offset)
            _close(c @ c.mH, v[:, :4] @ v[:, :4].mH)
            _, done = shared.expand(data, v[:, :3], request, diagonal=None, rounds=1, limit=4)
            assert done[0]["added"] == 0 and "no lower" in done[0]["stop"]
            _, limited = shared.expand(data, start, request, diagonal=None, rounds=1, limit=3)
            assert "no room" in limited[0]["stop"]

        def initial(rows):
            return rows @ start

        def measure(fn):
            a = fn(eye)
            return torch.stack((a, h @ a))

        def features(priority):
            _close(priority, torch.ones_like(priority))
            # Include a duplicate and an already represented unit.
            bank = v[:, [0, 1, 1]] * torch.tensor([1.0, 0.001, 2.0], dtype=dtype)
            return lambda rows: rows @ bank, bank

        model, block, log = heads.learn_columns(
            measure(initial),
            initial,
            request,
            features=features,
            measure=measure,
            diagonal=None,
            rounds=1,
            limit=4,
            core=len(v),
        )
        assert len(log[0]["independent_units"]) == 1
        _close(log[-1]["energy"], levels[:4])
        _close(measure(model), block)
        _close(model(eye[[4, 1, 4]]), block[0, [4, 1, 4]])


def test_independent_probes_reject_unsupported_rows(st):
    heads = import_module("_st_heads")
    x = torch.eye(35, dtype=C)
    # An unseen feature supported by a single stochastic draw must not
    # dominate an expansion. The deterministic column remains admissible.
    units = x[:, [3, 2, 2, 0]]
    w, ids = heads._independent_units(x[:, :2], units, 3, 3, 1.0e-8)
    assert len(ids) == 1
    _close((units @ w).abs(), x[:, 2:3].abs())
    # Two individually safe columns together exhaust one row's budget.
    pair = torch.zeros((35, 2), dtype=C)
    pair[3:19, 0] = 0.25
    pair.imag[3:11, 1] = 0.25
    pair.imag[11:19, 1] = -0.25
    _, ids = heads._independent_units(x[:, :2], pair, 2, 3, 1.0e-8)
    assert len(ids) == 1
    pair[0, 0] = torch.nan
    with pytest.raises(ArithmeticError, match="nonfinite hidden"):
        heads._independent_units(x[:, :2], pair, 2, 3, 1.0e-8)


def test_fixed_shift_readout_capacity(st):
    limits = st.block.readout_limits
    for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        for dtype in (R, C):
            # H sends the three basis vectors to orthogonal exterior
            # components of lengths 3,0,2. At shift 0 the ST eigenvalues
            # are -1/10, -1 and -1/5 despite identical center energies.
            x = torch.eye(5, 3, dtype=dtype, device=dev)
            hx = x.clone()
            hx[3, 0], hx[4, 2] = 3, 2
            mix = torch.randn(3, 3, dtype=dtype, device=dev) + 5 * x[:3]
            for a in (0.0, -150.0):
                shifted = (hx + a * x) @ mix
                for width in (4.0, 5.0, 6.0):
                    floor, info = limits(x @ mix, shifted, 2, (a, a + width))
                    assert floor == pytest.approx(2.0)
                    assert info["trace_min"] == pytest.approx(-1.2)
                    assert info["qth"] == pytest.approx(-0.2)
                    assert info["margin"] == pytest.approx(1.0 - 0.2 * width, abs=1.0e-10)
                    _, count = st.block.inertia(x @ mix, shifted, (a, a + width))
                    assert count == (2 if width > 5 else 1)
            assert limits(x, hx, 2, (1.0, 3.0))[1] is None
            assert limits(x, hx, 2, None)[1] is None
            with pytest.raises(ArithmeticError, match="rank"):
                limits(x[:, [0, 0, 2]], hx, 2, (0.0, 3.0))


def test_hermitian_core_control(st):
    cls = import_module("_st_coupling").CoreCoupling
    batch = import_module("_st_strata").CoreBatch
    core = torch.tensor([4, 0, 3, 6])
    tail = torch.tensor([2, 5, 1])
    p = torch.tensor([0.2, 0.7, 0.1], dtype=R)
    for complex_h in (False, True):
        h, _, _ = _system(complex_h, size=7)
        x = torch.randn(7, 3, dtype=C)
        x[1] = 0
        matrix = h._mat.to(C)
        origin = 0.63
        values = torch.stack([x, matrix @ x])
        control = cls(h, core[:, None], values[:, core], tile=2)
        mean = torch.zeros(3, 3, dtype=C)
        for i, j in enumerate(tail):
            ids = torch.cat([core, j.repeat(2)])
            q = torch.zeros(len(ids), dtype=R)
            q[-2:] = p[i].log()
            draws = batch(ids[:, None], q, proposal_log_prob=q, core_size=len(core))
            obs = values[:, ids] * draws.quadrature_weights().sqrt()[None, :, None]
            before = obs.clone()
            moment = control.matrix(draws, obs, origin=origin)
            _close(moment, moment.mH)
            _close(obs, before)
            mean += p[i] * moment
            with pytest.raises(ValueError, match="frozen core"):
                control.matrix(draws, obs * 2)
        _close(mean, x.mH @ (matrix @ x - origin * x))
        with pytest.raises(ValueError, match="duplicate"):
            cls(h, core[[0, 0, 2, 3], None], values[:, core])


def test_table_leverage_is_a_readout_bound(st):
    guide = import_module("_st_strata").TableCoreGuide
    h, _, _ = _system(True, size=10)
    core = torch.tensor([0, 2, 4, 6])
    table = torch.tensor([1, 3, 5, 7, 8])
    prior = guide(h.space, core[:, None], table, torch.ones(5, dtype=R), uniform=0.02)
    x = torch.randn(10, 3, dtype=C)
    x[3] = 0

    def refresh(v):
        return prior.with_leverage(v[core], lambda z: v[z[:, 0]], chunk=2)

    updated, total = refresh(x)
    mix = 4 * torch.eye(3, dtype=C) + torch.randn(3, 3, dtype=C)
    other, check = refresh(x @ mix)
    _close(updated.mass, other.mass)
    _close(total, check)
    assert updated.uniform == prior.uniform and torch.equal(updated.ids, table)
    z = torch.linalg.inv(torch.linalg.qr(x[core]).R)
    leverage = (x[table] @ z).abs().square().sum(1)
    _close(total, leverage.sum())
    _close(updated.mass, (prior.mass + leverage / total) / 2)
    prob = updated.uniform / updated.tail + (1 - updated.uniform) * updated.mass
    assert (leverage / prob <= 2 * total / (1 - updated.uniform)).all()
    with pytest.raises(ArithmeticError, match="rank"):
        refresh(x[:, [0, 0]])
    with pytest.raises(ValueError, match="replay"):
        prior.with_leverage(x[core].flip(0), lambda z: x[z[:, 0]])


def test_spin_scalar_orbital_response(st):
    from itertools import product

    response = import_module("_st_orbitals").orbital_response
    configs = [
        row
        for row in product(range(4), repeat=4)
        if sum(a & 1 for a in row) == sum(a >> 1 for a in row) == 2
    ]
    x = torch.tensor(configs)
    codes = {sum(a << (2 * i) for i, a in enumerate(row)): k for k, row in enumerate(configs)}
    y = torch.randn(len(x), 2, dtype=C)
    y[1] = 0

    def read(z):
        assert len(z) <= 7
        return y[[codes[sum(a << (2 * i) for i, a in enumerate(row))] for row in z.tolist()]]

    # Independent ket action in the full tiny sector. Remove then create,
    # counting the fermions below each operator in the intermediate state.
    oracle = torch.zeros(len(x), 4, 4, 2, dtype=C)
    for code, k in codes.items():
        for i, j, s in product(range(4), range(4), range(2)):
            src, dst = 1 << (2 * j + s), 1 << (2 * i + s)
            if not code & src:
                continue
            mid = code ^ src
            if mid & dst:
                continue
            parity = (code % src).bit_count() + (mid % dst).bit_count()
            oracle[codes[mid | dst], i, j] += (-1) ** parity * y[k]
    order = torch.cat((torch.arange(len(x)).flip(0), torch.tensor([1, 1])))
    result = response(x[order], read, chunk=7)
    _close(result, oracle[order])
    _close(result.diagonal(dim1=1, dim2=2).sum(-1), 4 * y[order])
    # In M_s = 0, S² = S_- S_+. Check the full matrix sum rule
    # sum_ij E_ij† E_ij = N(L + 2 - N/2) I - 2 S², including cross terms.
    s2 = torch.zeros(len(x), len(x), dtype=C)
    for k, row in enumerate(configs):
        s2[k, k] = row.count(2)
        for i, j in product(range(4), repeat=2):
            if row[i] == 1 and row[j] == 2:
                other = list(row)
                other[i], other[j] = 2, 1
                s2[configs.index(tuple(other)), k] = 1
    paths = result[: len(x)].reshape(-1, 2)
    _close(paths.mH @ paths, y.mH @ (16 * y - 2 * s2 @ y))
    # Both spin terms contribute on a doubly occupied site.
    full = torch.full((1, 4), 3, dtype=torch.long)
    _close(
        response(full, lambda z: torch.ones(len(z), 1, dtype=R))[0, :, :, 0],
        2 * torch.eye(4, dtype=R),
    )
    wide = torch.zeros((1, 33), dtype=torch.long)
    wide[0, -1] = 1
    result = response(wide, lambda z: z[:, 0, None].double())
    assert result.count_nonzero() == 1 and result[0, -1, 0, 0] == 1


def test_row_constrained_response_modes(st):
    choose = import_module("_st_compress").supported_modes
    for dtype in (R, C):
        phase = 1j if dtype == C else -1
        # The trace maximum of [[0,phase],[phase*,0]] at |x0|² <= b < 1/2
        # is exactly 2 sqrt(b (1-b)), via phase alignment.
        h = torch.tensor(
            [[0, phase], [complex(phase).conjugate() if dtype == C else phase, 0]], dtype=dtype
        )
        tail = torch.eye(2, dtype=dtype)[:1]
        cap = torch.tensor([1 / 16], dtype=R)
        exact = 2 * math.sqrt(15) / 16
        sel = choose(h, tail, cap, 1)
        assert sel is not None
        assert sel.score <= exact + 1.0e-12 and exact - sel.score < 5.0e-4
        assert exact - 1.0e-12 <= sel.upper_bound < exact + 5.0e-4
        assert (tail @ sel.rotation).abs().square().sum() <= cap[0] + 1.0e-12
        _close(sel.rotation.mH @ sel.rotation, torch.eye(1, dtype=dtype))
        u = torch.linalg.qr(torch.randn(2, 2, dtype=dtype)).Q
        shifted = choose(u.mH @ h @ u + 7 * torch.eye(2, dtype=R), tail @ u, cap, 1)
        assert shifted is not None
        assert abs(shifted.score - 7 - sel.score) < 1.0e-6
        assert choose(h, tail, cap, 2) is None
        # Exhausted rows force a null space, including redundant constraints.
        z = choose(h, tail.repeat(4, 1), torch.zeros(4, dtype=R), 1)
        assert z is not None and abs(z.score) < 1.0e-12
        _close(tail @ z.rotation, torch.zeros(1, 1, dtype=dtype))
        assert choose(h, tail, cap * 0, 2) is None

    bank = torch.linalg.qr(torch.randn(80, 6, dtype=C)).Q
    w = torch.randn(6, 6, dtype=C)
    h = w + w.mH
    sel = choose(h, bank, torch.ones(80, dtype=R), 3)
    assert sel is not None
    ref = torch.linalg.eigvalsh(h)[-3:].sum()
    assert abs(sel.upper_bound - ref) < 1.0e-10 and abs(sel.score - ref) < 1.0e-10
    with pytest.raises(ValueError, match="Hermitian"):
        choose(w, bank, torch.ones(80, dtype=R), 3)


def test_spin_restricted_overlap_from_incomplete_orbits(st):
    from itertools import combinations

    import numpy as np

    ep = import_module("_st_endpoint")
    for spin in (0, 2):
        # Build the S+ null space without any spin projector formula.
        length = spin + 4
        rows = torch.ones((math.comb(length, 2), length), dtype=torch.int64)
        for row, pair in zip(rows, combinations(range(length), 2), strict=True):
            row[list(pair)] = 2
        raising = (rows == 2).double().T
        basis = torch.linalg.svd(raising, full_matrices=True).Vh[length:].T
        for dtype in (R, C):
            u = torch.linalg.qr(torch.randn(basis.size(1), basis.size(1), dtype=dtype)).Q
            phi = (basis.to(dtype) @ u).numpy()
            previous = 0.0
            for n in range(1, len(rows) + 1):
                block = phi[:n]
                actual = ep.spin_restriction(rows[:n].numpy(), block, spin)
                # For any matrix of orthonormal spin columns spanning the sector,
                # the lifted Gram equals the projector onto the observed row span.
                _, s, vh = np.linalg.svd(block, full_matrices=False)
                keep = vh[s > 1.0e-10]
                gram = actual.conj().T @ actual
                np.testing.assert_allclose(gram, keep.conj().T @ keep, atol=1.0e-10)
                assert previous - 1.0e-10 <= gram[0, 0].real <= 1 + 1.0e-10
                previous = gram[0, 0].real
                bound = ep.restricted_overlap_bound(actual[:, :1], actual[:, 1:2])
                baseline = ep.restricted_overlap_bound(block[:, :1], block[:, 1:2])
                assert -1.0e-10 <= bound <= baseline + 1.0e-10
                if n == len(rows):
                    assert bound < 1.0e-10
            np.testing.assert_allclose(
                ep.spin_restriction(rows[:2].numpy(), phi[:2], spin, max_group=1), phi[:2]
            )
        with pytest.raises(ValueError, match="distinct"):
            ep.spin_restriction(rows[[0, 0]].numpy(), phi[:2], spin)
        with pytest.raises(ValueError, match="highest-weight"):
            ep.spin_restriction(rows.numpy(), phi, spin + 2)


def test_spin_control_variate_cross_terms(st):
    from itertools import combinations

    measure = import_module("_st_spin_measure").SpinMeasure
    for spin in (0, 2):
        length = spin + 4
        rows = torch.ones((math.comb(length, 2), length), dtype=torch.long)
        for i, pair in enumerate(combinations(range(length), 2)):
            rows[i, list(pair)] = 2
        raising = (rows == 2).double().T
        basis = torch.linalg.svd(raising, full_matrices=True).Vh[length:].T
        # Three charge patterns with different double occupancies, sharing the spin sector.
        n = len(rows)
        full = torch.cat(
            [torch.nn.functional.pad(rows, (0, 1)), torch.nn.functional.pad(rows, (1, 0))]
        )
        paired = torch.tensor([[3, 3] + [1] * spin + [0] * 3])
        full = torch.cat((full, paired))
        basis = torch.block_diag(basis, basis, torch.ones(1, 1, dtype=R))
        indices = torch.tensor([0, 1, 2, n, 3, n + 1, 2 * n])
        tail = torch.where(~torch.isin(torch.arange(len(full)), indices))[0]
        p = torch.arange(1, 1 + len(tail), dtype=R)
        p /= p.sum()
        for dtype in (R, C):
            cols = basis.to(dtype) @ torch.randn(basis.size(1), 4, dtype=dtype)
            # A Hermitian spin-preserving operator in the independently
            # constructed kernel of S+. Check all cross terms at once.
            h = st.block.herm(torch.randn(basis.size(1), basis.size(1), dtype=dtype))
            image = basis.to(dtype) @ h @ basis.to(dtype).mH @ cols
            pair = torch.cat((cols, image), dim=1)
            for max_group in (2, 256):
                expected = torch.zeros(8, 8, dtype=dtype)
                for row, prob in zip(tail, p, strict=True):
                    take = torch.cat((indices, row.repeat(2)))
                    w = torch.ones(len(take), dtype=R)
                    w[-2:] = 0.5 / prob
                    op = measure(full[take], w, len(indices), max_group=max_group)
                    z = pair[take] * w.sqrt()[:, None]
                    y = op(z)
                    expected += prob * (y.mH @ y)
                    g = torch.randn_like(y)
                    _close((y.conj() * g).sum(), (z.conj() * op(g, adjoint=True)).sum())
                    _close(op(z.T.reshape(2, 4, len(take)).mT).mT.reshape(8, -1), y.T)
                _close(expected, pair.mH @ pair)
        with pytest.raises(ValueError, match="disjoint"):
            measure(full[[0, 1, 0]], torch.ones(3, dtype=R), 2)


def test_physical_and_inverse_residual_blocks(st):
    probe = import_module("_st_residual").diagnose
    for dtype in (R, C):
        h = st.block.herm(torch.randn(19, 19, dtype=dtype))
        bank = torch.randn(19, 6, dtype=dtype)
        bank[0] = 0
        bank[:, 5] = bank[:, 1]
        c = torch.randn(6, 3, dtype=dtype)
        hx = h @ bank
        shift = 0.37
        d = probe(bank, hx, c, shift)
        assert d["search_rank"] == 5
        # Recover Ritz vectors using the reported coefficient rotation, but
        # check every action independently in the original dense coordinates.
        q = bank @ d["rotation"]
        eye = torch.eye(19, dtype=dtype)
        _close(q.mH @ q, torch.eye(3, dtype=dtype))
        _close(q.mH @ h @ q, torch.diag(d["energy"]).to(dtype))
        r = h @ q - q * d["energy"]
        assert r[0].norm() > 0
        _close(d["physical"]["gram"], r.mH @ r)
        _close(d["moment_defect"], torch.zeros(3, 3, dtype=dtype))
        w = r / r.norm(dim=0)
        _close(d["normalized"]["matrix"], w.mH @ w)
        ext = (eye - bank @ torch.linalg.pinv(bank)) @ h @ q
        _close(d["external"]["gram"], ext.mH @ ext)
        a = shift * eye - h
        y = a @ q
        lam, u = torch.linalg.eigh(y.mH @ y)
        z = y @ ((u / lam.sqrt()) @ u.mH)
        inv = torch.linalg.solve(a, z)
        inv_r = (eye - z @ z.mH) @ inv
        _close(d["inverse"]["gram"], inv_r.mH @ inv_r)
        _close(d["harmonic"], shift - 1 / torch.linalg.eigvalsh(z.mH @ inv))
        mix = torch.randn(3, 3, dtype=dtype)
        shifted = probe(bank, hx + 10000 * bank, c @ mix, shift + 10000)
        for key in ("physical", "external", "inverse"):
            _close(d[key]["singular"], shifted[key]["singular"])
        # A repeated observation must count twice, but not twice the mass.
        ids = torch.cat((torch.arange(19), torch.tensor([1, 7])))
        weights = torch.linspace(0.2, 1.8, 19, dtype=R)
        scale = (weights[ids] / torch.bincount(ids)[ids]).sqrt()[:, None]
        xp, hp = bank[ids] * scale, hx[ids] * scale
        mc = probe(xp, hp, c, shift, noise=torch.full((3,), math.inf))
        assert mc["normalized"]["excluded"] == ["noise"] * 3
        b = mc["rotation"]
        rv = hp @ b - (xp @ b) * mc["energy"]
        _close(rv.mH @ rv, mc["physical"]["gram"])
        off = (torch.eye(len(ids), dtype=dtype) - xp @ torch.linalg.pinv(xp)) @ hp @ b
        _close(off.mH @ off, mc["external"]["gram"])
        assert mc["skew"] > 0 and mc["moment_defect"].norm() > 0
        with pytest.raises(ArithmeticError, match="rank"):
            probe(bank, hx, c[:, [0, 0]], shift)


def test_residual_cluster_rotation_and_pole(st):
    probe = import_module("_st_residual").diagnose
    x = torch.eye(6, dtype=C)[:, :3]
    hx = x.clone()
    hx[3:, 1:] = torch.tensor([[1j, 0], [1, 1], [0, -1j]], dtype=C)
    u = torch.eye(3, dtype=C)
    a = probe(x, hx, u, 1.0)
    assert a["status"] == "unresolved_shift" and a["inverse"] is None
    assert a["physical"]["numerical_rank"] == 2
    assert a["normalized"]["excluded"] == ["numerical_zero", "", ""]
    mix = torch.linalg.qr(torch.randn(3, 3, dtype=C)).Q
    b = probe(x, hx, mix, 1.0)
    _close(a["physical"]["singular"], b["physical"]["singular"])
    d = probe(x, x, u, 0.0)
    assert d["physical"]["first"] is None
    assert d["normalized"]["indices"] == []
    assert d["physical"]["compression"] == [0, 0, 0]


def test_external_image_prediction_requires_frozen_maps(st):
    fit = import_module("_st_residual").fit_extension
    for dtype in (R, C):
        x = torch.randn(25, 4, dtype=dtype)
        z = torch.randn(25, 2, dtype=dtype)
        y = torch.randn(25, 3, dtype=dtype)
        extra = torch.cat((z, x[:, :1], 5 * z, z * 0), 1)
        both = torch.cat((x, extra), 1)
        pre, post, rank = fit(x, extra, y)
        assert rank == 2
        _close(both @ pre, x @ torch.linalg.pinv(x) @ y)
        _close(both @ post, both @ torch.linalg.pinv(both) @ y)
        pre, post, rank = fit(x, x, y)
        assert rank == 0
        _close(pre, post)
        # The held-out image reverses sign on the new coordinate. Training
        # explains it perfectly. A fresh least-squares fit would mask failure.
        eye = torch.eye(3, dtype=dtype)
        x, z = eye[:, :1], eye[:, 1:2]
        pre, post, rank = fit(x, z, z)
        assert rank == 1
        _close(eye[:, :2] @ post, z)
        _close((-z - eye[:, :2] @ post).norm(), 2 * (-z - eye[:, :2] @ pre).norm())


def test_compressed_restart_preserves_projection_on_both_channels(st):
    fit = import_module("_st_residual").fit_extension
    eye = torch.eye(4, dtype=C)
    # H(e0) = H(e2) = e1. A discarded eigenvector e3 contaminates the new
    # neural head. It must cancel at arbitrary kets before using its image.
    h = torch.tensor([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=C)
    bank = eye[:, [0, 3]]
    z = eye[:, 2:3] + 3j * bank[:, 1:2]
    before, after, rank = fit(bank, z, z)
    assert rank == 1
    direction = after - before
    all_cols = torch.cat((bank, z), dim=1)
    action = h @ all_cols
    clean = all_cols @ direction
    _close(clean, eye[:, 2:3])
    _close(action @ direction, h @ clean)
    r = action[:, :1]
    _close(r - action @ direction, torch.zeros_like(r))
    # Projecting only against the retained state cannot undo this mixing.
    noisy = h @ z
    best = r - noisy @ (torch.linalg.pinv(noisy) @ r)
    _close(best.norm().square(), torch.tensor(0.9, dtype=R))


def test_spin_pivots_reveal_local_dependencies_beyond_inversion(st):
    from itertools import combinations

    select = import_module("_st_radial").spin_pivots
    for b in (1, 2):
        # Four singles in either of two different spatial patterns. Construct
        # the exact highest-weight subspace independently as ker(S+).
        spins = list(combinations(range(4), b))
        raised = list(combinations(range(4), b - 1))
        op = torch.tensor([[set(y).issubset(z) for z in spins] for y in raised], dtype=R)
        basis = torch.linalg.svd(op, full_matrices=True).Vh[len(raised) :].T
        rank = basis.size(1)
        design = torch.block_diag(basis, basis)
        block = torch.tensor([[2 if i in beta else 1 for i in range(4)] for beta in spins])
        x = torch.cat(
            (torch.nn.functional.pad(block, (0, 1)), torch.nn.functional.pad(block, (1, 0)))
        )
        scores = torch.arange(len(x), 0, -1, dtype=R)
        seen = torch.arange(len(x)) < len(block)
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            ids = select(x.to(device), scores.to(device), seen.to(device), 2 * rank).cpu()
            assert (ids[:rank] >= len(block)).all()
            assert torch.linalg.matrix_rank(design[ids]) == 2 * rank
            assert ids.unique().numel() == len(ids)
            all_ids = select(x, scores, seen, len(x))
            assert all_ids.unique().numel() == len(x)
            assert torch.equal(seen, torch.arange(len(x)) < len(block))
            assert torch.equal(select(x, scores, torch.zeros_like(seen), 1), torch.tensor([0]))
        with pytest.raises(ValueError, match="sector"):
            select(x.clone().index_fill_(0, torch.tensor([0]), 3), scores, seen, 1)


def test_prefix_witnesses_check_the_actual_input(st):
    ep = import_module("_st_endpoint")
    rng = torch.Generator().manual_seed(793)
    for dtype in (R, C):
        y = torch.randn(17, 7, dtype=dtype, generator=rng)
        target = torch.linalg.qr(y[:, :2]).Q
        x = y[:, 2:]
        gauge = torch.tensor([1e-225, 1e175, -3, 1e-110, 1], dtype=R)
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            check = ep.prefix_witnesses
            results = check((x * gauge).to(dev), target.to(dev), [2, 5], coefficient_limit=100.0)
            for n, entry in zip((2, 5), results, strict=True):
                # Independent exact full-space projector via an SVD.
                basis = torch.linalg.svd(x[:, :n], full_matrices=False).U
                exact = torch.linalg.svdvals(basis.mH @ target)[-1].square()
                assert entry["ceiling"] == pytest.approx(float(exact), abs=2e-12)
                assert entry["leakage"] < 1e-13
            b = torch.cat([x, x, x * 0, x], 1)
            trial = check(b[:9].to(dev), target[:9].to(dev), [5, 10, 20], coefficient_limit=1e5)
            assert trial[0]["ceiling"] >= results[1]["ceiling"] - 1e-12
            assert trial[1]["ceiling"] == trial[2]["ceiling"] == 1.0
        with pytest.raises(ValueError, match="orthonormal"):
            ep.prefix_witnesses(x, target * 2, [2], coefficient_limit=1.0)


def test_bordered_ritz_distinguishes_residual_and_sampled_coupling(st):
    border = import_module("_st_residual").ritz_coupling
    for dtype in (C, R):
        a = torch.randn(14, 14, dtype=dtype)
        h = a + a.mH
        b = torch.randn(14, 6, dtype=dtype)
        x, z = b[:, :4], b[:, 4:]
        extra = torch.cat((z, x[:, :1], -5 * z), 1)
        joint = torch.cat((x, extra), 1)
        f = border(x, h @ x, extra, h @ extra)
        _close(f["forward"], f["reverse"])
        q = torch.linalg.qr(b).Q
        _close(f["extended"], torch.linalg.eigvalsh(q.mH @ h @ q))
        u = joint @ f["direction"]
        old = joint @ f["parent"]
        _close(u.mH @ u, torch.eye(2, dtype=dtype))
        _close(x.mH @ u, torch.zeros(4, 2, dtype=dtype))
        _close(f["forward"], u.mH @ (h @ old - old * f["energy"]))
        new = joint @ f["readout"]
        _close(new.mH @ h @ new, torch.diag(f["extended"]).to(dtype))
        same = border(x, h @ x, x, h @ x)
        assert same["direction"].shape[1] == 0
        _close(same["extended"], f["energy"])
        shifted = border(x, h @ x - 123 * x, extra, h @ extra - 123 * extra, origin=-123)
        _close(shifted["extended"] + 123, f["extended"])
        # A sampled image can couple only in the reverse direction.
        x, z = torch.eye(2, dtype=dtype).split(1, dim=1)
        skew = border(x, 0 * x, z, 2 * x)
        _close(skew["forward"].abs(), torch.zeros(1, 1, dtype=R))
        _close(skew["reverse"].abs(), torch.full((1, 1), 2.0, dtype=R))
        _close(skew["extended"], torch.tensor([-1.0, 1.0], dtype=R))


def test_lower_lock_is_a_physical_constraint_with_the_same_ridge(st):
    lock = import_module("_st_readout").locked_frame
    for dtype in (R, C):
        x = torch.randn(19, 7, dtype=dtype)
        h = torch.randn_like(x)
        g = torch.randn(7, 2, dtype=dtype)
        frame = lock(x, g)
        _close(frame.mH @ frame, torch.eye(5, dtype=dtype))
        _close((x @ g).mH @ (x @ frame), torch.zeros(2, 5, dtype=dtype))
        mix = torch.tensor([[2.0, 3.0], [1.0, 4.0]], dtype=dtype)
        f = lock(x, g @ mix)
        _close(frame @ frame.mH, f @ f.mH)
        # Compare a constrained small least-squares step to a direct KKT solve.
        b = torch.randn(19, 2, dtype=dtype)
        a = h.mH @ h + 0.2 * torch.eye(7, dtype=dtype)
        u = h.mH @ b
        normals = x.mH @ (x @ g)
        kkt = torch.cat((torch.cat((a, normals), 1), torch.nn.functional.pad(normals.mH, (0, 2))))
        expected = torch.linalg.solve(kkt, torch.nn.functional.pad(u, (0, 0, 0, 2)))[:7]
        _close(frame @ torch.linalg.solve(frame.mH @ a @ frame, frame.mH @ u), expected)
        with pytest.raises(ArithmeticError, match="rank"):
            lock(x, g[:, [0, 0]])
        with pytest.raises(ValueError):
            lock(x, g[:, :0])


def test_empirical_guard_partition_with_nonorthogonal_reference_blocks(st):
    import numpy as np

    partition = import_module("_st_endpoint").guard_defect
    eye = np.eye(6, dtype=np.complex128)
    target = eye[:, :2]
    lo = eye[:, 2:3] + 0.2j * target[:, :1]
    hi = eye[:, 3:4] + 1j * lo
    a = target.copy()
    a[:, 0] = (a[:, 0] + 1j * eye[:, 2]) / math.sqrt(2)
    a[:, 1] = (a[:, 1] + eye[:, 4]) / math.sqrt(2)
    d = partition(a, target, lo, hi)
    assert d == pytest.approx(
        dict(defect=1.0, worst=0.5, lower=0.375, upper=0.125, outside=0.5, order_spread=0.25)
    )
    mix = np.array([[2, 1j], [3, 1]])
    ref = partition(a @ mix, target @ mix.T, lo * 1e-151, hi * 1e151)
    assert ref == pytest.approx(d)
    swapped = partition(a, target, hi, lo)
    assert swapped["upper"] == pytest.approx(d["lower"])
    with pytest.raises(ArithmeticError, match="rank"):
        partition(a, target, lo, lo + 1j * target[:, 1:])
    with pytest.raises(ValueError):
        partition(a[:, :1], target, lo, hi)


def test_pair_spin_response_against_local_spin_matrices(st):
    from itertools import combinations, product

    response = import_module("_st_orbitals").spin_pair_response
    x = torch.tensor(list(product(range(4), repeat=3)))
    idx = torch.tensor([16, 4, 1])
    plus = torch.zeros(4, 4, dtype=C)
    plus[1, 2] = 1
    axes = [
        (plus + plus.mH) / 2,
        (plus - plus.mH) / (2j),
        torch.diag(torch.tensor([0.0, 0.5, -0.5, 0.0], dtype=C)),
    ]
    eye = torch.eye(4, dtype=C)
    ops = []
    for pair in combinations(range(3), 2):
        term = torch.zeros(64, 64, dtype=C)
        for axis in axes:
            a, b, c = [axis if k in pair else eye for k in range(3)]
            term += torch.kron(torch.kron(a, b), c)
        ops.append(term)
    total = sum(ops) + torch.diag(0.375 * ((x == 1) | (x == 2)).sum(1).to(C))
    order = torch.cat((torch.arange(64).flip(0), torch.tensor([6, 6])))
    for dtype in (R, C):
        values = torch.randn(len(x), 2, dtype=dtype)
        values[6] = 0

        def read(rows):
            assert len(rows) <= 7
            return values[rows @ idx]

        oracle = torch.stack([op @ values.to(C) for op in ops], 1)
        result = response(x[order], read, chunk=7)
        _close(result.to(C), oracle[order])
        for op in ops:
            _close(op @ total, total @ op)
