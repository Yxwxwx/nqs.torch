"""Small independent checks for the single-state product continuation path."""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from nqs_torch.driver._product_transport import ProductPolicy
from nqs_torch.estimator._product_forms import joint_forms, pool_forms
from nqs_torch.models.vibronic import orbital_frame, singlet_components
from nqs_torch.optimizer._projected_correction import horizontal_witness, signed_step
from nqs_torch.sampler.vibronic import DeterminantGuide, PilotMixture, ProductGuide, stencil_guide
from tools.validation.ipi_phase6.step import make

D = torch.float64


def test_density_is_incoherent_and_spin_raising_vanishes():
    n = 6
    d = torch.tensor([x for x in itertools.product(range(2), repeat=n) if sum(x) == n // 2])
    x = torch.cat([d.repeat_interleave(len(d), 0), d.repeat(len(d), 1)], 1)
    frame = orbital_frame(n)
    gs, a, b = singlet_components(x, frame)
    q = torch.stack([gs, (a + b) / math.sqrt(2)], 1)
    torch.testing.assert_close(q.T @ q, torch.eye(2, dtype=D))
    p = DeterminantGuide(frame, optical=True, uniform=0.0).log_prob(x).exp()
    torch.testing.assert_close(p, (a.square() + b.square()) / 2)
    assert abs(p.sum() - 1) < 1.0e-12 and ((q[:, 1].abs() < 1.0e-13) & (p > 1.0e-8)).any()
    raised = {}
    for z, w in zip(x, q, strict=True):
        for i in range(n):
            if z[i + n] and not z[i]:
                key = z.clone()
                key[i], key[n + i] = 1, 0
                sign = (-1) ** int(z[i + 1 : n + i].sum())
                row = tuple(key.tolist())
                raised[row] = raised.get(row, 0.0) + sign * w
    assert torch.stack(list(raised.values())).norm() < 1.0e-12


def test_proposals_condition_and_coalesce_all_routes():
    y = torch.tensor(list(itertools.product(range(4), repeat=3)))
    factors = torch.arange(1, 25, dtype=D).reshape(2, 3, 4)
    law = ProductGuide(torch.tensor([1.0, 2.0], dtype=D), factors, total=3)
    table = factors[:, torch.arange(3), y].prod(2)
    table[:, y.sum(1) > 3] = 0.0
    expected = (table / table.sum(1, keepdim=True)).T @ law.weights
    torch.testing.assert_close(law.log_prob(y).exp(), expected)
    pilot = PilotMixture(law, y[[0, 0, 1]], torch.tensor([1.0, 2.0, 3.0], dtype=D))
    expected *= 0.75
    expected[:2] += 0.125
    torch.testing.assert_close(pilot.log_prob(y).exp(), expected)
    assert (pilot.draw(512, torch.Generator().manual_seed(235)).sum(1) <= 3).all()


def test_signed_curvature_and_frozen_complex_map():
    s = torch.eye(4, dtype=torch.complex128)
    k = torch.diag(torch.tensor([1.0, -2.0, 2.0, 4.0], dtype=s.dtype))
    k[1:, 0] = torch.tensor([0.3, 0.25, 0.1], dtype=s.dtype)
    k[0, 1:] = k[1:, 0]
    j = s.clone()
    j[0, 1:] = torch.tensor(1j, dtype=j.dtype)
    for arm in [True, False]:
        step = signed_step(j.mH @ s @ j, j.mH @ k @ j, hermitian=arm, damping=0.0)
        torch.testing.assert_close(
            j @ step.displacement, torch.tensor([0.0, 0.1, -0.25, -0.1 / 3], dtype=s.dtype)
        )
        assert int((step.spectrum < 0).sum()) == 1
    assert signed_step(s, k.diag().diag()).target().equal(s[:, 0])

    # A row-weighted form can be strongly skew even for a Hermitian H.
    # Symmetrizing this triangular example introduces a false negative mode.
    weak = torch.diag(torch.tensor([0.0, 0.01, 1.0, 2.0], dtype=s.dtype))
    weak[1, 2] = 0.5
    assert int((signed_step(s, weak).spectrum < 0).sum()) == 1
    j[1, 2] = -0.5
    j[2, 2] = -1.5
    for shift in (0.0, 200.0):
        info = horizontal_witness(j.mH @ s @ j, j.mH @ (weak + shift * s) @ j)
        assert info.rank == 3 and info.orientation == 1
        torch.testing.assert_close(info.separation, torch.linalg.svdvals(weak[1:, 1:])[-1])
    weak[1, 1] = -0.01
    assert horizontal_witness(s, weak).orientation == -1
    weak[1, 1] = 0.0
    assert horizontal_witness(s, weak).orientation == 0
    assert horizontal_witness(torch.diag(s[0] + s[1]), weak).rank == 1


def test_large_space_no_enumeration_or_full_jacobian(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("large stream reached a table or full Jacobian")

    import numpy as np

    import nqs_torch.objective._ipi as legacy
    from nqs_torch.hilbert import Space
    from nqs_torch.models._vibronic_response import complete_oscillator_bank

    monkeypatch.setattr(legacy, "_design", forbidden)
    monkeypatch.setattr(Space, "index", property(forbidden), raising=False)
    monkeypatch.setattr(np, "indices", forbidden)
    monkeypatch.setattr(torch, "cartesian_prod", forbidden)
    monkeypatch.setattr(torch.func, "jacrev", forbidden)
    monkeypatch.setattr(torch.autograd.functional, "jacobian", forbidden)
    for case in [("ppp", 30, 6, "opt0"), ("pyra", 24, 24, "nu1")]:
        vmc = make(case, SimpleNamespace(device="cpu", m=12, seed=104109, count=48))
        model = vmc.state.model.state_view(0)
        if not model.n_electronic:
            op = vmc.H
            bank = model.vibration.products
            updated = complete_oscillator_bank(bank, op.local_matrices(), op.offset, op.parity)
            assert updated.shape == bank.shape and updated[0].equal(bank[0])
            assert updated[1].abs().amin(1).prod().square() > 0
            bank.copy_(updated)
        x, log_prob = vmc.state.sampling.joint()
        model.theta.data.fill_(0.02)
        vec = torch.linspace(-1.0, 1.0, 12, dtype=D)
        torch.testing.assert_close(model.jvp(x, vec), model.chart()(x)[:, 1:] @ vec)
        law = stencil_guide(model.vibration.products)
        z = law.draw(10, torch.Generator().manual_seed(234))
        assert law.log_prob(z).isfinite().all()
        s, k = joint_forms(vmc.H, model.chart(), x, log_prob, 0.125, chunk=8)
        assert torch.isfinite(s + k).all()


def test_repeated_product_rows_and_chunked_jacobian():
    vmc = make(("ppp", 6, 3, "opt0"), SimpleNamespace(device="cpu", m=4, seed=104101, count=7))
    model = vmc.state.model.state_view(0)
    chart = model.chart(torch.tensor([0, 3]))
    (e, p), (v, q) = vmc.state.sampling.pools()
    e[-1], p[-1] = e[0], p[0]
    # Repeated oscillator strings with distinct importance weights must
    # retain both contributions, including when all draws coincide.
    v[-1] = v[0]
    q[-1] = q[0] - math.log(2)
    x = torch.cat((e.repeat_interleave(len(v), 0), v.repeat(len(e), 1)), 1)
    a = pool_forms(vmc.H, chart.left, chart.right, chart.mix, (e, p), (v, q), 0.41)
    b = joint_forms(vmc.H, chart, x, (p[:, None] + q).flatten(), 0.41, chunk=3)
    torch.testing.assert_close(a, b)
    from nqs_torch.estimator._product_forms import _merge_occupations

    rows, weights = _merge_occupations(v[:1].expand_as(v), (-q).exp())
    assert torch.equal(rows, v[:1])
    torch.testing.assert_close(weights, (-q).exp().sum().reshape(1))
    from nqs_torch.estimator._product_forms import row_action
    from nqs_torch.estimator._product_guard import _paired_action, physical_rows

    with torch.no_grad():
        model.theta.fill_(0.02)
        direct = row_action(vmc.H, x, lambda z: model.amplitude(z)[:, None], 0.41)
        torch.testing.assert_close(
            physical_rows(vmc.H, model, x, 0.41, 11), tuple(z.flatten() for z in direct)
        )
        # The same word can occur in the exact core and the sampled tail.
        # Sharing its evaluation must preserve each electronic partner.
        core = [0, 2, -1]
        paired = _paired_action(vmc.H, model, e, v, 0.41, core=v[core])
        for actual, values in zip(paired, direct, strict=True):
            grid = values.reshape(len(e), len(v))
            expected = torch.cat((grid[:, core], grid.diagonal()[:, None]), dim=1)
            torch.testing.assert_close(actual, expected)


def test_checkpoint_resume_preserves_rejection_and_cursor(tmp_path):
    args = SimpleNamespace(device="cpu", m=12, seed=104109, count=256)
    case = ("bedt", 2, 24, "16")
    policy = ProductPolicy(1.0e-14, corrections=1)

    def attempt(limit, resume=False, change=False):
        vmc = make(case, args)
        op = vmc.H
        if change:
            vmc.state.model.state_view(0).vibration.products[0, 0].neg_()
        trace = []
        result = vmc.transport(
            path=SimpleNamespace(final=op, fingerprint="test1"),
            target=(16,),
            policy=policy,
            checkpoint=tmp_path / "state.pt",
            resume=resume,
            max_attempts=limit,
            callback=trace.append,
        )
        return result, trace

    all_steps, full = attempt(2)
    one, _ = attempt(1)
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        attempt(1, True, change=True)
    two, last = attempt(1, True)
    assert two.accepted == 0 and not next(two.model.parameters()).any() and two.coordinate == 0.0
    assert two.attempts == 2 and one.attempts == 1 and two.costs == all_steps.costs
    assert last[0]["cursor"] == one.costs["cursor"] and last[0]["events"] == full[-1]["events"]


def test_bond_differentials_keep_nodes_spin_and_inversion():
    from nqs_torch.models._vibronic_response import OpenShellBonds
    from nqs_torch.models.vibronic import peierls_state, singlet_amplitude

    n = 6
    strings = torch.tensor(
        [row for row in itertools.product((0, 1), repeat=n) if sum(row) == n // 2]
    )
    d = torch.cat((strings.repeat_interleave(len(strings), 0), strings.repeat(len(strings), 1)), 1)
    frame = orbital_frame(n)
    y = torch.zeros((len(d), n), dtype=torch.long)
    y[:, 0] = 1
    for optical in (False, True):
        amp, bonds = OpenShellBonds(n, optical)(d)
        ref = singlet_amplitude(d, frame, optical)
        torch.testing.assert_close(amp, ref, atol=1e-13, rtol=1e-12)
        for j in range(n - 1):
            val = torch.zeros_like(amp)
            for i in (j, j + n):
                z = d.clone()
                z[:, i : i + 2] = z[:, i : i + 2].flip(1)
                val += (d[:, i] != d[:, i + 1]) * singlet_amplitude(z, frame, optical)
            torch.testing.assert_close(bonds[:, j], val, atol=1e-13, rtol=1e-12)
        if optical:
            assert bonds[amp.abs() < 1e-14].abs().max() > 1e-3
        state = peierls_state(n, 3, 24, optical=optical, seed=998)
        t = torch.linspace(0.02, 0.12, 24, dtype=D)

        def value(d, y):
            return state.amplitude(torch.cat((d, y), 1), t)

        sign = -1 if optical else 1
        q = value(d, y)
        assert q.norm() > 0
        torch.testing.assert_close(value(1 - d, y), sign * q)
        torch.testing.assert_close(value(d.flip(1), y.flip(1)), -sign * q)
        raised = {}
        for row, w in zip(d, q, strict=True):
            for i in range(n):
                if row[i + n] and not row[i]:
                    key = row.clone()
                    key[i], key[n + i] = 1, 0
                    phase = (-1) ** int(row[i + 1 : n + i].sum())
                    ix = tuple(key.tolist())
                    raised[ix] = raised.get(ix, 0.0) + phase * w
        assert torch.stack(list(raised.values())).norm() < 1.0e-12


def test_force_response_free_equation_and_symmetries():
    from nqs_torch.hamiltonian.vibronic import PeierlsChain
    from nqs_torch.models.vibronic import peierls_state
    from tools.validation.ipi_phase6.coulomb import CoulombResponse
    from tools.validation.ipi_phase6.dressed import centered_interaction
    from tools.validation.ipi_phase6.linked import creations, fields

    n = 6
    h = PeierlsChain(n)
    strings = torch.tensor([a for a in itertools.product((0, 1), repeat=n) if sum(a) == n // 2])
    d = torch.cat((strings.repeat_interleave(len(strings), 0), strings.repeat(len(strings), 1)), 1)
    for optical in (True, False):
        state = peierls_state(
            n, 3, 64, optical=optical, excited_end=optical, phonon_to_hopping=h.omega / h.t
        )
        frame = state.electronic.bonds
        response = state.electronic.response

        def values(x):
            assert response is not None
            e, o = response(x, frame).chunk(2, 1)
            return e + o

        ans = values(d)
        q, b = frame(d)
        hop = torch.zeros_like(ans)
        response2 = CoulombResponse(h, optical)
        u = response2(d)
        hu = torch.zeros_like(u)
        for i in range(2 * n - 1):
            if i == n - 1:
                continue
            z = d.clone()
            z[:, i : i + 2] = d[:, i : i + 2].flip(1)
            hop -= h.t * ((d[:, i] != d[:, i + 1])[:, None] * values(z))
            hu -= h.t * ((d[:, i] != d[:, i + 1]) * response2(z))
        energy = -h.t * (q @ b.sum(1))
        v = h.electronic_diagonal(d)
        _, avg = centered_interaction(h, optical)
        torch.testing.assert_close(avg - n * h.u / 4, q.square() @ v)
        torch.testing.assert_close(
            hu - energy * u, (v - q.square() @ v) * q, rtol=1e-10, atol=2e-13
        )
        # Independent creation paths. Repeated, adjacent and disjoint
        # bonds have different boson factors and ordering multiplicities.
        _, displacement, pairs = fields(h, optical)
        occupations = torch.tensor(list(itertools.product(range(3), repeat=n)))
        _, _, square = creations(occupations, displacement, pairs)
        expected = torch.zeros_like(square)
        for i, j in itertools.product(range(n - 1), repeat=2):
            counts = torch.bincount(torch.tensor([i, i + 1, j, j + 1]), minlength=n)
            coeff = math.sqrt(math.prod(math.factorial(k) for k in counts.tolist()))
            expected[(occupations == counts).all(1)] += coeff * pairs[i] * pairs[j]
        torch.testing.assert_close(square, expected)
        force = torch.nn.functional.pad(b, (0, 1)) - torch.nn.functional.pad(b, (1, 0))
        delta = h.omega
        if optical:
            force = torch.cat((force, force[:, :1]), 1)
            delta = torch.cat((delta, -delta[:1]))
        torch.testing.assert_close(
            hop + (delta - energy) * ans, delta * force, rtol=1e-10, atol=2e-13
        )
        t = torch.linspace(-0.12, 0.1, 64, dtype=D)
        y = torch.zeros_like(strings[0]).repeat(len(d), 1)
        y[:, 0] = 1
        if optical:
            y[:, 1] = 1
        x = torch.cat((d, y), 1)
        v = state.amplitude(x, t)
        sign = -1 if optical else 1
        assert v.norm() > 0
        torch.testing.assert_close(state.amplitude(torch.cat((1 - d, y), 1), t), sign * v)
        torch.testing.assert_close(
            state.amplitude(torch.cat((d.flip(1), y.flip(1)), 1), t),
            sign * (-1) ** int(y[0].sum()) * v,
        )


def test_retract_keeps_a_direction_missing_from_training_rows():
    from nqs_torch.gradient._product_fit import retract
    from nqs_torch.models.vibronic import Identity, Phonons, ProductVibronicNQS

    basis = torch.eye(3, dtype=D)[:, None, :]
    model = ProductVibronicNQS(
        Identity(2),
        Phonons(basis, torch.Generator(), False),
        0,
        3,
        linear=True,
        anchor_tangent=True,
    )
    chart = model.chart()
    train = torch.tensor([[0], [1], [0]])
    test = torch.tensor([[0], [2], [1]])
    logp = torch.full((3,), -math.log(3), dtype=D)
    coeff = torch.tensor([2.0, 0.1, -0.2], dtype=D)
    err, size = retract(model, chart, coeff, (train, logp), (test, logp))
    assert err < 1e-12 and size > 0.1
    torch.testing.assert_close(model.theta, coeff[1:] / coeff[0])
