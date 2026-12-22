"""Check the bounded response model against the original independent coordinate oracle."""

import numpy as np
import pytest
import torch

from nqs_torch.estimator._product_forms import row_action
from nqs_torch.models.vibronic import Identity, ProductVibronicNQS
from tools.validation.ipi_phase4.common import reference
from tools.validation.ipi_phase6.active_basis import Core
from tools.validation.ipi_phase6.active_path import Bank, Panels
from tools.validation.ipi_phase6.systems import pyrazine


@torch.no_grad()
def test_selected_response_keeps_exterior_action_and_occupation_keys():
    op = pyrazine(4, 17, shifted=True)
    core = Core(op, 9, 512)
    panels = Panels(core, 512, 67)
    x, h, v = reference("pyra4").operators(16)
    frame = core.frame(core.e0, order=3)
    rank = frame.shape[1]
    bank = Bank(core, frame, torch.ones((512, rank - 1), dtype=torch.float64))
    model = ProductVibronicNQS(Identity(rank - 1), bank, 0, rank, anchor_tangent=True)
    model.theta.copy_(torch.linspace(-0.3, 0.2, rank - 1, dtype=torch.float64))
    rows = torch.from_numpy(x).long()
    q = model.amplitude(rows)
    assert torch.count_nonzero(q) <= len(core.states)
    action = (h + 0.41 * v) @ q.numpy()
    assert np.linalg.norm(action[q.numpy() == 0]) > 1.0e-5
    pos = {tuple(z): i for i, z in enumerate(x)}
    test = torch.cat((core.x[:23], panels.edges[:28], core.x[:4]))
    indices = [pos[tuple(z)] for z in test.tolist()]
    value, actual = row_action(op, test, lambda z: model.amplitude(z)[:, None], 0.41)
    torch.testing.assert_close(value[:, 0], q[indices])
    np.testing.assert_allclose(actual[:, 0], action[indices], atol=1.0e-12)
    assert model.amplitude(test[:0]).numel() == 0
    invalid = core.x.clone()
    invalid[1] = invalid[0]
    with pytest.raises(ValueError, match="selected"):
        Core(op, 9, 512, selected=invalid)


@torch.no_grad()
def test_separable_lift_matches_rotated_dense_hamiltonian():
    from nqs_torch.hamiltonian.vibronic import TwoSurface
    from tools.validation.ipi_phase6.response_probe import ResponseBank
    from tools.validation.ipi_phase6.surface_response import SurfaceResponse

    op = TwoSurface(
        [0.084, 0.102, 0.065],
        [[0.051, 0.0, -0.037], [-0.102, 0.0, 0.089]],
        [0.0, -0.151, 0.0],
        [-0.43, 0.36],
        levels=4,
    )
    response = SurfaceResponse(op, (1, 1, 0))
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    b, h0, v = response.columns(x)
    rotation = torch.ones((1, 1), dtype=torch.float64)
    for local in response.rotation:
        rotation = torch.kron(rotation, local.contiguous())
    original = rotation @ b
    rows = {tuple(z): i for i, z in enumerate(x.tolist())}

    def values(y):
        return original[[rows[tuple(z)] for z in y.tolist()]]

    for t in (0.0, 0.613, 1.0):
        _, hq = row_action(op, x, values, t)
        torch.testing.assert_close(rotation.T @ hq, h0 + t * v, rtol=2e-12, atol=2e-14)
    rhs = v[:, 0]
    torch.testing.assert_close(h0[:, 1] - response.energy * b[:, 1], rhs, atol=2e-8, rtol=1e-7)
    rhs = v[:, 1] - b[:, 0] * (b[:, 0] @ v[:, 1])
    torch.testing.assert_close(h0[:, 2] - response.energy * b[:, 2], rhs, atol=2e-14, rtol=1e-12)
    # An occupation-dependent readout changes across a hopping edge. Its
    # amplitude and each tangent have to be multiplied on the ket side.
    frame2 = SurfaceResponse(op, (0, 1, 0), center=response.energy)
    bank = ResponseBank([response, frame2], 350071)
    bank.scale[1:] *= 1.3
    bank.anchor = torch.tensor([1.0, 0.1, 0.03, -0.1, 0.08, 0.05], dtype=torch.float64)
    model = ProductVibronicNQS(Identity(5), bank, 0, 6, anchor_tangent=True)
    model.theta.copy_(torch.linspace(-0.4, 0.3, 5, dtype=torch.float64))
    panel, free, mixed = bank.action(x, model.theta, False)
    torch.testing.assert_close(panel, model.chart()(x), rtol=1e-12, atol=1e-14)
    d = torch.tensor([0.2, -0.35, 0.8, -1.0, 0.9], dtype=torch.float64)
    torch.testing.assert_close(panel[:, 1:] @ d, model.jvp(x, d), rtol=1e-12, atol=1e-14)
    original = rotation @ panel
    _, hq = row_action(op, x, values, 0.613)
    torch.testing.assert_close(rotation.T @ hq, free + 0.613 * mixed, rtol=2e-12, atol=2e-14)
    for z in response.columns(x[:0]):
        assert z.shape == (0, 3)
    with pytest.raises(ValueError, match="strictly above"):
        SurfaceResponse(TwoSurface([0.1], [[0], [0]], [0.2], [0.1, 0], levels=4), (1,))


@torch.no_grad()
def test_coupled_bath_returns_on_new_rows_and_poles():
    from nqs_torch.hamiltonian.vibronic import TwoSurface
    from tools.validation.ipi_phase6.bath_response import BathResponse, surface_moments

    op = TwoSurface(
        [0.084, 0.102, 0.065],
        [[0.051, 0.0, -0.037], [-0.102, 0.0, 0.089]],
        [0.0, -0.151, 0.0],
        [-0.43, 0.36],
        levels=4,
    )
    bath = BathResponse(op, 1, poles=3, depth=1, capacity=2)
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    rotation = torch.ones((1, 1), dtype=torch.float64)
    for u in bath.frame.rotation:
        rotation = torch.kron(rotation, u.contiguous())
    pos = {tuple(z): i for i, z in enumerate(x.tolist())}
    data = bath.prepare(x)
    for tau in (0.0, 0.47, 1.0):
        b, h, lo, hi = bath.split(data, tau, bath.energy)
        w = torch.linspace(0.7, 1.2, op.levels, dtype=b.dtype)
        i = x[:, bath.site]
        original = rotation @ (w[i, None] * b)
        _, action = row_action(op, x, lambda y: original[[pos[tuple(z)] for z in y.tolist()]], tau)
        reference = rotation.T @ action
        coeff = w[:, None] * torch.linspace(-0.5, 0.8, bath.width, dtype=b.dtype)
        qa, ha = bath.ladder(x, tau, bath.energy, coeff, tau)
        for value, ref in [(qa, original), (ha, action)]:
            expected = (rotation.T @ ref) @ coeff[0] / w[0]
            torch.testing.assert_close(
                value[torch.arange(len(x)), i], expected, atol=3e-13, rtol=1e-11
            )
        independent = torch.randn(
            (op.levels, bath.width), generator=torch.Generator().manual_seed(58), dtype=b.dtype
        )
        qa, ha = bath.ladder(x, tau, bath.energy, independent, tau)
        original_q = rotation @ (b * independent[i]).sum(1)
        _, independent_h = row_action(
            op, x, lambda y: original_q[[pos[tuple(z)] for z in y.tolist()], None], tau
        )
        torch.testing.assert_close(
            ha[torch.arange(len(x)), i], rotation.T @ independent_h[:, 0], atol=3e-13, rtol=1e-11
        )
        actual = w[i, None] * h + tau * (
            w[(i - 1).clamp_min(0), None] * lo + w[(i + 1).clamp_max(op.levels - 1), None] * hi
        )
        torch.testing.assert_close(actual, reference, atol=2e-13, rtol=1e-12)
        lower = i % 2 == 1
        upper, levels = bath.upper(x[~lower])
        w0 = w[i[lower], None]
        coupling = (
            w[(i - 1).clamp_min(0), None] * lo + w[(i + 1).clamp_max(op.levels - 1), None] * hi
        )
        gram, weak = surface_moments(
            b[lower] * w0,
            h[lower] * w0,
            coupling[lower],
            torch.ones_like(w0[:, 0]),
            tau,
            [(upper * w[i[~lower], None], levels, torch.ones_like(levels))],
        )
        torch.testing.assert_close(gram, original.T @ original, rtol=1e-12, atol=2e-13)
        torch.testing.assert_close(weak, original.T @ action, rtol=1e-12, atol=2e-13)
        assert (actual[b.abs().sum(1) == 0].abs().sum() > 0) == (tau > 0)
        outside = (i % 2 == 1) & (~(x[:, None] == bath.protected).all(2).any(1))
        torch.testing.assert_close(
            (h + tau * (lo + hi) - bath.energy * b)[outside, 3:],
            torch.zeros_like(b[outside, 3:]),
            atol=1e-13,
            rtol=0,
        )
        ix = [4, 13, 4, 10, 1]
        torch.testing.assert_close(bath.split(bath.prepare(x[ix]), tau, bath.energy)[0], b[ix])
        assert len(bath.cache) <= 2
        assert bath.split(bath.prepare(x[:0]), tau, bath.energy)[0].shape == (0, bath.width)


def test_passive_floor_is_an_ordered_lower_bound():
    from tools.validation.ipi_phase6.bath_bound import ground_bounds, lower_spectrum

    for levels in (3, 4):
        op = pyrazine(4, levels)
        x = torch.cartesian_prod(*(torch.arange(levels) for _ in range(op.modes)))
        positions = {tuple(z): i for i, z in enumerate(x.tolist())}
        eye = torch.eye(len(x), dtype=torch.float64)
        for tau in (0.0, 0.5, 1.0):
            _, h = row_action(op, x, lambda y: eye[[positions[tuple(z)] for z in y.tolist()]], tau)
            actual = torch.linalg.eigvalsh(h).numpy()
            bound = lower_spectrum(4, levels, tau, 16)
            assert np.all(bound <= actual[:16] + 1e-12)
            assert (
                bound[0] == pytest.approx(actual[0], abs=1e-12) if not tau else bound[0] < actual[0]
            )
            q = ground_bounds(4, levels, tau, energy_upper=float(actual[0]), rho_upper=1e-5)
            assert 0 < q["separation_eV"] <= actual[1] - actual[0] + 1.0e-12
            with pytest.raises(ArithmeticError):
                ground_bounds(4, levels, tau, energy_upper=bound[1], rho_upper=1e-5)


@torch.no_grad()
def test_frozen_bath_readout_and_residual_proposal():
    from tools.validation.ipi_phase6.bath_path import Bank as ConditionalBath
    from tools.validation.ipi_phase6.bath_path import values
    from tools.validation.ipi_phase6.bath_response import BathResponse, residual_guide

    op = pyrazine(4, 4)
    bath = BathResponse(op, 0, poles=3, depth=1, capacity=32)
    x = torch.cartesian_prod(*(torch.arange(op.levels) for _ in range(op.modes)))
    tau = 0.68
    frame = torch.randn(
        bath.width, 7, dtype=torch.double, generator=torch.Generator().manual_seed(414)
    )
    bank = ConditionalBath(bath, tau, bath.energy, frame, 19)
    model = ProductVibronicNQS(Identity(6), bank, 0, 7, anchor_tangent=True)
    model.theta.copy_(torch.linspace(-0.4, 0.3, 6, dtype=torch.double))
    q, h, v = bank.action(x, model.theta, False)
    torch.testing.assert_close(q, model.chart()(x))
    state = bank.freeze(model.theta)
    amp, image = values(bath, state, bath.prepare(x), tau)
    torch.testing.assert_close(amp, model.amplitude(x))
    torch.testing.assert_close(image, (h + tau * v)[:, 0])
    pilot = x[::3]
    law = residual_guide(bath, state, torch.cat((pilot, pilot)), bath.energy)
    prob = law.log_prob(x).exp()
    assert torch.all(prob > 0)
    assert float(prob.sum()) == pytest.approx(1.0, abs=1e-12)
    unique = residual_guide(bath, state, pilot, bath.energy)
    torch.testing.assert_close(prob, unique.log_prob(x).exp())


@torch.no_grad()
def test_selected_vibrational_ci_includes_coherent_exterior():
    from tools.validation.ipi_phase6.bath_ci import local
    from tools.validation.ipi_phase6.bath_selected import assemble, seed_rows

    op = pyrazine(4, 4)
    h, flip, rotation = local(op.modes, op.levels)
    grid = torch.cartesian_prod(*(torch.arange(4) for _ in range(4)))
    transform = np.ones((1, 1))
    for block in rotation:
        transform = np.kron(transform, block)
    idx = {tuple(z): i for i, z in enumerate(grid.tolist())}
    rows = seed_rows(h, 1, 9)
    assert rows.max(axis=1).max() > 1
    assert len(rows) > 9 and len(rows) < len(grid)
    coeff = np.random.default_rng(92).normal(size=len(rows))
    coeff /= np.linalg.norm(coeff)
    phi = transform[:, [idx[tuple(x)] for x in rows]] @ coeff
    state = torch.from_numpy(phi[:, None])
    for t in (0.0, 0.81):
        _, image = row_action(op, grid, lambda z: state[[idx[tuple(x)] for x in z.tolist()]], t)
        exact = transform.T @ image.numpy().ravel()
        for cut in (1e-11, 0.04):
            matrix, shell, coupling, bound = assemble(rows, h, flip, t, threshold=cut)
            assert set(map(tuple, rows)).isdisjoint(map(tuple, shell))
            assert len(set(map(tuple, shell))) == len(shell)
            result = np.zeros_like(exact)
            result[[idx[tuple(x)] for x in rows]] = matrix @ coeff
            result[[idx[tuple(x)] for x in shell]] = coupling @ coeff
            assert np.linalg.norm(result - exact) <= bound + 1e-13
            if cut < 1e-10:
                assert bound < 1e-9
                assert np.linalg.norm(coupling @ coeff) > 0
    with pytest.raises(ValueError, match="duplicate"):
        assemble(np.concatenate([rows, rows[:1]]), h, flip, 1.0)


@torch.no_grad()
def test_pole_core_weights_and_wrong_branch_rejection():
    from tools.validation.ipi_phase6.bath_path import PolePanel, Trial
    from tools.validation.ipi_phase6.bath_response import BathResponse

    op = pyrazine(4, 4)
    b = BathResponse(op, 1, poles=4, depth=2, relaxed=True, enriched=True)
    probe = PolePanel(b)
    rows = torch.cartesian_prod(*(torch.arange(4) for _ in range(4)))
    # Two equal-weight repeats of the full grid must reproduce the dense sum.
    x, w = probe.merge(rows.repeat(2, 1), torch.full((2 * len(rows),), 2**-0.5, dtype=torch.double))
    assert 0 < len(probe.core) < len(rows)
    assert len(x) == 2 * len(rows) - len(probe.core)
    table = torch.zeros([4] * 4, dtype=torch.double)
    table.index_put_(tuple(x.T), w.square(), accumulate=True)
    torch.testing.assert_close(table, torch.ones_like(table))
    readout = torch.zeros(4, b.width, dtype=torch.double)
    readout[:, 0] = 1
    witness, negative = probe.inspect(x, w, (0.0, b.energy, readout))
    assert witness.rank == len(probe.guard)
    assert int(witness.orientation) == -1 and negative == 1
    # A lower free eigenstate has exactly zero residual too. Its presence
    # in the probe list must expose the lost direction after projection.
    readout[:, 0] = 0
    readout[:, 1] = 1
    other, _ = probe.inspect(x, w, (0.0, b.energy, readout))
    assert other.rank < witness.rank
    # The first prediction may be clipped. The return operator must use
    # the second prediction, even when the first one looks accurate.
    trial = Trial.__new__(Trial)
    trial.b, trial.probe, trial.count = b, probe, 512
    trial.cursor, trial.seed = 0, 8137
    trial.mat = torch.eye(b.width, dtype=torch.double)[:, :5]
    event = {}
    old = (0.0, b.energy, trial.mat[:, 0].expand(b.levels, -1))
    center, _ = trial.predictor(old, 0.74, event)
    assert center == event["pilot"][-1][-1]
    assert abs(center - event["pilot"][0][-1]) > 1e-9


def test_grouped_local_products_match_uncompressed_rows_at_nodes():
    from tools.validation.ipi_phase6.bath_response import _grouped_action
    from tools.validation.ipi_phase6.surface_response import _local_action

    rng = torch.Generator().manual_seed(96)
    for modes in (2, 3, 8, 24):
        x = torch.randint(0, 8, (213, modes), generator=rng)
        x[1::3] = x[0]
        for dtype in (torch.float64, torch.complex128):
            p = torch.randn((9, modes, 8), generator=rng, dtype=dtype)
            p[0, 0] = 0
            p[1, :2] = 0
            h = torch.randn(p.shape, generator=rng, dtype=dtype)
            for rows in (x, x[:0]):
                torch.testing.assert_close(
                    _grouped_action(rows, p, h, modes - 1),
                    _local_action(rows, p, h, modes - 1),
                    rtol=1e-12,
                    atol=1e-12,
                )


def test_schur_brackets_count_states_of_original_parity_hamiltonian():
    from tools.validation.ipi_phase6.bath_isolation import counts

    for levels in (3, 4):
        op = pyrazine(4, levels)
        x = torch.cartesian_prod(*(torch.arange(levels) for _ in range(op.modes)))
        position = {tuple(z): i for i, z in enumerate(x.tolist())}
        eye = torch.eye(len(x), dtype=torch.double)
        for tau in (0.0, 0.67, 1.0):
            _, image = row_action(
                op, x, lambda y: eye[[position[tuple(z)] for z in y.tolist()]], tau
            )
            e = torch.linalg.eigvalsh(image).numpy()
            cuts = 0.5 * (e[:4] + e[1:5])
            result = counts(4, levels, tau, cuts, count=levels**3 // 2, neighbors=3)
            for i, entry in enumerate(result["cuts"], start=1):
                assert entry["lower"]["count"] <= i <= entry["upper"]["count"]
                if tau == 0:
                    assert entry["lower"]["count"] == entry["upper"]["count"]
            with pytest.raises(ArithmeticError, match="discarded space"):
                counts(4, levels, tau, [e[-1]], count=2, neighbors=0)
