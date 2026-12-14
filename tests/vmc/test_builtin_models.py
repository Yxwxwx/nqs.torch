"""Direct formula, Fock-order and generic autodiff checks for built-in models."""

import numpy as np
import pytest
import torch
from torch.func import functional_call, jacrev, jvp, vmap

from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF, RBM, Jastrow, MultiSlater, ProductWavefunction, Slater
from nqs_torch.vqs import FullSumState


def _sz(sites, electrons, ms2):
    return Space(
        [(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * sites,
        target=Q(electrons, ms2, 0),
    )


def _sgf(sites, electrons):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    q = driver.Q
    return Space([(q(0), q(1))] * sites, target=q(electrons))


def test_rbm_and_jastrow_formulas_and_encodings():
    torch.manual_seed(79)
    for space, encoding, x, v in (
        (_sgf(4, 2), "binary", [[0, 1, 1, 0], [1, 1, 0, 0]], [[-1, 1, 1, -1], [1, 1, -1, -1]]),
        (_sz(2, 2, 0), "occupation", [[1, 2], [3, 0]], [[1, -1, -1, 1], [1, 1, -1, -1]]),
    ):
        x, v = torch.tensor(x), np.asarray(v)
        rbm = RBM(space, alpha=2, encoding=encoding, use_hidden_bias=False)
        jastrow = Jastrow(space, encoding=encoding, use_visible_bias=True)
        with torch.no_grad():
            for p in (*rbm.parameters(), *jastrow.parameters()):
                p.normal_(std=0.2)
            field = v @ rbm.hidden.weight.numpy().T
            assert rbm.visible_bias is not None
            want_rbm = np.log(2 * np.cosh(field)).sum(1) + v @ rbm.visible_bias.numpy()
            pairs = np.triu_indices(v.shape[1], k=1)
            want_j = (v[:, pairs[0]] * v[:, pairs[1]]) @ jastrow.couplings.numpy()
            assert jastrow.visible_bias is not None
            want_j += v @ jastrow.visible_bias.numpy()
        for model, expected in ((rbm, want_rbm), (jastrow, want_j)):
            np.testing.assert_allclose(model(x).detach(), expected, atol=2e-14)
            assert model(x[:0]).shape == (0,)
            with pytest.raises(ValueError, match="int64"):
                model(x.float())
            with pytest.raises(ValueError, match="sites"):
                model(x[:, :1])
        for model in (rbm, jastrow):
            parameters = dict(model.named_parameters())
            assert torch.autograd.gradcheck(
                lambda *p: functional_call(model, dict(zip(parameters, p, strict=True)), (x,)),
                tuple(parameters.values()),
            )
        with torch.no_grad():
            rbm.hidden.weight.fill_(1e3)
        assert torch.isfinite(rbm(x)).all()
    with pytest.raises(ValueError, match="encoding"):
        Jastrow(_sz(2, 2, 0))
    with pytest.raises(ValueError, match="encoding"):
        RBM(_sgf(4, 2), encoding="occupation")


def test_slater_and_multislater_against_independent_determinants():
    rng = np.random.default_rng(77)
    for space, bits, particles in (
        (_sz(3, 3, 1), 2, 3),
        (_sgf(5, 3), 1, 3),
        (_sgf(3, 0), 1, 0),
        (_sgf(3, 1), 1, 1),
        (_sgf(3, 3), 1, 3),
    ):
        x = space.index.unrank(torch.arange(space.index.dimension))
        shape = (2, bits * len(space.dims), particles)
        orbitals = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        weights = np.asarray([-0.6 + 0.7j, 0.25])
        single = Slater(space, orbitals=orbitals[0], complex_orbitals=True)
        double = MultiSlater(
            space,
            orbitals=orbitals,
            coefficients=weights,
            complex_orbitals=True,
            complex_coefficients=True,
        )
        one = MultiSlater(space, 1, orbitals=orbitals[:1], complex_orbitals=True)
        occupied = [
            [bits * j + s for j, n in enumerate(row) for s in range(bits) if n & (1 << s)]
            for row in x.tolist()
        ]
        det = np.stack([np.linalg.det(orbitals[:, rows, :]) for rows in occupied])
        expected_sum = det @ weights
        orbitals.fill(0)
        weights.fill(0)
        for model, expected in ((single, det[:, 0]), (one, det[:, 0]), (double, expected_sum)):
            assert all(not p.is_complex() for p in model.parameters())
            assert model(x[:0]).shape == (0,)
            np.testing.assert_allclose(model(x).detach().exp(), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                model.amplitude(x, log_scale=3).detach(),
                np.exp(-3) * expected,
                rtol=1e-12,
                atol=1e-12,
            )
        torch.testing.assert_close(single(x), one(x))
    with pytest.raises(ValueError, match="complex"):
        Slater(_sgf(3, 1), orbitals=torch.zeros(3, 1, dtype=torch.complex128))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_single_complex_slater_log_differential(device):
    diagonal = torch.tensor([2j, -1 + 0.3j, 1e-14 + 2e-14j], dtype=torch.complex128, device=device)
    model = Slater(_sgf(3, 3), orbitals=diagonal.diag(), complex_orbitals=True, device=device)
    x = torch.ones(1, 3, dtype=torch.int64, device=device)
    params = dict(model.named_parameters())
    delta = {k: torch.ones_like(p) for k, p in params.items()}
    result = jvp(lambda p: functional_call(model, p, (x,)), (params,), (delta,))
    value, tangent = result[0], result[1]
    expected = ((1 + 1j) / diagonal).sum()
    torch.testing.assert_close(tangent[0], expected, rtol=1e-12, atol=1e-12)
    target = torch.full_like(value, 0.4 - 0.7j)
    grad = torch.autograd.grad(model(x), tuple(params.values()), target)
    torch.testing.assert_close(sum(g.sum() for g in grad), (target.conj() * expected).real.sum())
    torch.testing.assert_close(value.exp(), diagonal.prod()[None], atol=1e-26, rtol=1e-12)


@torch.no_grad()
def test_builtin_neighbor_values_with_wide_changes_and_slater_nodes():
    space = _sz(4, 4, 0)
    configurations = space.index.unrank(torch.arange(space.index.dimension))
    x = configurations[[2, 29]]
    parent = torch.arange(len(x)).repeat_interleave(len(configurations))
    y = configurations.repeat(len(x), 1)
    torch.manual_seed(91)
    jastrow = Jastrow(space, encoding="occupation", use_visible_bias=True)
    jastrow.couplings.normal_(std=0.1)
    assert jastrow.visible_bias is not None
    jastrow.visible_bias.normal_(std=0.1)
    orbitals = torch.randn((8, 4), dtype=torch.complex128)
    slater = Slater(space, orbitals=orbitals, complex_orbitals=True)
    assert jastrow.prepare_neighbors(x, n_neighbors=len(y)) is None
    # The Jastrow evaluator can be used in chunks of a larger connection batch.
    for model, n_neighbors in ((jastrow, 4096), (slater, len(y))):
        logs_result = model.prepare_neighbors(x, n_neighbors=n_neighbors)
        assert logs_result is not None
        logs, evaluate = logs_result
        torch.testing.assert_close(logs.exp(), model(x).exp(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            evaluate(parent, y).exp(), model(y).exp(), rtol=1e-12, atol=1e-12
        )
    with jastrow.register_forward_hook(lambda _m, _x, result: result + 0.1):  # pyright: ignore[reportOperatorIssue]
        assert jastrow.prepare_neighbors(x, n_neighbors=4096) is None

    # A center with an identity block has one-electron neighbors at exact nodes.
    center = configurations[(configurations == torch.tensor([3, 3, 0, 0])).all(1)]
    slater.orbitals[:4] = torch.eye(4, dtype=torch.float64)
    slater.orbitals[4:].zero_()
    assert slater.orbitals_imag is not None
    slater.orbitals_imag.zero_()
    evaluate_result = slater.prepare_neighbors(center, n_neighbors=len(configurations))
    assert evaluate_result is not None
    _, evaluate = evaluate_result
    logpsi = evaluate(torch.zeros(len(configurations), dtype=torch.int64), configurations)
    torch.testing.assert_close(logpsi, slater(configurations))

    slater.orbitals.zero_()
    assert slater.prepare_neighbors(x, n_neighbors=len(y)) is None


def test_singular_complex_term_and_zero_coefficient_under_transforms():
    space = _sgf(4, 3)
    # The first determinant vanishes but its derivative with respect to A[0,0] is 6.
    orbitals = torch.zeros(3, 4, 3, dtype=torch.complex128)
    orbitals[0, :3] = torch.diag(torch.tensor([0.0, 2.0, 3.0], dtype=torch.complex128))
    orbitals[1, :3] = torch.eye(3)
    orbitals[2, :3] = torch.diag(torch.tensor([1.0, 2.0, 4.0], dtype=torch.complex128))
    coefficients = torch.tensor([1 + 0.5j, -1j, 0], dtype=torch.complex128)
    model = MultiSlater(
        space,
        3,
        orbitals=orbitals,
        coefficients=coefficients,
        complex_orbitals=True,
        complex_coefficients=True,
        determinant_chunk_size=2,
        memory_budget_bytes=16 * 3**2 * 12 * 2,
    )
    x = torch.tensor([[1, 1, 1, 0]])
    params = dict(model.named_parameters())
    direction = {k: torch.zeros_like(v) for k, v in params.items()}
    direction["orbitals"][0, 0, 0] = 1
    direction["coefficients_imag"][2] = 1

    def call(parameters, row):
        return torch.view_as_real(functional_call(model, parameters, (row[None],))[0])

    want = torch.tensor([-11.0, 6.0], dtype=torch.float64)
    deriv = jvp(lambda p: call(p, x[0]), (params,), (direction,))[1]
    torch.testing.assert_close(deriv, want)
    jacobian = vmap(jacrev(call), in_dims=(None, 0))(params, x.repeat(2, 1))
    torch.testing.assert_close(
        sum((jacobian[k][0] * direction[k]).flatten(1).sum(1) for k in params), want
    )
    probe = dict(params, orbitals=params["orbitals"] + 1e-6 * direction["orbitals"])
    probe["coefficients_imag"] = params["coefficients_imag"] + 1e-6 * direction["coefficients_imag"]
    torch.testing.assert_close(
        (call(probe, x[0]) - call(params, x[0])) / 1e-6, want, atol=1e-4, rtol=0
    )
    torch.testing.assert_close(model(x.repeat(3, 1)), model(x).repeat(3))


def test_total_node_and_scaled_large_weighted_terms():
    space = _sgf(2, 2)
    x = torch.ones(1, 2, dtype=torch.int64)
    orbitals = torch.eye(2, dtype=torch.float64).expand(2, -1, -1) * 1e200
    model = MultiSlater(space, orbitals=orbitals, coefficients=[1, -1])
    assert model(x).real.isneginf().all()
    assert model(x).imag.eq(0).all()
    amp = model.amplitude(x, log_scale=400 * np.log(10))
    assert amp.item() == 0.0
    coeff_grad = torch.autograd.grad(amp.sum(), model.coefficients)[0]
    torch.testing.assert_close(coeff_grad, torch.ones_like(coeff_grad))
    with torch.no_grad():
        model.coefficients[1] = 0
    torch.testing.assert_close(
        model(x).real, torch.full((1,), 400 * np.log(10), dtype=torch.float64)
    )
    precise = Slater(_sgf(1, 1), orbitals=[[1 + 2**-35]])
    assert precise.orbitals.item() == 1 + 2**-35


def test_lu_and_singular_cofactors_in_the_same_batch():
    space = _sgf(8, 8)
    base = torch.eye(8, dtype=torch.float64)
    base[0, 0] = 0
    other = torch.eye(8, dtype=torch.float64)[:, [1, 0, *range(2, 8)]]
    model = MultiSlater(space, orbitals=torch.stack((base, other)), coefficients=[2, 3])
    amplitude = model.amplitude(torch.ones(1, 8, dtype=torch.int64))
    gradient, _ = torch.autograd.grad(amplitude.sum(), tuple(model.parameters()))
    assert amplitude.item() == pytest.approx(-3)
    expect_nodal = torch.zeros_like(base)
    expect_nodal[0, 0] = 2
    torch.testing.assert_close(gradient, torch.stack((expect_nodal, -3 * other)))


def test_full_sum_gradient_through_a_moving_node():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(2, target=driver.Q(1))
    h1 = np.array([[0.0, -1.0], [-1.0, 0.5]])
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=np.zeros((2, 2, 2, 2)))
    model = Slater(H.space, orbitals=[[1.0], [0.0]])
    state = FullSumState(H.space, model, execution="torch")
    energy, (grad,) = state.expect_and_grad(H)
    assert energy.real.item() == 0
    torch.testing.assert_close(grad[:, 0], torch.tensor([0.0, -2.0], dtype=grad.dtype))


def test_nnbf_per_row_scales_and_composition():
    torch.manual_seed(37)
    space = _sz(4, 4, 0)
    x = space.index.unrank(torch.arange(4))
    # Batch length equals the determinant order in one case. Scaling
    # columns instead of configurations used to broadcast silently.
    scales = torch.tensor([0.8, -0.2, 1.1, -1.3], dtype=torch.float64)
    for restricted in (True, False):
        model = NNBF(space, (5,), spin_restricted=restricted, complex_phase=True)
        actual = model.amplitude(x, log_scale=scales)
        ref = torch.cat(
            [model.amplitude(row, log_scale=s) for row, s in zip(x.split(1), scales, strict=True)]
        )
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(actual, (model(x) - scales).exp())
        gp = torch.autograd.grad(actual.real.sum(), tuple(model.parameters()))
        gr = torch.autograd.grad(ref.real.sum(), tuple(model.parameters()))
        torch.testing.assert_close(gp, gr)
        product = ProductWavefunction(model, Jastrow(space, encoding="occupation"))
        torch.testing.assert_close(product.amplitude(x, log_scale=scales), ref)
        with pytest.raises(ValueError, match="log_scale"):
            model.amplitude(x, log_scale=scales[:, None])
        with pytest.raises(ValueError, match="int64"):
            model(x.int())
    with pytest.raises(ValueError, match="ordered basis"):
        ProductWavefunction(Slater(space), RBM(_sz(4, 2, 0), encoding="occupation"))
