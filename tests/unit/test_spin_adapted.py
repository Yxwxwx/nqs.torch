"""Spin decomposition, S², phases and derivatives in the physical basis."""

from itertools import combinations
from math import comb, sqrt

import numpy as np
import pytest
import torch
from torch.func import functional_call, jacrev, vmap

from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from tests._fixtures.spin import _sector, _Spatial, _sz


def _spin_tensor(plan):
    slots = plan.tree.slots
    beta = (slots - plan.two_sz) // 2
    strings = []
    for positions in combinations(range(slots), beta):
        strings.append(tuple(int(j in positions) for j in range(slots)))
    factor = plan.factors.numpy()
    result = [
        plan.coefficients.numpy() @ factor[:, range(slots), string].prod(1) for string in strings
    ]
    return dict(zip(strings, result, strict=True))


def _fermionic_step(bits, mode, create):
    if bool(bits & (1 << mode)) == create:
        return None
    sign = (-1) ** ((bits & ((1 << mode) - 1)).bit_count())
    return bits ^ (1 << mode), sign


def _ladder(x, sites, up):
    result = {}
    for orbital in sites:
        alpha, beta = 2 * orbital, 2 * orbital + 1
        annihilate, create = (beta, alpha) if up else (alpha, beta)
        first = _fermionic_step(x, annihilate, False)
        if first is not None:
            second = _fermionic_step(first[0], create, True)
            if second is not None:
                result[second[0]] = first[1] * second[1]
    return result


def _spin_square(x, sites):
    bits = [sum(n << (2 * j) for j, n in enumerate(row)) for row in x.tolist()]
    position = {row: i for i, row in enumerate(bits)}
    mat = np.zeros((len(x), len(x)))
    for i, (row, value) in enumerate(zip(x.tolist(), bits, strict=True)):
        mz = sum((n & 1) - (n >> 1) for j, n in enumerate(row) if j in sites) / 2
        mat[i, i] = mz**2
        for up in (True, False):
            for mid, a in _ladder(value, sites, up).items():
                for out, b in _ladder(mid, sites, not up).items():
                    mat[position[out], i] += 0.5 * a * b
    return mat


def _spin_residual(x, value, two_s):
    value = value.detach().cpu().numpy()
    operator = _spin_square(x.cpu(), range(x.shape[1]))
    return np.linalg.norm(
        operator @ value - (two_s / 2) * (two_s / 2 + 1) * value
    ) / np.linalg.norm(value)


def test_fourier_reconstructs_singlet_and_intermediate_spin():
    singlet = prepare_spin_expansion(2, two_s=0, two_sz=0)
    small = _spin_tensor(singlet)
    np.testing.assert_allclose([small[0, 1], small[1, 0]], np.array([1, -1]) / np.sqrt(2))
    left = Couple(Spin(1), Spin(1), 0)
    tree = Couple(left, Spin(2), 2)
    plan = prepare_spin_expansion(4, two_s=2, two_sz=0, spin_tree=tree)
    dense = _spin_tensor(plan)
    x = torch.tensor([tuple(1 + s for s in string) for string in dense])
    value = np.array(list(dense.values()))
    np.testing.assert_allclose(np.linalg.norm(value), 1, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(4)) @ value, 2 * value, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(2)) @ value, 0, atol=1e-14)
    for slots, terms in ((12, 7), (50, 26)):
        assert len(prepare_spin_expansion(slots, two_s=0, two_sz=0).coefficients) == terms
    with pytest.raises(MemoryError, match="exact Fourier"):
        prepare_spin_expansion(50, two_s=0, two_sz=0, max_spin_terms=25)
    with pytest.raises(ValueError, match="triangle"):
        Couple(Spin(1), Spin(1), 4)


def test_projected_cp_rechecks_objective_for_a_nondefault_tree():
    tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(1), 1)
    options = {"two_s": 1, "two_sz": -1, "spin_tree": tree}
    plan = prepare_spin_expansion(
        3, **options, decomposition="projected_cp", spin_rank=2, spin_tol=1e-12
    )
    exact = _spin_tensor(prepare_spin_expansion(3, **options))
    fitted = _spin_tensor(plan)
    dense_loss = sum(abs(exact[k] - fitted[k]) ** 2 for k in exact)
    assert dense_loss <= 1e-12
    space = _sz(4, 3, -1)
    model = SpinAdaptedNNBF(
        space, **options, decomposition="projected_cp", spin_expansion=plan, spin_tol=1e-12
    )
    assert model.spin_loss == pytest.approx(dense_loss, abs=1e-15)
    assert model.n_spin_terms == 2
    x = _sector(space)
    assert _spin_residual(x, model.amplitude(x), 1) < 1e-5
    corrupted = SpinExpansion(tree, -1, plan.factors, plan.coefficients * 0)
    with pytest.raises(ValueError, match="projected CP loss"):
        SpinAdaptedNNBF(space, two_s=1, decomposition="projected_cp", spin_expansion=corrupted)
    with pytest.raises(ValueError, match="did not reach"):
        prepare_spin_expansion(6, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=1)
    # A minimal-spin pair of unequal blocks, largest on the right, also has
    # a beta-integral product expansion. Compare it with the independent DFT.
    two_blocks = Couple(Spin(2), Spin(3), 1)
    reference = _spin_tensor(prepare_spin_expansion(5, two_s=1, two_sz=-1, spin_tree=two_blocks))
    quadrature = prepare_spin_expansion(
        5, two_s=1, two_sz=-1, spin_tree=two_blocks, decomposition="projected_cp", spin_rank=2
    )
    np.testing.assert_allclose(
        list(_spin_tensor(quadrature).values()), list(reference.values()), atol=1e-14, rtol=0
    )


def test_exact_spin_square_for_arbitrary_spatial_backbones():
    torch.manual_seed(103)
    custom_tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(2), 2)
    for sites, particles, two_s, two_sz, core, tree in (
        (4, 4, 2, 0, 0, custom_tree),
        (4, 3, 3, -1, 0, None),
        (4, 4, 0, 0, 1, None),
        (4, 3, 1, 1, 1, None),
    ):
        space = _sz(sites, particles, two_sz)
        x = _sector(space)
        for complex_output in (False, True):
            backbone = _Spatial(sites, particles - core, complex_output)
            model = SpinAdaptedNNBF(
                space, two_s=two_s, backbone=backbone, spin_tree=tree, n_core_pairs=core
            )
            value = model.amplitude(x)
            torch.testing.assert_close(
                model(x).exp(), value.to(torch.complex128), atol=1e-12, rtol=1e-12
            )
            assert _spin_residual(x, value, two_s) <= 1e-10
            assert model(x[:0]).shape == (0,)
            assert model.spin_loss < 1e-26


def test_hole_phase_and_spin_in_original_fock_basis():
    torch.manual_seed(54)
    sites = 4
    space = _sz(sites, 5, -1)
    x = _sector(space)
    backbone = _Spatial(sites, 3, complex_output=True)
    model = SpinAdaptedNNBF(space, two_s=1, backbone=backbone, determinant_chunk_size=1)
    complement = SpinAdaptedNNBF(_sz(sites, 3, 1), two_s=1, backbone=backbone)
    assert (model.representation, model.n_effective_electrons, model.two_sz_effective) == (
        "hole",
        3,
        1,
    )
    signs = []
    for holes in (3 - x).tolist():
        filled, sign = (1 << (2 * sites)) - 1, 1
        for p in reversed(range(2 * sites)):
            if holes[p // 2] & (1 << (p % 2)):
                filled_result = _fermionic_step(filled, p, False)
                assert filled_result is not None
                filled, parity = filled_result
                sign *= parity
        signs.append(sign)
    expect = torch.as_tensor(signs) * complement.amplitude(3 - x)
    torch.testing.assert_close(model.amplitude(x), expect, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(model(x).exp(), expect, atol=1e-12, rtol=1e-12)
    assert _spin_residual(x, expect, 1) < 1e-10


def test_sa_transforms_and_adjoint_match_finite_differences():
    torch.manual_seed(11)
    space = _sz(4, 3, 1)
    x = _sector(space)[:5]
    model = SpinAdaptedNNBF(
        space,
        two_s=1,
        backbone=_Spatial(4, 3, complex_output=True),
        determinant_chunk_size=1,
        execution="torch",
    )
    params = dict(model.named_parameters())
    direction = {key: torch.randn_like(p) for key, p in params.items()}
    deriv = LogDerivatives(model, x, chunk_size=2)
    vector = flatten(direction.values())
    differential = deriv.jvp(vector)

    def call(p, row):
        return torch.view_as_real(functional_call(model, p, (row[None],))[0])

    jacobian = vmap(jacrev(call), in_dims=(None, 0))(params, x)
    compiled = torch.stack([(jacobian[k] * direction[k]).flatten(2).sum(2) for k in params]).sum(0)
    torch.testing.assert_close(differential, torch.view_as_complex(compiled.contiguous()))
    eps = 1e-6
    hi = functional_call(model, {k: p + eps * direction[k] for k, p in params.items()}, (x,))
    lo = functional_call(model, {k: p - eps * direction[k] for k, p in params.items()}, (x,))
    torch.testing.assert_close(differential, (hi - lo) / (2 * eps), atol=1e-8, rtol=1e-8)
    test = torch.randn_like(differential)
    torch.testing.assert_close(
        torch.vdot(test, differential).real, flatten(deriv.adjoint(test)) @ vector
    )


def test_batched_cofactors_keep_rank_deficient_derivatives():
    from nqs_torch.models._ops._determinant import _cofactors, _svd_cofactors

    generator = torch.Generator().manual_seed(72)
    for dtype in (torch.float64, torch.complex128):
        matrix = torch.randn((4, 2, 8, 8), dtype=dtype, generator=generator)
        matrix[1, 0, 0] = matrix[1, 0, 1]  # Rank seven: some cofactors are nonzero.
        matrix[2, 1, :2] = 0  # Rank six: all cofactors are zero.
        weight = torch.tensor((0.6, -0.3), dtype=dtype)
        scale = torch.tensor((1.3, -0.4, 0.0, 2.5), dtype=torch.float64)

        def cofactor(rows, log_scale):
            return _cofactors(rows, weight, log_scale)

        rows = np.arange(8)
        expected = np.empty(matrix.shape, dtype=matrix.numpy().dtype)
        for i in rows:
            for j in rows:
                minor = matrix.numpy()[..., rows != i, :][..., rows != j]
                expected[..., i, j] = (-1) ** (i + j) * np.linalg.det(minor)
        expected *= (weight[None, :] * (-scale[:, None]).exp()).numpy()[..., None, None]
        actual = vmap(cofactor)(matrix, scale)
        torch.testing.assert_close(actual, torch.from_numpy(expected), atol=1e-10, rtol=1e-10)
        nested = vmap(vmap(cofactor))(matrix.reshape(2, 2, 2, 8, 8), scale.reshape(2, 2))
        torch.testing.assert_close(nested.flatten(0, 1), actual, atol=1e-10, rtol=1e-10)

        # Reverse-over-vmap must still differentiate the cofactor expression.
        def contracted(operation, x):
            return vmap(lambda a, s: operation(a, weight, s))(x, scale).real.sum()

        regular = matrix[[0, 3]]
        scale = scale[[0, 3]]
        autodiff = jacrev(lambda x: contracted(_cofactors, x))
        reference = jacrev(lambda x: contracted(_svd_cofactors, x))
        if dtype == torch.float64:
            torch.testing.assert_close(autodiff(regular), reference(regular), atol=1e-9, rtol=1e-9)


def test_sa_rejects_incompatible_spin_charges_and_plans():
    space = _sz(2, 2, 0)
    with pytest.raises(ValueError, match="two_sz"):
        SpinAdaptedNNBF(space, two_s=0, two_sz=2)
    unequal = Space(
        [
            (Q(0, 0, 0), Q(1, 1, 1), Q(1, -1, 0), Q(2, 0, 1)),
            (Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0)),
        ],
        target=Q(2, 0, 0),
    )
    with pytest.raises(ValueError, match="invariant"):
        SpinAdaptedNNBF(unequal, two_s=0)
    real_plan = prepare_spin_expansion(2, two_s=0, two_sz=0)
    fake = SpinExpansion(
        real_plan.tree, 0, real_plan.factors, real_plan.coefficients * 0, "fourier"
    )
    with pytest.raises(ValueError, match="canonical"):
        SpinAdaptedNNBF(space, two_s=0, spin_expansion=fake)
    singlet = SpinAdaptedNNBF(space, two_s=0)
    triplet = SpinAdaptedNNBF(space, two_s=2)
    with pytest.raises(ValueError, match="metadata"):
        singlet.load_state_dict(triplet.state_dict())
    state = singlet.state_dict()
    state["_spin_weights"] = -state["_spin_weights"]
    with pytest.raises(ValueError, match="fingerprint"):
        singlet.load_state_dict(state)


def _plan(a, b, s, m, **options):
    return prepare_spin_expansion(
        a + b,
        spin_tree=Couple(Spin(a), Spin(b), s),
        two_s=s,
        two_sz=m,
        decomposition="spin_quadrature",
        **options,
    )


def _spin_basis(a, b, s, m):
    # S² in the orthonormal product of two symmetric spin multiplets.
    beta = (a + b - m) // 2
    left = np.arange(max(0, beta - b), min(a, beta) + 1)
    right = beta - left
    d = (a * (a + 2) + b * (b + 2)) / 4 + 2 * (a / 2 - left) * (b / 2 - right)
    off = np.sqrt((a - left) * (left + 1) * right * (b - right + 1))[:-1]
    op = np.diag(d) + np.diag(off, 1) + np.diag(off, -1)
    e, v = np.linalg.eigh(op)
    target = s * (s + 2) / 4
    idx = np.argmin(abs(e - target))
    assert abs(e[idx] - target) < 3e-13
    return op, v[:, idx] * np.sign(v[0, idx]), zip(left.tolist(), right.tolist(), strict=True)


def test_real_quadrature_reconstructs_extremal_and_minimum_spin_multiplets():
    cases = [(21, 18, 3, 3), (20, 19, 3, -3), (3, 6, 3, -1), (0, 0, 0, 0)]
    for s in range(0, 11, 2):
        cases.extend((5, 5, s, m) for m in {-s, s})
        cases.extend((5 + s // 2, 5 - s // 2, s, m) for m in range(-s, s + 1, 2))
    for a, b, s, m in cases:
        p = _plan(a, b, s, m)
        assert p.factors.dtype == p.coefficients.dtype == torch.float64
        assert len(p.coefficients) == (a + b - s) // 4 + 1
        op, expected, sectors = _spin_basis(a, b, s, m)
        values = []
        embedded = []
        for i, j in sectors:
            string = [1] * i + [0] * (a - i) + [1] * j + [0] * (b - j)
            value = p.coefficients @ p.factors[:, range(a + b), string].prod(1)
            mass = sqrt(comb(a, i) * comb(b, j))
            values.append(float(value) * mass)
            if abs(m) == s:
                # Project the two equal singlet blocks onto all-beta or all-alpha auxiliaries.
                width = (a + b + s) // 2
                r = i + (width - a if m >= 0 else 0)
                embedded.append((-1) ** r * mass / comb(width, r))
        actual = np.asarray(values)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-14)
        if embedded:
            projected = np.asarray(embedded) * np.sign(embedded[0]) / np.linalg.norm(embedded)
            np.testing.assert_allclose(actual, projected, rtol=0, atol=5e-14)
        np.testing.assert_allclose(op @ actual, s * (s + 2) / 4 * actual, rtol=0, atol=3e-12)


def test_quadrature_keeps_singlet_plan_and_rejects_invalid_spin_or_budget():
    old = prepare_spin_expansion(10, two_s=0, two_sz=0, decomposition="singlet_quadrature")
    assert old.fingerprint == _plan(5, 5, 0, 0).fingerprint
    with pytest.raises(ValueError, match="minimum"):
        _plan(5, 5, 4, 0)
    with pytest.raises(ValueError, match="symmetric"):
        prepare_spin_expansion(
            4,
            two_s=2,
            two_sz=2,
            decomposition="spin_quadrature",
            spin_tree=Couple(Couple(Spin(1), Spin(1), 0), Spin(2), 2),
        )
    with pytest.raises(MemoryError, match="3 terms"):
        _plan(5, 5, 2, 2, max_spin_terms=2)
    with pytest.raises(MemoryError):
        _plan(7, 3, 4, -2, memory_budget_bytes=1)


def test_prefixed_spin_expansion_rejects_incomplete_state():
    model = SpinAdaptedNNBF(_sz(5, 6, 2), two_s=2, decomposition="spin_quadrature")
    state: dict[str, object] = dict(model.state_dict(prefix="head."))
    plan = SpinExpansion.from_state_dict(state, prefix="head.")
    assert plan.representation == "hole" and plan.two_sz == -2
    with pytest.raises(ValueError, match="metadata"):
        SpinExpansion.from_state_dict({**state, "head._extra_state": {}}, prefix="head.")
    with pytest.raises(ValueError, match="tensor"):
        SpinExpansion.from_state_dict({**state, "head._spin_weights": None}, prefix="head.")
    with pytest.raises(ValueError, match="incomplete imaginary"):
        SpinExpansion.from_state_dict(
            {**state, "head._spin_weights_imag": torch.zeros_like(plan.coefficients)},
            prefix="head.",
        )
    corrupt = model.state_dict()
    corrupt["_extra_state"]["spin_loss"] = float("nan")
    with pytest.raises(ValueError, match="spin_loss"):
        model.load_state_dict(corrupt)
    del state["head._spin_factors"]
    with pytest.raises(KeyError, match="_spin_factors"):
        SpinExpansion.from_state_dict(state, prefix="head.")
