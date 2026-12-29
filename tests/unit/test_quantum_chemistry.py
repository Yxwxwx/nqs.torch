"""Complex bra rows, fermion phases and molecular symmetry."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from tests._fixtures.hamiltonian import data, molecular_driver, sgf_driver


def test_double_templates_preserve_complex_bra_order_across_tiles():
    from itertools import combinations

    from nqs_torch.hamiltonian._qc import _double_templates

    modes = np.arange(30)
    ids = (modes[:, None] + modes) % 2

    def integral(a, b, i, j):
        return ((i + a) % 3) * (b + 1j * j)

    rows = _double_templates(ids, integral)
    for charge in (1, 0):
        pairs = [(p, q) for p, q in combinations(range(len(modes)), 2) if ids[p, q] == charge]
        for i, j in pairs:
            expected = [
                (a, b, integral(a, b, i, j).conjugate())
                for a, b in pairs
                if i not in (a, b) and j not in (a, b) and (i + a) % 3
            ]
            p, q, a, b, h = next(rows)
            assert (p, q) == (i, j)
            assert list(zip(a, b, h, strict=True)) == expected
    assert next(rows, None) is None


def dsl_molecule(driver, h1, g2, ecore):
    """Build the original second-quantized sum for an independent small-system oracle."""
    up = np.zeros((4, 4))
    up[1, 0] = up[3, 2] = 1
    down = np.zeros((4, 4))
    down[2, 0], down[3, 1] = 1, -1
    q = driver.Q
    basis = [
        [(q(), 1), (q(1, 1, g), 1), (q(1, -1, g), 1), (q(2, 0, 0), 1)] for g in driver._orb_sym
    ]
    ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T}
    driver.ghamil = driver.get_custom_hamiltonian(basis, [ops] * driver.n_sites)
    builder = driver.expr_builder().add_const(ecore)
    for create, annihilate in ("cd", "CD"):
        builder.add_sum_term(create + annihilate, h1, cutoff=0)
        for other_c, other_a in ("cd", "CD"):
            builder.add_sum_term(
                create + other_c + other_a + annihilate,
                g2,
                cutoff=0,
                perm=(0, 2, 3, 1),
                factor=0.5,
            )
    return driver.get_hamiltonian(builder.finalize())


def test_grouped_pair_rows_match_operator_strings_and_flat_slot_order():
    for irreps in ((0, 0, 0, 0), (0, 1, 0, 1)):
        labels, h1, full, _, packed = data(irreps)
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
        driver.initialize_system(4, sector={0: 4, 1: 0}, orb_sym=labels)
        h = driver.get_qc_hamiltonian(h1e=h1, g2e=packed, ecore=0.25)
        oracle = dsl_molecule(driver, h1, full, 0.25).to_scipy_csr().toarray()
        basis = h.index.unrank(torch.arange(h.index.dimension))
        flat = h.connections(basis)
        # Repetition crosses the blocked pair threshold without enlarging the oracle.
        batch = basis.repeat(8, 1)
        rows = h.connections(batch)
        torch.testing.assert_close(rows.states, flat.states.repeat(8, 1), rtol=0, atol=0)
        torch.testing.assert_close(rows.values, flat.values.repeat(8), rtol=0, atol=0)
        assert torch.equal(rows.row_offsets.diff(), flat.row_offsets.diff().repeat(8))
        reconstructed = torch.zeros(len(batch), len(basis), dtype=torch.float64)
        reconstructed[torch.arange(len(batch)), h.index.rank(batch)] = rows.diagonal
        bra = torch.repeat_interleave(torch.arange(len(batch)), rows.row_offsets.diff())
        reconstructed[bra, h.index.rank(rows.states)] = rows.values
        np.testing.assert_allclose(reconstructed, np.tile(oracle, (8, 1)), rtol=0, atol=2e-13)


def test_qc_packing_point_group_and_constant():
    labels, h1, full, s4, s8 = data()
    dimensions = []
    for target in (None, 0, 1):
        driver = molecular_driver(3, target, labels=labels)
        reference = dsl_molecule(driver, h1, full, 0.25).to_scipy_csr().toarray()
        h = driver.get_qc_hamiltonian(h1e=h1, g2e=s8, ecore=0.25)
        dimensions.append(h.index.dimension)
        np.testing.assert_allclose(h.to_scipy_csr().toarray(), reference, atol=1e-12, rtol=0)
        for packed in (full, s4):
            supplied_h1, supplied_g2 = h1.copy(), packed.copy()
            shifted = driver.get_qc_hamiltonian(h1e=supplied_h1, g2e=supplied_g2, ecore=0)
            supplied_h1.fill(0)
            supplied_g2.fill(0)
            np.testing.assert_allclose(
                shifted.to_scipy_csr().toarray() + 0.25 * np.eye(h.index.dimension),
                reference,
                atol=1e-12,
                rtol=0,
            )
        v = np.arange(h.index.dimension) + 1j
        np.testing.assert_allclose(
            np.asarray(h.as_linear_operator() @ v), reference @ v, atol=1e-12, rtol=0
        )
        expected = np.linalg.eigvalsh(reference)[0]
        ground = h.diagonalize(k=1, representation="csr")
        assert ground.eigenvalues.item() == pytest.approx(expected)
        assert h.diagonalize(k=1, representation="matrix_free").eigenvalues.item() == pytest.approx(
            expected
        )
        x = h.index.unrank(torch.arange(h.index.dimension))

        if target is not None:
            amplitude = ground.eigenvectors[:, 0].to(torch.complex128)
            assert amplitude.ne(0).all()

            def eigenstate(s):
                return amplitude[h.index.rank(s)].log()

            for execution in ("torch", "auto"):
                actual = local_energy(h, eigenstate, x, execution=execution, chunk_size=2)
                torch.testing.assert_close(
                    actual,
                    ground.eigenvalues.to(actual.dtype).expand_as(actual),
                    atol=1e-10,
                    rtol=1e-9,
                )

        def model(s):
            return s.to(torch.float64) @ s.new_tensor([0.1, -0.2, 0.3], dtype=torch.float64)

        logpsi = model(x)
        expected = (reference @ logpsi.exp().numpy()) / logpsi.exp().numpy()
        np.testing.assert_allclose(local_energy(h, model, x), expected, atol=1e-12, rtol=0)

        for angle in (torch.pi, 0.7):

            def complex_model(s):
                phase = ((s[:, 0] + s[:, 1]) % 2).to(torch.float64) * angle
                return torch.complex(model(s), phase)

            psi = complex_model(x).exp().numpy()
            np.testing.assert_allclose(
                local_energy(h, complex_model, x), (reference @ psi) / psi, atol=1e-12, rtol=0
            )
        torch.testing.assert_close(
            local_energy(h, model, x) - local_energy(shifted, model, x),
            torch.full_like(logpsi, 0.25),
        )
    assert dimensions == [9, 5, 4]


def test_qc_reorders_orbitals_and_fermion_phase():
    labels, h1, full, _, _ = data()
    h = molecular_driver(3, labels=labels).get_qc_hamiltonian(h1e=h1, g2e=full)
    perm = np.array([2, 0, 1])
    reversed_h = molecular_driver(3, labels=labels[perm]).get_qc_hamiltonian(
        h1e=h1[np.ix_(perm, perm)], g2e=full[np.ix_(perm, perm, perm, perm)]
    )
    x = h.index.unrank(torch.arange(h.index.dimension))
    new_id = reversed_h.index.rank(x[:, perm]).numpy()
    # One spatial swap moves both of its spin modes past the two modes of each prior orbital.
    phase = (
        1
        - 2
        * (x[:, 2] % 3 != 0).numpy()
        * (((x[:, 0] % 3 != 0).long() + (x[:, 1] % 3 != 0).long()) % 2).numpy()
    )
    matrix = reversed_h.to_scipy_csr().toarray()[np.ix_(new_id, new_id)]
    np.testing.assert_allclose(
        phase[:, None] * matrix * phase, h.to_scipy_csr().toarray(), atol=1e-12
    )


def test_qc_integral_and_sector_validation():
    labels, h1, _, s4, s8 = data()
    with pytest.raises(ValueError, match="orb_sym"):
        molecular_driver(3).get_qc_hamiltonian(h1e=h1, g2e=s8)
    driver = molecular_driver(3, labels=labels)
    with pytest.raises(ValueError, match="s1"):
        driver.get_qc_hamiltonian(h1e=h1, g2e=np.zeros(6))
    changed = h1.copy()
    changed[0, 2] = changed[2, 0] = 0.01
    with pytest.raises(ValueError, match="PG-forbidden"):
        driver.get_qc_hamiltonian(h1e=changed, g2e=s8)
    changed[0, 2], changed[2, 0] = 1.2e-12, 0.4e-12
    with pytest.raises(ValueError, match="PG-forbidden"):
        driver.get_qc_hamiltonian(h1e=changed, g2e=s8)
    s4[0, 1] += 0.01
    with pytest.raises(ValueError, match="permutation"):
        driver.get_qc_hamiltonian(h1e=h1, g2e=s4)
    for bad in ([0, 1], [0, 1, 8], [0, 1.0, 1]):
        with pytest.raises(ValueError, match="orb_sym"):
            molecular_driver(3, labels=bad)


def sgf_reference(driver, h1, g2, constant):
    q = HamiltonianDriver()
    q.set_symmetry_groups("U1Fermi", "AbelianPG")
    q.initialize_system(driver.n_sites, sector=driver._sector)
    basis = [[(q.Q(), 1), (q.Q(1, g), 1)] for g in driver._orb_sym]
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    q.ghamil = q.get_custom_hamiltonian(basis, [{"": np.eye(2), "c": c, "d": c.T}] * driver.n_sites)
    expr = q.expr_builder().add_const(constant)
    expr.add_sum_term("cd", h1, cutoff=0)
    expr.add_sum_term("ccdd", g2, factor=0.5, perm=(0, 2, 3, 1), cutoff=0)
    return q.get_hamiltonian(expr.finalize())


def test_complex_spinor_rows_and_local_energy():
    rng = np.random.default_rng(594)
    pg = np.array([0, 1, 1, 0, 1])
    gamma = pg[:, None] ^ pg
    h1 = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    h1 = (h1 + h1.T.conj()) * (gamma == 0)
    g = rng.normal(size=(5,) * 4) + 1j * rng.normal(size=(5,) * 4)
    g = g + g.transpose(2, 3, 0, 1)
    g = (g + g.transpose(1, 0, 3, 2).conj()) * (gamma[:, :, None, None] == gamma)
    d = sgf_driver(5, 2, pg, 1)
    h = d.get_qc_hamiltonian(h1e=h1, g2e=g, ecore=0.29)
    reference = sgf_reference(d, h1, g, 0.29).to_scipy_csr().toarray()
    assert h.dtype == torch.complex128
    assert abs(reference.imag).max() > 0.1
    np.testing.assert_allclose(h.to_scipy_csr().toarray(), reference, atol=1e-12, rtol=0)
    result = h.diagonalize(k=2, representation="matrix_free")
    np.testing.assert_allclose(result.eigenvalues, np.linalg.eigvalsh(reference)[:2], atol=1e-10)
    x = h.index.unrank(torch.arange(h.index.dimension))

    def model(x):
        return (
            x.to(torch.complex128)
            @ torch.arange(5, dtype=torch.float64).to(torch.complex128)
            * (0.09 + 0.31j)
        )

    psi = model(x).exp().numpy()
    np.testing.assert_allclose(local_energy(h, model, x), (reference @ psi) / psi, atol=1e-11)
    asymmetric = g.copy()
    asymmetric[0, 3, 2, 1] += 0.1j
    with pytest.raises(ValueError, match="permutation symmetry"):
        d.get_qc_hamiltonian(h1e=h1, g2e=asymmetric)


@pytest.mark.parametrize("family", ["uhf", "ghf", "dhf"])
def test_molecular_direct_preserves_bra_coefficients_and_phase(family, monkeypatch):
    rng = np.random.default_rng(299)
    n = 8
    p = n * (n + 1) // 2
    h = rng.normal(scale=0.08, size=(n, n))
    g = rng.normal(scale=0.04, size=(p, p))
    if family == "uhf":
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(n, target=driver.Q(3, 1))
        h1e = (h + h.T, 1.3 * (h + h.T))
        g2e = (g + g.T, g, 0.6 * (g + g.T))
        x = torch.tensor([[1, 0, 2, 0, 1, 0, 0, 0]])
    else:
        driver = sgf_driver(n, 3)
        x = torch.tensor([[1, 0, 1, 0, 1, 0, 0, 0]])
        if family == "ghf":
            h1e, g2e = h + h.T, g + g.T
        else:
            h = h + 1j * rng.normal(scale=0.08, size=(n, n))
            g = rng.normal(scale=0.04, size=(n,) * 4) + 0.03j * rng.normal(size=(n,) * 4)
            g = g + g.transpose(2, 3, 0, 1)
            h1e, g2e = h + h.T.conj(), g + g.transpose(1, 0, 3, 2).conj()
    hamiltonian = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=0.41)
    assert "_doubles" not in vars(hamiltonian._plan)

    def forbidden(*args, **kwargs):
        raise AssertionError("direct enumerated full rows")

    def model(states):
        phase = states.double() @ torch.linspace(-0.4, 0.7, n, dtype=torch.float64)
        return phase * (0.1 + 0.7j)

    with monkeypatch.context() as patch:
        patch.setattr(hamiltonian._plan, "rows", forbidden)
        proposal = hamiltonian.prepare_connections(threshold=0.075, device=x.device)
        diagonal, strong = proposal.deterministic(x)
        generator = torch.Generator().manual_seed(88)
        weak = proposal.draw(x, n_draws=8192, generator=generator)
        sampled = local_energy(
            hamiltonian,
            model,
            x.repeat(512, 1),
            method="direct",
            threshold=0.075,
            n_draws=24,
            generator=generator,
        )
        assert "_doubles" not in vars(hamiltonian._plan)

    exact = hamiltonian.connections(x, execution="torch")
    torch.testing.assert_close(diagonal, exact.diagonal.real, atol=1e-12, rtol=0)
    expected = dict(zip(map(tuple, exact.states.tolist()), exact.values.tolist(), strict=True))
    assert len(strong.values) == sum(abs(value) >= 0.075 for value in expected.values())
    assert weak is not None and weak.log_probability is not None
    assert len(weak.values) and (weak.log_probability < 0).all()
    for event in (strong, weak):
        assert event is not None
        reference = event.values.new_tensor([expected[tuple(y)] for y in event.states.tolist()])
        torch.testing.assert_close(event.values, reference, atol=1e-12, rtol=0)
    ref = local_energy(hamiltonian, model, x, execution="torch")[0]
    for obs, mean in ((sampled.real, ref.real), (sampled.imag, ref.imag)):
        assert (obs.mean() - mean).abs() < 6 * obs.std() / len(obs) ** 0.5
