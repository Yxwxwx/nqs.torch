"""Test Hamiltonian matrix rows and conventions with independent small-matrix oracles."""

from itertools import product

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, Q, local_energy


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_packed_hopping_uses_local_matrices(device):
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1")
    d.initialize_system(3, target=d.Q(3, 1))
    basis = [(d.Q(n, m), 1) for n, m in ((0, 0), (1, 1), (1, -1), (2, 0))]
    up, down = np.zeros((4, 4)), np.zeros((4, 4))
    up[1, 0] = up[3, 2] = down[2, 0] = 1
    down[3, 1] = -1
    # The same name means different spins at sites 0 and 2.
    ops = {"": np.eye(4), "p": up, "q": up.T, "r": down, "s": down.T}
    reversed_spins = {"": np.eye(4), "p": down, "q": down.T, "r": up, "s": up.T}
    d.ghamil = d.get_custom_hamiltonian([basis] * 3, [ops, ops, reversed_spins])
    b = d.expr_builder().add_const(0.125)
    b.add_term("ps", [0, 2], 0.75).add_term("qr", [0, 2], -0.75)
    b.add_term("rq", [0, 2], -1.5).add_term("sp", [0, 2], 1.5)
    b.add_term("pqrs", [i for i in range(3) for _ in range(4)], 2.25)
    h = d.get_hamiltonian(b.finalize(fermionic_ops="pqrs"))
    states = h.index.unrank(torch.arange(h.index.dimension))
    reference = h.reference_connections(states)
    x = states.to(device)
    assert h._hubbard is not None
    actual = h.connections(x)

    # Compare full bra rows, allowing a different order of emitted neighbors.
    def dense(rows):
        result = torch.diag(rows.diagonal.cpu())
        bra = torch.arange(len(x)).repeat_interleave(rows.row_offsets.cpu().diff())
        result[bra, h.index.rank(rows.states.cpu())] = rows.values.cpu()
        return result

    torch.testing.assert_close(dense(actual), dense(reference), rtol=0, atol=0)
    if device == "cuda":
        bits = torch.stack((x & 1, x >> 1), dim=-1).flatten(1).byte()
        result = h.padded_fermion_connections(bits)
        if torch.cuda.device_count() > 1:
            other = (x.get_device() + 1) % torch.cuda.device_count()
            with torch.cuda.device(other):
                legal = h.space.contains(x)
                compact = h.connections(x)
                padded = h.padded_fermion_connections(bits)
                assert torch.cuda.current_device() == other
            assert legal.all()
            torch.testing.assert_close(compact, actual, rtol=0, atol=0)
            torch.testing.assert_close(padded, result, rtol=0, atol=0)
        assert len(result) == 3
        y, values, offsets = result
        target = (y[:, ::2] + 2 * y[:, 1::2]).cpu()
        bra = torch.arange(len(x)).repeat_interleave(offsets.cpu().diff())
        rebuilt = torch.zeros_like(dense(reference))
        rebuilt.index_put_((bra, h.index.rank(target)), values.cpu(), accumulate=True)
        torch.testing.assert_close(rebuilt, dense(reference), rtol=0, atol=0)
    # An unpaired directed hopping cannot use a symmetric flip table.
    b.add_term("ps", [0, 2], 1)
    assert d.get_hamiltonian(b.finalize(fermionic_ops="pqrs"))._hubbard is None


def _spin_model(n, edges, target=None):
    driver = HamiltonianDriver()
    driver.initialize_system(n, target=target)
    p = np.array([[0.0, 0.0], [1.0, 0.0]])
    z = np.diag([-0.5, 0.5])
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(Q(0, -1, 0), 1), (Q(0, 1, 0), 1)]] * n,
        [{"": np.eye(2), "Z": z, "P": p, "M": p.T}] * n,
    )
    terms = driver.expr_builder()
    bonds = [i for edge in edges for i in edge]
    terms.add_term("ZZ", bonds, 1.0)
    terms.add_term("PM", bonds, 0.5)
    terms.add_term("MP", bonds, 0.5)
    return driver.get_hamiltonian(terms.finalize(fermionic_ops=""))


def test_four_site_heisenberg():
    h = _spin_model(4, [(0, 1), (1, 2), (2, 3)], Q(0, 0, 0))
    rows = h.connections(torch.tensor([[1, 0, 1, 0]]))
    assert rows.diagonal.tolist() == [-0.75]
    assert sorted(rows.states.tolist()) == [[0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]]
    assert rows.row_offsets.tolist() == [0, 3] and rows.values.tolist() == [0.5] * 3
    a = h.to_scipy_csr()
    sx = np.array([[0, 1], [1, 0]]) / 2
    sy = np.array([[0, 1j], [-1j, 0]]) / 2
    sz = np.diag([-0.5, 0.5])
    bond = sum(np.kron(s, s) for s in (sx, sy, sz))
    oracle = np.kron(bond, np.eye(4)) + np.kron(np.eye(2), np.kron(bond, np.eye(2)))
    oracle += np.kron(np.eye(4), bond)
    ids = [3, 5, 6, 9, 10, 12]
    np.testing.assert_array_equal(a.toarray(), oracle[np.ix_(ids, ids)])
    result = h.diagonalize(k=1, representation="csr")
    assert result.eigenvalues.item() == pytest.approx(-(3 + 2 * np.sqrt(3)) / 4, abs=1e-12)

    # Add next-nearest-neighbor interactions through the same public DSL.
    j1j2 = _spin_model(4, [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)], Q(0, 0, 0))
    extra = sum(np.kron(np.kron(u, np.eye(2)), np.kron(u, np.eye(2))) for u in (sx, sy, sz))
    extra += sum(np.kron(np.kron(np.eye(2), u), np.kron(np.eye(2), u)) for u in (sx, sy, sz))
    np.testing.assert_array_equal(j1j2.to_scipy_csr().toarray(), (oracle + extra)[np.ix_(ids, ids)])


def test_su2_triplet():
    h = _spin_model(2, [(0, 1)])
    np.testing.assert_allclose(
        h.diagonalize(k=4, representation="dense").eigenvalues, [-0.75, 0.25, 0.25, 0.25]
    )


def test_100_sites_local_only(monkeypatch):
    h = _spin_model(100, [(j, j + 1) for j in range(99)], Q(0, 0, 0))
    x = torch.tensor([[1, 0] * 50, [0, 1] * 50, [0] * 50 + [1] * 50])
    assert "index" not in vars(h.space)

    def forbidden_index(_):
        pytest.fail("a local row query requested the full sector index")

    with monkeypatch.context() as patch:
        patch.setattr(type(h.space), "index", property(forbidden_index))
        rows = h.connections(x)
        assert rows.row_offsets.tolist() == [0, 99, 198, 199]
        assert rows.diagonal.tolist() == [-24.75, -24.75, 24.25]
    with pytest.raises(MemoryError, match="int64"):
        h.diagonalize()


def _spinless(n, sector=None):
    d = HamiltonianDriver()
    d.initialize_system(n, sector=sector)
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    d.ghamil = d.get_custom_hamiltonian(
        [[(Q(0, 0, 0), 1), (Q(1, 0, 1), 1)]] * n,
        [{"": np.eye(2), "c": (Q(1, 0, 1), c), "d": (Q(-1, 0, 1), c.T), "N": c @ c.T}] * n,
    )
    return d


def test_complex_hopping_and_local_energy():
    driver = _spinless(3)
    b = driver.expr_builder()
    b.add_term("cd", [0, 2, 2, 0], [1j, -1j])
    hopping = driver.get_hamiltonian(b.finalize()).to_scipy_csr()
    assert (hopping[4, 1], hopping[6, 3], hopping[3, 6]) == (1j, -1j, 1j)
    b.add_term("N", [1, 2, 2], [0.25, 2, -2]).add_const(-0.3)
    for expr, ids, c in [
        ("cd", [1, 1], 1),
        ("dc", [1, 1], 1),
        ("", [], -1),
        ("cd", [1, 0], 2),
        ("dc", [0, 1], 2),
        ("cc", [0, 0], 1),
    ]:
        b.add_term(expr, ids, c)
    h = driver.get_hamiltonian(b.finalize(adjust_order=False, merge=False))
    x = torch.tensor(list(product(range(2), repeat=3)))
    rows = h.connections(x)
    ref = h.reference_connections(x)
    for a, o in zip(rows, ref):
        torch.testing.assert_close(a, o, rtol=0, atol=1e-14)
    c = np.array([[0, 0], [1, 0]])
    z = np.diag([1, -1])
    c0, c2 = np.kron(c, np.eye(4)), np.kron(np.kron(z, z), c)
    expected = 1j * (c0 @ c2.T - c2 @ c0.T) + np.kron(np.kron(np.eye(2), c @ c.T), np.eye(2)) / 4
    expected -= 0.3 * np.eye(8)
    psi = torch.complex(torch.arange(1.0, 9.0), torch.arange(8.0, 0.0, -1)).to(torch.complex128)
    local = rows.diagonal * psi
    for i, (start, stop) in enumerate(zip(rows.row_offsets[:-1], rows.row_offsets[1:])):
        local[i] += rows.values[start:stop] @ psi[h.index.rank(rows.states[start:stop])]
    np.testing.assert_allclose(local / psi, (expected @ psi.numpy()) / psi.numpy(), atol=1e-12)


def test_heterogeneous_spin_boson():
    d = HamiltonianDriver()
    d.initialize_system(2, sector={"n": 1})
    e = np.diag(np.sqrt([1.0, 2.0]), -1)
    d.ghamil = d.get_custom_hamiltonian(
        [[(Q(0, 0, 0), 1), (Q(1, 0, 0), 1)], [(Q(0, 0, 0), 3)]],
        [{"": np.eye(2), "N": np.diag([0, 1])}, {"": np.eye(3), "E": e, "F": e.T}],
        site_parity=[[0, 1], [0, 0, 0]],
    )
    b = d.expr_builder().add_term("EF", [1, 1], 0.7)
    b.add_term("NE", [0, 1], 0.25).add_term("NF", [0, 1], 0.25)
    expr = b.finalize(fermionic_ops="")
    expected = np.diag([0, 0.7, 1.4]) + (e + e.T) / 4
    e.fill(0)
    b.add_const(1.0)
    h = d.get_hamiltonian(expr)
    d.initialize_system(1)
    np.testing.assert_allclose(h.to_scipy_csr().toarray(), expected, atol=1e-12)
    np.testing.assert_allclose(h.as_linear_operator().matmat(np.eye(3)), expected, atol=1e-12)
    x = torch.tensor([[1, 0], [1, 2]])
    retained = h.connections(x[:1])
    h.connections(x[1:])
    for current, oracle in zip(retained, h.reference_connections(x[:1]), strict=True):
        torch.testing.assert_close(current, oracle)


def test_batch_tensor_and_odd_subscripts():
    d = HamiltonianDriver()
    d.initialize_system(2, sector={"n": 1})
    c = np.array([[0.0, 0.0], [1.0, 0.0]])
    d.ghamil = d.get_custom_hamiltonian(
        [[(Q(0, 0, 0), 1), (Q(1, 0, 0), 1)]] * 2,
        [{"": np.eye(2), "C_{up}": c, "D_u": c.T}] * 2,
    )
    name = "C_{up}D_u"
    arr = np.array([[1e-5, 2j], [-2j, 0]])
    a = d.expr_builder().add_term(name, [0, 1, 1, 0], [1j, -1j])
    b = d.expr_builder().add_terms(name, [0, -1j, 1j], [[0, 0], [1, 0], [0, 1]], cutoff=0)
    t = d.expr_builder().add_sum_term(name, arr, factor=-0.5, perm=[1, 0], cutoff=1e-4, fast=False)
    oracle = np.array([[0, -1j], [1j, 0]])
    with pytest.raises(ValueError, match="explicit fermionic_ops"):
        a.finalize()
    for builder in (a, b, t):
        h = d.get_hamiltonian(builder.finalize(fermionic_ops={"C_{up}", "D_u"}))
        np.testing.assert_array_equal(h.to_scipy_csr().toarray(), oracle)


def test_sector_rank_and_leakage_with_cancellation():
    d = _spinless(3, {"n": 1, "pg": 1})
    h = d.get_hamiltonian(d.expr_builder().add_term("dc", [1, 1], 1).finalize())
    ranks = torch.arange(h.index.dimension)
    states = h.index.unrank(ranks)
    assert states.tolist() == [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    torch.testing.assert_close(h.index.rank(states), ranks)
    with pytest.raises(ValueError, match="outside"):
        h.index.rank(torch.tensor([[0, 0, 0]]))
    with pytest.raises(ValueError, match="outside"):
        h.index.unrank(torch.tensor([3]))
    b = d.expr_builder().add_term("c", [0], 1)
    with pytest.raises(ValueError, match="leaks"):
        d.get_hamiltonian(b.finalize())
    b.add_term("c", [0], -1).add_const(0.2)
    h = d.get_hamiltonian(b.finalize(merge=False))
    rows = h.connections(states[[2, 2, 0]])
    assert rows.row_offsets.tolist() == [0, 0, 0, 0]
    assert rows.states.shape == (0, 3)
    assert h.connections(states[:0]).row_offsets.tolist() == [0]
    torch.testing.assert_close(rows.diagonal, torch.tensor([0.2] * 3, dtype=torch.float64))

    def constant(x):
        assert (x.sum(dim=1) == 1).all()
        return torch.zeros(len(x), dtype=torch.float64)

    torch.testing.assert_close(
        local_energy(h, constant, states, method="semistochastic", threshold=0.1, n_draws=0),
        rows.diagonal,
    )
    with pytest.raises(ValueError, match="coalesce sector cancellations"):
        local_energy(h, constant, states, method="direct", threshold=0.1)


def test_sz_blocks_and_complex_spin_flip():
    c = np.zeros((4, 4))
    C = c.copy()
    c[1, 0] = c[3, 2] = C[2, 0] = 1
    C[3, 1] = -1
    basis = [(Q(0, 0, 0), 1), (Q(1, 1, 0), 1), (Q(1, -1, 0), 1), (Q(2, 0, 0), 1)]
    ops = {"": np.eye(4), "c": c, "d": c.T, "C": C, "D": C.T}

    def model(sector, flip=False):
        d = HamiltonianDriver()
        d.initialize_system(2, sector=sector)
        d.ghamil = d.get_custom_hamiltonian([basis] * 2, [ops] * 2)
        b = d.expr_builder()
        b.add_term("cd", [0, 1, 1, 0], -1.0).add_term("CD", [0, 1, 1, 0], -1.0)
        if flip:
            b.add_term("cD", [0, 0], 0.6j).add_term("Cd", [0, 0], -0.6j)
        return d.get_hamiltonian(b.finalize())

    sz = [model({"n": 1, "two_sz": m}).to_scipy_csr().toarray() for m in (-1, 1)]
    all_spins = model({"n": 1}).to_scipy_csr().toarray()
    np.testing.assert_allclose(
        np.linalg.eigvalsh(all_spins), np.sort(np.concatenate([np.linalg.eigvalsh(a) for a in sz]))
    )
    expected = all_spins.astype(complex)
    # Lexicographic basis: (0,α), (0,β), (α,0), (β,0).
    expected[2, 3], expected[3, 2] = 0.6j, -0.6j
    np.testing.assert_array_equal(model({"n": 1}, flip=True).to_scipy_csr().toarray(), expected)
    with pytest.raises(ValueError, match="leaks"):
        model({"n": 1, "two_sz": 1}, flip=True)


def test_four_fermion_integral_against_jordan_wigner():
    d = _spinless(4, {"n": 2})
    coef = 0.37 + 0.52j
    b = d.expr_builder().add_term("ccdd", [0, 3, 1, 2, 2, 1, 3, 0], [coef, coef.conjugate()])
    h = d.get_hamiltonian(b.add_const(-0.17).finalize())
    plus, parity = np.array([[0, 0], [1, 0]]), np.diag([1, -1])
    create = []
    for i in range(4):
        left = np.eye(1)
        for _ in range(i):
            left = np.kron(left, parity)
        create.append(np.kron(np.kron(left, plus), np.eye(1 << (3 - i))))
    x = create[0] @ create[3] @ create[1].T @ create[2].T
    expected = coef * x + coef.conjugate() * x.T - 0.17 * np.eye(16)
    sector = [i for i in range(16) if i.bit_count() == 2]
    np.testing.assert_allclose(
        h.to_scipy_csr().toarray(), expected[np.ix_(sector, sector)], atol=1e-12
    )
