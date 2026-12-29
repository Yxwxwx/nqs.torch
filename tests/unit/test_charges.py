"""Sector ranks, selection rules and double group characters."""

from functools import reduce
from itertools import product
from operator import xor

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, Q
from nqs_torch.hilbert import AbelianDoubleGroup
from tests._fixtures.hamiltonian import CHARACTERS


def test_eight_charges_match_brute_force_sectors():
    driver = HamiltonianDriver()
    groups = ("U1", "Z3", "AbelianPG", "LZ", "Z8Fermi", "U1", "U1", "Z2")
    driver.set_symmetry_groups(*groups)
    charge = driver.Q
    local = [(0,) * 8, (1, 2, 3, -1, 1, 2, -2, 1), (2, 1, 5, 2, 3, -1, 1, 1)]
    basis = [(charge(*q), 1) for q in local]
    ops = {"": np.eye(3), "D": np.diag([1, 4, 7])}
    target = charge(4, 5, 5, 0, 5, 3, -3, 3)
    assert target == Q(4, 2, 5, 0, 5, 3, -3, 1, groups=groups)
    assert target.types == groups and target.values[-1] == 1

    def totals(state):
        axes = list(zip(*(local[i] for i in state)))
        result = list(map(sum, axes))
        for axis, modulus in ((1, 3), (4, 8), (7, 2)):
            result[axis] %= modulus
        result[2] = reduce(xor, axes[2])
        return tuple(result)

    all_states = list(product(range(3), repeat=4))
    for full in (True, False):
        selected = range(8) if full else (1, 6)
        expected = [
            x for x in all_states if all(totals(x)[i] == target.values[i] for i in selected)
        ]
        if full:
            driver.initialize_system(4, target=target)
        else:
            driver.initialize_system(4, sector={1: -1, 6: -3})
        driver.ghamil = driver.get_custom_hamiltonian([basis] * 4, [ops] * 4)
        b = driver.expr_builder().add_term("D", range(4), [1, 2, 4, 8])
        h = driver.get_hamiltonian(b.finalize(fermionic_ops=""))
        assert h.index.dimension == len(expected) > 0
        ranks = torch.arange(len(expected))
        states = h.index.unrank(ranks)
        assert states.tolist() == [list(x) for x in expected]
        torch.testing.assert_close(h.index.rank(states), ranks)
        levels = [sum((1 + 3 * i) * weight for i, weight in zip(x, (1, 2, 4, 8))) for x in expected]
        np.testing.assert_array_equal(h.to_scipy_csr().toarray(), np.diag(levels))
        assert h.diagonalize(k=1).eigenvalues.item() == pytest.approx(min(levels))
        with pytest.raises(ValueError, match="outside"):
            h.connections(torch.zeros((1, 4), dtype=torch.int64))


def test_cyclic_transfer_wraps_and_leakage_is_detected():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("Z3", "AbelianPG")
    q = driver.Q
    assert q(2, 5) + q(2, 3) == q(1, 6)
    assert q(0, 0) - q(2, 3) == -q(2, 3) == q(1, 3)
    driver.initialize_system(2, target=q())
    step = np.roll(np.eye(3), 1, axis=0)
    ops = {"": np.eye(3), "P": (q(1, 0), step), "M": (q(-1, 0), step.T)}
    basis = [(q(i, 0), 1) for i in range(3)]
    driver.ghamil = driver.get_custom_hamiltonian([basis] * 2, [ops] * 2)
    b = driver.expr_builder().add_term("PM", [0, 1], 1).add_term("MP", [0, 1], 1)
    h = driver.get_hamiltonian(b.finalize(fermionic_ops=""))
    np.testing.assert_array_equal(h.to_scipy_csr().toarray(), np.ones((3, 3)) - np.eye(3))
    assert h.index.unrank(torch.arange(3)).tolist() == [[0, 0], [1, 2], [2, 1]]
    b.add_term("P", [0], 1)
    with pytest.raises(ValueError, match="leaks from"):
        driver.get_hamiltonian(b.finalize(fermionic_ops=""))


def test_fermi_labels_include_spectators_and_exclude_neutral_charges():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1", "U1Fermi", "Z4Fermi")
    q = driver.Q
    assert q(1, 1, 0).is_fermion
    assert q(0, 0, 1).is_fermion
    assert not q(0, 1, 1).is_fermion
    assert not q(1, 0, 0).is_fermion
    driver.initialize_system(4, sector={1: 1})
    plus = np.array([[0, 0], [1, 0]])
    electron = [(q(), 1), (q(0, 1, 0), 1)]
    electron_ops = {"": np.eye(2), "c": plus, "d": plus.T}
    driver.ghamil = driver.get_custom_hamiltonian(
        [electron, [(q(1, 0, 0), 1)], [(q(), 1), (q(0, 0, 1), 1)], electron],
        [electron_ops, {"": np.eye(1)}, {"": np.eye(2)}, electron_ops],
    )
    b = driver.expr_builder().add_term("cd", [0, 3, 3, 0], 1)
    h = driver.get_hamiltonian(b.finalize(fermionic_ops="cd"))
    expected = np.array([[0, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, -1, 0, 0]])
    np.testing.assert_array_equal(h.to_scipy_csr().toarray(), expected)


def test_zero_charge_product_space():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    zero = driver.Q()
    assert zero.values == () and not zero.is_fermion
    driver.initialize_system(2, target=zero)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(zero, 2)], [(zero, 3)]], [{"": np.eye(2)}, {"": np.eye(3)}]
    )
    h = driver.get_hamiltonian(driver.expr_builder().add_const(2).finalize(fermionic_ops=""))
    np.testing.assert_array_equal(h.to_scipy_csr().toarray(), 2 * np.eye(6))
    assert h.index.unrank(torch.arange(6)).tolist() == [
        list(x) for x in product(range(2), range(3))
    ]


@pytest.mark.parametrize(
    ("groups", "values"),
    [
        (("JZ", "U1Fermi", "JZ"), (True, 1, 1)),
        (("JZ", "U1Fermi", "JZ"), (0.5, 1, 1)),
        (("U1", "U1", "AbelianPG"), (1.5, 2, 1)),
    ],
)
def test_charge_rejects_nonintegers(groups, values):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups(*groups)
    with pytest.raises(TypeError, match="integer"):
        driver.Q(*values)


def test_charge_schema_validation():
    assert Q(2, two_sz=0, pg=0) == Q(2, 0, 0)
    driver = HamiltonianDriver()
    with pytest.raises(ValueError, match="unsupported Abelian.*SU2"):
        driver.set_symmetry_groups("SU2")
    with pytest.raises(TypeError, match="names"):
        driver.set_symmetry_groups("U1", names=("charge",))  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="unsupported Abelian.*n_fermi"):
        driver.set_symmetry_groups("n_fermi")
    driver.set_symmetry_groups("U1", "U1", "AbelianPG")
    q = driver.Q
    assert q(3, 2, 1).types == ("U1", "U1", "AbelianPG")
    with pytest.raises(ValueError, match="expected 3 charges"):
        q(1, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        q(1, 2, -1)
    with pytest.raises(ValueError, match="unknown conserved charge position"):
        driver.initialize_system(1, sector={"n": 0})
    with pytest.raises(ValueError, match="unknown conserved charge position"):
        driver.initialize_system(1, sector={-1: 0})
    with pytest.raises(ValueError, match="invalid target"):
        driver.initialize_system(1, sector={0: True})
    with pytest.raises(ValueError, match="target must match"):
        driver.initialize_system(1, target=Q(0, 0, 0))
    driver.initialize_system(1)
    with pytest.raises(ValueError, match="local Q"):
        driver.get_custom_hamiltonian([[(Q(0, 0, 0), 1)]], [{"": np.eye(1)}])
    with pytest.raises(ValueError, match="incompatible charge delta"):
        driver.get_custom_hamiltonian([[(q(), 1)]], [{"": (Q(0, 0, 0), np.eye(1))}])
    with pytest.raises(ValueError, match="different symmetry groups"):
        _ = q() + Q(0, 0, 0)


def test_double_group_characters_and_fusion():
    for index, (name, characters) in enumerate(CHARACTERS.items()):
        dg = AbelianDoubleGroup(name, convention=0x4151434447000100 + index)
        d = HamiltonianDriver()
        d.set_symmetry_groups(*dg.groups)
        signatures = list(zip(*characters, strict=True))
        for raw, signature in enumerate(signatures):
            q = d.Q(*dg.encode(raw))
            actual = tuple(
                (1j if g == "Z4" else -1) ** v for g, v in zip(q.types, q.values, strict=True)
            )
            assert actual == signature
            assert dg.decode((-q).values) == signatures.index(tuple(np.conj(signature)))
            for other in range(len(signatures)):
                fusion = tuple(a * b for a, b in zip(signature, signatures[other], strict=True))
                assert dg.decode((q + d.Q(*dg.encode(other))).values) == signatures.index(fusion)
            if raw < len(signatures) // 2:
                with pytest.raises(ValueError, match="central"):
                    dg.encode(raw, spinor=True)
            else:
                assert dg.encode(raw, spinor=True) == q.values
        assert dg.convention == 0x4151434447000100 + index
        with pytest.raises(ValueError, match="convention"):
            AbelianDoubleGroup(name, convention=0)
        for value in (-1, len(signatures)):
            with pytest.raises((TypeError, ValueError)):
                dg.encode(value)
        with pytest.raises(ValueError):
            dg.decode([7])
    for name in ("D2*", "C2v*", "D2h*", "C2"):
        with pytest.raises(ValueError, match="unsupported"):
            AbelianDoubleGroup(name)


@pytest.mark.parametrize("invalid", [True, 0.0])
def test_double_group_rejects_noninteger_labels(invalid):
    for name in CHARACTERS:
        with pytest.raises(TypeError, match="integer"):
            AbelianDoubleGroup(name).encode(invalid)
