"""Small complete Fock matrices and characters independent of the QC and sector implementations."""

from functools import partial
from itertools import product

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.hilbert import AbelianDoubleGroup

OFFSET = 0.413
# Characters of the Cartesian generators, read directly from AutoQC's representation.
# For C2h the second generator here is inversion (positive lift of Cartesian mask 7).
CHARACTERS = {
    "C1*": ((1, -1),),
    "Ci*": ((1, 1, -1, -1), (1, -1, 1, -1)),
    "C2*": ((1, -1, -1j, 1j),),
    "Cs*": ((1, -1, -1j, 1j),),
    "C2h*": ((1, -1, 1, -1, -1j, 1j, -1j, 1j), (1, -1, -1, 1, 1, 1, -1, -1)),
}


def fock_matrix(one, two, bits, electrons, offset=OFFSET):
    """Apply raw operators to kets, counting earlier occupied modes at each action."""
    spatial = bits == 2
    mixed = np.ndim(one) == 3
    n = np.shape(one)[-1]
    m = bits * n
    assert m <= 8
    states = np.array(
        [
            s
            for s in product(range(1 << bits), repeat=n)
            if sum(v.bit_count() for v in s) == electrons
        ]
    )
    words = [sum(int(v) << (bits * i) for i, v in enumerate(s)) for s in states]
    rank = {w: i for i, w in enumerate(words)}
    H = np.eye(len(words), dtype=np.complex128) * offset

    def apply(ops, coefficient):
        if not coefficient:
            return
        for column, word in enumerate(words):
            sign = 1
            for mode, create in ops:
                if (word >> mode) & 1 == create:
                    break
                if (word & ((1 << mode) - 1)).bit_count() % 2:
                    sign = -sign
                word ^= 1 << mode
            else:
                H[rank[word], column] += sign * coefficient

    for p, q in product(range(m), repeat=2):
        if spatial and p % 2 != q % 2:
            continue
        h = one[p % 2] if mixed else one
        apply(((q, 0), (p, 1)), h[p // bits, q // bits])
        for r, s in product(range(m), repeat=2):
            if spatial and r % 2 != s % 2:
                continue
            idx = (p // bits, q // bits, r // bits, s // bits)
            if mixed and p % 2 > r % 2:
                idx = idx[2:] + idx[:2]
            g = two[p % 2 + r % 2] if mixed else two
            apply(((q, 0), (s, 0), (r, 1), (p, 1)), 0.5 * g[idx])
    return states, np.array(words), H


def integrals(labels, moduli, *, real=False, seed=110):
    """Generate directed chemist integrals using unsigned generator comparisons or integer sums."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    allow_one = np.ones((n, n), bool)
    allow_two = np.ones((n,) * 4, bool)
    for v, mod in zip(np.asarray(labels).T, moduli, strict=True):
        d = v[:, None] - v
        diff = d[:, :, None, None] + d
        allow_one &= (d % mod if mod else d) == 0
        allow_two &= (diff % mod if mod else diff) == 0

    def array(shape):
        value = rng.normal(size=shape)
        return value if real else value + 1j * rng.normal(size=shape)

    h = array((n, n))
    g = array((n,) * 4)
    g = g + g.transpose(2, 3, 0, 1)
    return (h + h.T.conj()) * allow_one, (g + g.transpose(1, 0, 3, 2).conj()) * allow_two


def build(groups, labels, sector, bits, h, g, offset=OFFSET):
    d = HamiltonianDriver()
    d.set_symmetry_groups(*groups)
    d.initialize_system(len(labels) // bits, sector=sector)
    return d.get_qc_hamiltonian(
        h1e=h,
        g2e=g,
        ecore=offset,
        orbital_layout="spatial" if bits == 2 else "spinor",
        orbital_charges=[d.Q(*row) for row in labels],
        integral_layout="general_s1",
    )


def logpsi(x):
    w = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=torch.float64)
    return (x.double() @ w) * (0.013 + 0.19j)


def verify_rows(h, states, matrix, device, execution, *, estimators=False):
    x = torch.tensor(states, device=device)
    batch = torch.cat((x.flip(0), x[:1]))
    order = np.r_[np.arange(len(x))[::-1], 0]
    ptr = {tuple(row): i for i, row in enumerate(states)}
    diag, offsets, neighbors, coeff = h.connections(batch, execution=execution)
    assert all(t.device == x.device for t in (diag, offsets, neighbors, coeff))
    result = np.zeros((len(batch), len(x)), dtype=complex)
    result[np.arange(len(batch)), order] = diag.cpu().numpy()
    for i, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True)):
        columns = [ptr[tuple(row)] for row in neighbors[start:end].tolist()]
        assert len(set(columns)) == len(columns) and order[i] not in columns
        result[i, columns] = coeff[start:end].cpu().numpy()
    np.testing.assert_allclose(result, matrix[order], atol=2e-12, rtol=1e-13)
    psi = logpsi(x).exp().cpu().numpy()
    expected = ((matrix @ psi) / psi)[order]
    e = None
    for method in ("exact", "semistochastic", "direct") if estimators else ("exact",):
        e = local_energy(
            h, logpsi, batch, execution=execution, method=method, threshold=1e-14, n_draws=4
        )
        np.testing.assert_allclose(e.cpu(), expected, atol=3e-11, rtol=1e-13)
    assert e is not None
    return np.max(abs(result - matrix[order])), np.max(abs(e.cpu().numpy() - expected))


def verify_blocks(groups, labels, bits, n, one, two, totals, *, sparse=True):
    states, words, full = fock_matrix(one, two, bits, n)
    keys = [tuple(totals(int(w))) for w in words]
    expected_spectrum = np.linalg.eigvalsh(full)
    values = []
    visited = np.zeros(len(words), int)
    errors = np.zeros(7)
    degeneracies = 0
    for key in dict.fromkeys(keys):
        sel = np.array([i for i, k in enumerate(keys) if k == key])
        visited[sel] += 1
        V = np.eye(len(words))[:, sel]
        block = V.T @ full @ V
        np.testing.assert_allclose(full @ V, V @ block, atol=1e-12)
        h = build(groups, labels, dict(enumerate(key)), bits, one, two)
        row, energy = verify_rows(h, states[sel], block, "cpu", "auto")
        assert "index" not in vars(h.space)
        verify_rows(h, states[sel], block, "cpu", "torch")
        assert h.index.dimension == len(sel)
        ranks = torch.arange(len(sel))
        np.testing.assert_array_equal(h.index.unrank(ranks), states[sel])
        np.testing.assert_array_equal(h.index.rank(torch.from_numpy(states[sel])), ranks)
        np.testing.assert_allclose(h.to_scipy_csr().toarray(), block, atol=2e-12, rtol=1e-13)
        sol = h.diagonalize(k=len(sel), representation="dense")
        w, v = sol.eigenvalues.numpy(), V @ sol.eigenvectors.numpy()
        values.extend(w)
        residual = np.linalg.norm(full @ v - v * w, axis=0).max()
        gram = np.linalg.norm(v.conj().T @ v - np.eye(len(w)))
        ref, U = np.linalg.eigh(block)
        # Compare the whole eigenspace when a solver can rotate degenerate columns.
        projector = 0.0
        for cluster in np.split(np.arange(len(w)), np.flatnonzero(np.diff(ref) > 1e-10) + 1):
            left, right = V @ U[:, cluster], v[:, cluster]
            degeneracies += len(cluster) > 1
            projector = max(
                projector, np.linalg.norm(left @ left.conj().T - right @ right.conj().T)
            )
        leakage = np.max(abs(full @ V - V @ block))
        rel = row / max(1, np.linalg.norm(block))
        errors = np.maximum(
            errors, np.array([row, rel, leakage, residual, gram, projector, energy])
        )
        if sparse and len(sel) > 3:
            for rep in ("csr", "matrix_free"):
                pair = h.diagonalize(k=1, representation=rep)
                np.testing.assert_allclose(pair.eigenvalues, ref[:1], atol=2e-10)
                lifted = V @ pair.eigenvectors.numpy()
                assert np.linalg.norm(full @ lifted - lifted * pair.eigenvalues.numpy()) < 2e-10
            sparse = False
    np.testing.assert_array_equal(visited, 1)
    spectral = np.max(abs(np.sort(values) - expected_spectrum))
    assert max(*errors, spectral) < 2e-10
    print(
        "oracle",
        groups,
        "D",
        len(words),
        "sectors",
        len(set(keys)),
        "matrix_abs/rel/leak/residual/gram/projector/Eloc",
        errors.tolist(),
        "spectrum",
        spectral,
        "degenerate clusters",
        degeneracies,
    )
    return degeneracies


def scalar_data():
    m = np.array([-1, 0, 1])
    return m, [(1, s, int(v)) for v in m for s in (1, -1)]


def soc_data():
    ml = np.repeat([-1, 0, 1], 2)
    sz = np.tile([1, -1], 3)
    mj = 2 * ml + sz
    # L+ S- raises ml and lowers ms. Work in the |ml,ms> order.
    h = np.diag(ml * sz / 2).astype(np.complex128)
    for i in (0, 2):
        h[i + 3, i] = h[i, i + 3] = np.sqrt(2) / 2
    return mj, ml, sz, h


def test_scalar_lz_blocks_and_unrestricted_ab_ba():
    m, labels = scalar_data()
    axial_labels: list[tuple[int, ...]] = list(labels)

    def total(w):
        return (
            w.bit_count(),
            sum(row[1] for i, row in enumerate(labels) if w >> i & 1),
            sum(row[2] for i, row in enumerate(axial_labels) if w >> i & 1),
        )

    for real in (True, False):
        h, g = integrals(m[:, None], (0,), real=real)
        assert abs(g - g.swapaxes(0, 1)).max() > 0.1 and abs(g[0, 1, 2, 1]) > 0.1
        H = build(("U1Fermi", "U1", "LZ"), labels, {0: 2, 1: 0, 2: -2}, 2, h, g)
        assert H.space.charges[0][-1].values == (2, 0, -2) and H.index.dimension == 1
        verify_blocks(("U1Fermi", "U1", "LZ"), labels, 2, 2, h, g, total)
    # Spin-dependent, directed charges and non-pair-symmetric complex ab block.
    beta = -m
    labels = [(int(projection), 1) for pair in zip(m, beta, strict=True) for projection in pair]
    ha, gaa = integrals(m[:, None], (0,))
    hb, gbb = integrals(beta[:, None], (0,), seed=234)
    rng = np.random.default_rng(33)
    ab = rng.normal(size=gaa.shape) + 1j * rng.normal(size=gaa.shape)
    ab = (ab + ab.transpose(1, 0, 3, 2).conj()) * (
        (m[:, None] - m)[:, :, None, None] + (beta[:, None] - beta) == 0
    )
    assert abs(ab - ab.transpose(2, 3, 0, 1)).max() > 1
    verify_blocks(
        ("LZ", "U1Fermi"),
        labels,
        2,
        2,
        (ha, hb),
        (gaa, ab, gbb),
        lambda w: (sum(row[0] for i, row in enumerate(labels) if w >> i & 1), 2),
    )


def test_spinor_soc_and_same_charge_rotation():
    mj, ml, sz, h = soc_data()

    def comm(op):
        return np.linalg.norm(h @ np.diag(op) - np.diag(op) @ h)

    assert comm(mj) == 0 and comm(ml) > 1 and comm(sz) > 1
    labels = [(int(q), 1) for q in mj]

    def total(w):
        return (sum(int(q) for i, q in enumerate(mj) if w >> i & 1), 2)

    g = np.zeros((6,) * 4, np.complex128)
    assert verify_blocks(("JZ", "U1Fermi"), labels, 1, 2, h, g, total) > 0
    # A field along Jz splits time-reversed partners while preserving Jz.
    h = h + np.diag(0.17 * mj)
    _, g = integrals(mj[:, None], (0,))
    groups = ("JZ", "U1Fermi", "Z4")
    labels = [(int(q), 1, int(-q) % 4) for q in mj]
    verify_blocks(groups, labels, 1, 2, h, g, lambda w: (*total(w), -total(w)[0] % 4))
    U = np.eye(6, dtype=complex)
    same = np.flatnonzero(mj == -1)
    U[np.ix_(same, same)] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    hp = U.conj().T @ h @ U
    gp = np.einsum("pi,qj,rk,sl,pqrs->ijkl", U.conj(), U, U.conj(), U, g, optimize=True)
    states, _, full = fock_matrix(h, g, 1, 2)
    occ = [np.flatnonzero(row) for row in states]
    wedge = np.array([[np.linalg.det(U[np.ix_(a, b)]) for b in occ] for a in occ])
    H = build(groups, labels, {1: 2}, 1, hp, gp)
    np.testing.assert_allclose(
        H.to_scipy_csr().toarray(), wedge.conj().T @ full @ wedge, atol=2e-12
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(full), np.linalg.eigvalsh(H.to_scipy_csr().toarray()), atol=2e-12
    )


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
        for value in (-1, len(signatures), True, 0.0):
            with pytest.raises((TypeError, ValueError)):
                dg.encode(value)
        with pytest.raises(ValueError):
            dg.decode([7])
    for name in ("D2*", "C2v*", "D2h*", "C2"):
        with pytest.raises(ValueError, match="unsupported"):
            AbelianDoubleGroup(name)


def test_double_group_fock_blocks_and_joint_sector():
    for name, characters in CHARACTERS.items():
        length = len(characters[0])
        raw = np.resize(np.arange(length // 2, length), 6)
        phases = np.array(characters, dtype=complex)[:, raw].T
        dg = AbelianDoubleGroup(name)
        labels = [(1, *dg.encode(x, spinor=True)) for x in raw]
        mod = tuple(4 if group == "Z4" else 2 for group in dg.groups)
        # Decode the reference generator characters independently of the adapter.
        primitive = [1j if p == 4 else -1 for p in mod]
        physical = [
            [
                next(k for k in range(mod[j]) if primitive[j] ** k == chi)
                for j, chi in enumerate(row)
            ]
            for row in phases
        ]
        h, g = integrals(physical, mod)

        def total(w):
            chi = phases[[i for i in range(len(raw)) if w >> i & 1]].prod(axis=0)
            return (
                2,
                *(
                    next(k for k in range(p) if z**k == v)
                    for z, p, v in zip(primitive, mod, chi, strict=True)
                ),
            )

        verify_blocks(("U1Fermi", *dg.groups), labels, 1, 2, h, g, total)
        if name == "C2h*":
            verify_blocks(("U1Fermi", *dg.groups), labels, 1, 3, h, g, lambda w: (3, *total(w)[1:]))
        _, words, full = fock_matrix(h, g, 1, 2)
        assert any(
            abs(full[i, j]) > 1e-8 and (int(x) ^ int(y)).bit_count() == 4
            for i, x in enumerate(words)
            for j, y in enumerate(words)
        )
        assert len({total(int(w)) for w in words}) == (1 if name == "C1*" else length // 2)
    mj, _, _, h = soc_data()
    _, g = integrals(mj[:, None], (0,))
    for name in ("C2*", "C2h*"):
        dg = AbelianDoubleGroup(name)
        labels = [(1, int(q), (-int(q)) % 4, *((0,) if name == "C2h*" else ())) for q in mj]
        group = ("U1Fermi", "JZ", *dg.groups)
        partial = build(group, labels, {0: 2, 1: 0}, 1, h, g)
        full = build(group, labels, {0: 2, 1: 0, 2: 0}, 1, h, g)
        assert full.index.dimension == partial.index.dimension
        np.testing.assert_array_equal(
            full.to_scipy_csr().toarray(), partial.to_scipy_csr().toarray()
        )
        empty = build(group, labels, {0: 2, 1: 0, 2: 2}, 1, h, g)
        assert empty.index.dimension == 0
        with pytest.raises(ValueError, match=r"no eigenpairs in an empty sector \(D=0\)"):
            empty.diagonalize()
        with pytest.raises(ValueError, match="empty"):
            empty.space.random_states(1, generator=torch.Generator())


def test_electron_layout_and_sector_sampling():
    from nqs_torch.models import NNBF, SpinAdaptedNNBF
    from nqs_torch.sampler.rules import ConstrainedRule, DoubleExcitationRule, FermionHopRule

    groups = ("LZ", "U1", "U1Fermi", "U1")
    # The first axis changes under a spin exchange at one site only.
    labels = [(m, s, 1, s) for m, s in ((1, 1), (-1, -1), (0, 1), (0, -1))]
    h, g = np.zeros((2, 2)), np.zeros((2,) * 4)
    H = build(groups, labels, {0: 0, 1: 0, 2: 2, 3: 0}, 2, h, g)
    assert H.space.fermion_layout == (2, 2, 0)
    x = torch.tensor([[3, 0], [0, 3]])
    assert torch.isfinite(NNBF(H.space)(x)).all()
    for make in (
        lambda sp: NNBF(sp, spin_restricted=True),
        lambda sp: SpinAdaptedNNBF(sp, two_s=0),
    ):
        with pytest.raises(ValueError, match="spin exchange"):
            make(H.space)
        allowed = build(groups, labels, {1: 0, 2: 2, 3: 0}, 2, h, g)
        assert torch.isfinite(make(allowed.space)(x)).all()
    with pytest.raises(ValueError, match="conflicting"):
        build(groups, labels, {1: 2, 2: 2, 3: 0}, 2, h, g)
    d = HamiltonianDriver()
    d.set_symmetry_groups("JZ", "U1Fermi", "JZ")
    assert (d.Q(-3, 1, 1) + d.Q(1, 1, 1)).values == (-2, 2, 2)
    for invalid in (True, 0.5):
        with pytest.raises(TypeError, match="integer"):
            d.Q(invalid, 1, 1)

    labels = [(m, 1) for m in (-3, -1, 1, 3)]
    H = build(("JZ", "U1Fermi"), labels, {0: 0, 1: 2}, 1, np.eye(4), np.zeros((4,) * 4))
    assert H.space.fermion_layout == (1, 2, None)
    x = torch.tensor([[1, 0, 0, 1]]).repeat(512, 1)
    gen = torch.Generator().manual_seed(982)
    hop, _ = FermionHopRule()(H.space, x, generator=gen)
    assert not H.space.contains(hop).any()
    double, _ = DoubleExcitationRule()(H.space, x, generator=gen)
    assert (H.space.contains(double) & (double != x).any(1)).any()
    legal, _ = ConstrainedRule()(H.space, x, generator=gen)
    assert set(map(tuple, legal.tolist())) == {(1, 0, 0, 1), (0, 1, 1, 0)}
    assert "index" not in vars(H.space)
    from nqs_torch.models import Autoregressive

    ar = Autoregressive(H.space, torch.nn.Embedding(3, 2, dtype=torch.float64))
    supported = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]])
    torch.testing.assert_close(
        (2 * ar(supported).real).exp().sum(), torch.tensor(1.0, dtype=torch.float64)
    )
    big = 2**54 + 1
    wide = build(
        ("JZ", "U1Fermi"), [(big, 1), (-big, 1)], {0: -big, 1: 1}, 1, np.eye(2), np.zeros((2,) * 4)
    )
    assert wide.index.unrank(torch.tensor([0])).tolist() == [[0, 1]]
    assert H.space.charges[0][1].is_fermion and not H.space.charges[0][0].is_fermion


def test_directed_conservation_and_validation(capsys):
    d = HamiltonianDriver()
    d.set_symmetry_groups("JZ", "U1Fermi")
    charges = [d.Q(q, 1) for q in (-3, -1, 1, 3)]
    d.initialize_system(4, sector={1: 2})
    build_qc = partial(d.get_qc_hamiltonian, orbital_layout="spinor", orbital_charges=charges)
    h = np.eye(4)
    g = np.zeros((4,) * 4)
    # The two real chemist pairs carry equal +2 transfers; their sum is nonzero.
    bad = g.copy()
    for idx in ((1, 0, 3, 2), (3, 2, 1, 0), (0, 1, 2, 3), (2, 3, 0, 1)):
        bad[idx] = 0.125
    _, _, full = fock_matrix(h, bad, 1, 2)
    assert np.max(abs(full - np.diag(np.diag(full)))) == 0.125
    with pytest.raises(ValueError, match="g2e.*modes.*JZ"):
        build_qc(h1e=h, g2e=bad)
    for value in (0.25, 1.2e-12):
        changed = h.copy()
        changed[0, 1] = value
        changed[1, 0] = value if value > 1e-10 else 0.4e-12
        with pytest.raises(ValueError, match="h1e.*modes.*JZ"):
            build_qc(h1e=changed, g2e=g)
    cleaned = build_qc(h1e=h, g2e=bad * 4e-12, iprint=1)
    assert (
        "discarded 4" in capsys.readouterr().out
        and getattr(cleaned._plan, "forbidden_max") == 5e-13
    )
    np.testing.assert_array_equal(cleaned.to_scipy_csr().toarray(), 2 * np.eye(6))
    perturbed = h.astype(np.complex128)
    perturbed[0, 0] += 2e-13j
    cleaned = build_qc(h1e=perturbed, g2e=g, iprint=1)
    assert "symmetrized 1 allowed integral entries" in capsys.readouterr().out
    assert perturbed[0, 0].imag == 2e-13
    np.testing.assert_array_equal(cleaned.to_scipy_csr().toarray(), 2 * np.eye(6))
    for altered in (
        {"orbital_layout": "auto"},
        {"orbital_charges": charges[:-1]},
        {"orbital_charges": [d.Q(2, 1)] * 4},
        {"orbital_charges": [d.Q(1, 0)] * 4},
        {"integral_layout": "s4"},
        {"orbital_charges": None},
    ):
        with pytest.raises(ValueError):
            build_qc(
                h1e=h,
                g2e=g,
                orbital_layout=altered.get("orbital_layout", "spinor"),
                orbital_charges=altered.get("orbital_charges", charges),
                integral_layout=altered.get("integral_layout"),
            )
    wrong = g.copy()
    wrong[1, 0, 2, 3] = 0.5
    with pytest.raises(ValueError, match="permutation"):
        build_qc(h1e=h, g2e=wrong)
    with pytest.raises(TypeError, match="float64"):
        build_qc(h1e=h.astype(np.float32), g2e=g)
    d.initialize_system(4, orb_sym=[0] * 4)
    with pytest.raises(ValueError, match="orb_sym"):
        build_qc(h1e=h, g2e=g)
    d.set_symmetry_groups("U1Fermi", "Z4Fermi")
    d.initialize_system(4)
    with pytest.raises(ValueError, match="Fermi"):
        build_qc(h1e=h, g2e=g)
    d.set_symmetry_groups("U1Fermi", "LZ")
    d.initialize_system(4)
    with pytest.raises(ValueError, match="ordered groups"):
        build_qc(h1e=h, g2e=g)


def test_complex_spatial_extraction_against_ao_contractions():
    pyscf = pytest.importorskip("pyscf")
    from nqs_torch._pyscf.ao2mo import integrals as itg

    mol = pyscf.gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    eri = mol.intor("int2e", aosym="s1")
    packed = pyscf.ao2mo.restore(8, eri, mol.nao)
    rng = np.random.default_rng(657)
    peak = 0.0
    for restricted in (True, False):
        mf = (pyscf.scf.RHF(mol) if restricted else pyscf.scf.UHF(mol)).run()
        get = itg.get_rhf_integrals if restricted else itg.get_uhf_integrals
        raw = np.array(mf.mo_coeff, ndmin=3)
        coeff = []
        for mo in raw:
            U = np.linalg.qr(rng.normal(size=mo.shape) + 1j * rng.normal(size=mo.shape))[0]
            coeff.append(mo @ U)
        mf.mo_coeff = (coeff[0] if restricted else np.array(coeff)).copy()
        orig = mf.mo_coeff.copy()
        for layout in (4, 8):
            with pytest.raises(ValueError, match="g2e_symm=1"):
                get(mf, ncore=1, ncas=3, pg_symm=False, g2e_symm=layout)
        for source, core in ((eri, 1), (packed, 1), (None, 0), (None, 1)):
            mf._eri = source
            mf.max_memory = 0 if source is packed or source is None else 1000
            n, ne, sz, c, h, g, _ = get(mf, ncore=core, ncas=3, pg_symm=False)
            assert (n, ne, sz) == (3, mol.nelectron - 2 * core, mol.spin)
            orbitals = [coeff[0]] * 2 if restricted else coeff
            dm = [C[:, :core] @ C[:, :core].conj().T for C in orbitals]
            J = np.einsum("pqrs,sr->pq", eri, dm[0] + dm[1])
            V = [J - np.einsum("puvq,uv->pq", eri, D) for D in dm]
            hc = mf.get_hcore()
            e = mol.energy_nuc() + sum(
                np.trace(D @ (hc + v / 2)) for D, v in zip(dm, V, strict=True)
            )
            assert abs(e - c) < 2e-12
            act = [o[:, core : core + 3] for o in orbitals]
            for channel in range(2):
                C = act[channel]
                ref = C.conj().T @ (hc + V[channel]) @ C
                peak = max(peak, np.max(abs((h if restricted else h[channel]) - ref)))
            for a, b in ((0, 0), (0, 1), (1, 1)):
                A, B = act[a], act[b]
                ref = np.einsum(
                    "pqrs,pi,qj,rk,sl->ijkl", eri, A.conj(), A, B.conj(), B, optimize=True
                )
                got = g if restricted else g[a + b]
                peak = max(peak, np.max(abs(got - ref)))
            assert peak < 2e-12
            groups = ("U1Fermi", "U1", "LZ")
            labels = [(1, s, 0) for _ in range(n) for s in (1, -1)]
            H = build(groups, labels, {0: ne, 1: sz, 2: 0}, 2, h, g, offset=c)
            states, _, full = fock_matrix(h, g, 2, ne, offset=c)
            keep = np.array([sum(int(v == 1) - int(v == 2) for v in row) == sz for row in states])
            np.testing.assert_allclose(
                H.to_scipy_csr().toarray(), full[np.ix_(keep, keep)], atol=2e-12
            )
            np.testing.assert_array_equal(mf.mo_coeff, orig)
        mf.get_hcore = lambda: hc + 0.002j * np.eye(mol.nao)
        with pytest.raises(ValueError, match="frozen-core energy"):
            get(mf, ncore=1, ncas=3, pg_symm=False)
    print("complex AO2MO max absolute error", peak)


@pytest.mark.gpu
def test_angular_channels_on_device():
    mj, _, _, soc = soc_data()
    m, spatial = scalar_data()
    h, g = integrals(m[:, None], (0,))
    _, v = integrals(mj[:, None], (0,))
    spinor = [(int(q), (-int(q)) % 4, 1) for q in mj]
    for groups, labels, bits, sector, one, two in (
        (("U1Fermi", "U1", "LZ"), spatial, 2, {0: 2, 1: 0, 2: 0}, h, g),
        (("JZ", "Z4", "U1Fermi"), spinor, 1, {0: 0, 1: 0, 2: 2}, soc, v),
    ):
        H = build(groups, labels, sector, bits, one, two)
        states, words, full = fock_matrix(one, two, bits, 2)
        keep = []
        for i, word in enumerate(words):
            total = np.array(labels)[[j for j in range(len(labels)) if word >> j & 1]].sum(axis=0)
            if "Z4" in groups:
                total[groups.index("Z4")] %= 4
            if all(total[k] == target for k, target in sector.items()):
                keep.append(i)
        block = full[np.ix_(keep, keep)]
        for execution in ("torch", "auto"):
            verify_rows(H, states[keep], block, "cuda", execution, estimators=True)
            for rep in ("csr", "matrix_free"):
                sol = H.diagonalize(k=1, device="cuda", representation=rep, execution=execution)
                assert sol.eigenvectors.is_cuda
                ref = np.linalg.eigvalsh(block)[0]
                assert abs(sol.eigenvalues.item() - ref) < 1e-10
                assert (
                    np.linalg.norm(
                        block @ sol.eigenvectors.cpu().numpy()
                        - ref * sol.eigenvectors.cpu().numpy()
                    )
                    < 1e-10
                )
    big = 2**54 + 1
    large = build(
        ("JZ", "U1Fermi"), [(big, 1), (-big, 1)], {0: -big, 1: 1}, 1, np.eye(2), np.zeros((2,) * 4)
    )
    assert large.space.contains(torch.tensor([[0, 1], [1, 0]], device="cuda")).tolist() == [
        True,
        False,
    ]
    verify_weak_proposals("cuda")


def test_angular_weak_proposals_match_fock_coefficients():
    verify_weak_proposals("cpu")


def verify_weak_proposals(device):
    projections = np.array([-3, -1, 1, 3, -1, 1])
    labels = [(int(m), 1) for m in projections]
    h, g = integrals(projections[:, None], (0,))
    H = build(("JZ", "U1Fermi"), labels, {0: 0, 1: 2}, 1, h, g)
    states, words, full = fock_matrix(h, g, 1, 2)
    keep = [
        i
        for i, w in enumerate(words)
        if sum(m for j, m in enumerate(projections) if w >> j & 1) == 0
    ]
    matrix = full[np.ix_(keep, keep)]
    x = torch.from_numpy(states[keep]).to(device)
    ranks = {tuple(s): i for i, s in enumerate(x.tolist())}
    threshold = np.median(np.abs(matrix[np.triu_indices(len(matrix), 1)]))
    assert threshold > 0
    proposal = H.prepare_connections(threshold=threshold, device=x.device)
    diagonal, strong = proposal.deterministic(x)
    np.testing.assert_allclose(diagonal.cpu(), matrix.diagonal(), atol=1e-12)
    weak = proposal.draw(x, n_draws=256, generator=torch.Generator(device=x.device).manual_seed(55))
    assert weak is not None
    assert len(weak.values) > 0 and len(strong.values) > 0
    magnitudes = abs(matrix)
    masses = np.where((magnitudes < threshold) & ~np.eye(len(x), dtype=bool), magnitudes, 0).sum(
        axis=1
    )
    for events in (strong, weak):
        assert events is not None
        cols = [ranks[tuple(row)] for row in events.states.tolist()]
        bra = events.rows.cpu().numpy()
        values = matrix[bra, cols]
        np.testing.assert_allclose(events.values.cpu(), values, atol=2e-12, rtol=0)
        if events is weak:
            assert events.log_probability is not None
            np.testing.assert_allclose(
                events.log_probability.exp().cpu(), abs(values) / masses[bra], atol=1e-12
            )
    psi = logpsi(x).exp().cpu().numpy()
    expected = (matrix @ psi) / psi
    for method in ("direct", "semistochastic"):
        rows = x.repeat(192, 1)
        samples = (
            local_energy(
                H,
                logpsi,
                rows,
                method=method,
                threshold=threshold,
                n_draws=16,
                generator=torch.Generator(device=x.device).manual_seed(991),
            )
            .reshape(-1, len(x))
            .cpu()
            .numpy()
        )
        stderr = samples.std(axis=0) / np.sqrt(len(samples))
        assert np.all(abs(samples.mean(axis=0) - expected) < 6 * stderr + 2e-12)
