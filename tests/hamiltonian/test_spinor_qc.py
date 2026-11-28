"""Independent operator and PySCF references for UHF and spinor Hamiltonians."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch._pyscf.ao2mo import integrals as itg


def sgf_driver(n, ne, labels=None, target=0):
    driver = HamiltonianDriver()
    if labels is None:
        driver.set_symmetry_groups("U1Fermi")
        driver.initialize_system(n, target=driver.Q(ne))
    else:
        driver.set_symmetry_groups("U1Fermi", "AbelianPG")
        driver.initialize_system(n, target=driver.Q(ne, target), orb_sym=labels)
    return driver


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


def test_uhf_pyscf_frozen_core_and_independent_alpha_beta_labels():
    pyscf = pytest.importorskip("pyscf")
    from pyscf import fci, mcscf

    mol = pyscf.gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", symmetry="C2v", verbose=0)
    mf = pyscf.scf.UHF(mol).run(conv_tol=1e-12)
    # Exchange different virtual irreps in beta alone; keep the determinant unchanged.
    mo = np.asarray(mf.mo_coeff).copy()
    labels = pyscf.symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo[1])
    p = next(i for i in range(3, len(labels)) if labels[i] != labels[2])
    mo[1, :, [2, p]] = mo[1, :, [p, 2]]
    mf.mo_coeff = mo
    cas = mcscf.UCASCI(mf, mol.nao - 1, (1, 1))
    cas.ncore = (1, 1)
    h_ref, c_ref = cas.get_h1eff()
    g_ref = cas.get_h2eff()
    energy, _ = fci.direct_uhf.kernel(h_ref, g_ref, cas.ncas, (1, 1), ecore=c_ref)

    outputs = []
    for symmetry in (1, 4, 8):
        n, ne, spin, c, h1, g2, pg = itg.get_uhf_integrals(mf, ncore=1, g2e_symm=symmetry)
        assert isinstance(pg, tuple) and pg[0] != pg[1]
        assert h1[0].dtype == h1[1].dtype == np.float64
        assert abs(h1[0] - h1[1]).max() > 1e-2
        assert (
            np.shape(g2[1]) == (n,) * 4
            if symmetry == 1
            else np.shape(g2[1]) == (n * (n + 1) // 2,) * 2
        )
        d = HamiltonianDriver()
        d.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
        d.initialize_system(n, sector={0: ne, 1: spin}, orb_sym=pg)
        h = d.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=c)
        outputs.append(h.to_scipy_csr().toarray())
        assert h.diagonalize().eigenvalues.item() == pytest.approx(energy, abs=1e-10)
        x = h.index.unrank(torch.arange(h.index.dimension))
        fast_rows = h.connections(x)
        portable = h.connections(x, execution="torch")
        # Within a row the two paths may emit in different orders.
        for i, (a, b) in enumerate(zip(fast_rows.row_offsets[:-1], fast_rows.row_offsets[1:])):
            c0, d0 = portable.row_offsets[i : i + 2]
            fast = dict(
                zip(map(tuple, fast_rows.states[a:b].tolist()), fast_rows.values[a:b].tolist())
            )
            ref = dict(
                zip(map(tuple, portable.states[c0:d0].tolist()), portable.values[c0:d0].tolist())
            )
            # The two reduction orders can preserve different roundoff-level entries.
            assert {k for k in fast if abs(fast[k]) > 1e-13} == {
                k for k in ref if abs(ref[k]) > 1e-13
            }
            assert all(
                abs(fast.get(k, 0) - ref.get(k, 0)) < 1e-12 for k in fast.keys() | ref.keys()
            )
    for matrix in outputs[1:]:
        np.testing.assert_allclose(matrix, outputs[0], atol=1e-12, rtol=0)


def test_ghf_real_spinor_integrals():
    pyscf = pytest.importorskip("pyscf")
    from pyscf.fci import fci_dhf_slow

    mol = pyscf.gto.M(atom="Li 0 0 0; H 0 0 1.7", basis="sto-3g", symmetry="C2v", verbose=0)
    mf = pyscf.scf.GHF(mol).run(conv_tol=1e-12)
    matrices = []
    for symmetry in (1, 4, 8):
        n, ne, _, c, h1, g2, pg = itg.get_ghf_integrals(mf, ncore=1, g2e_symm=symmetry)
        assert h1.dtype == g2.dtype == np.float64
        assert (n, ne) == (2 * (mol.nao - 1), 2)
        d = sgf_driver(n, ne)
        h = d.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=c)
        matrices.append(h.to_scipy_csr().toarray())
        occupations = torch.zeros((1, n), dtype=torch.int64)
        occupations[0, :ne] = 1
        assert h.connections(occupations).diagonal.item() == pytest.approx(mf.e_tot, abs=1e-10)
        if symmetry == 1:
            e, _ = fci_dhf_slow.kernel(
                h1.astype(complex), g2.astype(complex), n, ne, ecore=c, verbose=0
            )
            assert h.diagonalize().eigenvalues.item() == pytest.approx(e, abs=1e-9)
            assert len(pg) == n
    for matrix in matrices[1:]:
        np.testing.assert_allclose(matrix, matrices[0], atol=1e-12, rtol=0)


def test_dhf_no_pair_gaunt_breit_against_pyscf_jk_and_fci():
    pyscf = pytest.importorskip("pyscf")
    from pyscf.fci import fci_dhf_slow

    mol = pyscf.gto.M(atom="H 0 0 0; H 0.4 0.2 0.75", basis="sto-3g", verbose=0)
    rng = np.random.default_rng(91)
    matrices = []
    for gaunt, breit in ((False, False), (True, False), (False, True)):
        mf = pyscf.scf.DHF(mol).set(with_gaunt=gaunt, with_breit=breit).run(conv_tol=1e-12)
        n, ne, _, c, h1, g, _ = itg.get_dhf_integrals(mf)
        assert n == mol.nao_2c() and h1.dtype == g.dtype == np.complex128
        active = mf.mo_coeff[:, n:]
        dm = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        dm = dm + dm.T.conj()
        j, k = mf.get_jk(mol, active @ dm @ active.T.conj())
        actual = np.einsum("pqrs,sr->pq", g, dm) - np.einsum("prsq,rs->pq", g, dm)
        np.testing.assert_allclose(actual, active.T.conj() @ (j - k) @ active, atol=2e-10)
        h = sgf_driver(n, ne).get_qc_hamiltonian(h1e=h1, g2e=g, ecore=c)
        np.testing.assert_allclose(
            h.connections(torch.tensor([[1, 1, 0, 0]])).diagonal.item(), mf.e_tot, atol=1e-10
        )
        ref, _ = fci_dhf_slow.kernel(h1, g, n, ne, ecore=c, verbose=0)
        assert h.diagonalize().eigenvalues.item() == pytest.approx(ref, abs=1e-9)
        matrices.append(g)
    assert np.max(abs(matrices[1] - matrices[2])) > 1e-7


def test_dhf_frozen_core_is_a_projection_of_the_no_pair_hamiltonian():
    pyscf = pytest.importorskip("pyscf")
    mol = pyscf.gto.M(atom="Li 0 0 0; H 0.1 0.2 1.6", basis="sto-3g", verbose=0)
    mf = pyscf.scf.DHF(mol).set(with_gaunt=True, with_breit=True).run(conv_tol=1e-12)
    n, ne, _, c, h1, g, _ = itg.get_dhf_integrals(mf)
    h = sgf_driver(n, ne).get_qc_hamiltonian(h1e=h1, g2e=g, ecore=c)
    nf, nef, _, cf, h1f, gf, _ = itg.get_dhf_integrals(mf, ncore=1, ncas=4)
    frozen = sgf_driver(nf, nef).get_qc_hamiltonian(h1e=h1f, g2e=gf, ecore=cf)
    assert (nf, nef) == (8, ne - 2)
    x = frozen.index.unrank(torch.arange(frozen.index.dimension))
    with_core = torch.cat((x.new_ones((len(x), 2)), x, x.new_zeros((len(x), n - nf - 2))), dim=1)
    indices = h.index.rank(with_core).numpy()
    full = h.to_scipy_csr()
    np.testing.assert_allclose(
        frozen.to_scipy_csr().toarray(), full[indices][:, indices].toarray(), atol=2e-11, rtol=0
    )


@pytest.mark.gpu
def test_unrestricted_and_spinor_rows_on_cuda():
    rng = np.random.default_rng(8124)
    a, b = np.array([0, 1, 0]), np.array([1, 0, 1])
    p, q = np.tril_indices(3)

    def two_body(left, right, symmetric):
        g = rng.normal(size=(len(p), len(p)))
        if symmetric:
            g = g + g.T
        return g * ((left[p] ^ left[q])[:, None] == (right[p] ^ right[q]))

    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    d.initialize_system(3, sector={0: 2, 1: 0}, orb_sym=(a, b))
    hf = d.get_qc_hamiltonian(
        h1e=(np.diag([1.0, -0.1, 0.2]), np.diag([-0.5, 0.4, 0.7])),
        g2e=(two_body(a, a, True), two_body(a, b, False), two_body(b, b, True)),
    )
    n = 6
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    g = rng.normal(size=(n,) * 4) + 1j * rng.normal(size=(n,) * 4)
    g = g + g.transpose(2, 3, 0, 1)
    g = g + g.transpose(1, 0, 3, 2).conj()
    spinor = sgf_driver(n, 2).get_qc_hamiltonian(h1e=h + h.T.conj(), g2e=g)

    def model(x):
        x = x.to(torch.float64)
        weights = torch.linspace(-0.2, 0.2, x.shape[1], device=x.device, dtype=x.dtype)
        return (x @ weights) * (0.5 - 0.7j)

    for hamiltonian in (hf, spinor):
        x = hamiltonian.index.unrank(torch.arange(hamiltonian.index.dimension))
        independent = hamiltonian.to_scipy_csr()
        psi = model(x).exp().numpy()
        for mode in ("exact", "semistochastic"):
            np.testing.assert_allclose(
                local_energy(
                    hamiltonian, model, x.cuda(), method=mode, threshold=1e-13, n_draws=3
                ).cpu(),
                (independent @ psi) / psi,
                atol=1e-11,
                rtol=0,
            )
        actual = hamiltonian.diagonalize(device="cuda", representation="matrix_free", k=2)
        np.testing.assert_allclose(
            actual.eigenvalues.cpu(),
            np.linalg.eigvalsh(independent.toarray())[:2],
            atol=1e-9,
        )
