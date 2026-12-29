"""Tests of the standalone molecular driver and independent operator-string oracle."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy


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


@pytest.mark.gpu
def test_segmented_qc_sampling_preserves_integer_draws():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows, sample_segments
    from nqs_torch.hamiltonian._local_rows import semistochastic_rows
    from nqs_torch.hamiltonian._proposal import RNG_STEPS
    from nqs_torch.hamiltonian._qc_occupations import OccupationTemplates

    sites, electrons = 42, 20
    rng = np.random.default_rng(318)
    labels = np.arange(sites) % 4
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    driver.initialize_system(sites, sector={0: electrons * 2, 1: 0}, orb_sym=labels)
    rows, cols = np.tril_indices(sites)
    charges = labels[rows] ^ labels[cols]
    p, q = np.tril_indices(len(rows))
    integrals = 0.01 * rng.normal(size=len(p)) * (charges[p] == charges[q])
    h = driver.get_qc_hamiltonian(h1e=np.diag(rng.random(sites)), g2e=integrals)
    x = np.zeros((3, sites), dtype=np.int64)
    for row in x:
        row[rng.choice(sites, electrons, replace=False)] |= 1
        row[rng.choice(sites, electrons, replace=False)] |= 2
    batch = torch.as_tensor(x, device="cuda")
    _, _, provider = semistochastic_rows(h, batch, "auto", nvidia=True)
    assert isinstance(provider, OccupationTemplates)
    centers, diagonal, orbital, values = provider.sample_data(batch)
    codes, dtype_source, diag, orb, fill = provider.sample_segments(batch)
    torch.testing.assert_close((codes, diag, orb), (centers, diagonal, orbital))
    assert provider.slots > 131072
    seed = torch.Generator(device="cuda").manual_seed(19)
    expected = sample_rows(values, 0.04, 257, seed, RNG_STEPS)
    actual = sample_segments(
        dtype_source, len(batch), provider.slots, fill, 0.04, 257, seed.manual_seed(19), RNG_STEPS
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def molecular_driver(n, irrep=None, *, labels=None):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
    if irrep is None:
        driver.initialize_system(n, orb_sym=labels, sector={0: 2, 1: 0})
    else:
        driver.initialize_system(n, orb_sym=labels, target=driver.Q(2, 0, irrep))
    return driver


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


def data(irreps=(0, 1, 1)):
    rng = np.random.default_rng(381)
    labels = np.asarray(irreps)
    n = len(labels)
    h = rng.normal(size=(n, n))
    h = (h + h.T) * (labels[:, None] == labels)
    p, q = np.tril_indices(n)
    gamma = labels[p] ^ labels[q]
    g = rng.normal(size=(len(p), len(p)))
    g = (g + g.T) * (gamma[:, None] == gamma)
    pair = np.zeros((n, n), dtype=int)
    pair[p, q] = pair[q, p] = np.arange(len(p))
    full = g[pair[:, :, None, None], pair[None, None, :, :]]
    return labels, h, full, g, g[np.tril_indices(len(p))]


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


@pytest.mark.gpu
def test_qc_cuda_rows_and_local_energy():
    from nqs_torch.hamiltonian._packed import unpack

    for dtype, sites in ((torch.int32, 16), (torch.int64, 32)):
        words = torch.tensor([torch.iinfo(dtype).min, 0, -1, 0, 1, 0], dtype=dtype, device="cuda")
        for sample in (words[::2], words[:0]):
            torch.testing.assert_close(
                unpack(sample, sites, 2).cpu(), unpack(sample.cpu(), sites, 2)
            )

    labels, h1, _, _, s8 = data()
    h = molecular_driver(3, 1, labels=labels).get_qc_hamiltonian(
        h1e=h1, g2e=s8, ecore=23.572439395527272
    )
    x = h.index.unrank(torch.tensor([0, 3, 0, 2]))

    def model(states):
        return (states * states.new_tensor([2, -3, 1])).sum(1).to(torch.float64) * (0.1 + 0.12j)

    cpu = h.connections(x)
    gpu = h.connections(x.cuda())
    for expected, actual in zip(cpu, gpu):
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(local_energy(h, model, x.cuda()).cpu(), local_energy(h, model, x))
    with pytest.raises(ValueError, match="out-of-range"):
        h.connections(torch.tensor([[4, 0, 0]], device="cuda"))
    with pytest.raises(ValueError, match="outside the selected"):
        h.connections(torch.tensor([[3, 0, 0]], device="cuda"))


@pytest.mark.gpu
def test_multiword_diagonal_ignores_padding_at_each_word_boundary():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.hamiltonian.qc_occupations import occupied_rows

    rng = torch.Generator(device="cuda").manual_seed(311)
    for modes in (65, 128, 129, 191, 256):
        # Two adjacent occupied modes per row, including the sign bit of each complete word.
        mask = torch.eye(modes, dtype=torch.int64, device="cuda")
        mask = mask + torch.roll(mask, 1, 1)
        bits = torch.nn.functional.pad(mask, (0, -modes % 64), value=1)
        words = (bits.view(modes, -1, 64) << torch.arange(64, device="cuda")).sum(2)
        jk = torch.randn(modes, modes, dtype=torch.float64, device="cuda", generator=rng)
        h = jk[0].clone()
        core = h.new_tensor(-0.375)
        actual, _ = occupied_rows(words.T.contiguous(), h, jk, core, modes, 2, 0, 1)
        x = mask.double()
        expected = core + x @ h + 0.5 * ((x @ jk) * x).sum(1)
        torch.testing.assert_close(actual, expected, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("sites", [32, 33, 65])
def test_qc_wide_word(device, sites):
    labels, h1, _, s4, _ = data()
    active = np.array([0, 16, sites - 1])
    pg = np.zeros(sites, dtype=int)
    pg[active] = labels
    h1e = np.zeros((sites, sites))
    h1e[np.ix_(active, active)] = h1
    p, q = np.tril_indices(3)
    pair = active[p] * (active[p] + 1) // 2 + active[q]
    pairs = sites * (sites + 1) // 2
    g2e = np.zeros((pairs, pairs))
    g2e[np.ix_(pair, pair)] = s4
    h = molecular_driver(sites, 1, labels=pg).get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=0.125)
    x = torch.zeros((3, sites), device=device, dtype=torch.int64)
    x[:, 0], x[:, -1], x[1, 16] = x.new_tensor([1, 2, 1]), x.new_tensor([2, 0, 2]), 1

    packed = h._packed_rows(x, "auto")
    if sites == 32 and (device == "cuda" or hasattr(np, "bitwise_count")):
        assert packed is not None
        codes, _, _ = packed
        assert codes.dtype == torch.int64 and torch.equal(codes < 0, x[:, -1] == 2)
    elif device == "cuda":
        assert packed is not None
        codes, _, _ = packed
        torch.testing.assert_close(codes[-1], x[:, -1])
    else:
        assert packed is None
    expected, actual = h.connections(x, execution="torch"), h.connections(x)
    torch.testing.assert_close(actual.diagonal, expected.diagonal, atol=1e-12, rtol=0)
    torch.testing.assert_close(actual.row_offsets, expected.row_offsets)
    for row in range(len(x)):
        sections = []
        for rows in (expected, actual):
            start, end = rows.row_offsets[row : row + 2].tolist()
            order = torch.argsort(h.index.rank(rows.states[start:end]))
            sections.append((rows.states[start:end][order], rows.values[start:end][order]))
        torch.testing.assert_close(sections[0], sections[1], atol=1e-12, rtol=0)

    def compact_model(states):
        return (
            states.to(torch.float64)
            @ states.new_tensor([0.1, 0.25, -0.4], dtype=torch.float64)
            * (1 + 0.3j)
        )

    small = molecular_driver(3, 1, labels=labels).get_qc_hamiltonian(h1e=h1, g2e=s4, ecore=0.125)
    torch.testing.assert_close(
        local_energy(h, lambda s: compact_model(s[:, active]), x, chunk_size=2),
        local_energy(small, compact_model, x[:, active], chunk_size=2, execution="torch"),
        atol=1e-12,
        rtol=0,
    )

    def model(s):
        return compact_model(s[:, active])

    for execution in ("torch", "auto"):
        # Keep every nonzero edge to compare exact coefficients and both words.
        for method, draws in (("direct", 0), ("direct", 3), ("semistochastic", 3)):
            torch.testing.assert_close(
                local_energy(
                    h,
                    model,
                    x,
                    execution=execution,
                    method=method,
                    threshold=1e-14,
                    n_draws=draws,
                    chunk_size=2,
                ),
                local_energy(h, model, x, execution=execution),
                atol=1e-12,
                rtol=0,
            )


@pytest.mark.gpu
def test_qc_double_tiles_preserve_bra_and_slot_order():
    rng = np.random.default_rng(93)
    n = 10
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(10, 0))
    pairs = n * (n + 1) // 2
    h = driver.get_qc_hamiltonian(h1e=np.eye(n), g2e=rng.normal(size=pairs * (pairs + 1) // 2))
    x = h.index.unrank(torch.tensor([0, 47, 183, 92, 47]))
    for expected, actual in zip(h.connections(x), h.connections(x.cuda()), strict=True):
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=0)
