"""Tests of the standalone molecular driver and independent operator-string oracle."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from tests._fixtures.hamiltonian import data, molecular_driver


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
