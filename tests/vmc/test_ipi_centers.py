"""Independent molecular shell, marginal weight and affine contraction checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import IPIPolicy, MolecularPath
from nqs_torch.driver._ipi_centers import CenterPanels
from nqs_torch.gradient._ipi_affine import contract_affine
from nqs_torch.local_energy._one_hop import OneHop
from nqs_torch.optimizer._ipi_lift import _tiled_step
from nqs_torch.sampler._edge_panel import EdgePanel

from .test_ipi_transport import _branch

R = torch.float64
C = torch.complex128


def test_coupled_shells_and_block_projection():
    eps = np.array([-2.0, -1.0, -0.9, 1.0])
    h = np.diag(eps)
    h[1, 2] = h[2, 1] = 0.2
    h[1, 3] = h[3, 1] = 0.04
    path = MolecularPath(eps=eps, ne=(2, 2), c0=3.0, h1e=h, g2e=np.zeros((4,) * 4), ecore=2.0)
    support = path.coupled((1, 2))
    q = support.coefficients
    torch.testing.assert_close(q.mH @ q, torch.eye(2, dtype=R))
    torch.testing.assert_close(q[0], -q[1])
    torch.testing.assert_close(
        path.diagonal(support.core), torch.tensor([-2.9, -2.9, -2.8], dtype=R)
    )

    def embed(x, values):
        return values.new_zeros((path.space.index.dimension, values.shape[1])).index_copy_(
            0, path.space.index.rank(x), values
        )

    q = embed(support.core, q)
    d = embed(support.source_rows, support.first_order)
    rows = path.space.index.unrank(torch.arange(len(q)))
    op = OneHop.build(path.final, rows, torch.ones(len(q), dtype=R))
    hq = -op.apply(q[path.space.index.rank(op.states)])[1]
    torch.testing.assert_close(q.T @ d, torch.zeros((2, 2), dtype=R))
    energy = torch.tensor(support.metadata["energies"], dtype=R)
    torch.testing.assert_close((energy - path.diagonal(rows)[:, None]) * d, hq - q @ (q.T @ hq))
    with pytest.raises(ValueError, match="ordinal"):
        path.coupled((2, 1))


def test_edge_marginal_coherent_duplicates_and_global_counts():
    class Index:
        dimension = 1_547_282_880

        def rank(self, x):
            return x[:, 0]

        def unrank(self, ranks):
            return ranks[:, None]

    def connections(x):
        assert len(x) == 2
        return (
            torch.zeros(2, dtype=R),
            torch.tensor([0, 3, 5]),
            torch.tensor([[3], [3], [6], [3], [9]]),
            torch.tensor([2j, -2j, 3.0, 4j, 2.0], dtype=C),
        )

    h = SimpleNamespace(space=SimpleNamespace(index=Index()), connections=connections)
    parents = torch.tensor([[1], [2]])
    q = torch.tensor([[1j, 1], [2.0, 0]], dtype=C)
    table = EdgePanel.build(h, parents, q, [1, 2])
    expected = torch.tensor([64.0, 18.0, 16.0], dtype=R) / 98
    torch.testing.assert_close(table.mass, expected)
    u = torch.linalg.qr(torch.randn((2, 2), dtype=C)).Q
    torch.testing.assert_close(EdgePanel.build(h, parents, q @ u, [1, 2]).mass, expected)
    ids, w, counts = table.indices(120, 101)
    assert int(counts.sum()) == 120 and ids.unique().numel() == len(ids)
    torch.testing.assert_close(w[2:] * table.probability(ids[2:]), counts[2:].double() / 118)
    assert table.probability(torch.tensor([18])) > 0
    assert table.probability(torch.tensor([2])) == 0
    fallback = EdgePanel.build(h, parents, 0 * q, [1, 2])
    assert len(fallback.mass) == 0 and fallback.indices(120, 102)[0].max() < Index.dimension


def test_complex_tiled_hj_with_repeated_centers():
    rng = torch.Generator().manual_seed(392)

    def rand(*shape):
        return torch.randn(*shape, dtype=C, generator=rng)

    block = OneHop(
        centers=torch.tensor([3, 1]),
        order=torch.tensor([1, 0, 1]),
        diag=rand(2),
        scale=rand(3).real,
        bra=torch.tensor([0, 0, 1, 1, 1]),
        ket=torch.tensor([2, 5, 0, 2, 5]),
        values=rand(5),
        states=torch.arange(6)[:, None],
    )
    rows = SimpleNamespace(shift=0.54, scale=None, layout=None, chunk=4)
    d, f = rand(6, 5), rand(6, 7)

    def factors(x, *_):
        yield 0, slice(0, 35), d[x[:, 0]], f[x[:, 0]]

    result = torch.zeros((2, 3, 1, 35), dtype=C)
    contract_affine(rows, block, result, factors, None, None, tile=2, stripe=3)
    full = (d[:, :, None] * f[:, None, :]).flatten(1)
    torch.testing.assert_close(result[:, :, 0], block.apply(full, 0.54))


def test_projected_stripes_against_dense_constraints():
    rng = torch.Generator().manual_seed(393)
    j = torch.randn((27, 43), dtype=R, generator=rng)
    v = torch.linalg.qr(torch.randn((43, 6), dtype=R, generator=rng)).Q
    s = torch.arange(1, 7, dtype=R)
    mu = s.new_tensor(0.13)

    def tiles():
        for i in range(0, 43, 7):
            yield slice(i, i + 7), j[:, i : i + 7]

    a = torch.linalg.solve(j.T @ j + mu.square() * torch.eye(43, dtype=R), v)
    torch.testing.assert_close(
        v / s + _tiled_step(tiles, v, s, mu), a @ torch.linalg.inv(v.T @ a) / s
    )


def test_center_resume_and_refresh(tmp_path):
    support = _branch()

    def create():
        panel = CenterPanels.create(support, support.sampling(5, first=2, capacity=3), 1, "cpu")
        return support.driver(panel, seed=14, width=4, sets=1, lift="sampled_ket", guard_rows=1)

    def run(driver, attempts, *, checkpoint=None, resume=False):
        return driver.transport(
            path=support.path,
            target=support.target,
            policy=IPIPolicy(segments=16, acceptance="paired"),
            max_attempts=attempts,
            checkpoint=checkpoint,
            resume=resume,
        )

    d = create()
    direct = run(d, 3)
    file = tmp_path / "state.chk"
    run(create(), 1, checkpoint=file)
    continued = run(create(), 2, checkpoint=file, resume=True)
    assert direct.attempts == continued.attempts == 3
    for u, v in zip(direct.model.parameters(), continued.model.parameters(), strict=True):
        torch.testing.assert_close(u, v)
    seg = {"hits": 0}
    for hit, rebuild in ((0, True), (1, False), (8, True)):
        seg["hits"] = hit
        _, info = d.state.sampling.draw_fit(
            support.path, d.state.model, seg, 9, "cpu", SampleParallel()
        )
        assert info["rebuilt"] == rebuild


@pytest.mark.distributed
def test_edge_panel_partition_with_empty_rank(distributed_device):
    import torch.distributed as dist

    team = SampleParallel(dist.group.WORLD)
    s = _branch()
    table = CenterPanels.create(s, s.sampling(5, first=2, capacity=3), 1, distributed_device).audit
    ids, w, mult = table.global_indices(5, 899 + team.rank, team)
    torch.testing.assert_close((ids, w, mult), table.indices(5, 899))
    for n in (1, len(ids)):
        batch = table.partition(
            s.path.space, ids[:n], w[:n], mult[:n], device=distributed_device, parallel=team
        )
        start, count = team.partition(n)
        torch.testing.assert_close(
            s.path.space.index.rank(batch.configurations).cpu(), ids[start : start + count]
        )
        torch.testing.assert_close(team.sum_((-batch.log_measure).exp().sum()).cpu(), w[:n].sum())


def test_crossfit_ritz_rotation_and_exterior_nodes():
    from tools.validation.ipi_phase3.assessment import summarize
    from tools.validation.ipi_phase3.endpoint import tails

    # Pooled whitening can be arbitrarily rotated with respect to the Ritz basis.
    h = torch.tensor([[1, 1j, 2], [-1j, 1, 0], [2, 0, 4]], dtype=C)
    psi = torch.tensor([[1, 2j], [0, 1], [0, 0]], dtype=C)
    raw = torch.stack((psi, h @ psi, 2 * psi))
    pairs = [(raw, raw)] * 8
    report: dict = summarize(pairs, -91.0, 2.0)
    metrics = report["statistics"]
    torch.testing.assert_close(metrics["energies"]["point"], torch.tensor([-91.0, -89.0], dtype=R))
    torch.testing.assert_close(metrics["node_square"]["point"], torch.full((2,), 2.0, dtype=R))
    torch.testing.assert_close(metrics["spin_error"]["point"], torch.zeros(2, dtype=R))
    torch.testing.assert_close(
        tails(pairs, 2, -91.0)["residual"]["fraction"], torch.ones(2, dtype=R)
    )


def test_one_hop_reverse_mass_including_nodes():
    from tools.validation.ipi_phase3.chain_check import population_size, reverse_mass

    rng = np.random.default_rng(319)
    t = rng.normal(size=(4, 4))
    g = rng.normal(size=(10, 10))
    path = MolecularPath(
        eps=np.arange(4, dtype=float),
        ne=(2, 1),
        c0=1.0,
        h1e=t + t.T,
        g2e=(g + g.T)[np.tril_indices(10)],
        ecore=-14.0,
    )
    index = path.space.index
    x = index.unrank(torch.arange(index.dimension))
    op = OneHop.build(path.final, x, torch.ones(len(x), dtype=R))
    p = torch.arange(len(x), dtype=R)
    p[:4] = 0
    p /= p.sum()
    q = reverse_mass(op, p[index.rank(op.states)], population_size(4, path.ne))
    bits = torch.stack((x & 1, x >> 1), dim=2)
    near = (bits[:, None] != bits[None, :]).sum((2, 3)) <= 4
    expected = 0.5 * p + 0.5 * (near.double() @ p) / near.sum(1)
    torch.testing.assert_close(q, expected)
    assert q[:4].min() > 0


def test_comparison_cuts_ignore_transient_and_late_states(tmp_path):
    from tools.validation.ipi_phase3.born import digest, write
    from tools.validation.ipi_phase3.ledger import time_frames

    write(tmp_path / "header.json", {"args": {}})
    for name, attempt, wall, lam in (
        ("anchor", 0, 12, 0),
        ("trial", 1, 17, 1),
        ("commit-2", 2, 60, 0.125),
        ("commit-3", 3, 120.001, 1),
        ("terminal", 4, 121, 1),
    ):
        torch.save(dict(attempt=attempt, wall=wall, coordinate=lam), tmp_path / f"{name}.pt")
    files = {file.name: digest(file) for file in tmp_path.iterdir()}
    write(tmp_path / "sealed.json", dict(budget=120, files=files))
    frames = time_frames(tmp_path)
    assert [frame["step"] for frame in frames] == [0, 2, 2, 2]
    assert all(frame["status"] == "target_not_reached" for frame in frames)
    (tmp_path / "commit-2.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="unsealed"):
        time_frames(tmp_path)
