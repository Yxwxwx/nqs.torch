"""Regression probes for the opt-in frozen frontier sampler."""

from dataclasses import replace

import pytest
import torch

from tools.validation._st_anchor import (
    FrontierPool,
    PairedPool,
    choose_core,
    coverage_statistics,
    exterior_table,
    merge_quadratures,
)

from .test_block_horizontal import _target
from .test_block_shifted import C, R, _check, _system


def test_signed_exterior_and_invertible_mixing():
    for dtype in (R, C):
        h, _ = _system(dtype)
        r = torch.arange(6)[:, None]
        gen = torch.Generator().manual_seed(4)
        x = torch.randn(6, 2, generator=gen, dtype=dtype)
        y = 0.2 * x - h._mat @ x
        mix = x.new_tensor([[2.0, 0.1], [-0.3, 0.7]])
        ix = choose_core(h.space, r, x, 4, y=y)
        assert torch.equal(choose_core(h.space, r, x @ mix, 4, y=y @ mix), ix)
        q = torch.linalg.qr(x[ix], mode="reduced").Q
        out, mass = exterior_table(h, r[ix], x[ix], 20)
        assert len(out) == 2
        wanted = (h._mat[out[:, 0]][:, ix] @ q).abs().square().sum(1)
        _check(mass, wanted)
        other, t = exterior_table(h, r[ix], x[ix] @ mix, 20)
        assert torch.equal(other, out)
        _check(t, wanted)


def test_frozen_and_refresh_guards():
    h, _ = _system(R)
    r = torch.arange(6)[:, None]
    x = torch.randn(6, 2, generator=torch.Generator().manual_seed(15), dtype=R)
    ix = choose_core(h.space, r, x, 3, previous=r[:2], retain=2)
    assert set(ix.tolist()) >= {0, 1}
    with pytest.raises(ValueError):
        choose_core(h.space, r, x, 3, previous=r[:1], retain=2)
    with pytest.raises(ArithmeticError):
        choose_core(h.space, r, x, 3, y=x * 0.0)
    with pytest.raises(ValueError):
        FrontierPool(h, r[:1], r[:2], torch.ones(2, dtype=R), slots=1)
    with pytest.raises(ValueError):
        FrontierPool(h, r[:1], r[1:3], torch.ones(2, dtype=R), slots=0)


def test_stratum_mass_and_iid_duplicate_counts():
    h, _ = _system(R)
    r = torch.arange(6)[:, None]
    for iid in (True, False):
        rng = torch.Generator().manual_seed(772)
        p = FrontierPool(
            h,
            r[:1],
            r[1:4],
            torch.tensor([2.0, 1.0, 1.0], dtype=R),
            slots=1,
            scheme="uniform",
            iid=iid,
        )
        estimate = torch.zeros(6, dtype=R)
        for _ in range(1600):
            b = p._draw([], 3, rng, 5)
            i = b.selected
            assert len(i) == 3 and len(b.ranks.unique()) == len(b.ranks)
            assert int(b.counts.sum()) == b.draws
            estimate.index_add_(0, b.ranks[i], b.masses[i] / b.pi[i])
        assert float((estimate / 1600 - 1).abs().max()) < 0.15


def test_full_census_reproduces_block_force():
    for dtype in (R, C):
        h, s = _system(dtype)
        r = torch.arange(6)[:, None]
        p = FrontierPool(h, r[:2], r[2:4], torch.zeros(2, dtype=R), slots=2)
        target = _target()
        full = target.evaluate(h, s)
        b = p.sample_measure(
            h.space,
            [],
            n_samples=6,
            generator=torch.Generator().manual_seed(5),
            parallel=s.parallel,
            chunk_size=4,
        )[0]
        assert b.weights is not None and torch.equal(b.weights, torch.ones(6, dtype=R))
        s.set_fixed_batch(b)
        trial = target.evaluate(h, s)
        _check(trial.force, full.force)
        _check(trial.loss, full.loss)


def test_empty_strata_and_budget():
    h, _ = _system(R)
    r = torch.arange(6)[:, None]
    gen = torch.Generator().manual_seed(1)
    p = FrontierPool(h, r[:1], r[1:3], torch.ones(2, dtype=R), slots=2)
    with pytest.raises(ValueError):
        p._draw([], 2, gen, 3)
    for k in (2, 6):
        p = FrontierPool(h, r[:k], r[k:], torch.ones(6 - k, dtype=R), slots=1)
        b = p._draw([], 6, gen, 3)
        assert b.draws == 0 and len(b.selected) == 6
        _check(b.pi, torch.ones(6, dtype=R))
    p = FrontierPool(h, r[:1], r[:0], torch.empty(0, dtype=R), slots=0, scheme="uniform")
    assert len(p._draw([], 3, gen, 4).selected) == 3


def test_global_merge_raw_weights_only():
    h, s = _system(R)
    r = torch.arange(6)[:, None]
    gen = torch.Generator().manual_seed(6)
    p = FrontierPool(h, r[:1], r[1:4], torch.arange(1, 4, dtype=R), slots=1, scheme="uniform")
    batches = [
        p.sample_measure(
            h.space, [], n_samples=3, generator=gen, parallel=s.parallel, chunk_size=4
        )[0]
        for _ in range(3)
    ]
    with pytest.raises(ValueError):
        merge_quadratures(h.space, batches)
    batches = [replace(b, model_revision=(1,)) for b in batches]
    out = merge_quadratures(h.space, batches)
    paired = PairedPool(p, p)
    merged = paired._draw([], 5, torch.Generator().manual_seed(6), 4)
    pair = merge_quadratures(h.space, batches[:2])
    assert pair.weights is not None
    _check(merged.masses, pair.weights)
    assert merged.masses[0] == 1
    assert torch.equal(merged.ranks, pair.configurations[:, 0])
    with pytest.raises(ValueError):
        PairedPool(p, FrontierPool(_system(R)[0], r[:1], r[1:4], torch.ones(3, dtype=R), slots=1))
    raw = torch.zeros(6, dtype=R)
    for b in batches:
        assert b.weights is not None
        raw.index_add_(0, b.configurations[:, 0], b.weights / 3)
    assert out.weights is not None
    assert out.weights[0] == 1 and out.n_draws_global == int(raw.count_nonzero())
    _check(out.weights, raw[out.configurations[:, 0]])
    for bad in [
        replace(batches[0], model_revision=(2,)),
        replace(batches[0], guide_identity="new"),
    ]:
        with pytest.raises(ValueError):
            merge_quadratures(h.space, [batches[1], bad])


def test_separate_force_cross_moment():
    t = torch.tensor([[2.0, 0, 0], [0, 0.5, 0]], dtype=R)
    g = torch.tensor([[1.0, 3.0, 0.0], [2.0, -3.0, 0.0]], dtype=R)
    r = coverage_statistics(t, g, 1.0)
    assert r["rank"] == 1 and r["isotropic"] == 1 / 3
    assert r["total"] == 23 and r["captured"] == 5
    assert r["cross_total"] == -7 and r["cross_captured"] == 2
    assert coverage_statistics(t * 0, g, 1.0)["cross_captured"] == 0
    with pytest.raises(ValueError):
        coverage_statistics(t, g[:1], 1.0)


def test_tiled_cancellation_budget_and_nonuniform_moments():
    h, _ = _system(C)
    rows = torch.arange(6)[:, None]
    core = rows[:3]
    x = torch.ones(3, 1, dtype=C)
    # The largest individual contributions cancel across two different tiles.
    h._mat.zero_()
    h._mat[3:, :3] = torch.tensor([[30j, -30j, 0], [0, 0, 2j], [1, 0, 0]], dtype=C)
    h._mat[:3, 3:] = h._mat[3:, :3].mH.clone()
    with pytest.raises(MemoryError):
        exterior_table(h, core, x, 1, workspace=32)
    for tile in (1, 2, 3):
        table, mass = exterior_table(h, core, x, 1, tile=tile)
        assert table.tolist() == [[4]]
        _check(mass, torch.tensor([4 / 3], dtype=R))
    pool = FrontierPool(h, rows[:1], rows[1:4], torch.tensor([10, 1, 3], dtype=R), slots=2)
    gen = torch.Generator().manual_seed(833)
    u = torch.arange(6, dtype=R) - 2
    v = torch.stack((torch.ones_like(u), u, u.square() + u.flip(0).square()), dim=1)
    moments = []
    for _ in range(512):
        result = pool._draw([lambda x: x[:, 0].double()], 4, gen, 16)
        j = result.selected
        assert set(result.ranks[j[-1:]].tolist()) <= {4, 5}
        assert not torch.isin(result.ranks[4:], pool.table).any()
        moments.append((result.masses[j] / result.pi[j]) @ v[result.ranks[j]])
    values = torch.stack(moments)
    assert (
        (values.mean(0) - v.sum(0)).abs() <= 5 * values.std(0) / len(values) ** 0.5 + 1e-12
    ).all()


def test_gram_projection_panel_matches_realified_svd():
    from tools.validation._st_anchor import projection_panel

    rng = torch.Generator().manual_seed(142)
    g = torch.randn(8, 22, generator=rng, dtype=R)
    g[0].zero_()
    t = torch.randn(4, 22, generator=rng, dtype=C)
    t[3] = t[0] * 1j + 1e-11 * t[2]
    design = torch.cat((t.real, t.imag))
    vals, panel = projection_panel(design, g, 0.1, (2, 20))
    _, s, vh = torch.linalg.svd(design, full_matrices=False)
    keep = s.square() > s[0].square() * 1e-12
    assert int(keep.sum()) == 6
    _check(vals.flip(0), s.square())
    for key, measures in panel.items():
        lam = s.square()[keep]
        w = lam / (lam + 0.1) if key == "soft" else (lam >= float(key.split("-")[1]) * 0.1).double()
        a = vh[keep] * w[:, None]
        _check(measures["projected"].square().sum(1), (g @ a.T).square().sum(1))
        _check(
            measures["group_null"],
            g[:, :2].square().mean(1) * a[:, :2].square().sum()
            + g[:, 2:].square().mean(1) * a[:, 2:].square().sum(),
        )
        assert abs(measures["isotropic"] - float(a.square().sum() / 22)) < 1e-12
    _, zero = projection_panel(torch.zeros_like(design), g, 0.1, (22,))
    assert all(v["trace"] == 0 for v in zero.values())
