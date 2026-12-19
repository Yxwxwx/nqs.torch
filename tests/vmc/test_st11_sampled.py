"""Frozen weak-edge oracles and driver replay for opt-in A1/A2."""

import pytest
import torch

from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.gradient._amplitude import realify_residual
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective._block_shifted import BlockShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, MeasureBatch
from nqs_torch.vqs import MultiState
from tools.validation._st11_sampled import SampledTrial, _direct_module, _stencil

from .test_block_shifted import C, R, _check, _system


def test_exact_limit_and_repeated_centers():
    for dtype in (R, C):
        h, s = _system(dtype)
        ids = torch.tensor([3, 1, 2, 1, 0, 5])
        s.set_fixed_batch(MeasureBatch(ids[:, None], torch.linspace(-0.4, 0.5, len(ids), dtype=R)))
        ref = BlockShiftedTarget(0.27, force_estimator="horizontal_zv").evaluate(
            h, s, need_tangent=True
        )
        for pilot in [0, 1]:
            ev = SampledTrial(0.27, threshold=0, draws=1, forward_draws=pilot).evaluate(
                h, s, need_tangent=True
            )
            _check(ev.loss, ref.loss)
            _check(ev.force, ref.force)
            assert ev.tangent is not None and ref.tangent is not None
            _check(ev.tangent.design_matrix(), ref.tangent.design_matrix())


def test_sampled_linear_table_weight_and_adjoint():
    from types import SimpleNamespace

    # Exactly one weak edge per bra. All weak hits repeat. Mixed strong
    # and weak edges are deliberately interleaved in the original order.
    h, s = _system(C)
    mask = torch.zeros_like(h._mat.real, dtype=torch.bool)
    mask[torch.arange(6), torch.arange(6) ^ 1] = True
    h._mat[mask] *= 0.01 / h._mat[mask].abs()
    other = ~mask & ~torch.eye(6, dtype=torch.bool)
    h._mat[other] /= h._mat[other].abs()
    x = torch.tensor([[2], [0], [4], [0]])
    rows = SimpleNamespace(h=h, execution="auto", workspace=None, stats={})
    w = torch.tensor([1.0, 5.0, 2.0, 0.1], dtype=R)
    op = _stencil(rows, x, w, 0.2, 21, torch.Generator().manual_seed(4), "test")
    assert len(op.values) == 15 and (op.bra.diff() >= 0).all()
    rng = torch.Generator().manual_seed(25)
    f = torch.randn(6, 2, dtype=C, generator=rng)
    idx = op.states[:, 0]
    y = op.apply(f[idx], 0.57)
    _check(y[1], (0.57 * f - h._mat @ f)[x[:, 0]] * w[:, None])
    q = torch.randn(y.shape, dtype=C, generator=rng)
    _check((y.conj() * q).sum(), (f[idx].conj() * op.pull(q, 0.57)).sum())


def test_random_forward_and_derivative_replay_complex():
    h, s = _system(C)
    g = s.estimator_rng
    saved = g.get_state().clone()
    evs = []
    for pilot in [0, 1, 1]:
        g.set_state(saved)
        trial = SampledTrial(0.27, threshold=10.0, draws=2, forward_draws=pilot)
        ev = trial.evaluate(h, s, need_tangent=True)
        evs.append(ev)
        after = g.get_state().clone()
        assert ev.tangent is not None and ev.target is not None
        t = ev.tangent.design_matrix()
        _check(t.T @ ev.target, ev.force)
        _check(realify_residual(ev.tangent.jvp(ev.force)), t @ ev.force)
        assert torch.equal(g.get_state(), after)
        work = ev.diagnostics["work"]
        assert work["derivative_seed"] == evs[0].diagnostics["work"]["derivative_seed"]
        assert work["pilot_seed"] != work["derivative_seed"]
    _check(evs[1].force, evs[2].force)
    assert not torch.equal(evs[0].loss, evs[1].loss)


def test_a1_zero_force_on_invariant_block():
    h, s = _system(R)
    energies, vectors = torch.linalg.eigh(h._mat)
    with torch.no_grad():
        for p, col in zip(s.model.parameters(), vectors.T[2:4], strict=True):
            p.copy_(col)
    obj = SampledTrial(float(energies[:2].mean()), threshold=10.0, draws=1)
    for _ in range(4):
        ev = obj.evaluate(h, s, need_tangent=True)
        assert ev.diagnostics["work"]["derivative_sampled_edges"] == 6
        assert ev.force.norm() < 1e-11


def test_checkpoint(tmp_path):
    h, s = _system(R)

    def engine(draws):
        return ExcitedVMC(
            h,
            state=s,
            objective=SampledTrial(0.27, threshold=0.7, draws=draws, forward_draws=2),
            optimizer=torch.optim.SGD(s.model.parameters(), lr=1e-3),
            preconditioner=MinSR(diag_shift=0.1),
        )

    run = engine(3)
    run.step()
    path = tmp_path / "edge.chk"
    save_checkpoint(run, path, fingerprint="A2")
    run.step()
    wanted = [p.detach().clone() for p in s.model.parameters()]
    load_checkpoint(run, path, fingerprint="A2")
    run.step()
    assert all(torch.equal(p, q) for p, q in zip(s.model.parameters(), wanted, strict=True))
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(engine(2), path, fingerprint="A2")


def test_analytic_sampled_skips_rows_and_matches_generic():
    direct = _direct_module()
    h = direct.problem({"molecules": {}}, "hubbard")
    model = direct.family(h, 123, 5, 2, shared=True, sets=1)
    state = MultiState(
        h.space, model=model, sampling=ExactSum(), n_samples=6, memory=MemoryPolicy(1 << 30)
    )
    rows = h.space.index.unrank(torch.tensor([0, 4, 10, 18, 21, 35]))
    state.set_fixed_batch(MeasureBatch(rows, torch.zeros(6, dtype=R)))
    saved = state.estimator_rng.get_state()
    for pilot in (0, 1):
        evs = []
        for fast in (False, True):
            state.estimator_rng.set_state(saved)
            obj = SampledTrial(-3.0, threshold=2.0, draws=1, forward_draws=pilot, analytic=fast)
            state.plan_memory(
                h,
                preconditioner=MinSR(diag_shift=0.1),
                objective=obj,
                need_tangent=True,
                atomic_step=False,
            )
            evs.append(obj.evaluate(h, state, need_tangent=True))
        ref, analytic = evs
        _check(analytic.force, ref.force)
        assert analytic.tangent is not None and ref.tangent is not None
        _check(analytic.tangent.design_matrix(), ref.tangent.design_matrix())
        work = analytic.diagnostics["work"]
        assert work["factor_rows"] == work["derivative_kets"]
        if not pilot:
            assert work["factor_rows"] < work["forward_kets"]


def test_shared_complex_tables_and_repeated_tile_centers():
    from types import SimpleNamespace

    from tools.validation._st11_sampled import _EdgeTable, _join_stencils

    h, _ = _system(C)
    h._mat /= h._mat.abs().clamp_min(1e-200)
    h._mat[torch.arange(6), torch.arange(6) ^ 1] *= 1e-140
    x = torch.tensor([[3], [1], [3], [4], [3], [2]])
    w = torch.arange(1, 7, dtype=R)
    f = torch.randn(6, 2, dtype=C, generator=torch.Generator().manual_seed(32))
    for threshold in (0, 0.5):
        rows = SimpleNamespace(h=h, execution="auto", threshold=threshold, stats={})
        blocks = []
        for xx, ww in zip(x.split(3), w.split(3), strict=True):
            tab = _EdgeTable(rows, xx, ww)
            for draws in (0, 17):
                hop = tab.draw(draws, torch.Generator().manual_seed(17), "trial")
                _check(
                    hop.apply(f[hop.states[:, 0]], 0.1)[1],
                    (0.1 * f - h._mat @ f)[xx[:, 0]] * ww[:, None],
                )
                if draws:
                    blocks.append(hop)
        hop = _join_stencils(blocks, h.space.dims, "auto")
        assert len(hop.states) == 6
        _check(hop.apply(f[hop.states[:, 0]], 0.1)[1], (0.1 * f - h._mat @ f)[x[:, 0]] * w[:, None])
        assert rows.stats["trial_weak_draws"] == (85 if threshold else 0)
