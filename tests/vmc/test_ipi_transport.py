"""Reference identities for inverse transport and its sampling boundary."""

import pytest
import torch

from nqs_torch.gradient._grassmann import whiten
from nqs_torch.gradient._ipi import horizontal_system
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver

from .test_block_shifted import C, R, _system


def _equation(h, x, jac, weights, shift: str | float = "ritz"):
    restrict = weights.sqrt()[:, None]
    a = restrict * x
    z, _ = whiten(a)
    return horizontal_system(
        a,
        -restrict * (h @ x),
        restrict[..., None] * jac,
        -restrict[..., None] * (h @ jac.flatten(1)).view_as(jac),
        z,
        0.0,
        shift,
        exact=bool((weights == 1).all()),
    )


def test_signed_scalar_inverse_and_degenerate_panel_covariance():
    rng = torch.Generator().manual_seed(142)

    def rand(*dims):
        return torch.randn(*dims, generator=rng, dtype=C)

    basis = torch.linalg.qr(rand(9, 9)).Q
    h = (basis * torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.1, 1.0, 2.0])) @ basis.mH
    x = basis[:, 3:4] + 0.05j * basis[:, 7:8] + 0.04 * basis[:, 2:3]
    eye = torch.eye(9, dtype=C)
    jac = torch.cat([eye, 1j * eye], 1)[:, None]
    eq = _equation(h, x, jac, torch.ones(9, dtype=R), -0.9)
    result = IPISolver().solve(eq)
    assert result.diagnostics["negative_curvatures"] == 6
    q = x / x.norm()
    ref = torch.linalg.solve(h + 0.9 * eye, q)
    ref = ref / (q.mH @ ref)
    d = -result.direction
    v = (jac @ d.to(C)) / x.norm()
    torch.testing.assert_close(q + v - q @ (q.mH @ v), ref, atol=1e-11, rtol=1e-10)
    x = basis[:, 4:7] + 0.01 * rand(9, 3)
    jac = rand(9, 3, 7)
    for w in (
        torch.ones(9, dtype=R),
        torch.tensor([1.0, 0.0, 4.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0], dtype=R),
    ):
        eq = _equation(h, x, jac, w)
        sol = IPISolver().solve(eq)
        for _ in range(8):
            u = torch.linalg.qr(rand(3, 3)).Q
            other = _equation(h + 7 * eye, x @ u, torch.einsum("ijp,jk->ikp", jac, u), w)
            torch.testing.assert_close(
                IPISolver().solve(other).direction, sol.direction, atol=1e-11, rtol=1e-9
            )


def test_forward_only_keeps_node_residual(monkeypatch):
    h, state = _system(C, m=1)
    matrix = torch.zeros((6, 6), dtype=C)
    matrix[2, 1] = matrix[2, 3] = 1.0
    h._mat = matrix + matrix.mH
    p, imag = state.model.parameters()
    with torch.no_grad():
        p.zero_()
        imag.zero_()
        p[0] = p[1] = 0.5
        p[3] = p[4] = -0.5

    def forbidden(*_):
        pytest.fail("monitor requested derivatives")

    monkeypatch.setattr(BlockIPI, "_jacobian", forbidden)
    base = BlockIPI().evaluate(h, state, need_tangent=False)
    assert base.ipi is None and base.loss == 0 and base.force.numel() == 0
    with torch.no_grad():
        p[3:5] = 0.0
        imag[3:5] = -0.5
    e = BlockIPI().evaluate(h, state, need_tangent=False)
    assert e.loss.item() == pytest.approx(0.5)
    assert e.physical_energy.item() == pytest.approx(0.0)
    assert e.diagnostics["hj_columns"] == 0
    assert e.diagnostics["node_residual_sq"] == pytest.approx(0.5)
    h._mat.zero_()
    assert BlockIPI().evaluate(h, state, need_tangent=False).loss == 0


def _branch(static=False):
    import numpy as np

    from nqs_torch.driver import IPIBranch, MolecularPath

    levels = np.array([-2.0, -0.6, 0.4, 1.0])
    h = np.diag(levels)
    if not static:
        h[2, 1] = h[1, 2] = 0.07
    path = MolecularPath(eps=levels, ne=(2, 0), c0=1.0, h1e=h, g2e=np.zeros((4,) * 4), ecore=1.0)
    return path.prepare(IPIBranch((1, 1, 0, 0), 0))


def test_stratified_finite_population_and_weight_convention():
    from nqs_torch.driver._ipi_trial import PhysicalPanel
    from nqs_torch.sampler import StratifiedMeasure

    sampler = StratifiedMeasure(15, (8, 1), (((8, 2, 3, 4), 3), ((1, 4, 6), 2)), 8)
    assert sampler.allocation == ((2, 2), (3, 2), (10, 4))
    accum = torch.zeros(15, dtype=R)
    for i in range(3000):
        idx, weight = sampler.indices(i)
        assert len(set(idx)) == 8 and set(idx) >= {8, 1}
        accum[idx] += torch.tensor(weight, dtype=R)
    torch.testing.assert_close(accum / 3000, torch.ones_like(accum), rtol=0.09, atol=0)
    with pytest.raises(ValueError):
        StratifiedMeasure(6, (1,), (), 6)
    support = _branch()
    sample = support.sampling(4, first=2, capacity=3)
    d = support.driver(sample, seed=0, width=4, sets=1)
    batch = sample.draw(d.state.space, 7)
    d.state.set_fixed_batch(batch)
    frame = PhysicalPanel(d.H, d.state, batch)(d.state.model)
    ev = d.objective.evaluate(d.H, d.state)
    assert not ev.ipi.exact
    torch.testing.assert_close(ev.loss, frame.norm.square())
    torch.testing.assert_close(ev.physical_energy, frame.energies.sum())


def test_stationary_transport_resume_and_input_guard(tmp_path):
    from nqs_torch.driver import IPIPolicy

    a = _branch(static=True)
    sp = a.sampling(3, first=1, capacity=3)

    def driver():
        return a.driver(sp, seed=14, width=4, sets=1)

    args: dict = dict(
        path=a.path,
        target=a.target,
        checkpoint=tmp_path / "state.chk",
        policy=IPIPolicy(segments=1),
    )
    first = driver().transport(**args, max_attempts=2)
    assert first.status == "paused" and first.costs["rejected"] == 2
    with pytest.raises(ValueError, match="fingerprint"):
        driver().transport(**args, max_seconds=120, resume=True)
    end = driver().transport(**args, max_attempts=3, resume=True)
    assert end.status == "candidate" and end.coordinate == 1 and end.attempts == 3
    assert end.accepted == 0 and end.estimates["maximum_upper"] < 1e-12
    assert end.elapsed > first.elapsed and end.rotation is not None


def test_singular_and_wrong_branch_rejected():
    from nqs_torch.driver._ipi_transport import _screen
    from nqs_torch.driver._ipi_trial import physical_frame

    x = torch.eye(5, dtype=C)[:, :2]
    duplicate = x[:, 0, None].expand(5, 2)
    with pytest.raises(ArithmeticError, match="rank"):
        physical_frame(duplicate, duplicate, 0.0)
    before = physical_frame(x, x, 0.0)
    after = physical_frame(x.roll(2, 0), x.roll(2, 0), 0.0)
    fail = _screen([after] * 8, [before.retained(after)] * 8, [x.mH @ x.roll(2, 0)] * 8)
    assert "branch_unresolved" in fail["flags"]
    unseen = _screen([before] * 8, [1.0] * 8, [x.mH @ x] * 8, observable=False)
    assert "phase_unresolved" in unseen["flags"]


def test_molecular_anchor_identity_and_streamed_action():
    from nqs_torch.driver import IPIBranch, IPICluster
    from nqs_torch.driver._ipi_trial import PhysicalPanel
    from nqs_torch.gradient._amplitude import RealParameterLayout

    support = _branch()
    path = support.path
    with pytest.raises(ValueError, match="ordinal"):
        path.prepare(IPIBranch((1, 1, 0, 0), 1))
    with pytest.raises(ValueError, match="anchor_unresolved"):
        path.prepare(IPICluster((), (0,)))
    sampler = support.sampling(4, first=2, capacity=3)
    d = support.driver(sampler, seed=104, width=4, sets=1)
    model = d.state.model
    layout = RealParameterLayout(model)
    sample = sampler.draw(path.space, 104)
    d.state.set_fixed_batch(sample)
    with pytest.raises(ValueError, match="independent"):
        d.transport(path=path, target=support.target)
    ev = d.objective.evaluate(d.H, d.state)
    system = ev.ipi
    assert system is not None
    op = PhysicalPanel(d.H, d.state, sample).blocks[0]
    # Independent autograd contraction keeps nodes, one-hop derivatives and
    # the horizontal subtraction in the same real parameter coordinates.
    x, y = op.apply(model.amplitude(op.states, log_scale=ev.diagnostics["log_scale"]))
    factor = (-0.5 * sample.log_measure).exp().max()
    assert system.whitening is not None
    q = (x @ system.whitening) / factor
    hq = (-y @ system.whitening) / factor
    frozen = q.detach()
    projection = frozen.mH @ q
    t = q - frozen @ projection
    b = hq - hq.detach() @ projection - t @ (frozen.mH @ hq.detach())
    v = torch.arange(len(q), dtype=R)[:, None]
    gradients = torch.autograd.grad((v * t + v.flip(0) * b).sum(), layout.parameters)
    expected = torch.cat([g.flatten() for g in gradients])
    observed = system.t.T @ v.flatten() + system.b.T @ v.flip(0).flatten()
    torch.testing.assert_close(observed, expected, atol=1e-11, rtol=1e-9)
    with torch.no_grad():
        layout.parameters[0].add_(0.1)
    with pytest.raises(RuntimeError, match="changed"):
        IPISolver().solve(system)


def test_pause_accounts_for_payload_sync(monkeypatch, tmp_path):
    """The resumed budget includes the time to persist the last checkpoint payload."""
    import h5py

    import nqs_torch.checkpoint as checkpoint
    from nqs_torch.driver import IPIPolicy

    clock = [0.0]
    sync = checkpoint.os.fsync

    def slow_sync(fd):
        sync(fd)
        clock[0] += 0.75

    monkeypatch.setattr(checkpoint, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(checkpoint.os, "fsync", slow_sync)
    a = _branch(static=True)
    driver = a.driver(a.sampling(3, first=1, capacity=3), seed=14, width=4, sets=1)
    path = tmp_path / "state.chk"
    driver.transport(
        path=a.path, target=a.target, policy=IPIPolicy(segments=1), checkpoint=path, max_attempts=1
    )
    with h5py.File(path) as saved:
        assert saved.attrs["transport_save_seconds"] == 0.75
