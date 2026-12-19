"""Independent dense and determinant-node checks of the Ritz residual split."""

from dataclasses import replace

import pytest
import torch

from tools.validation import _st11_residual as r
from tools.validation import _st11_resolvent as b


def test_two_poles_normalization_and_equivalence():
    gen = torch.Generator().manual_seed(80)

    def rand(n, m):
        return torch.randn(n, m, dtype=torch.complex128, generator=gen)

    h = rand(16, 16)
    h = h + h.mH
    x = rand(16, 3)
    x[0] = 0
    frame = r.ritz(x, h @ x, 0.45, 0.3)
    q = frame.q
    V = torch.cat((q, rand(len(h), 4)), 1)
    corrections = []
    images = []
    assert frame.residual[0].norm() > 0
    for sign in (1, -1):
        A = (0.45 + sign * 0.3j) * torch.eye(len(h), dtype=h.dtype) - h
        target, norm = frame.source(True, sign)
        delta = torch.linalg.solve(A, target) * norm
        psi = torch.linalg.solve(A, 0.3 * q)
        torch.testing.assert_close(q * frame.diagonal(sign) + delta, psi)
        corrections.append(delta)
        images.append(psi)
        a, _ = b.least_squares(A @ V, 0.3 * q)
        c, _ = b.least_squares(A @ V, target)
        torch.testing.assert_close(
            V @ c * norm + q * frame.diagonal(sign), V @ a, atol=1e-11, rtol=1e-11
        )
    kq = b.window_action(q, *images)
    torch.testing.assert_close(frame.horizontal(*corrections), kq - q @ (q.mH @ kq))
    with pytest.raises(TypeError):
        frame.horizontal(corrections[0])


def test_transport_rotated_degenerate_cluster_and_rank_failure():
    h = torch.diag(torch.arange(8, dtype=torch.float64)).to(torch.complex128)
    h[1, 1] = 0
    h[2, 0] = h[0, 2] = 0.1
    h[3, 1] = h[1, 3] = 0.2
    q = torch.eye(8, dtype=h.dtype)[:, :2]
    f = r.ritz(q, h @ q, 0.2, 0.3)
    u = torch.tensor([[1.0, 1j], [1j, 1.0]], dtype=q.dtype) / 2**0.5
    new = replace(f, q=f.q @ u, residual=f.residual @ u)
    A = (0.2 + 0.3j) * torch.eye(8, dtype=h.dtype) - h
    delta = torch.linalg.solve(A, f.source(False)[0])
    direct = torch.linalg.solve(A, new.source(False)[0])
    torch.testing.assert_close(f.transport(new, direct), delta)
    torch.testing.assert_close(new.transport(f, delta), delta @ u)
    with pytest.raises(ArithmeticError):
        f.transport(replace(f, q=torch.roll(q, 3, 0)), delta)
    with pytest.raises(ArithmeticError):
        r.ritz(q[:, [0, 0]], h @ q[:, [0, 0]], 0.2, 0.3)


def test_invariant_and_near_invariant():
    q = torch.eye(9, dtype=torch.float64)[:, :3]
    h = torch.diag(torch.arange(9, dtype=q.dtype))
    f = r.ritz(q, h @ q, 0.4, 0.13)
    assert f.source(True)[0].count_nonzero() == 0
    assert f.horizontal(torch.ones_like(q, dtype=torch.complex128) * 1j).count_nonzero() == 0
    h[4, 0] = h[0, 4] = 1e-10
    f = r.ritz(q, h @ q, 0.4, 0.13)
    z, s = f.source(True)
    assert s.count_nonzero() == 1
    torch.testing.assert_close(z * s, f.source(False)[0])
    torch.testing.assert_close(z.norm(), torch.ones((), dtype=q.dtype))
    assert torch.isfinite(z).all()


@torch.no_grad()
def test_frozen_response_replay_and_physical_bound():
    from nqs_torch.local_energy._one_hop import OneHop
    from tools.validation._st11_sampled import _direct_module

    api = _direct_module()
    h = api.problem({"molecules": {}}, "hubbard")
    m = api.family(h, 83, 8, 2, shared=True, sets=1)
    x = h.space.index.unrank(torch.arange(h.space.index.dimension))
    w = torch.ones(len(x), dtype=torch.float64)
    panel = b.Equation(x, w, [OneHop.build(h, x, w)], 0.4, 1.2)
    ham = torch.tensor(h.to_scipy_csr().toarray(), dtype=torch.complex128)
    a = (0.4 + 1.2j) * torch.eye(len(x), dtype=ham.dtype) - ham
    prev = None
    for expected in (4, 2):
        original = m.amplitude(x).clone()
        sol = r.fit(m, panel, warm=prev, export=True)
        assert sol.response is not None and sol.info["h_actions"] == expected
        assert sol.info["reused"] is (prev is not None)
        f = sol.frame
        exact = torch.linalg.solve(a, 1.2 * f.q.to(a.dtype))
        u = f.q * f.diagonal() + sol.delta
        torch.testing.assert_close(sol.info["equation_error"], (a @ u - 1.2 * f.q).norm())
        assert (f.horizontal(exact) - sol.horizontal).norm() <= sol.info["bound"] + 1e-12
        torch.testing.assert_close(m.amplitude(x), original, rtol=0, atol=0)
        prev = sol.warm
        assert prev is not None
        next(m.parameters()).mul_(1.01)
        replay = sol.response.response(x) @ f.basis.to(a.dtype)
        torch.testing.assert_close(u, replay)
