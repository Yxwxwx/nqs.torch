"""Independent checks of the bounded spectral action and physical SR."""

import pytest
import torch

from nqs_torch.local_energy._one_hop import OneHop
from tools.validation import _st11_resolvent as b
from tools.validation._st11_sampled import _direct_module


def test_window_with_complex_hamiltonian():
    rng = torch.Generator().manual_seed(865)
    a = torch.randn((13, 13), dtype=torch.complex128, generator=rng)
    h = (a + a.mH) / 2
    psi = torch.randn((13, 3), dtype=a.dtype, generator=rng)
    eye = torch.eye(13, dtype=a.dtype)
    c, eta = 0.2, 0.7
    centered = c * eye - h
    p = torch.linalg.solve(centered + 1j * eta * eye, eta * psi)
    n = torch.linalg.solve(centered - 1j * eta * eye, eta * psi)
    action = b.window_action(psi, p, n)
    torch.testing.assert_close(
        action, psi - 2 * eta**2 * torch.linalg.solve(centered @ centered + eta**2 * eye, psi)
    )
    with pytest.raises(TypeError):
        b.window_action(psi, p)
    assert torch.linalg.norm(action - psi - 2 * p.imag) > 0.1


def test_physical_pullback_gauge_nodes_and_lift():
    rng = torch.Generator().manual_seed(501)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng)

    x, j = rand(15, 3), rand(15, 3, 21)
    x[0] = 0
    a = rand(15, 15)
    k = (a + a.T) / 2
    theta = rand(21).zero_().requires_grad_()
    f = x + j @ theta
    loss = torch.linalg.solve(f.T @ f, f.T @ k @ f).trace()
    g = torch.autograd.grad(loss, theta)[0]
    d, got, stats = b.physical(x, k @ x, j, 0.1)
    torch.testing.assert_close(got, g)
    assert stats["primal"] < 1e-10
    rot = rand(3, 3)
    dr, gr, _ = b.physical(x @ rot, k @ x @ rot, torch.einsum("njp,jk->nkp", j, rot), 0.1)
    torch.testing.assert_close(gr, g)
    torch.testing.assert_close(dr, d)
    with pytest.raises(ArithmeticError):
        b.physical(x, x @ rot, j, 0.1)


@torch.no_grad()
def test_neural_response_replays_on_other_rows():
    api = _direct_module()
    h = api.problem({"molecules": {}}, "hubbard")
    m = api.family(h, 83, 8, 2, shared=True, sets=1)
    x = h.space.index.unrank(torch.arange(h.space.index.dimension))

    def eq(x, w):
        op = OneHop.build(h, x, w)
        return b.Equation(x, w.sqrt(), [op], 0.4, 1.2)

    w = torch.ones(len(x), dtype=torch.float64)
    full = eq(x, w)
    before = m.amplitude(x).clone()
    res = b.fit(m, full, full, 4)
    assert len(res.models) == 4 and res.inner == 6
    torch.testing.assert_close(m.amplitude(x), before, rtol=0, atol=0)
    torch.testing.assert_close(res.audit(full)["whitened"], res.info[-1]["fit_whitened"])
    assert res.info[-1]["fit_residual"] <= res.info[0]["fit_residual"]
    ids = torch.tensor([2, 2, 13, 4, 1, 5, 17, 9])
    ww = torch.arange(1, 9, dtype=torch.float64)
    phi = res.response(x)
    ham = torch.tensor(h.to_scipy_csr().toarray(), dtype=torch.complex128)
    defect = (0.4 + 1.2j) * phi - ham @ phi - 1.2 * before
    actual = res.audit(eq(x[ids], ww))
    ref = (ww.sqrt()[:, None] * defect[ids]).norm() / (
        1.2 * (ww.sqrt()[:, None] * before[ids]).norm()
    )
    torch.testing.assert_close(actual["unwhitened"], ref)
