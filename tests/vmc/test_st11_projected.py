"""B0 and B1 independent CPU oracles for the validation-only inner iteration."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from tools.validation._st11_projected import ComplexResponse, ProjectedInverse, galerkin

from .test_block_shifted import C, R, _system


class _Nonlinear(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.theta = nn.Parameter(values.clone())
        self.grad_rows = []

    def forward(self, x):
        if torch.is_grad_enabled():
            self.grad_rows.append(x.clone())
        theta = self.theta[x[:, 0]]
        return theta + 0.05 * torch.tanh(theta)


def test_galerkin_response_and_false_projected_solution():
    eye = torch.eye(2, dtype=R)
    h = torch.diag(torch.tensor([-1.0, 1.0], dtype=R))
    pair = torch.ones(2, 1, dtype=R)
    with pytest.raises(ArithmeticError, match="compressed"):
        galerkin(h, pair, pair, 0.0)
    with pytest.raises(ArithmeticError, match="rank"):
        galerkin(h, pair.expand(-1, 2), pair, 2.0)
    phi, projected, rel = galerkin(h, eye[:, 0:1], eye[:, 1:2], 0.5j)
    assert projected == 0 and rel.item() == 1 and phi.norm() == 0
    phi, projected, rel = galerkin(h, eye, pair, 0.5j)
    torch.testing.assert_close(phi, torch.linalg.solve(0.5j * eye - h, pair.to(C)))
    assert projected < 1e-13 and rel.max() < 1e-13


def test_complex_weighted_vjp_observes_only_centres():
    h, _ = _system(C)
    gen = torch.Generator().manual_seed(777)
    a, b, rhs = [_Nonlinear(torch.randn(6, 2, generator=gen, dtype=R)) for _ in range(3)]
    x = torch.tensor([[4], [0], [4], [1]])
    ids = x[:, 0]
    w = torch.tensor([1.0, 0.5, 0.3, 2.0], dtype=R)
    z = 0.27 + 0.4j
    m = ComplexResponse(a, b).eval()
    trial = ProjectedInverse(h, m, rhs, z, ridge=0.12, chunk=2)
    theta = torch.cat([a.theta.flatten(), b.theta.flatten()]).detach().requires_grad_()

    def full(t):
        q = t.reshape(2, 6, 2)
        y = q + 0.05 * q.tanh()
        return torch.complex(y[0], y[1])

    def real_centres(t):
        return torch.view_as_real(w.sqrt()[:, None] * full(t)[ids]).reshape(-1)

    jac = torch.autograd.functional.jacobian(real_centres, theta)
    r = ((z * torch.eye(6, dtype=C) - h._mat) @ full(theta))[ids] - rhs(x)
    seed = torch.view_as_real(-1j * w.sqrt()[:, None] * r).flatten()
    force = jac.T @ seed
    d = torch.linalg.solve(jac.T @ jac + 0.12 * torch.eye(len(force), dtype=R), force)
    with torch.no_grad():
        rhs.theta.fill_(1e3)
    observed = trial.step(x, w, tau=0.07)
    assert observed.work["forward_kets"] == 6
    assert observed.work["neighbor_derivatives"] == 0
    assert len(a.grad_rows) == len(b.grad_rows) == 1
    assert torch.equal(a.grad_rows[0], x) and torch.equal(b.grad_rows[0], x)
    torch.testing.assert_close(observed.force, force)
    torch.testing.assert_close(observed.direction, d)
    torch.testing.assert_close(torch.cat([a.theta.flatten(), b.theta.flatten()]), theta - 0.07 * d)
    assert observed.primal_error < 1.0e-12


def test_nonlinear_complex_inner_iteration():
    h, _ = _system(R)
    h._mat *= 0.1
    x = torch.arange(6)[:, None]
    rng = torch.Generator().manual_seed(281)
    w = torch.ones(6, dtype=R)
    rhs = _Nonlinear(torch.randn(6, 2, generator=rng, dtype=R))
    response = ComplexResponse(
        _Nonlinear(torch.zeros(6, 2, dtype=R)), _Nonlinear(torch.zeros(6, 2, dtype=R))
    ).eval()
    trial = ProjectedInverse(h, response, rhs, 1j, ridge=0.03)
    torch.testing.assert_close(trial.audit(x, w), torch.ones(2, dtype=R))
    for _ in range(24):
        trial.step(x, w, tau=0.75)
    ref = torch.linalg.solve(1j * torch.eye(6, dtype=R) - h._mat, rhs(x).to(C))
    torch.testing.assert_close(response(x), ref, atol=1.0e-7, rtol=1.0e-7)
    assert trial.audit(x, w).max() < 1.0e-7


def test_sampled_edges_replay_and_nqs_nodes():
    h, s = _system(R)
    rows = torch.tensor([[0], [2], [0], [3]])
    w = torch.tensor([0.5, 1.0, 2.0, 0.2], dtype=R)

    def run(gen, threshold):
        m = deepcopy(s.model).eval()
        trial = ProjectedInverse(h, m, m, 0.36)
        return trial.step(rows, w, tau=0.02, threshold=threshold, draws=12, generator=gen)

    rng = torch.Generator().manual_seed(79)
    exact = run(rng, 0.0)
    census = run(rng, 1e-15)
    torch.testing.assert_close(census.direction, exact.direction)
    st = rng.get_state()
    a = run(rng, 10.0)
    assert not torch.equal(st, rng.get_state())
    rng.set_state(st)
    b = run(rng, 10.0)
    assert torch.equal(a.direction, b.direction)
    assert torch.equal(a.force, b.force)
    assert a.direction[0].abs() > 0
    assert a.work["neighbor_derivatives"] == 0


def test_insufficient_channels_and_budget_leave_parameters_intact():
    h, s = _system(R)
    rows = torch.arange(6)[:, None]
    w = torch.ones(6, dtype=R)
    m = s.model.eval()
    before = tuple(p.detach().clone() for p in m.parameters())
    with pytest.raises(ValueError, match="complex response"):
        ProjectedInverse(h, m, m, 0.7j).step(rows, w, tau=0.1)
    with pytest.raises(MemoryError, match="budget"):
        ProjectedInverse(h, m, m, 0.5, max_design_bytes=12).step(rows, w, tau=0.1)
    with pytest.raises(ValueError, match="generator"):
        ProjectedInverse(h, m, m, 0.5).step(rows, w, tau=0.1, threshold=0.2)
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters(), strict=True))


def test_bound_applies_to_whole_parameter_vector():
    h, s = _system(R)
    rows = torch.arange(6)[:, None]
    model = s.model.eval()
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    trial = ProjectedInverse(h, model, model, 0.3)
    step = trial.step(rows, torch.ones(6, dtype=R), tau=1e3, max_displacement=0.12)
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert step.applied_tau < 1e3
    assert abs(float((before - after).norm()) - 0.12) < 1e-12
    torch.testing.assert_close(before - after, step.applied_tau * step.direction)


def test_affine_centers_match_channel_autograd():
    from tools.validation._st11_sampled import _direct_module

    direct = _direct_module()
    h = direct.problem({"molecules": {}}, "hubbard")
    m = ComplexResponse(*(direct.family(h, s, 5, 2, sets=1) for s in (12, 15))).eval()
    rows = h.space.index.unrank(torch.tensor([1, 7, 7, 23, 35]))
    weights = torch.tensor([1.0, 2.0, 0.3, 0.1, 2.5], dtype=R)
    solver = ProjectedInverse(h, m, m, 0.3 + 0.2j)
    params = tuple(m.parameters())
    center = m(rows).detach() * weights.sqrt()[:, None]
    generic = solver._centers(rows, weights, center, params)
    solver.analytic = True
    torch.testing.assert_close(
        solver._centers(rows, weights, center, params), generic, rtol=1e-10, atol=1e-13
    )
