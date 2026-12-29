"""Iterative solver history, normalized tangents and distributed directions."""

import copy
import math

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.models import FrozenState, StateCollection
from nqs_torch.objective import NES, OverlapPenalty
from nqs_torch.optimizer import DIIS, RayleighMatrices
from nqs_torch.optimizer.solver import lsmr
from nqs_torch.sampler import ExactSum, MeasureBatch, NESMetropolis, TupleBatch
from nqs_torch.vqs import MultiState
from tests._fixtures.dense import _TableState, single_site


@pytest.mark.distributed
def test_pulay_history_restart_and_rejection(distributed_device):
    gen = torch.Generator(device=distributed_device).manual_seed(971)
    x, e = torch.randn(2, 11, 7, dtype=torch.float64, generator=gen, device=distributed_device)
    mixer = DIIS(x[0], history=4, beta=0.2)
    for j in range(11):
        if j == 6:
            state = copy.deepcopy(mixer.state_dict())
            mixer = DIIS(x[0], history=4)
            mixer.load_state_dict(state)
        actual = mixer(x[j], e[j])
        if j < 4:
            torch.testing.assert_close(actual, x[j])
            continue
        # Eliminate the affine constraint before least squares.
        slopes = e[j - 3 : j] - e[j]
        c = torch.linalg.lstsq(slopes.T, -e[j]).solution
        y = x[j - 3 : j + 1] + 0.2 * e[j - 3 : j + 1]
        torch.testing.assert_close(actual, y[-1] + c @ (y[:-1] - y[-1]), rtol=1e-11, atol=1e-12)
    with pytest.raises(ValueError, match="finite"):
        mixer(x[-1], e[-1] * torch.nan)
    assert int(mixer.steps) == 11
    mixer = DIIS(x[0], history=4)
    for row in x:
        torch.testing.assert_close(mixer(row, e[0]), row)


def check(device, parallel):
    gen = torch.Generator().manual_seed(50)
    a = torch.randn(17, 6, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(17, generator=gen, dtype=torch.float64).to(device)
    a[:, 3] = a[:, 0] + 1e-8 * a[:, 3]
    x0 = torch.arange(6, device=device, dtype=a.dtype)
    original = x0.clone()
    shard = slice(parallel.rank, None, parallel.size)
    matrix = torch.cat((a, 0.5 * torch.eye(6, dtype=a.dtype, device=device)))
    expected = torch.linalg.lstsq(matrix, torch.cat((y, y.new_zeros(6))), driver="gels").solution

    def solve(start, steps=40):
        return lsmr(
            a[shard].mv,
            lambda u: parallel.sum_(a[shard].T @ u),
            y[shard],
            initial_guess=start,
            parallel=parallel,
            diag_shift=0.25,
            tolerance=1e-10,
            max_steps=steps,
        )

    for start in (None, x0, expected):
        result = solve(start)
        torch.testing.assert_close(result.direction, expected, rtol=1e-8, atol=1e-9)
        assert result.residual <= 1e-10
        if start is expected:
            assert result.iterations == 0
    torch.testing.assert_close(x0, original, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="LSMR failed"):
        solve(x0, steps=1)


def test_lsmr():
    check("cpu", SampleParallel())


@pytest.mark.distributed
def test_distributed_lsmr(distributed_device):
    check(distributed_device, SampleParallel(dist.group.WORLD))


@pytest.mark.distributed
def test_rayleigh_directions(distributed_device):
    par = SampleParallel(dist.group.WORLD)
    h = torch.diag(torch.arange(5, device=distributed_device, dtype=torch.float64))
    h[0, 1] = h[1, 0] = 0.25
    basis = torch.eye(5, device=h.device, dtype=h.dtype)
    basis[0, 1:] = 1.5
    rows = slice(par.rank, None, par.size)

    def project(x):
        return RayleighMatrices.from_actions(x[rows], (h @ x)[rows], parallel=par)

    problem = project(basis)
    torch.testing.assert_close(problem.hamiltonian, h)
    direction = problem.rgn(epsilon=2.0, delta=0.3, damping=0.02)
    expected = h[1:, 0] / 1.81
    torch.testing.assert_close(direction, expected)
    d = problem.linear_method(delta=0, xi=1)
    v = torch.cat((d.new_ones(1), -d))
    torch.testing.assert_close(h @ v, torch.linalg.eigvalsh(h)[0] * v, atol=1e-12, rtol=1e-12)
    for step in (direction, d):
        params = torch.nn.Parameter(torch.zeros_like(step))
        params.grad = step
        torch.optim.SGD([params], lr=1.0).step()
        psi = torch.cat((params.new_ones(1), params))
        assert psi @ h @ psi < 0
    with pytest.raises(MemoryError):
        RayleighMatrices.from_actions(basis, h, memory_budget_bytes=12)
    with pytest.raises(ValueError):
        project(basis * 0)
    with pytest.raises(ValueError):
        problem.rgn(epsilon=-1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_normalized_scalar_tangent_matches_dense_projection(device):
    _check_projection(device, SampleParallel())


@pytest.mark.distributed
def test_normalized_scalar_tangent_across_ranks(distributed_device):
    _check_projection(distributed_device, SampleParallel(torch.distributed.group.WORLD))


def _check_projection(device, parallel):
    start, count = parallel.partition(3)
    part = slice(start, start + count)
    h = torch.tensor([[1, -0.5j, 0], [0.5j, 2, 1], [0, 1, 3]], dtype=torch.complex128)
    op = single_site(h)
    psi = torch.tensor([1, 0, 2j], dtype=h.dtype, device=device)
    ref = torch.tensor([1j, 1, 0], dtype=h.dtype, device=device)
    model = StateCollection([_TableState(op.space, psi.real, psi.imag)])
    frozen = FrozenState(_TableState(op.space, ref.real, ref.imag))
    rows = torch.arange(3)[part, None]
    weights = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)[part]
    basis = torch.eye(3, dtype=h.dtype, device=device)
    unit = psi / psi.norm()
    jac = (basis - unit[:, None] * unit.conj()) @ torch.cat((basis, 1j * basis), 1) / psi.norm()
    design = torch.cat((jac[part].real, jac[part].imag))
    direction = torch.arange(1, 7, device=device, dtype=torch.float64)
    for guided in (True, False):
        sampling = NESMetropolis(mode="guided") if guided else ExactSum()
        state = MultiState(
            op.space, model=model, sampling=sampling, chunk_size=2, parallel=parallel
        )
        if guided:
            objective = NES()
            effective = h.to(device)
        else:
            objective = OverlapPenalty(references=[frozen], beta=1.5)
            effective = h.to(device) + 1.5 * torch.outer(ref, ref.conj()) / ref.abs().square().sum()
        rhs = 2 * (effective @ unit - unit * torch.vdot(unit, effective @ unit))
        force = (jac.mH @ rhs).real
        for offset in (0.0, -2000.0, 2000.0):
            log_u = weights.log() + offset
            batch = (
                TupleBatch(rows[:, None], log_u, weights=weights)
                if guided
                else MeasureBatch(rows, log_u, weights=weights)
            )
            state.set_fixed_batch(batch)
            ev = objective.evaluate(op, state, need_tangent=True)
            assert ev.tangent is not None and ev.target is not None
            assert math.isfinite(float(ev.loss))
            torch.testing.assert_close(ev.force, force, atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(ev.tangent.design_matrix(), design, atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(
                ev.tangent.jvp(direction), jac[part] @ direction.to(h.dtype), atol=2e-12, rtol=2e-12
            )
            torch.testing.assert_close(
                ev.tangent.adjoint_euclidean(ev.target), force, atol=2e-12, rtol=2e-12
            )

    model.requires_grad_(False)
    frozen_ev = objective.evaluate(op, state, need_tangent=True)
    assert frozen_ev.tangent is not None
    assert frozen_ev.tangent.design_matrix().shape == (2 * count, 0)
