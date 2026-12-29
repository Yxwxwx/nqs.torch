"""Determinants, nodal derivatives and specialized row evaluation."""

import numpy as np
import pytest
import torch
from torch.func import functional_call, jvp

from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hamiltonian import HamiltonianDriver
from nqs_torch.models import Slater
from nqs_torch.vqs import FullSumState
from nqs_torch.wavefunction import PreparedNeighbors, prepare_neighbors
from tests._fixtures.models import _sgf


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_single_complex_slater_log_differential(device):
    diagonal = torch.tensor([2j, -1 + 0.3j, 1e-14 + 2e-14j], dtype=torch.complex128, device=device)
    model = Slater(_sgf(3, 3), orbitals=diagonal.diag(), complex_orbitals=True, device=device)
    x = torch.ones(1, 3, dtype=torch.int64, device=device)
    params = dict(model.named_parameters())
    delta = {k: torch.ones_like(p) for k, p in params.items()}
    result = jvp(lambda p: functional_call(model, p, (x,)), (params,), (delta,))
    value, tangent = result[0], result[1]
    expected = ((1 + 1j) / diagonal).sum()
    torch.testing.assert_close(tangent[0], expected, rtol=1e-12, atol=1e-12)
    target = torch.full_like(value, 0.4 - 0.7j)
    grad = torch.autograd.grad(model(x), tuple(params.values()), target)
    torch.testing.assert_close(sum(g.sum() for g in grad), (target.conj() * expected).real.sum())
    torch.testing.assert_close(value.exp(), diagonal.prod()[None], atol=1e-26, rtol=1e-12)


def test_full_sum_gradient_through_a_moving_node():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(2, target=driver.Q(1))
    h1 = np.array([[0.0, -1.0], [-1.0, 0.5]])
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=np.zeros((2, 2, 2, 2)))
    model = Slater(H.space, orbitals=[[1.0], [0.0]])
    state = FullSumState(H.space, model, execution="torch")
    energy, (grad,) = state.expect_and_grad(H)
    assert energy.real.item() == 0
    torch.testing.assert_close(grad[:, 0], torch.tensor([0.0, -2.0], dtype=grad.dtype))


@pytest.mark.gpu
def test_half_warp_cofactors_preserve_nodes_and_log_scales(native_namespace, monkeypatch):
    if native_namespace is None or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Ada and the modern native operators")
    pytest.importorskip("triton")
    from nqs_torch import _native
    from nqs_torch._kernels.triton.models.cofactors import cofactors

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(195)
    launch = native_namespace.weighted_cofactors
    calls = []

    def record(a, w, s):
        calls.append(a.shape[-1])
        return launch(a, w, s)

    monkeypatch.setattr(_native, "native_operator", lambda device, name: record)
    for n in range(9, 17):
        a = torch.randn(513, n, n, dtype=torch.float64, device=device, generator=rng)
        a[1, :, 0] = 0
        a[2, :2] = 0
        a[3, -1] = 0
        a[4, :, 2] *= 1e-120
        a[4, :, -1] *= 1e120
        a[5, :, 1] = a[5, :, 0]
        a[-1, -1, -1] = torch.inf
        w = a.new_tensor(-0.25).expand(len(a))
        s = torch.randn(len(a), dtype=a.dtype, device=device, generator=rng)
        out = cofactors(a, w, s)
        assert calls[-1] == n and out[-1].isnan().all()
        assert out[1, :, 0].abs().max() > 0 and out[2].count_nonzero() == 0
        # Independent signed minors at both singular ranks, including the weak first column.
        i = torch.arange(n, device=device)
        keep = i.expand(n, n)[i[:, None] != i].view(n, n - 1)
        minors = a[:5, keep[:, None, :, None], keep[None, :, None, :]]
        sign, logs = torch.linalg.slogdet(minors)
        expected = sign * (-1.0) ** (i[:, None] + i) * w[0] * (logs - s[:5, None, None]).exp()
        torch.testing.assert_close(out[:5], expected, atol=1e-8, rtol=1e-10)
        with monkeypatch.context() as fallback:
            fallback.setattr(_native, "native_operator", lambda *_: None)
            ref = cofactors(a, w, s, num_warps=1)
        torch.testing.assert_close(out, ref, atol=0, rtol=0, equal_nan=True)
    assert calls == list(range(9, 17))
    a = torch.eye(9, device=device, dtype=torch.float64).repeat(2, 1, 1)
    w, s = a.new_ones(2), a.new_zeros(2)
    for invalid in (a.mT, a.float(), a[:, :8, :8].contiguous(), a.clone().requires_grad_()):
        with pytest.raises(RuntimeError):
            launch(invalid, w, s)
    with pytest.raises(RuntimeError, match="one weight"):
        launch(a, w[:1], s)


@pytest.mark.distributed
def test_two_shards_balance_spatial_work_and_restore_every_row(distributed_device, monkeypatch):
    from nqs_torch import wavefunction

    plan = wavefunction.SpatialOrder()
    monkeypatch.setattr(wavefunction, "use_balanced_spatial_split", lambda x: len(x) > 1)
    for n in (128, 129):
        # 64 spin arrangements have one common spatial occupation.
        ids = torch.arange(n, device=distributed_device)
        shift = torch.arange(7, device=ids.device)
        digits = (ids[:, None] >> shift) & 1
        x = torch.where(ids[:, None] < 64, 1 + digits, 3 * digits)
        codes = (x << (2 * shift)).sum(1)
        order = ids.roll(37)
        rows, inverse, phase = plan(codes[order], partitions=2)
        assert phase is None and torch.equal(rows[inverse], codes[order])
        counts = []
        for chunk in rows.tensor_split(2):
            z = chunk[:, None] >> (2 * shift)
            charge = (z & 1) + ((z >> 1) & 1)
            counts.append(len(torch.unique_consecutive(charge, dim=0)))
        assert abs(counts[0] - counts[1]) <= 1
        assert sum(counts) <= 1 + len(torch.unique((x & 1) + (x >> 1), dim=0))


def test_collection_shares_external_input_only_for_one_inference():
    from nqs_torch.models import StateCollection
    from nqs_torch.wavefunction import shared_log_values

    class External(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(weight, dtype=torch.float64))

        def forward(self, x):
            return self.weight * x.sum(1)

    computed = []

    @shared_log_values.register(External)
    def evaluate(model, x, *, cache):
        if External not in cache:
            computed.append(len(x))
            cache[External] = x.sum(1)
        return model.weight * cache[External]

    family = StateCollection([External(2), External(-3)])
    x = torch.arange(4096).reshape(1024, 4) % 3
    for batch in (x, x.flip(0)):
        expected = family(batch)
        with torch.no_grad():
            torch.testing.assert_close(family(batch), expected)
        for grad in torch.autograd.grad(expected.sum(), tuple(family.parameters())):
            assert grad == batch.sum()
    assert computed == [1024, 1024]


def test_nnbf_batch_products_and_factors_against_autograd():
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import NNBF
    from nqs_torch.wavefunction import linearize_log_wavefunction, log_derivative_factors

    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    torch.manual_seed(871)
    model = NNBF(space, hidden_sizes=(3,), complex_phase=True)
    x = space.index.unrank(torch.arange(6))
    params = tuple(model.parameters())
    u = torch.randn(len(x), dtype=torch.complex128)
    direction = torch.randn_like(flatten(params))
    layout = log_derivative_factors(model)
    assert layout is not None
    result = layout.evaluate(x, retain_products=False)
    assert result is not None
    factors, _ = result
    gradients = {}
    for (weight, biases), (activation, delta) in zip(layout.parameters, factors, strict=True):
        weighted = (torch.view_as_real(u)[:, :, None] * delta).sum(1)
        gradients[weight] = weighted.T @ activation
        for bias in biases:
            gradients[bias] = weighted.sum(0).reshape_as(bias)
    expected = torch.autograd.grad((u.conj() * model(x)).real.sum(), params)
    torch.testing.assert_close(tuple(gradients[p] for p in params), expected)
    model.orbitals.requires_grad_(False)
    model.extra = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    derivatives = LogDerivatives(model, x, chunk_size=len(x))
    jac = derivatives.jacobian()
    direction = direction[: derivatives.n_parameters]
    assert log_derivative_factors(model) is None
    assert linearize_log_wavefunction(model, x, memory_budget_bytes=1) is None
    products_result = linearize_log_wavefunction(model, x, memory_budget_bytes=1 << 20)
    assert products_result is not None
    products, size = products_result
    assert 0 < size <= 1 << 20
    assert products.jvp is not None and products.vjp is not None
    torch.testing.assert_close(products.jvp(direction), jac @ direction.to(jac.dtype))
    torch.testing.assert_close(products.vjp(u), (jac.mH @ u).real)
    model.requires_grad_(False)
    assert linearize_log_wavefunction(model, x, memory_budget_bytes=1 << 20) is None
    model.extra.requires_grad_(True)
    products_result = linearize_log_wavefunction(model, x, memory_budget_bytes=1 << 20)
    assert products_result is not None
    products, _ = products_result
    assert products.vjp is not None
    torch.testing.assert_close(products.vjp(u), torch.zeros_like(model.extra))


def test_registered_neighbor_logs_match_dense_rows_at_a_neighbor_node():
    import numpy as np

    from nqs_torch import HamiltonianDriver, local_energy

    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    matrix = np.array([[0.1, 2j, 1], [-2j, -1, 0.2j], [1, -0.2j, 0.3]])
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(driver.Q(), 3)]], [{"": np.eye(3), "A": matrix}]
    )
    h = driver.get_hamiltonian(driver.expr_builder().add_term("A", [0], 1).finalize())
    psi = torch.tensor([1j, 0, -0.4 + 0.2j], dtype=torch.complex128)

    class Wavefunction:
        def __call__(self, x):
            return psi[x[:, 0]].log()

    calls = []

    @prepare_neighbors.register(Wavefunction)
    def adapter(model, x, *, n_neighbors):
        centers = model(x)

        def evaluate(parent, y):
            calls.append(len(y))
            assert torch.all(x[parent] != y)
            return model(y)

        return PreparedNeighbors(centers, evaluate)

    x = torch.tensor([[0], [2], [0], [2]])
    result = local_energy(h, Wavefunction(), x, chunk_size=2)
    torch.testing.assert_close(result, (torch.as_tensor(matrix) @ psi)[x[:, 0]] / psi[x[:, 0]])
    assert len(calls) > 1 and max(calls) <= 2
