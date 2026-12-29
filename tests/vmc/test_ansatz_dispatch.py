"""Optional operations on third-party models and partially prepared derivatives."""

import pytest
import torch

from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.wavefunction import LogLinearization, PreparedNeighbors, prepare_neighbors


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


def test_registration_inherits_declines_and_propagates_errors():
    class External:
        def prepare_neighbors(self, x, *, n_neighbors):
            return x, self

    class Derived(External):
        pass

    model = Derived()
    x = torch.arange(2)
    assert isinstance(prepare_neighbors(model, x, n_neighbors=2), PreparedNeighbors)

    class Proxy:
        def __getattr__(self, name):
            return getattr(model, name)

    assert prepare_neighbors(Proxy(), x, n_neighbors=2) is None

    @prepare_neighbors.register(External)
    def adapter(model, x, *, n_neighbors):
        if n_neighbors == 0:
            return None
        raise TypeError("adapter failure")

    assert prepare_neighbors(model, x, n_neighbors=0) is None
    with pytest.raises(TypeError, match="adapter failure"):
        prepare_neighbors(model, x, n_neighbors=2)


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


def test_frozen_column_probe_rescales_an_opted_in_signed_batch_only():
    from nqs_torch._precision.failure import NumericalValueError
    from nqs_torch._wavefunction import frozen_family, global_column_scales
    from nqs_torch.distributed import SampleParallel
    from nqs_torch.models.multistate import as_multistate
    from nqs_torch.wavefunction import reusable_signed_logs

    class Signed(torch.nn.Module):
        logs: torch.Tensor
        n_states = 2

        def forward(self, x):
            return self.logs[x[:, 0]]

        def amplitude(self, x, *, log_scale):
            raise AssertionError("unexpected second forward")

    @reusable_signed_logs.register(Signed)
    def reusable(model):
        return True

    model = Signed()
    values = torch.tensor([[880.0, -910.0], [-torch.inf, -911.0]], dtype=torch.float64)
    model.logs = torch.complex(values, values.new_tensor([[torch.pi, 0], [0, -torch.pi]]))
    x = torch.tensor([[0], [1]])

    def probe(chunk):
        return global_column_scales(model, x, chunk, SampleParallel())

    assert probe(2)[1] is None
    with torch.no_grad():
        assert probe(1)[1] is None
        with model.register_forward_hook(lambda *_: None):
            assert probe(2)[1] is None
        scales, logs = probe(2)
        assert logs is not None
        wrapped = as_multistate(model)
        _, forwarded = global_column_scales(wrapped, x, 2, SampleParallel())
        torch.testing.assert_close(forwarded, logs)
        torch.testing.assert_close(scales, values[0])
        actual = frozen_family(model, x, scales, 2, logs)
        torch.testing.assert_close(actual, values.new_tensor([[-1, 1], [0, -0.36787944117144233]]))
        model.logs.imag[0, 1] = 0.2
        with pytest.raises(NumericalValueError, match="invalid signed phase"):
            probe(2)


def test_automatic_multihead_wrapper_preserves_external_row_operations():
    from nqs_torch.models.multistate import SharedBackboneStates, as_multistate
    from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order, shared_log_values

    class External(torch.nn.Module):
        n_states = 2

        def forward(self, x):
            return x[:, :2].double()

    @packed_spatial_order.register(External)
    def order(model):
        return SpatialOrder()

    @shared_log_values.register(External)
    def read(model, x, *, cache):
        return cache[External]

    class Mixed(SharedBackboneStates):
        def forward(self, x):
            return super().forward(x).flip(1)

    model = External()
    family = as_multistate(model)
    x = torch.arange(15).reshape(5, 3) % 3
    cache: dict[object, object] = {External: family(x)}
    assert shared_log_values(family, x, cache=cache) is None
    with torch.no_grad():
        assert packed_spatial_order(family) == SpatialOrder()
        assert shared_log_values(family, x, cache=cache) is cache[External]
        with model.register_forward_hook(lambda *_: None):
            assert packed_spatial_order(family) is None
            assert shared_log_values(family, x, cache=cache) is None
        mixed = Mixed(model, n_states=2)
        assert packed_spatial_order(mixed) is None
        assert shared_log_values(mixed, x, cache=cache) is None
        with pytest.raises(ValueError, match="multi-state"):
            shared_log_values(family, x, cache={External: x.float()})


def test_partial_linearization_with_frozen_parameter():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
            self.offset = torch.nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, x):
            return self.scale * x[:, 0] * (1 + 2j) + self.offset

        def linearize_log_wavefunction(self, x, *, memory_budget_bytes):
            if x[0, 0] > 1:
                return None
            return LogLinearization(jvp=lambda d: d * x[:, 0] * (1 + 2j)), 0

    x = torch.arange(4)[:, None]
    model = Model()
    derivatives = LogDerivatives(model, x, chunk_size=2)
    derivatives.prepare(32)
    direction = torch.tensor([0.3], dtype=torch.float64)
    u = torch.tensor([1j, 1, -1j, 4j], dtype=torch.complex128)
    torch.testing.assert_close(derivatives.jvp(direction), direction * x[:, 0] * (1 + 2j))
    expected = torch.autograd.grad((u.conj() * model(x)).real.sum(), model.scale)
    torch.testing.assert_close(flatten(derivatives.adjoint(u)), expected[0])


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
