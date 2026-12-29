"""Optional operations on third-party models and partially prepared derivatives."""

import pytest
import torch

from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.wavefunction import LogLinearization, PreparedNeighbors, prepare_neighbors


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

        rows = x.repeat(205, 1)
        columns = as_multistate([family.state_view(0), family.state_view(1)])
        torch.testing.assert_close(shared_log_values(columns, rows, cache=None), model(rows))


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
    with pytest.raises(ValueError, match="chunk_size"):
        LogDerivatives(model, x, chunk_size=-1)
    with pytest.raises(ValueError, match="trainable"):
        LogDerivatives(torch.nn.Identity(), x, chunk_size=2)
    derivatives = LogDerivatives(model, x, chunk_size=2)
    derivatives.prepare(32)
    direction = torch.tensor([0.3], dtype=torch.float64)
    u = torch.tensor([1j, 1, -1j, 4j], dtype=torch.complex128)
    torch.testing.assert_close(derivatives.jvp(direction), direction * x[:, 0] * (1 + 2j))
    expected = torch.autograd.grad((u.conj() * model(x)).real.sum(), model.scale)
    torch.testing.assert_close(flatten(derivatives.adjoint(u)), expected[0])
    with pytest.raises(ValueError, match="direction"):
        derivatives.jvp(direction.repeat(2))
    with pytest.raises(ValueError, match="cotangent"):
        derivatives.adjoint(torch.cat([u, u[:1]]))
