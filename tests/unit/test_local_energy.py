"""Exact and stochastic actions at nodes and memory boundaries."""

import numpy as np
import pytest
import torch

from nqs_torch import local_energy
from tests._fixtures.local_energy import one_site, rng


def test_complex_rows_repeats_chunks_and_updated_model():
    matrix = np.array([[1.7, 2j, 0.1], [-2j, 0, -0.2], [0.1, -0.2, 1.5]])
    h = one_site(matrix)

    class Model(torch.nn.Module):
        psi: torch.Tensor
        output: torch.Tensor

        def __init__(self):
            super().__init__()
            self.register_buffer("psi", torch.tensor([0.4j, -0.2 + 0.6j, 1 - 0.1j]))
            self.register_buffer("output", torch.empty((2, 2), dtype=torch.complex128))

        def forward(self, x):
            assert x.shape[0] <= 2
            logs = self.psi[x[:, 0]].log()
            # Repeated forwards may overwrite the same view, as with CUDA graph replay.
            view = self.output[: len(x), 1]
            view.copy_(logs.conj())
            return view.conj()

    x = torch.tensor([[2], [0], [2], [1]])
    model = Model()
    for execution in ("torch", "auto"):
        psi = model.psi.numpy().astype(np.complex128)
        oracle = (matrix @ psi / psi)[x[:, 0]]
        model.psi = model.psi.to(torch.complex128)
        np.testing.assert_allclose(
            local_energy(h, model, x, execution=execution, chunk_size=2), oracle, atol=1e-12
        )
        model.psi[1] = model.psi.new_tensor(0.75 - 0.19j)
    assert model.training
    assert local_energy(h, model, x[:0]).shape == (0,)

    mixed_psi = torch.tensor([1.0, 2.0, -1j], dtype=torch.complex128)

    def mixed_model(states):
        logs = mixed_psi[states[:, 0]].log()
        return logs if logs.imag.any() else logs.real

    expected = (matrix @ mixed_psi.numpy() / mixed_psi.numpy())[x[:, 0]]
    np.testing.assert_allclose(local_energy(h, mixed_model, x, chunk_size=2), expected, atol=1e-12)


def test_nodes_and_large_but_representable_weighted_ratio():
    h = one_site(np.array([[0, 1e-100, 3], [1e-100, 0, 0], [3, 0, 0]]))
    values = torch.tensor([-750.0, 0.0, -torch.inf], dtype=torch.float64)

    def model(x):
        return values[x[:, 0]]

    expected = torch.tensor(750.0 + np.log(1e-100), dtype=torch.float64).exp()
    torch.testing.assert_close(
        local_energy(h, model, torch.tensor([[0]]))[0], expected, rtol=1e-13, atol=0
    )
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        local_energy(h, model, torch.tensor([[0], [2], [1]]))


def test_pure_diagonal_with_complex_model():
    h = one_site(np.diag([1.1, -0.2]))

    def model(x):
        return x[:, 0].to(torch.complex128) * 2j

    torch.testing.assert_close(
        local_energy(h, model, torch.tensor([[1], [0], [1]])),
        torch.tensor([-0.2, 1.1, -0.2], dtype=torch.complex128),
    )


def test_memory_policy_keeps_explicit_caps_with_custom_complex_rows():
    from nqs_torch.memory import MemoryPolicy

    matrix = np.array([[1.5, 1j, -0.3], [-1j, -0.8, 0.2j], [-0.3, -0.2j, 0.4]])
    compiled = one_site(matrix)
    psi = torch.tensor([0.5 + 0.3j, 2j, -0.2 - 0.4j], dtype=torch.complex128)
    x = torch.tensor([[2], [0], [2], [1]])

    class Rows:
        dtype = compiled.dtype
        connections = staticmethod(compiled.connections)

    def model(x):
        assert len(x) <= 2
        return psi[x[:, 0]].log()

    with pytest.raises(ValueError, match="requires a MemoryPolicy"):
        local_energy(Rows(), model, x, chunk_size="auto")
    with pytest.raises(MemoryError):
        local_energy(Rows(), model, x, memory=MemoryPolicy(1))
    info = {}
    result = local_energy(
        Rows(),
        model,
        x,
        memory=MemoryPolicy(1 << 20),
        chunk_size=2,
        amplitude_cache_bytes=0,
        cache_info=info,
    )
    expected = (torch.from_numpy(matrix) @ psi / psi)[x[:, 0]]
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
    assert info["forward_chunk"] == 2 and info["cache_capacity_bytes"] == 0
    result = local_energy(
        compiled,
        model,
        x,
        memory=MemoryPolicy(1 << 20),
        chunk_size=2,
        amplitude_cache_bytes="auto",
        cache_info=info,
    )
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
    assert info["window_rows"] > info["row_chunk"]


def test_nnbf_partial_cancellation_and_node():
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import NNBF

    basis = [Q(n, groups=("U1Fermi",)) for n in (0, 1)]
    space = Space([basis] * 2, sector={0: 1})
    base = np.array([[[1.0], [1.0]], [[-(1 - 1e-8)], [1.0]]])
    model = NNBF(space, hidden_sizes=(), n_determinants=2)
    assert model.backflow is not None
    with torch.no_grad():
        model.orbitals.copy_(torch.from_numpy(base))
        model.backflow.weight.zero_()
        model.backflow.bias.zero_()
    x = torch.eye(2, dtype=torch.int64)
    with torch.no_grad():
        psi = model(x).exp()
    torch.testing.assert_close(
        psi[0] / psi[1],
        torch.tensor((1 + base[1, 0, 0]) / 2, dtype=psi.dtype),
        rtol=1e-9,
        atol=1e-15,
    )
    with torch.no_grad():
        model.orbitals[1, 0, 0] = -1
        assert model(x)[0].real == -torch.inf


def test_action_weak_sum_overflow_and_nodal_gradient():
    from nqs_torch.local_energy import apply_operator

    h = one_site(np.array([[1, 1.2e308, 1.1e308], [1.2e308, 0, 0], [1.1e308, 0, 0]]))
    x = torch.zeros((4, 1), dtype=torch.int64)

    class NodalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, y):
            return torch.where(y[:, 0] == 0, -torch.inf, self.gain - 710)

        def amplitude(self, y, *, log_scale):
            return (self(y) - log_scale).exp()

    model = NodalModel()
    expected = x.new_full((len(x),), 2.3 * np.exp(np.log(1e308) - 710), dtype=torch.float64)
    options = {"threshold": 1.6e308, "n_draws": 3}
    action = apply_operator(h, model, x, method="semistochastic", generator=rng(), **options)
    torch.testing.assert_close(action, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(torch.autograd.grad(action.sum(), model.gain)[0], expected.sum())
    with torch.no_grad():
        sampled = apply_operator(h, model, x, method="semistochastic", generator=rng(), **options)
        torch.testing.assert_close(sampled, action, rtol=1e-12, atol=0)
        with pytest.raises(ValueError, match="weak tail"):
            apply_operator(h, model, x, method="semistochastic", threshold=1.6e308, n_draws=0)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            apply_operator(h, model, x, method="semistochastic", threshold=np.nan)


@pytest.mark.parametrize("invalid", [1, 0])
def test_adaptive_draws_rejects_integer_flags(invalid):
    from nqs_torch.objective import NES

    with pytest.raises(TypeError, match="bool"):
        NES(born_estimator="marginal", adaptive_draws=invalid)
