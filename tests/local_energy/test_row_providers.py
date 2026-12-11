"""Exercise ordinary, registered and packed Hamiltonian rows with the same Ansatz."""

import pytest
import torch

from nqs_torch import local_energy
from nqs_torch.hamiltonian import (
    Connections,
    PackedConnections,
    PackedRows,
    PreparedRows,
    prepare_rows,
)
from nqs_torch.local_energy import apply_operator

devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])


class Operator:
    dtype = torch.float64

    def __init__(self):
        self.calls = []

    def connections(self, x):
        self.calls.append("connections")
        diagonal, offsets, codes, weights = self.row_data(x)
        return Connections(diagonal, offsets, (codes ^ 1)[:, None], weights)

    @staticmethod
    def row_data(x):
        codes = x[:, 0]
        diagonal = codes.to(torch.float64) * 0.4
        offsets = torch.arange(len(codes) + 1, device=x.device)
        weights = torch.where(codes < 2, -0.5, 0.3).to(torch.float64)
        return diagonal, offsets, codes, weights


@devices
def test_custom_connections_use_the_shared_compact_reduction(device, monkeypatch):
    if device == "cpu":
        from nqs_torch.local_energy import _api as reduction

        name = "_reduce_cpu"
    else:
        pytest.importorskip("triton")
        from nqs_torch._kernels.triton.local_energy import reduce as reduction

        name = "reduce_rows"
    fast = getattr(reduction, name)
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["validate"])
        return fast(*args, **kwargs)

    monkeypatch.setattr(reduction, name, record)
    h = Operator()
    x = torch.tensor([[2], [0], [1], [0], [3]], device=device)
    logpsi = torch.tensor([0.2j, 0.1 + 0.4j, -0.4j, 0.3], device=device, dtype=torch.complex128)

    def model(y):
        return logpsi[y[:, 0]]

    diag, _, c, w = h.row_data(x)
    expected = diag + w * (logpsi[c ^ 1] - logpsi[c]).exp()
    torch.testing.assert_close(local_energy(h, model, x, chunk_size=2), expected)
    assert calls == [True, True, True]
    torch.testing.assert_close(local_energy(h, model, x, execution="torch"), expected)
    assert calls == [True, True, True]


@devices
def test_registered_packed_rows_and_portable_fallback(device):
    class External(Operator):
        pass

    @prepare_rows.register(External)
    def adapter(h, *, device, execution):
        assert execution == "auto"
        h.calls.append("prepare")

        def evaluate(x):
            assert x.device == device
            h.calls.append("packed")
            diagonal, offsets, codes, weights = h.row_data(x)
            return PackedRows(codes, PackedConnections(diagonal, offsets, codes ^ 1, weights), 2)

        return PreparedRows(evaluate, capacity=1)

    x = torch.tensor([[2], [2], [0], [1], [3]], device=device)
    h = External()

    def model(y):
        return y[:, 0] * torch.tensor(0.2j, device=device, dtype=torch.complex128)

    expected = local_energy(h, model, x, execution="torch", chunk_size=2)
    assert h.calls == ["connections"] * 3
    for method in ("exact", "semistochastic"):
        h.calls.clear()
        torch.testing.assert_close(
            local_energy(h, model, x, chunk_size=2, method=method, threshold=0.7, n_draws=8),
            expected,
        )
        assert h.calls == ["prepare", "packed", "packed", "packed"]

    h.calls.clear()
    with torch.no_grad():
        psi = model(x).exp()
        torch.testing.assert_close(apply_operator(h, model, x, chunk_size=2), expected * psi)
        rngs = [torch.Generator(device=device).manual_seed(401) for _ in range(2)]
        for execution, rng in zip(("auto", "torch"), rngs, strict=True):
            result = apply_operator(
                h,
                model,
                x,
                chunk_size=2,
                method="semistochastic",
                threshold=0.7,
                n_draws=8,
                generator=rng,
                execution=execution,
            )
            torch.testing.assert_close(result, expected * psi)
        assert torch.equal(rngs[0].get_state(), rngs[1].get_state())
    assert "packed" in h.calls and "connections" in h.calls


@devices
def test_prepared_row_capacity_and_offsets_are_checked(device):
    if device == "cuda":
        pytest.importorskip("triton")

    class Custom(Operator):
        def __init__(self, bad_offsets):
            self.bad_offsets = bad_offsets

        def prepare_rows(self, *, execution, device):
            def evaluate(x):
                diagonal, offsets, codes, weights = self.row_data(x)
                if self.bad_offsets:
                    offsets[0] = -1
                    return Connections(diagonal, offsets, (codes ^ 1)[:, None], weights)
                targets = torch.stack((codes ^ 1, codes ^ 2), dim=1).reshape(-1, 1)
                return Connections(diagonal, 2 * offsets, targets, weights.repeat_interleave(2))

            return PreparedRows(evaluate, capacity=1)

    x = torch.tensor([[0], [1], [2]], device=device)

    def model(y):
        return y[:, 0].to(torch.float64)

    with pytest.raises(ValueError, match="capacity"):
        local_energy(Custom(False), model, x)
    with pytest.raises(ValueError, match="offsets"):
        local_energy(Custom(True), model, x)
