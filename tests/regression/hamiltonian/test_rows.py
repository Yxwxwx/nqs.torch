"""Test Hamiltonian matrix rows and conventions with independent small-matrix oracles."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, Q
from tests._fixtures.hamiltonian import _spin_model


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_packed_hopping_uses_local_matrices(device):
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1")
    d.initialize_system(3, target=d.Q(3, 1))
    basis = [(d.Q(n, m), 1) for n, m in ((0, 0), (1, 1), (1, -1), (2, 0))]
    up, down = np.zeros((4, 4)), np.zeros((4, 4))
    up[1, 0] = up[3, 2] = down[2, 0] = 1
    down[3, 1] = -1
    # The same name means different spins at sites 0 and 2.
    ops = {"": np.eye(4), "p": up, "q": up.T, "r": down, "s": down.T}
    reversed_spins = {"": np.eye(4), "p": down, "q": down.T, "r": up, "s": up.T}
    d.ghamil = d.get_custom_hamiltonian([basis] * 3, [ops, ops, reversed_spins])
    b = d.expr_builder().add_const(0.125)
    b.add_term("ps", [0, 2], 0.75).add_term("qr", [0, 2], -0.75)
    b.add_term("rq", [0, 2], -1.5).add_term("sp", [0, 2], 1.5)
    b.add_term("pqrs", [i for i in range(3) for _ in range(4)], 2.25)
    h = d.get_hamiltonian(b.finalize(fermionic_ops="pqrs"))
    states = h.index.unrank(torch.arange(h.index.dimension))
    reference = h.reference_connections(states)
    x = states.to(device)
    assert h._hubbard is not None
    actual = h.connections(x)

    # Compare full bra rows, allowing a different order of emitted neighbors.
    def dense(rows):
        result = torch.diag(rows.diagonal.cpu())
        bra = torch.arange(len(x)).repeat_interleave(rows.row_offsets.cpu().diff())
        result[bra, h.index.rank(rows.states.cpu())] = rows.values.cpu()
        return result

    torch.testing.assert_close(dense(actual), dense(reference), rtol=0, atol=0)
    if device == "cuda":
        bits = torch.stack((x & 1, x >> 1), dim=-1).flatten(1).byte()
        result = h.padded_fermion_connections(bits)
        if torch.cuda.device_count() > 1:
            other = (x.get_device() + 1) % torch.cuda.device_count()
            with torch.cuda.device(other):
                legal = h.space.contains(x)
                compact = h.connections(x)
                padded = h.padded_fermion_connections(bits)
                assert torch.cuda.current_device() == other
            assert legal.all()
            torch.testing.assert_close(compact, actual, rtol=0, atol=0)
            torch.testing.assert_close(padded, result, rtol=0, atol=0)
        assert len(result) == 3
        y, values, offsets = result
        target = (y[:, ::2] + 2 * y[:, 1::2]).cpu()
        bra = torch.arange(len(x)).repeat_interleave(offsets.cpu().diff())
        rebuilt = torch.zeros_like(dense(reference))
        rebuilt.index_put_((bra, h.index.rank(target)), values.cpu(), accumulate=True)
        torch.testing.assert_close(rebuilt, dense(reference), rtol=0, atol=0)
    # An unpaired directed hopping cannot use a symmetric flip table.
    b.add_term("ps", [0, 2], 1)
    assert d.get_hamiltonian(b.finalize(fermionic_ops="pqrs"))._hubbard is None


def test_100_sites_local_only(monkeypatch):
    h = _spin_model(100, [(j, j + 1) for j in range(99)], Q(0, 0, 0))
    x = torch.tensor([[1, 0] * 50, [0, 1] * 50, [0] * 50 + [1] * 50])
    assert "index" not in vars(h.space)

    def forbidden_index(_):
        pytest.fail("a local row query requested the full sector index")

    with monkeypatch.context() as patch:
        patch.setattr(type(h.space), "index", property(forbidden_index))
        rows = h.connections(x)
        assert rows.row_offsets.tolist() == [0, 99, 198, 199]
        assert rows.diagonal.tolist() == [-24.75, -24.75, 24.25]
    with pytest.raises(MemoryError, match="int64"):
        h.diagonalize()
