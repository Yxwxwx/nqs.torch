"""Integer-grid checks for correlated weak-edge draws."""

import pytest
import torch

from nqs_torch.hamiltonian import Connections
from nqs_torch.hamiltonian._proposal import RNG_STEPS
from nqs_torch.local_energy._sampling import row_events


@pytest.mark.distributed
def test_all_circular_shifts(distributed_device):
    if distributed_device.type != "cuda":
        pytest.skip("Triton")
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    # Enumerate the product of two independent shifts. A single second shift
    # shared by all tiles suffices for the marginal of every single edge.
    g = 32
    t = torch.arange(g, device=distributed_device)
    base = torch.cartesian_prod(t, t)
    row = torch.zeros(2053, device=t.device, dtype=torch.complex128)
    row[[0, 4, 1025, 1901, 2048, 2049, 2051]] = row.new_tensor(
        [0.125, 0.25j, -0.03, -0.14j, 0.1875, -0.23, 1.25j]
    )
    rows = row.expand(len(base), -1).contiguous()
    for m in (1, 5, 8):
        levels = base[:, :, None].expand(-1, -1, m).contiguous()
        _, ids, values, logs, _ = sample_rows(rows, 1.0, m, None, g, levels=levels, systematic=True)
        recovered = torch.zeros_like(rows).flatten().scatter_add_(0, ids, values * logs.exp())
        torch.testing.assert_close(recovered.view_as(rows).mean(0), row, rtol=1e-12, atol=1e-12)


@pytest.mark.distributed
def test_randomized_grid_order(distributed_device):
    device = distributed_device
    if device.type != "cuda":
        pytest.skip("Triton")
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    # Two equal masses at both levels. The integer scheme assigns rounding
    # remainder to the first maximum, five extra ticks for two valid slots.
    g = RNG_STEPS
    split = g // 2 + 5
    values = torch.zeros((41, 1026), dtype=torch.float64, device=device)
    values[:, [0, 1, 1024, 1025]] = 0.125
    for m in (7, 32, 257):
        rng = torch.Generator(device=device).manual_seed(143)
        levels = torch.randint(g, (len(values), 2, m), generator=rng, device=device)
        next_state = rng.get_state()
        rng.manual_seed(143)
        _, ids, _, _, _ = sample_rows(values, 1.0, m, rng, g, systematic=True)
        assert torch.equal(next_state, rng.get_state())
        first = (levels[:, 0, :1] + torch.arange(m, device=device) * (g // m)) % g
        tile = (first >= split).long()
        n = tile.sum(-1, keepdim=True)
        count = torch.where(tile == 1, n, m - n)
        order = first.argsort().argsort() - tile * (m - n)
        second = (
            levels[:, 1].gather(1, tile) + order * torch.div(g, count, rounding_mode="floor")
        ) % g
        expected = tile * 1024 + (second >= split).long()
        torch.testing.assert_close(
            ids.long().view_as(expected) % values.shape[1], expected, atol=0, rtol=0
        )


@pytest.mark.distributed
def test_systematic_portable(distributed_device):
    device = distributed_device
    g = torch.Generator(device=device).manual_seed(42)
    x = torch.arange(8, device=device)
    v = torch.full((8,), 0.125, device=device, dtype=torch.float64)
    row = Connections(v[:1], x.new_tensor([0, 8]), x[:, None], v)
    _, _, sample = row_events(row, 1.0, 8, g, systematic=True)
    torch.testing.assert_close(sample.states[:, 0].sort().values, x)
    torch.testing.assert_close(sample.values * (-sample.log_probability).exp(), torch.ones_like(v))
    after = g.get_state()
    g.manual_seed(42)
    row_events(row, 1.0, 8, g)
    assert torch.equal(g.get_state(), after)
