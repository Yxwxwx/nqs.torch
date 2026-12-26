import pytest
import torch

from nqs_torch.hamiltonian import Connections
from nqs_torch.sampler import fixed_node_step


class TwoSites:
    def connections(self, x):
        w = torch.ones(len(x), device=x.device, dtype=torch.float64)
        return Connections(w, torch.arange(len(x) + 1, device=x.device), 1 - x, w)


@pytest.mark.distributed
def test_fixed_node_signed_guide(distributed_device):
    x = torch.arange(8192, device=distributed_device).remainder(2)[:, None]
    w = torch.ones(len(x), device=x.device, dtype=torch.float64)

    def guide(x):
        return (
            torch.where(x[:, 0] == 0, w.new_tensor(1.0), w.new_tensor(-2.0))
            .to(torch.complex128)
            .log()
        )

    g = torch.Generator(device=x.device).manual_seed(402)
    initial = g.get_state()
    y, v, e = fixed_node_step(TwoSites(), guide, x, w, shift=3.0, generator=g)
    torch.testing.assert_close(e[::2], -w[::2])
    torch.testing.assert_close(e[1::2], 0.5 * w[1::2])
    torch.testing.assert_close(v, 3 - e)
    for j, p in enumerate((0.5, 0.2)):
        assert abs(float((y[j::2] != j).double().mean()) - p) < 0.04
    g.set_state(initial)
    assert torch.equal(fixed_node_step(TwoSites(), guide, x, w, shift=3.0, generator=g)[0], y)
    _, b, _ = fixed_node_step(TwoSites(), guide, x, w, shift=3.0, generator=g, branch=True)
    torch.testing.assert_close(b, 3.25 * w)

    def positive(x):
        return torch.zeros(len(x), device=x.device, dtype=torch.float64)

    z, m, _ = fixed_node_step(TwoSites(), positive, x, w, shift=3.0, generator=g)
    assert torch.equal(z, x) and torch.equal(m, w)
    with pytest.raises(ValueError, match="shift"):
        fixed_node_step(TwoSites(), positive, x, w, shift=1.0, generator=g)
