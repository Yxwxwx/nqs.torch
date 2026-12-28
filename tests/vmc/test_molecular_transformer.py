"""Small physical sectors with normalized complex autoregressive wavefunctions."""

import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import MLPPhase, Transformer
from nqs_torch.sampler import AutoregressiveSampler


def orbitals(length, n, m, *, pg=None):
    sites = [(Q(), Q(1, 1, i % 2), Q(1, -1, i % 2), Q(2, 0, 0)) for i in range(length)]
    sector = {0: n, 1: m}
    if pg is not None:
        sector[2] = pg
    return Space(sites, sector)


def test_four_state_decoder():
    torch.manual_seed(109)
    space = orbitals(4, 4, 0, pg=0)
    x = space.index.unrank(torch.arange(space.index.dimension))
    phase = MLPPhase(space.dims, hidden_sizes=(12,) * 4, activation="relu")
    model = Transformer(
        space, d_model=8, n_heads=4, n_layers=2, dim_feedforward=32, phase_model=phase
    )
    logs = model(x)
    torch.testing.assert_close(logs.exp().abs().square().sum(), logs.real.new_ones(()))
    h = torch.nn.functional.one_hot(x, 4).flatten(1).double()
    for layer in phase.hidden_layers:
        h = (h @ layer.weight.T + layer.bias).relu()
    torch.testing.assert_close(logs.imag, phase.output_layer(h).flatten())
    assert phase.checkpoint_identity()["activation"] == "relu"
    torch.testing.assert_close(
        torch.autograd.grad(logs.imag.sum(), phase.output_layer.weight)[0], h.sum(0, keepdim=True)
    )
    joint = torch.zeros_like(logs.real)
    for site in range(x.shape[1]):
        probs = model.conditional_log_probs(x[:, :site], site=site).exp()
        same = (x[:, None, :site] == x[None, :, :site]).all(-1)
        expected = same.double() @ (
            logs.real.mul(2).exp()[:, None] * torch.nn.functional.one_hot(x[:, site], 4)
        )
        torch.testing.assert_close(
            probs, expected / expected.sum(1, keepdim=True), atol=1e-13, rtol=1e-12
        )
        joint += probs.gather(1, x[:, site : site + 1]).flatten().log()
    torch.testing.assert_close(joint, 2 * logs.real)
    for method, traversal in (("iid", "auto"), ("tree", "bfs"), ("tree", "dfs"), ("tree", "auto")):
        sampler = AutoregressiveSampler(space, method=method, traversal=traversal, validate=True)
        batch, _ = sampler.sample(
            model, generator=torch.Generator().manual_seed(893), n_samples=256
        )
        assert space.contains(batch.configurations).all()
        torch.testing.assert_close(batch.log_psi, model(batch.configurations))
