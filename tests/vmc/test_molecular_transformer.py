"""Small physical sectors with normalized complex autoregressive wavefunctions."""

import pytest
import torch

from nqs_torch.gradient._amplitude import (
    RealParameterLayout,
    parameter_jvp_functional,
    parameter_vjp_from_output,
)
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import MLPPhase, SpinAdaptedTransformer, Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.wavefunction import conditional_log_probs, packed_spatial_order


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
        assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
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


def spin_model(space, spin=0, **kwargs):
    return SpinAdaptedTransformer(space, two_s=spin, d_model=8, n_layers=1, tail_hidden=8, **kwargs)


def test_coupled_spin_and_sampling():
    torch.manual_seed(119)
    for length, n, s, m, pg in [
        (4, 4, 0, 0, None),
        (4, 4, 2, 0, 0),
        (4, 4, 2, 2, None),
        (3, 3, 1, -1, 1),
        (2, 4, 0, 0, None),
    ]:
        space = orbitals(length, n, m, pg=pg)
        model = spin_model(space, s)
        assert conditional_log_probs.resolve(model) is None
        order = packed_spatial_order(model)
        assert order is not None and order.flip_parity is None
        x = space.index.unrank(torch.arange(space.index.dimension))
        v = model.amplitude(x)
        torch.testing.assert_close(v.norm(), v.real.new_ones(()), rtol=0, atol=1e-12)
        torch.testing.assert_close(v, model(x).exp(), rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(model(x[:0]).exp(), v[:0])
        # Interleaved Fock ordering makes S+ a sum of beta-to-alpha substitutions.
        rows, sites = torch.where(x == 2)
        raised = x[rows]
        raised[torch.arange(len(rows)), sites] = 1
        target, inverse = raised.unique(dim=0, return_inverse=True)
        plus = v.new_zeros((len(target), len(x)))
        plus[inverse, rows] = 1
        torch.testing.assert_close(
            plus.mH @ (plus @ v), (s * (s + 2) - m * (m + 2)) * v / 4, rtol=0, atol=2e-12
        )
        if s > abs(m):
            assert (v[((x == 1) | (x == 2)).sum(1) < s] == 0).all()
        for method in ("iid", "tree"):
            sampler = AutoregressiveSampler(space, method=method, validate=True)
            batch, _ = sampler.sample(
                model, n_samples=4096, generator=torch.Generator().manual_seed(327)
            )
            p = v.abs().square()
            ids = (x[:, None] == batch.configurations).all(-1)
            freq = ids.double() @ batch.normalized_weights()
            assert ((freq - p).abs() <= 6 * (p * (1 - p) / 4096).sqrt() + 2 / 4096).all()
            assert not freq[p == 0].any()
        for k in model.paths:
            first, rows_k, cols = model._blocks[k].tolist()
            c = model._coupling[first : first + rows_k, :cols]
            torch.testing.assert_close(c.T @ c, torch.eye(cols, dtype=c.dtype), atol=2e-13, rtol=0)


def test_spin_amplitude_derivatives_and_nodes():
    torch.manual_seed(630)
    space = orbitals(4, 4, 0)
    model = spin_model(space)
    x = space.index.unrank(torch.arange(space.index.dimension)).repeat(2, 1)
    layout = RealParameterLayout(model)
    v = torch.randn(layout.n_parameters, dtype=torch.float64)
    v /= v.norm()
    cot = torch.randn(len(x), dtype=torch.complex128)

    def evaluate(mod):
        assert isinstance(mod, SpinAdaptedTransformer)
        return mod.amplitude(x)

    d = parameter_jvp_functional(evaluate, layout, v)
    adj = parameter_vjp_from_output(model.amplitude(x), layout, cot)
    torch.testing.assert_close(d.vdot(cot).real, v @ adj, rtol=1e-10, atol=2e-12)
    assert all(t.norm() > 0 for t in layout.unflatten(adj))

    def shifted(h):
        weights = {
            name: p + h * dp
            for name, p, dp in zip(
                layout.names, layout.parameters, layout.unflatten(v), strict=True
            )
        }
        return torch.func.functional_call(model, weights, x).exp()

    torch.testing.assert_close(d, (shifted(1e-5) - shifted(-1e-5)) / 2e-5, atol=1e-9, rtol=1e-6)
    # The second singlet path has zero coefficient on alpha-alpha-beta-beta.
    layer = model.tail[-1]
    assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(layer.bias.new_tensor([0.0, 0.0, 1.0, 0.0]))
    node = torch.tensor([[1, 1, 2, 2]])
    raw = model.amplitude(node)
    assert raw.item() == 0 and model(node).real.isneginf().all()
    assert torch.autograd.grad(raw.real.sum(), layer.bias)[0][0].abs() > 1e-5
    with torch.no_grad():
        layer.bias.zero_()
    with pytest.raises(ValueError, match="norm"):
        model(node)
    with pytest.raises(MemoryError, match="coupled spin"):
        spin_model(orbitals(20, 20, 0), memory_budget_bytes=1 << 20)
    with pytest.raises(ValueError, match="two_s"):
        spin_model(space, 1)
