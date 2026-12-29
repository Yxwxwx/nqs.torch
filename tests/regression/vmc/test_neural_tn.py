"""Use quimb and the unlowered symmray algebra as independent contraction oracles."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch._quimb import _graded
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NeuralTensorNetwork
from nqs_torch.wavefunction import conditional_log_probs, prepare_neighbors


def test_configuration_dependent_mps_and_nodes():
    qtn = pytest.importorskip("quimb.tensor")
    graph = qtn.MPS_rand_state(4, 3, dtype="complex128", seed=137)
    space = Space([(Q(), Q())] * 4)

    class Shift(nn.Module):
        def forward(self, x):
            return tuple(
                (1j * x[:, i, None]).to(torch.complex128).expand(-1, a.size) * 0.03
                for i, a in enumerate(graph.arrays)
            )

    model = NeuralTensorNetwork(space, graph, site_inds=graph.site_inds, correction=Shift())
    x = space.index.unrank(torch.arange(16))
    expected = []
    for row in x.tolist():
        changed = graph.copy()
        for i, t in enumerate(changed):
            t.modify(data=t.data + 0.03j * row[i])
        expected.append(changed.to_dense().reshape(-1)[len(expected)])
    assert conditional_log_probs.resolve(model) is None
    assert prepare_neighbors.resolve(model) is None
    torch.testing.assert_close(model(x).exp(), torch.from_numpy(np.array(expected)))
    with pytest.raises(MemoryError):
        NeuralTensorNetwork(space, graph, site_inds=graph.site_inds, memory_budget_bytes=128)(x)


def check_fermions(device):
    sr = pytest.importorskip("symmray")
    pytest.importorskip("quimb.tensor")
    torch.manual_seed(8)
    graph = sr.PEPS_fermionic_rand("Z2", 2, 2, 4, phys_dim=4, duals="random", seed=24)
    groups = ("U1Fermi", "U1")
    local = [Q(*a, groups=groups) for a in ((0, 0), (1, 1), (1, -1), (2, 0))]
    space = Space([local] * 4, target=Q(4, 0, groups=groups))
    x = space.index.unrank(torch.arange(36, device=device))
    inds = tuple(reversed(graph.site_inds))
    basis = []
    for name in inds:
        t = next(t for t in graph if name in t.inds)
        ix = t.data.indices[t.inds.index(name)]
        basis.append(
            [
                (ix.linearmap.index(k), -1 if i == 3 else 1)
                for i, k in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))
            ]
        )

    def build():
        return NeuralTensorNetwork(
            space, graph, site_inds=inds, site_basis=basis, hidden_size=4, device=device
        )

    model = build()
    boundary = NeuralTensorNetwork(
        space, graph, site_inds=inds, site_basis=basis, hidden_size=4, device=device, boundary_chi=4
    )
    boundary.correction.load_state_dict(model.correction.state_dict())
    torch.testing.assert_close(boundary(x).exp(), model(x).exp())
    with patch.object(_graded, "graded_plan", return_value=None):
        ref = build()
    ref.load_state_dict(model.state_dict())
    v = model.amplitude(x, log_scale=0.0)
    u = ref.amplitude(x, log_scale=0.0)
    torch.testing.assert_close(v, u, atol=2e-11, rtol=2e-11)
    torch.testing.assert_close(torch.vmap(lambda row: model(row[None])[0])(x).exp(), u)
    dv = torch.autograd.grad(v.real.sum(), tuple(model.parameters()))
    du = torch.autograd.grad(u.real.sum(), tuple(ref.parameters()))
    for a, b in zip(dv, du, strict=True):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)


def test_graded_peps_batched_signs_and_force():
    check_fermions("cpu")


@pytest.mark.gpu
def test_graded_peps_cuda():
    check_fermions("cuda")


def check_cut(device):
    qtn = pytest.importorskip("quimb.tensor")
    graph = qtn.PEPS.rand(3, 4, bond_dim=3, phys_dim=2, dtype="complex128", seed=16)
    space = Space([(Q(), Q())] * 12)
    torch.manual_seed(52)
    x = torch.randint(2, (8, 12), device=device)

    def build(chi):
        return NeuralTensorNetwork(
            space, graph, site_inds=graph.site_inds, device=device, boundary_chi=chi
        )

    full = build(None)
    high = build(4)
    low = build(2)
    for model in (high, low):
        model.correction.load_state_dict(full.correction.state_dict())
    torch.testing.assert_close(high(x).exp(), full(x).exp(), rtol=2e-10, atol=2e-11)
    assert high.boundary_error(x).max() < 1e-12
    assert (low.boundary_error(x) > 0).any()
    with pytest.raises(ValueError, match="topology"):
        high.load_state_dict(low.state_dict())
    bias = low.get_parameter("correction.heads.0.bias")
    direction = torch.randn_like(bias)

    def amplitude():
        return low.amplitude(x, log_scale=0).real.sum()

    (grad,) = torch.autograd.grad(amplitude(), bias)
    with torch.no_grad():
        initial = bias.clone()
        bias.copy_(initial + direction * 1e-6)
        plus = amplitude()
        bias.copy_(initial - direction * 1e-6)
        minus = amplitude()
    torch.testing.assert_close(
        (direction * grad).sum(), (plus - minus) / 2e-6, rtol=2e-6, atol=1e-8
    )


def test_peps_boundary_projector():
    check_cut("cpu")


@pytest.mark.gpu
def test_peps_boundary_projector_cuda():
    check_cut("cuda")


def test_exchange_probabilities_and_large_sector():
    from nqs_torch.sampler import MetropolisSampler
    from nqs_torch.sampler.rules import FermionExchangeRule

    groups = ("U1Fermi", "U1")
    local = [Q(*a, groups=groups) for a in ((0, 0), (1, 1), (1, -1), (2, 0))]
    space = Space([local] * 36, target=Q(36, 0, groups=groups))
    generator = torch.Generator().manual_seed(22)
    rule = FermionExchangeRule(0, 1)
    x = torch.cartesian_prod(torch.arange(4), torch.arange(4)).repeat_interleave(8, dim=0)
    with patch("torch.randint", return_value=torch.arange(8).repeat(16)):
        y, ratio = rule(space, x, generator=generator)
    counts = torch.bincount(4 * y[:, 0] + y[:, 1], minlength=16)
    assert ratio is None and (counts == 8).all()
    transition = nn.functional.one_hot(4 * y[:, 0] + y[:, 1], 16).view(16, 8, 16).sum(1)
    assert torch.equal(transition, transition.T)
    assert transition[3, [3, 6, 9, 12]].tolist() == [1, 2, 2, 3]
    sampler = MetropolisSampler(
        space, rule=(rule, FermionExchangeRule(1, 2)), n_chains=8, n_discard=1
    )
    with patch.object(Space, "index", None):
        batch, _ = sampler.sample(
            lambda rows: rows[:, 0].double(), n_samples=32, generator=generator
        )
    assert space.contains(batch.configurations).all()


def test_real_min_sr_matches_full_complex_design():
    from types import SimpleNamespace

    from nqs_torch.gradient._log_derivatives import LogDerivatives
    from nqs_torch.optimizer import QGT, MinSR
    from nqs_torch.wavefunction import real_log_derivatives

    qtn = pytest.importorskip("quimb.tensor")
    torch.manual_seed(35)
    graph = qtn.MPS_rand_state(8, 3, dtype="float64", seed=114)
    space = Space([(Q(), Q())] * 8)
    model = NeuralTensorNetwork(space, graph, site_inds=graph.site_inds, hidden_size=3)
    x = torch.randint(2, (7, 8))
    x[0].zero_()
    weights = torch.arange(1, 8, dtype=torch.float64) / 28
    energy = torch.randn(7, dtype=torch.complex128)
    derivatives = LogDerivatives(model, x, chunk_size=3)
    with patch.object(model.correction, "compress_tokens", False):
        ref = QGT(derivatives.jacobian(), weights)
    assert model.correction.compress_tokens
    assert real_log_derivatives(model)
    solver = MinSR(0.01)
    actual, counts = solver._dense_qgt(derivatives, SimpleNamespace(weights=weights), ref.parallel)
    assert counts == (len(x),)
    torch.testing.assert_close(actual.design, ref.design[: len(x)])
    torch.testing.assert_close(actual.force(energy), ref.force(energy))
    torch.testing.assert_close(
        solver.solve(actual, energy).direction, solver.solve(ref, energy).direction
    )
    with model.register_forward_hook(lambda *args: None):
        assert not real_log_derivatives(model)
