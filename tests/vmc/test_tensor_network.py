"""Independent small-vector oracles for exact tensor networks and neural correlators."""

import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction
from nqs_torch.vqs import FullSumState
from nqs_torch.wavefunction import (
    conditional_log_probs,
    finalize_autoregressive,
    log_derivative_factors,
)


def spin_space(*dims):
    return Space([[Q(groups=())] * d for d in dims])


def spin_h(length):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(length)
    ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * length, [ops] * length)
    terms = driver.expr_builder().add_term("X", range(length), 1.0)
    if length > 1:
        terms.add_term("ZZ", [k for i in range(length - 1) for k in (i, i + 1)], -0.4)
    return driver.get_hamiltonian(terms.finalize())


def test_optional_boundary_and_parameter_ownership():
    script = """
import sys
from nqs_torch.models import TensorNetworkWavefunction, ProductWavefunction
assert all(name not in sys.modules for name in ('quimb','cotengra','symmray','pyblock2','pyscf'))
import torch
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    qtn = pytest.importorskip("quimb.tensor")
    leaf = torch.tensor([[1.0, -0.4], [0.3, 0.8]], dtype=torch.float64, requires_grad=True)

    def graph(a, b):
        return qtn.TensorNetwork([qtn.Tensor(a, inds=("s", "b")), qtn.Tensor(b, inds=("t", "b"))])

    g = graph(leaf, leaf)
    m = TensorNetworkWavefunction(spin_space(2, 2), g, site_inds=("s", "t"))
    ((name, p),) = m.named_parameters()
    x = torch.tensor([[1, 0], [1, 1]])
    ref = m(x)
    with torch.no_grad():
        leaf.add_(1)
    torch.testing.assert_close(m(x), ref)
    torch.testing.assert_close(
        torch.func.functional_call(m, {name: p * 2}, (x,)).exp(), 4 * ref.exp()
    )
    m(x).real.sum().backward()
    assert leaf.grad is None and p.grad is not None
    with pytest.raises(ValueError, match="overlapping"):
        TensorNetworkWavefunction(m.space, graph(leaf, leaf.T), site_inds=("s", "t"))
    frozen = TensorNetworkWavefunction(m.space, g, site_inds=("s", "t"), trainable=False)
    assert not list(frozen.parameters()) and list(frozen.buffers())
    with pytest.raises(ValueError, match="topology"):
        frozen.load_state_dict(m.state_dict())


def test_selected_dense_graphs_and_scaling():
    qtn = pytest.importorskip("quimb.tensor")
    rng = np.random.default_rng(373)

    def array(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    tree = qtn.TensorNetwork(
        [
            qtn.Tensor(array((3, 3, 2)), inds=("a", "b", "c")),
            qtn.Tensor(array((2, 3)), inds=("z", "a")),
            qtn.Tensor(array((3, 3)), inds=("x", "b")),
            qtn.Tensor(array((2, 2)), inds=("y", "c")),
        ]
    )
    mps = qtn.MPS_rand_state(4, 3, dtype="complex128", seed=29)
    peps = qtn.PEPS.rand(2, 2, 2, dtype="complex128", seed=47)
    for graph, legs in (
        (mps, tuple(mps.site_ind(i) for i in range(4))),
        (tree, ("z", "y", "x")),
        (peps, tuple(peps.site_ind(i, j) for j in range(2) for i in range(2))),
    ):
        ids = {i: k for k, i in enumerate(graph.ind_map)}
        args = []
        for tensor in graph:
            args.extend((tensor.data, [ids[i] for i in tensor.inds]))
        vector = torch.tensor(
            np.einsum(*args, [ids[i] for i in legs]), dtype=torch.complex128
        ).flatten()
        space = spin_space(*(graph.ind_size(i) for i in legs))
        x = space.index.unrank(torch.arange(len(vector)))
        model = TensorNetworkWavefunction(space, graph, site_inds=legs)
        order = torch.cat((torch.arange(len(x)).flip(0), torch.tensor([1, 1, 0])))
        torch.testing.assert_close(model(x[order]).exp(), vector[order], atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(model.amplitude(x, log_scale=0), vector)
        torch.testing.assert_close(torch.vmap(lambda row: model(row[None])[0])(x).exp(), vector)
        assert model(x[:0]).dtype == torch.complex128
        with pytest.raises(ValueError, match="local ID"):
            model(torch.full_like(x[:1], 99))
    # Network exponent is log10, parameter scaling is relative to each configuration.
    t = qtn.TensorNetwork(
        [
            qtn.Tensor(np.array([0.0, -2.0]), inds=("a",)),
            qtn.Tensor(np.array([1e250, 0.5e250]), inds=("b",)),
        ]
    )
    t.exponent = 200.0
    m = TensorNetworkWavefunction(spin_space(2, 2), t, site_inds=("a", "b"))
    x = torch.tensor([[0, 1], [1, 0]])
    logs = m(x)
    assert logs.real[0].isneginf() and logs.imag[0] == 0
    assert logs.real[1].item() == pytest.approx(np.log(2.0) + 450 * np.log(10.0))
    torch.testing.assert_close(
        m.amplitude(x, log_scale=450 * np.log(10.0)),
        torch.tensor([0.0, -2.0], dtype=torch.complex128),
    )


def test_node_amplitude_and_dense_transforms():
    qtn = pytest.importorskip("quimb.tensor")
    h = spin_h(1)
    model = TensorNetworkWavefunction(
        h.space,
        qtn.TensorNetwork([qtn.Tensor(np.array([0.0, 1.0]), inds=("s",))]),
        site_inds=("s",),
    )
    state = FullSumState(h.space, model)
    e, (grad,) = state.expect_and_grad(h)
    assert e.abs() < 1e-14 and grad[0].item() == pytest.approx(2.0) and grad[1].abs() < 1e-14
    x = torch.tensor([[0], [1]])
    (p,) = model.parameters()
    with torch.no_grad():
        p.copy_(torch.tensor([0.4, -1.0], dtype=p.dtype))
    key = next(iter(dict(model.named_parameters())))

    def call(params):
        return torch.view_as_real(torch.func.functional_call(model, {key: params}, (x,)))

    jac = torch.func.jacrev(call)(p)
    torch.testing.assert_close(jac[:, 0], torch.diag(1 / p))
    torch.testing.assert_close(jac[:, 1], torch.zeros_like(jac[:, 1]))
    v = torch.tensor([0.2, -0.7], dtype=p.dtype)
    w = torch.tensor([[0.5, 0.1], [-0.3, 0.6]], dtype=p.dtype)
    jv = torch.func.jvp(call, (p,), (v,))[1]
    jt = torch.func.vjp(call, p)[1](w)[0]
    torch.testing.assert_close((jv * w).sum(), jt @ v)


def test_product_nodes_law_and_capability_isolation():
    qtn = pytest.importorskip("quimb.tensor")
    h = spin_h(1)
    g = qtn.TensorNetwork([qtn.Tensor(np.array([0.0, 1.0]), inds=("s",))])
    m = TensorNetworkWavefunction(h.space, g, site_inds=("s",))

    class Field(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.21, dtype=torch.float64))

        def forward(self, x):
            return (x[:, 0] + 1) * self.weight

    f = Field()
    product = ProductWavefunction(m, f)
    x = torch.tensor([[0], [1]])
    torch.testing.assert_close(
        product.amplitude(x, log_scale=0), m.amplitude(x, log_scale=0) * f(x).exp()
    )
    _, (grad, gf) = FullSumState(h.space, product).expect_and_grad(h)
    assert grad[0].item() == pytest.approx(2 * np.exp(-0.21)) and gf.abs() < 1e-13
    assert all(
        op.resolve(product) is None
        for op in (conditional_log_probs, finalize_autoregressive, log_derivative_factors)
    )
    frozen = TensorNetworkWavefunction(h.space, g, site_inds=("s",), trainable=False)
    assert tuple(ProductWavefunction(frozen, f).parameters()) == (f.weight,)
    with torch.no_grad():
        next(m.parameters())[0] = 0.3
    assert not torch.allclose(product(x).real.softmax(0), m(x).real.softmax(0))
    phase = Field()
    phase.register_forward_hook(lambda m, args, v: 1j * v)
    torch.testing.assert_close(ProductWavefunction(m, phase)(x).real, m(x).real)


def test_sparse_charge_blocks_and_graded_exchange():
    qtn = pytest.importorskip("quimb.tensor")
    sr = pytest.importorskip("symmray")
    groups = ("U1Fermi",)
    site = [Q(0, groups=groups), Q(1, groups=groups)]
    space = Space([site, site], target=Q(2, groups=groups))
    ix = sr.BlockIndex({0: 1, 1: 1}, dual=False)
    array = sr.FermionicArray(
        (ix, ix), charge=2, blocks={(1, 1): np.array([[2.0]])}, label=0, symmetry="U1"
    )
    graph = qtn.TensorNetwork([qtn.Tensor(array, inds=("b", "a"))])
    basis = [((0, 1), (1, 1))] * 2
    model = TensorNetworkWavefunction(space, graph, site_inds=("a", "b"), site_basis=basis)
    x = torch.ones((2, 2), dtype=torch.long)
    values = model.amplitude(x, log_scale=0)
    torch.testing.assert_close(values.real, torch.tensor([-2.0, -2.0], dtype=torch.float64))
    values.real.sum().backward()
    assert next(model.parameters()).grad.item() == pytest.approx(-2.0)
    wrong = Space([site, site], target=Q(1, groups=groups))
    with pytest.raises(ValueError, match="charge"):
        TensorNetworkWavefunction(wrong, graph, site_inds=("a", "b"), site_basis=basis)

    groups = ("U1", "U1")
    charges = [(0, 0), (1, 0), (0, 1)]
    site = [Q(*v, groups=groups) for v in charges]
    space = Space([site, site], target=Q(1, 1, groups=groups))
    ix = sr.BlockIndex(
        {v: 1 for v in charges}, dual=False, linearmap=tuple((v, 0) for v in charges)
    )
    a = sr.AbelianArray(
        (ix, ix),
        charge=(1, 1),
        symmetry="U1U1",
        blocks={
            ((1, 0), (0, 1)): np.array([[0.25 + 0.5j]]),
            ((0, 1), (1, 0)): np.array([[-0.75 + 0.2j]]),
        },
    )
    graph = qtn.TensorNetwork([qtn.Tensor(a, inds=("l", "r"))])
    m = TensorNetworkWavefunction(space, graph, site_inds=("l", "r"))
    x = torch.tensor([[2, 1], [1, 2], [2, 1]])
    expected = torch.tensor([-0.75 + 0.2j, 0.25 + 0.5j, -0.75 + 0.2j], dtype=torch.complex128)
    torch.testing.assert_close(m(x).exp(), expected)
    m.amplitude(x, log_scale=0).real.sum().backward()
    assert sorted(p.grad.item() for name, p in m.named_parameters() if name.endswith("real")) == [
        1.0,
        2.0,
    ]
    params = dict(m.named_parameters())
    torch.testing.assert_close(
        torch.func.functional_call(m, {k: 2 * v for k, v in params.items()}, (x,)).exp(),
        2 * expected,
    )
