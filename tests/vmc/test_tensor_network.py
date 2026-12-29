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
    with pytest.raises(ValueError, match="overlapping"):
        TensorNetworkWavefunction(m.space, graph(leaf[:1].expand(2, 2), leaf), site_inds=("s", "t"))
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

    # The physical node is still zero if exp(scale) alone is beyond FP64.
    assert m.amplitude(x[:1], log_scale=0).item() == 0j

    x_chunks = torch.tensor([[1, 0], [0, 1], [1, 1], [1, 0], [0, 0], [0, 0]])
    budget = m._fixed_bytes + 32 * len(x_chunks) + 2 * m._plan.row_bytes
    bounded = TensorNetworkWavefunction(
        m.space, t, site_inds=("a", "b"), memory_budget_bytes=budget
    )
    with torch.no_grad():
        torch.testing.assert_close(bounded(x_chunks), m(x_chunks))
    with pytest.raises(MemoryError, match="saved intermediates"):
        bounded(x_chunks)

    from nqs_torch.wavefunction import prepare_neighbors

    chain = qtn.MPS_rand_state(20, 5, seed=271, dtype="complex128")
    m = TensorNetworkWavefunction(spin_space(*([2] * 20)), chain, site_inds=chain.site_inds)
    centers = torch.randint(2, (8, 20), generator=torch.Generator().manual_seed(15))
    parent = torch.tensor([3, 0, 3, 5, 1, 1])
    y = centers[parent].clone()
    y[1:, 2] ^= 1
    y[3, 16] ^= 1
    y[5, 3] ^= 1
    with torch.no_grad():
        prepared = prepare_neighbors(m, centers, n_neighbors=len(centers) * 20)
        assert prepared is not None
        torch.testing.assert_close(prepared.logpsi.exp(), m(centers).exp())
        torch.testing.assert_close(
            prepared.evaluate(parent, y).exp(), m(y).exp(), rtol=1e-10, atol=1e-12
        )
        assert prepared.evaluate(parent[:0], y[:0]).numel() == 0
        with m.register_forward_hook(lambda module, args, value: value + 0.5):  # pyright: ignore[reportOperatorIssue]
            assert prepare_neighbors(m, centers, n_neighbors=len(centers) * 20) is None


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
    phase.register_forward_hook(lambda m, args, v: 1j * v)  # pyright: ignore[reportOperatorIssue]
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
    grad = next(model.parameters()).grad
    assert grad is not None
    assert grad.item() == pytest.approx(-2.0)
    wrong = Space([site, site], target=Q(1, groups=groups))
    with pytest.raises(ValueError, match="charge"):
        TensorNetworkWavefunction(wrong, graph, site_inds=("a", "b"), site_basis=basis)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_sparse_mapped_rows_and_parameter_derivatives(device, monkeypatch):
    qtn = pytest.importorskip("quimb.tensor")
    sr = pytest.importorskip("symmray")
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
    m = TensorNetworkWavefunction(space, graph, site_inds=("l", "r"), device=device)
    x = torch.tensor([[2, 1], [1, 2], [2, 1]], device=device)
    expected = torch.tensor(
        [-0.75 + 0.2j, 0.25 + 0.5j, -0.75 + 0.2j], dtype=torch.complex128, device=device
    )
    torch.testing.assert_close(m(x).exp(), expected)
    mapped = torch.vmap(lambda row: m(row[None])[0])
    torch.testing.assert_close(mapped(x).exp(), expected)
    with pytest.raises(ValueError, match="charge sector"):
        mapped(torch.zeros_like(x))
    pairs = torch.stack([x, x.roll(1, 0)], dim=1)
    torch.testing.assert_close(
        torch.vmap(mapped, in_dims=1)(pairs).exp(), torch.stack([expected, expected.roll(1, 0)])
    )
    shifts = torch.tensor([0.2, -0.8, 0.1], dtype=torch.float64, device=device)
    direct = torch.vmap(lambda row, s: m.amplitude(row[None], log_scale=s)[0])(x, shifts)
    torch.testing.assert_close(direct, expected * (-shifts).exp())
    direct.real.sum().backward()
    gradients = [p.grad for name, p in m.named_parameters() if name.endswith("real")]
    assert all(grad is not None for grad in gradients)
    assert sorted(grad.item() for grad in gradients if grad is not None) == pytest.approx(
        sorted([float((-shifts[1]).exp()), float((-shifts[::2]).exp().sum())])
    )
    m.zero_grad(set_to_none=True)
    m.amplitude(x, log_scale=0).real.sum().backward()
    gradients = [p.grad for name, p in m.named_parameters() if name.endswith("real")]
    assert all(grad is not None for grad in gradients)
    assert sorted(grad.item() for grad in gradients if grad is not None) == [
        1.0,
        2.0,
    ]
    params = dict(m.named_parameters())
    torch.testing.assert_close(
        torch.func.functional_call(m, {k: 2 * v for k, v in params.items()}, (x,)).exp(),
        2 * expected,
    )

    def amplitude_at(weights, row):
        log = torch.func.functional_call(m, weights, (row[None],))[0]
        return torch.view_as_real(log.exp())

    batched = torch.vmap(amplitude_at, in_dims=(None, 0))
    values, tangent = torch.func.jvp(lambda weights: batched(weights, x), (params,), (params,))[:2]
    torch.testing.assert_close(values, torch.view_as_real(expected))
    torch.testing.assert_close(tangent, values)
    jac = torch.vmap(torch.func.jacrev(amplitude_at), in_dims=(None, 0))(params, x)
    # Each active coefficient differentiates to one in its own charge block.
    for name, grad in jac.items():
        index = int(name.endswith("imag"))
        component = torch.view_as_real(expected)[:, index]
        active = component == params[name].detach().reshape(())
        reference = torch.zeros_like(grad)
        reference[active, index] = 1
        torch.testing.assert_close(grad, reference, rtol=1e-13, atol=1e-14)

    # A mapped leading dimension counts toward the contraction budget.
    budget = m._fixed_bytes + 2 * m._memory_forward_workspace(x.shape[1])
    with monkeypatch.context() as patch:
        patch.setattr(m, "_budget", budget)
        with pytest.raises(MemoryError, match="budget"):
            mapped(x)
        with torch.no_grad():
            torch.testing.assert_close(mapped(x).exp(), expected)


def projected_mps(scale: int | complex = 1):
    qtn = pytest.importorskip("quimb.tensor")
    weights = np.sqrt(np.array([[0.45, 0.05], [0.40, 0.10]]))
    left = scale * np.diag([1.0, -1.0])
    tn = qtn.MatrixProductState([left, weights], shape="lrp")
    site = [Q(k, groups=("U1",)) for k in range(2)]
    space = Space([site, site], target=site[1])
    return TensorNetworkWavefunction(space, tn, site_inds=tn.site_inds), tn


def test_projected_born_law_and_raw_sample_logs():
    from nqs_torch.sampler import AutoregressiveSampler
    from nqs_torch.wavefunction import log_born_normalizer

    m, _ = projected_mps()
    phase, tn = projected_mps(-3j)
    x = torch.tensor([[0, 1], [1, 0]])
    root = x[:1, :0]
    for model, scale in ((m, 1), (phase, -3j)):
        z = log_born_normalizer(model, space=model.space, device=x.device)
        assert z is not None
        assert z.item() == pytest.approx(np.log(0.45 * abs(scale) ** 2))
        root_logp = conditional_log_probs(model, root, site=0)
        assert root_logp is not None
        prob = root_logp.exp()
        torch.testing.assert_close(prob, torch.tensor([[1 / 9, 8 / 9]], dtype=torch.float64))
        next_logp = conditional_log_probs(model, x[:, :1], site=1)
        assert next_logp is not None
        torch.testing.assert_close(
            next_logp.exp(),
            torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
        )
        expected = torch.tensor([np.sqrt(0.05), -np.sqrt(0.40)], dtype=torch.complex128) * scale
        torch.testing.assert_close(model(x).exp(), expected)
        for sampler in (
            AutoregressiveSampler(model.space, cache="none", validate=True, chunk_size=64),
            AutoregressiveSampler(model.space, method="tree", validate=True, chunk_size=64),
            AutoregressiveSampler(
                model.space, method="tree", cache="none", validate=True, chunk_size=64
            ),
        ):
            batch, _ = sampler.sample(
                model, n_samples=1024, generator=torch.Generator().manual_seed(271)
            )
            counts = (
                batch.counts if sampler.method == "tree" else torch.ones(len(batch.configurations))
            )
            assert counts is not None and batch.log_psi is not None
            assert (
                int(counts.sum()) == 1024
                and abs(counts[batch.configurations[:, 0] == 0].sum().item() / 1024 - 1 / 9) < 0.04
            )
            torch.testing.assert_close(batch.log_psi.exp(), expected[batch.configurations[:, 0]])
    free = TensorNetworkWavefunction(spin_space(2, 2), tn, site_inds=tn.site_inds)
    for seed in range(4):
        row, omega = tn.sample_configuration(seed=seed)
        prefix = torch.tensor([row])
        selected = []
        for j in range(2):
            logp = conditional_log_probs(free, prefix[:, :j], site=j)
            assert logp is not None
            selected.append(logp[0, row[j]])
        lp = torch.stack(selected).sum()
        assert lp.exp().item() == pytest.approx(omega)

    # A compressed TN tree must preserve independent stochastic observations on repeats.
    from nqs_torch.estimator import LocalEnergyEstimator
    from nqs_torch.vqs import MCState

    h = spin_h(2)
    m = TensorNetworkWavefunction(h.space, tn, site_inds=tn.site_inds)
    counted = AutoregressiveSampler(h.space, method="tree").sample(
        m, n_samples=79, generator=torch.Generator().manual_seed(8)
    )[0]
    est = LocalEnergyEstimator(method="semistochastic", threshold=3.0, n_draws=1)
    state = MCState(m, None, seed=21, chunk_size=256)
    rng = torch.Generator().set_state(state.estimator_rng.get_state())
    obs = state.estimate(h, samples=counted, estimator=est)
    assert counted.counts is not None
    expanded = est(h, m, counted.configurations.repeat_interleave(counted.counts, 0), generator=rng)
    assert obs.m2_abs is not None
    for i, draws in enumerate(expanded.split(counted.counts.tolist())):
        torch.testing.assert_close(obs.values[i], draws.mean())
        torch.testing.assert_close(obs.m2_abs[i], (draws - draws.mean()).abs().square().sum())
    assert obs.m2_abs.sum() > 0 and torch.equal(rng.get_state(), state.estimator_rng.get_state())


def test_mps_session_lifetime_and_workspace():
    from nqs_torch.sampler import AutoregressiveSampler
    from nqs_torch.wavefunction import log_born_normalizer, prepare_autoregressive

    model, _ = projected_mps()

    def sample(n, **kwargs):
        sampler = AutoregressiveSampler(model.space, validate=True, **kwargs)
        return sampler.sample(model, n_samples=n, generator=torch.Generator().manual_seed(7))[0]

    assert sample(0, memory_budget_bytes=1).configurations.shape == (0, 2)
    with pytest.raises(MemoryError, match="budget"):
        sample(8, memory_budget_bytes=100)
    with pytest.raises(MemoryError, match="output"):
        sample(50000, memory_budget_bytes=32000)
    with pytest.raises(ValueError, match="cache"):
        sample(2, cache="contiguous")
    device = torch.device("cpu")
    session = prepare_autoregressive(
        model, space=model.space, device=device, cache="auto", memory_budget_bytes=1 << 20
    )
    root = torch.empty((1, 0), dtype=torch.long)
    assert session is not None
    _, anchor = session.step(root, site=0, cache=session.initial(1))
    copies = session.branch(anchor, torch.tensor([0, 0]))
    child = torch.tensor([[0], [1]])
    a, _ = session.step(child, site=1, cache=copies)
    torch.testing.assert_close(a.exp(), torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64))
    assert session.materialized_bytes > 0
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.step(root, site=0, cache=None)
    with torch.no_grad():
        next(model.parameters())[0].zero_()
    with pytest.raises(ValueError, match="zero Born"):
        conditional_log_probs(model, child[:1], site=1)
    normalizer = log_born_normalizer(model, space=model.space, device=device)
    assert normalizer is not None
    assert normalizer.exp().item() == pytest.approx(0.40)
    only = sample(2**36, method="tree")
    assert only.counts is not None
    assert only.configurations.tolist() == [[1, 0]] and only.counts.tolist() == [2**36]
    with torch.no_grad():
        next(model.parameters()).zero_()
    with pytest.raises(ValueError, match="zero or nonfinite"):
        sample(2)


def test_mps_metric_solvers_and_checkpoint_trajectory(tmp_path):
    from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
    from nqs_torch.distributed import SampleParallel
    from nqs_torch.driver import VMC
    from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
    from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
    from nqs_torch.sampler import AutoregressiveSampler, SampleBatch
    from nqs_torch.vqs import MCState
    from nqs_torch.vqs._mc_state import MonteCarloEstimate

    qtn = pytest.importorskip("quimb.tensor")
    h = spin_h(2)
    a = np.array([[0.2 - 0.4j, 0.8 + 0.1j], [-0.3 + 0.4j, 1.2 - 0.3j]])
    b = np.array([[0.7 + 0.2j, -0.6 - 0.2j], [0.8 - 0.2j, 0.6 + 0.3j]])

    def build():
        g = qtn.MatrixProductState([a.copy(), b.copy()], shape="lrp")
        m = TensorNetworkWavefunction(h.space, g, site_inds=g.site_inds)
        state = MCState(
            m, AutoregressiveSampler(h.space, method="tree", validate=True), n_samples=71, seed=541
        )
        return VMC(h, state=state, optimizer=torch.optim.Adam(m.parameters(), lr=0.008))

    vmc = build()
    m = vmc.state.model
    x = h.space.index.unrank(torch.arange(4))
    rows = []
    for i, j in x.tolist():
        psi = a[:, i] @ b[:, j]
        da, db = np.zeros_like(a), np.zeros_like(b)
        da[:, i], db[:, j] = b[:, j] / psi, a[:, i] / psi
        rows.append(np.concatenate([v.ravel() for v in (da, 1j * da, db, 1j * db)]))
    jac = torch.from_numpy(np.stack(rows))
    derivatives = LogDerivatives(m, x, chunk_size=3)
    torch.testing.assert_close(derivatives.jacobian(), jac)
    v = torch.arange(jac.shape[1], dtype=torch.float64) / 9
    values = torch.tensor([0.3 + 0.5j, -1.1j, 0.4 - 1j, 1 + 0.1j], dtype=torch.complex128)
    torch.testing.assert_close(derivatives.jvp(v), jac @ v.to(jac.dtype))
    torch.testing.assert_close(flatten(derivatives.adjoint(values)), (jac.mH @ values).real)
    w = torch.tensor([0.13, 0.23, 0.25, 0.39], dtype=torch.float64)
    centered = jac - w.to(jac.dtype) @ jac
    metric = ((centered.mH * w) @ centered).real + 0.19 * torch.eye(len(v), dtype=v.dtype)
    mean = w.to(jac.dtype) @ values
    force = 2 * (centered.mH @ (w * (values - mean))).real
    ref = torch.linalg.solve(metric, force)
    est = MonteCarloEstimate(SampleBatch(x), values, w, mean)
    for solver in (SR(0.19), MinSR(0.19), MatrixFreeSR(0.19, tolerance=1e-10)):
        result = solver.direction(
            m,
            est,
            force.split([p.numel() for p in m.parameters()]),
            parallel=SampleParallel(),
            chunk_size=3,
        )
        torch.testing.assert_close(result.direction, ref, atol=1e-9, rtol=1e-9)
        assert (metric @ result.direction - force).norm() / force.norm() < 1e-9

    vmc.step()
    save_checkpoint(vmc, tmp_path, fingerprint="mps-charge-test")
    expected = vmc.step()
    resumed = build()
    load_checkpoint(resumed, tmp_path, fingerprint="mps-charge-test")
    observed = resumed.step()
    assert (observed.energy, observed.iteration) == (expected.energy, expected.iteration)
    for p, q in zip(m.parameters(), resumed.state.model.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    assert torch.equal(vmc.state.sampler_rng.get_state(), resumed.state.sampler_rng.get_state())
