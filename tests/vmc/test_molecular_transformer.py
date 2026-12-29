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
    for sampler in (
        AutoregressiveSampler(space, validate=True),
        AutoregressiveSampler(space, method="tree", traversal="bfs", validate=True),
        AutoregressiveSampler(space, method="tree", traversal="dfs", validate=True),
        AutoregressiveSampler(space, method="tree", validate=True),
    ):
        batch, _ = sampler.sample(
            model, generator=torch.Generator().manual_seed(893), n_samples=256
        )
        assert space.contains(batch.configurations).all()
        torch.testing.assert_close(batch.log_psi, model(batch.configurations))


def spin_model(space, spin=0, **kwargs):
    return SpinAdaptedTransformer(space, two_s=spin, d_model=8, n_layers=1, tail_hidden=8, **kwargs)


def test_packed_spatial_prefixes_include_the_sign_bit():
    order = packed_spatial_order(spin_model(orbitals(4, 4, 2), 2))
    assert order is not None and order.prefix_first
    for dtype in (torch.int32, torch.int64):
        bits = torch.iinfo(dtype).bits
        shifts = torch.arange(0, bits, 2)
        # Vary both ends of a signed word, including both possible spins on single sites.
        ids = torch.arange(256)
        codes = ((ids & 63) | ((ids >> 6) << (bits - 2))).to(dtype)
        ordered, restore, phase = order(codes)
        assert phase is None and torch.equal(ordered[restore], codes)
        d = (ordered[:, None].long() >> shifts) & 3
        charges = (d & 1) + (d >> 1)
        for depth in (1, 2, 3, len(shifts)):
            prefix = charges[:, :depth]
            assert len(prefix.unique_consecutive(dim=0)) == len(prefix.unique(dim=0))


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
        assert order is not None
        assert order.flip_parity == (None if m else (n + s) // 2 % 2)
        x = space.index.unrank(torch.arange(space.index.dimension))
        v = model.amplitude(x)
        if m == 0:
            shifts = 2 * torch.arange(length)
            packed = (x << shifts).sum(1)
            ordered, inverse, phase = order(packed)
            assert phase is not None
            representative = (ordered[:, None] >> shifts) & 3
            torch.testing.assert_close(
                model.amplitude(representative)[inverse] * phase, v, rtol=1e-12, atol=1e-13
            )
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


def test_wide_cpu_spin_blocks_preserve_physical_rows_and_conditionals():
    torch.manual_seed(301)
    space = orbitals(10, 10, 0)
    model = spin_model(space, 2)
    # Include a forbidden closed shell, repeated spatial strings and the widest block.
    x = torch.tensor([[1, 2] * k + [0, 3] * (5 - k) for k in range(6)])
    x = torch.cat((x, x.flip(1)))
    expected = model.amplitude(x).detach()
    assert expected[0] == 0
    with torch.no_grad():
        torch.testing.assert_close(
            model.amplitude(x.repeat(256, 1)), expected.repeat(256), atol=2e-14, rtol=1e-12
        )
    for method in ("iid", "tree"):
        sampler = AutoregressiveSampler(space, method=method, validate=True, chunk_size=32)
        batch, _ = sampler.sample(
            model, n_samples=128, generator=torch.Generator().manual_seed(301)
        )
        assert batch.log_psi is not None
        torch.testing.assert_close(
            batch.log_psi.exp(), model.amplitude(batch.configurations), atol=2e-14, rtol=1e-12
        )


def test_mixed_spatial_density_matches_independent_prefix_counts():
    torch.manual_seed(449)
    space = orbitals(4, 4, 0, pg=0)
    x = space.index.unrank(torch.arange(space.index.dimension))
    spatial, inverse = torch.unique((x & 1) + (x >> 1), dim=0, return_inverse=True)
    prior = torch.ones(len(spatial), dtype=torch.float64)
    for i, a in enumerate(spatial):
        for j in range(len(a)):
            matches = (spatial[:, :j] == a[:j]).all(1)
            prior[i] /= len(spatial[matches, j].unique())
    torch.testing.assert_close(prior.sum(), prior.new_ones(()))
    base = spin_model(space)
    model = spin_model(space, spatial_prior=0.37)
    model.load_state_dict(base.state_dict())
    assert model.checkpoint_identity() != base.checkpoint_identity()
    raw = base.amplitude(x)
    mass = torch.zeros_like(prior).index_add_(0, inverse, raw.abs().square())
    expected = raw * (0.63 + 0.37 * prior[inverse] / mass[inverse]).sqrt()
    torch.testing.assert_close(model.amplitude(x), expected, atol=1e-13, rtol=1e-12)
    for method in ("tree", "iid"):
        sampler = AutoregressiveSampler(space, method=method, validate=True)
        batch, _ = sampler.sample(
            model, n_samples=8192, generator=torch.Generator().manual_seed(723)
        )
        freq = (x[:, None] == batch.configurations).all(-1).double() @ batch.normalized_weights()
        p = expected.abs().square()
        assert ((freq - p).abs() <= 6 * (p * (1 - p) / 8192).sqrt() + 2 / 8192).all()
    for invalid in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="spatial_prior"):
            spin_model(space, spatial_prior=invalid)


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


def test_adjacent_prefixes():
    from nqs_torch.models.transformer import _prefix_tree

    tokens = torch.tensor([[3, 1, 2, 0], [3, 1, 2, 0], [3, 1, 0, 0], [3, 2, 0, 0], [3, 1, 2, 0]])
    positions, depth, links = _prefix_tree(tokens)
    assert len(positions) == 12
    torch.testing.assert_close(tokens.flatten()[positions][links], tokens)
    torch.testing.assert_close(depth[links], torch.arange(4).expand_as(tokens))
    for i in range(len(tokens)):
        for j in range(4):
            representative = int(positions[links[i, j]]) // 4
            assert torch.equal(tokens[i, : j + 1], tokens[representative, : j + 1])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tree_attention_matches_dense_paths_at_extreme_scales():
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models.prefix_attention import tree_attention
    from nqs_torch.models.transformer import _prefix_tree

    generator = torch.Generator(device="cuda").manual_seed(737)
    tokens = torch.randint(3, (17, 21), generator=generator, device="cuda")
    tokens[:, 0] = 3
    tokens[1] = tokens[0]
    positions, depth, links = _prefix_tree(tokens)
    qkv = torch.randn(
        (len(positions), 1, 3, 2, 32), generator=generator, dtype=torch.float64, device="cuda"
    )
    qkv[:, 0, :2, 0] *= 7
    # A uniform average is finite even when summing the unnormalized values would overflow.
    qkv[:, 0, :2, 1] = 0
    qkv[:, 0, 2, 1] = 1e307
    actual = tree_attention(qkv, 0, links=links, positions=positions.int())
    query, key, value = qkv[:, 0].unbind(1)
    paths = links[positions // tokens.shape[1]].long()
    scores = (query[:, None] * key[paths]).sum(-1) / 32**0.5
    mask = torch.arange(tokens.shape[1], device="cuda")[None, :] > depth[:, None]
    probabilities = scores.masked_fill(mask[..., None], -torch.inf).softmax(1)
    expected = (probabilities[..., None] * value[paths]).sum(1)
    torch.testing.assert_close(actual[:, :, 0], expected, rtol=2e-13, atol=2e-13)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_final_block_keeps_forced_ancestors_and_duplicate_leaves(monkeypatch):
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import prefix_attention

    torch.manual_seed(396)
    model = SpinAdaptedTransformer(
        orbitals(8, 12, 0), two_s=0, d_model=64, n_heads=4, n_layers=1
    ).cuda()
    decoder = model.spatial.amplitude_model
    sequences = torch.tensor(
        [
            [2, 2, 2, 2, 1, 1, 1, 1],
            [2, 2, 2, 2, 1, 1, 1, 1],
            [2, 2, 2, 2, 1, 1, 2, 0],
            [1, 2, 2, 2, 1, 2, 1, 1],
            [2, 2, 2, 2, 1, 1, 1, 1],
        ],
        device="cuda",
    )
    tokens = model.spatial._tokens(sequences)
    dense, _ = decoder.decode(tokens, hidden=True)
    expected = decoder.head[1](dense[:, :-1])
    attention = prefix_attention.tree_attention
    sizes = []

    def record(qkv, layer, *, links, positions):
        sizes.append((len(qkv), len(positions)))
        return attention(qkv, layer, links=links, positions=positions)

    monkeypatch.setattr(prefix_attention, "tree_attention", record)
    for forced in ((), (0, 3, 5, 7), tuple(range(8))):
        legal = torch.ones_like(expected, dtype=torch.bool)
        legal[:, forced, 1:] = False
        logits, last = decoder.tree_readout(tokens, legal)
        torch.testing.assert_close(last, dense[:, -1], atol=1e-13, rtol=2e-12)
        actual = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
        reference = expected.masked_fill(~legal, -torch.inf).log_softmax(-1)
        torch.testing.assert_close(actual, reference, atol=1e-13, rtol=2e-12)
    nodes, counts = zip(*sizes, strict=True)
    assert len(set(nodes)) == 1
    assert nodes[0] == counts[0] > counts[1] > counts[2] == 4


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_sequence_tree_readout(monkeypatch):
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.models.transformer import _Decoder

    class ScaledLinear(torch.nn.Linear):
        def forward(self, input):
            return super().forward(input) * 0.375

    torch.manual_seed(1247)
    model = SpinAdaptedTransformer(
        orbitals(14, 22, 0), two_s=0, d_model=128, n_heads=4, n_layers=2, tail_hidden=32
    ).cuda()
    decoder = model.spatial.amplitude_model
    decoder.blocks[0].qkv = ScaledLinear(128, 384, device="cuda", dtype=torch.float64)
    assert not decoder.can_fuse_projections()
    x = torch.tensor([3] * 8 + [1, 2] * 3)[torch.rand(3600, 14).argsort(1)].cuda()
    calls = []
    readout = _Decoder.tree_readout

    def record(self, inputs, legal):
        calls.append(len(inputs))
        return readout(self, inputs, legal)

    monkeypatch.setattr(_Decoder, "tree_readout", record)
    with torch.no_grad():
        fast = model.amplitude(x)
        if torch.cuda.get_device_capability() in {(7, 0), (8, 9)}:
            pytest.importorskip("triton")
            assert len(calls) == 1
        if torch.cuda.get_device_capability() == (8, 9):
            from nqs_torch._kernels.triton.linalg import products

            project = products.affine_projection
            accelerated = []

            def trace(x, weight, bias, workspace):
                out = project(x, weight, bias, workspace)
                if out is not None:
                    accelerated.append(id(weight))
                return out

            monkeypatch.setattr(products, "affine_projection", trace)
            with _inference_workspace(1024):
                limited = model.amplitude(x)
            assert not accelerated
            with _inference_workspace(2 << 30):
                projected = model.amplitude(x)
            assert id(decoder.blocks[0].qkv.weight) in accelerated
            torch.testing.assert_close(limited, fast, rtol=0, atol=0)
            torch.testing.assert_close(projected, fast, rtol=2e-11, atol=1e-13)
        calls.clear()
        hook = model.spatial.amplitude_model.head[0].register_forward_hook(lambda *_: None)
        try:
            guarded = model.amplitude(x)
        finally:
            hook.remove()
        model.spatial.execution = "torch"
        reference = model.amplitude(x)
        assert not calls
        for result in (fast, guarded):
            torch.testing.assert_close(result, reference, rtol=2e-11, atol=1e-13)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tree_projection_handles_cancellation_and_tail():
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Ada projection")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.linalg.products import affine_projection

    torch.manual_seed(239)
    x = torch.randn(1027, 128, dtype=torch.float64, device="cuda")
    weight = torch.randn_like(x[:128])
    bias = torch.randn_like(x[0])
    x[0].zero_()
    x[0, 0], x[0, 1] = 1.0, 2.0**-230
    weight[0, 0], weight[0, 1], bias[0] = 0.0, 1.0, 0.0
    bias[1] = -weight[1, 0]
    x[1] *= 2.0**450
    x[2] *= 2.0**-460
    x[-1, 0] = torch.nan
    assert affine_projection(x, weight, bias, 1) is None
    assert affine_projection(x, weight.T, bias, 1 << 26) is None
    actual = affine_projection(x, weight, bias, 1 << 26)
    assert actual is not None
    assert actual[0, 0].item() == 2.0**-230
    reference = torch.nn.functional.linear(x, weight, bias)
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=1e-13, equal_nan=True)


def test_spin_basis_recovers_scaled_complex_gram():
    from nqs_torch.objective._column_gram import _one_panel
    from nqs_torch.wavefunction import scaled_amplitude_basis

    torch.manual_seed(110)
    space = orbitals(4, 4, 0)
    model = SpinAdaptedTransformer(space, two_s=0, d_model=8, n_layers=1, tail_hidden=8)
    x = space.index.unrank(torch.randperm(space.index.dimension))
    scales = torch.randn(len(x), dtype=torch.float64)
    factor = scaled_amplitude_basis(model, x, log_scale=scales)
    assert factor is not None
    matrix, values = factor
    assert matrix.shape == (36, 20)
    direct = model.amplitude(x, log_scale=scales)
    z = values(model, torch.arange(matrix.shape[1]))
    torch.testing.assert_close(matrix.to(z.dtype) @ z, direct, atol=2e-13, rtol=2e-13)

    layout = RealParameterLayout(model)
    n = 2 * len(x)
    basis = torch.linalg.qr(torch.randn(n, 6, dtype=scales.dtype)).Q
    grams = [torch.zeros((n, n), dtype=scales.dtype) for _ in range(2)]
    for i, gram in enumerate(grams):
        _one_panel(gram, model, layout, x, scales, basis, 7, compress=bool(i))
    torch.testing.assert_close(*grams, atol=1e-10, rtol=1e-10)
    # Widely separated gauges must retain the physical-row implementation.
    assert scaled_amplitude_basis(model, x, log_scale=100 * torch.arange(36).double()) is None
