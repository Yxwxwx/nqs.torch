"""Small physical sectors with normalized complex autoregressive wavefunctions."""

import pytest
import torch

from nqs_torch.models import SpinAdaptedTransformer
from nqs_torch.sampler import AutoregressiveSampler
from tests._fixtures.models import orbitals, spin_model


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
    selected = positions[1::3].int().contiguous()
    sparse = tree_attention(qkv, 0, links=links, positions=selected)
    torch.testing.assert_close(sparse[:, :, 0], expected[1::3], rtol=2e-13, atol=2e-13)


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

    sampler = AutoregressiveSampler(model.space, chunk_size=512)
    rng = torch.Generator(device="cuda").manual_seed(503)
    sizes = []
    decode = model._decode

    def measured(block):
        sizes.append(len(block))
        return decode(block)

    monkeypatch.setattr(model, "_decode", measured)
    baseline = rng.clone_state()
    grouped, _ = sampler.sample(model, n_samples=537, generator=rng)
    with model.tail.register_forward_hook(lambda *_: None):
        reference, _ = sampler.sample(model, n_samples=537, generator=baseline)
    assert sizes[0] < 512 and sizes[1:] == [25, 512, 25]
    assert torch.equal(grouped.configurations, reference.configurations)
    assert torch.equal(rng.get_state(), baseline.get_state())
    torch.testing.assert_close(grouped.log_psi, reference.log_psi, atol=1e-12, rtol=1e-12)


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
