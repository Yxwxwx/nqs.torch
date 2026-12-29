"""FP64 spatial networks, occupied projections and workspace limits."""

import pytest
import torch
from torch import nn

from nqs_torch.models import SpinAdaptedNNBF
from tests._fixtures import output_hook
from tests._fixtures.spin import _sz


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_linear_silu_preserves_values_and_hooks(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada FP64 inference")
    from nqs_torch._kernels.triton.models import activation

    monkeypatch.setattr(_native, "native_operator", lambda device, name: None)
    calls = []
    fused = activation.bias_silu_

    def observed(values, bias):
        calls.append(len(values))
        return fused(values, bias)

    monkeypatch.setattr(activation, "bias_silu_", observed)
    gen = torch.Generator(device=device).manual_seed(951)
    x = torch.randn((4415, 48), dtype=torch.float64, device=device, generator=gen)
    for width in (112, 256, 512):
        net = nn.Sequential(nn.Linear(48, width), nn.SiLU()).to(x)
        layer = net[0]
        assert isinstance(layer, nn.Linear)
        layer.weight.normal_(generator=gen)
        layer.bias.copy_(torch.linspace(-900, 900, width, device=device, dtype=x.dtype))
        old = layer.bias.clone()
        ref = net(x)
        actual = spatial_forward(net, x, "auto")
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, old, atol=0, rtol=0)
        assert calls == [len(x)]
        with layer.register_forward_hook(output_hook(lambda result: result + 1)):
            torch.testing.assert_close(spatial_forward(net, x, "auto"), net(x), rtol=0, atol=0)
        with torch.enable_grad():
            assert spatial_forward(net, x, "auto").requires_grad
        torch.testing.assert_close(spatial_forward(net, x, "torch"), ref, rtol=0, atol=0)
        assert calls == [len(x)]
        calls.clear()


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_embedding_table_preserves_layer_contracts(distributed_device, monkeypatch):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada spatial embedding")
    from nqs_torch._kernels.triton.models import activation

    calls = []
    op = activation.site_silu

    def observed(*args):
        calls.append((len(args[0]), args[-1]))
        return op(*args)

    monkeypatch.setattr(activation, "site_silu", observed)
    gen = torch.Generator(device=device).manual_seed(2477)
    for sites, width, features in ((12, 128, 1), (21, 352, 3), (16, 256, 8), (32, 512, 16)):
        cfg = torch.randint(3, (1031, sites), device=device, generator=gen)
        net = nn.Sequential(
            nn.Embedding(3, features), nn.Flatten(), nn.Linear(sites * features, width), nn.SiLU()
        ).to(device=device, dtype=torch.float64)
        for param in net.parameters():
            param.normal_(generator=gen)
        layer = net[2]
        assert isinstance(layer, nn.Linear)
        layer.bias.copy_(torch.linspace(-850.0, 850.0, width, device=device))
        budget = cfg.untyped_storage().nbytes() + 8 * (len(cfg) + 3 * sites) * width

        def check(limit=budget):
            actual = spatial_forward(net, cfg, "auto", budget=limit)
            torch.testing.assert_close(actual, net(cfg), atol=2e-13, rtol=2e-13)

        check()
        embedding = net[0]
        assert isinstance(embedding, nn.Embedding)
        embedding.weight.add_(0.5)
        check()
        check(budget - 1)
        with net[1].register_forward_hook(output_hook(lambda out: out + 2)):
            check()
        assert calls == [(len(cfg), 0)] * 2
        calls.clear()
        large = torch.randint(3, (8193, sites), device=device, generator=gen)
        extra = 8 * 3**7 * width
        limit = large.untyped_storage().nbytes() + 8 * (len(large) + 3 * sites) * width + extra
        base = spatial_forward(net, large, "auto", budget=limit - 1)
        cached = spatial_forward(net, large, "auto", budget=limit)
        torch.testing.assert_close(cached, base, atol=0, rtol=0)
        torch.testing.assert_close(cached, net(large), atol=2e-13, rtol=2e-13)
        embedding.max_norm = 0.5
        check()
        assert calls == [(len(large), 0), (len(large), 7)]
        calls.clear()


@pytest.mark.distributed
@torch.no_grad()
def test_embedding_adjoint_resolves_repeated_charges_in_site_order(distributed_device, monkeypatch):
    from nqs_torch.models._ops._spatial_factors import _embedding_adjoint

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial embedding")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import activation

    gen = torch.Generator(device=device).manual_seed(220)
    for sites, width in ((1, 1), (19, 3), (32, 16)):
        x = torch.randint(3, (197, sites), device=device, generator=gen)
        x[0].fill_(2)
        d = torch.randn(197, sites, width, device=device, generator=gen, dtype=torch.float64)
        ref = d.new_zeros(len(x), 3, width)
        rows = torch.arange(len(x), device=device)
        for site in range(sites):
            ref[rows, x[:, site]] += d[:, site]
        for _ in range(2):
            assert torch.equal(_embedding_adjoint(x, d, 3, "auto"), ref)
    monkeypatch.setattr(activation, "site_adjoint", lambda *_: pytest.fail("unexpected dispatch"))
    torch.testing.assert_close(_embedding_adjoint(x, d, 3, "torch"), ref, rtol=0, atol=1e-14)
    larger = _embedding_adjoint(x, d, 4, "auto")
    torch.testing.assert_close(larger[:, :3], ref, rtol=0, atol=1e-14)
    assert not larger[:, 3].any()


@pytest.mark.distributed
@torch.no_grad()
def test_native_spatial_layers_match_dense_inference(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada spatial inference")
    op = _native.native_operator(device, "spatial_linear")
    if op is None:
        pytest.skip("requires native spatial projection")

    calls = []

    def observe(x, weight, bias, silu):
        calls.append(silu)
        return op(x, weight, bias, silu)

    monkeypatch.setattr(_native, "native_operator", lambda dev, name: observe)
    gen = torch.Generator(device=device).manual_seed(333)
    x = torch.randn((4123, 63), generator=gen, device=device, dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(333)
        net = nn.Sequential(
            nn.Linear(63, 128), nn.SiLU(), nn.Linear(128, 180), nn.Unflatten(-1, (18, 10))
        ).to(x)
    layer = net[0]
    assert isinstance(layer, nn.Linear)
    layer.bias.copy_(torch.linspace(-900, 900, 128, device=device, dtype=x.dtype))
    for n, expected in [(0, []), (997, []), (2141, [True]), (4123, [True, False])]:
        calls.clear()
        ref = net(x[:n])
        actual = spatial_forward(net, x[:n], "auto")
        torch.testing.assert_close(actual, ref, atol=2e-14, rtol=2e-13)
        assert calls == expected
        if expected == [True, False]:
            # The native projection adds bias after the dot product. Verify that order
            # separately from addmm, which can round differently near cancellation.
            projection = net[2]
            assert isinstance(projection, nn.Linear)
            hidden = net[:2](x[:n])
            explicit = hidden @ projection.weight.T + projection.bias
            torch.testing.assert_close(actual.flatten(1), explicit, atol=2e-14, rtol=2e-13)
    with graph_kernels():
        for n in (63, 64, 319, 512):
            calls.clear()
            actual = spatial_forward(net, x[:n], "auto")
            torch.testing.assert_close(actual, net(x[:n]), atol=0, rtol=0)
            assert calls == ([] if n < 64 else [True])
    calls.clear()
    with net[2].register_forward_hook(output_hook(lambda y: y + 1)):
        torch.testing.assert_close(spatial_forward(net, x, "auto"), net(x), atol=0, rtol=0)
    assert not calls
    with pytest.raises(RuntimeError, match="matching spatial bias"):
        op(x, layer.weight.detach(), layer.bias.detach()[:1], True)
    with pytest.raises(RuntimeError, match="FP64 inference"):
        op(x, net[0].weight, net[0].bias, True)


@pytest.mark.gpu
@torch.no_grad()
def test_occupied_projection_matches_fp64_dense_for_partial_tiles(native_namespace):
    if native_namespace is None:
        pytest.skip("requires the native occupied projection operator")
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(218)
    op = native_namespace.occupied_projection
    narrow = [(n, n) for n in range(8, 16)]
    wide = [(18, 9), (24, 6), (32, 8), (40, 10), (48, 16), (56, 14), (64, 8)]
    for width, order in narrow + [(16, 8)] + wide:
        batch, sites, features = 197, 13, 80
        a, w, b = (
            torch.randn(shape, dtype=torch.float64, device=device, generator=gen)
            for shape in ((batch, features), (sites * width, features), (sites * width,))
        )
        occupation = torch.randint(3, (batch, sites), device=device, generator=gen)
        occupation[:, 0] = 0
        occupation[:, 1] = 2
        occupation[1:, 2] = 0
        occupation[0, 2] = 1
        active = (
            (occupation[:, None, :, None] != 0)
            .expand(-1, width // order, -1, order)
            .reshape(batch, -1)
        )
        ref = torch.where(active, torch.nn.functional.linear(a, w, b), 0)
        actual = op(a, w, b, occupation, order)
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-13)
        assert not actual[~active].count_nonzero()
        if (width, order) == wide[-1]:
            assert op(a[:0], w, b, occupation[:0], order).shape == (0, len(b))
            with pytest.raises(RuntimeError, match="feature width"):
                op(a[:, 1:].contiguous(), w[:, 1:].contiguous(), b, occupation, order)
            with pytest.raises(RuntimeError, match="orbital columns"):
                op(a, w, b, occupation, 3)
            with pytest.raises(RuntimeError, match="contiguous"):
                op(a, w, b, occupation.to(torch.int32), order)


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_product_digits_and_guarded_retries(distributed_device, monkeypatch):
    from fractions import Fraction
    from math import ulp

    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels, initial_moment_scope
    from nqs_torch.models._ops._spatial_factors import _occupied_projection

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial products")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import spatial

    gen = torch.Generator(device=device).manual_seed(938)
    batch, sites, sets, order, width = 12545, 12, 3, 5, 128
    layer = nn.Linear(width, sets * sites * order, device=device, dtype=torch.float64)
    layer.weight.uniform_(-0.125, 0.125, generator=gen)
    layer.bias.uniform_(-1, 1, generator=gen)
    reshape = nn.Unflatten(1, (sets, sites, order))
    x = torch.randn(batch, width, generator=gen, device=device, dtype=torch.float64)
    occ = torch.randint(3, (batch, sites), generator=gen, device=device)
    occ[:16].fill_(1)
    occ[-1].zero_()
    x[0].uniform_(0.5, 1.0, generator=gen)
    x[0, 0] = 1 - 2.0**-53
    layer.weight[0].uniform_(0.05, 0.1, generator=gen)
    x[1].zero_()
    x[2, 1] = 2.0**-60
    x[3, 0] = 2.0**-1050
    x[4].mul_(2.0**920)
    x[5, 0] = float("nan")
    x[6, 0] = float("inf")
    layer.weight[1].zero_()
    layer.weight[1, 0] = 1
    layer.bias[1] = -1
    x[7, 0] = 1 + 2.0**-50
    layer.weight[2, 2] = 2.0**-80
    monkeypatch.setattr(_native, "native_operator", lambda *_: None)

    def evaluate(limit):
        return _occupied_projection(layer, reshape, x, occ, order, limit)

    live = (
        x.untyped_storage().nbytes() + occ.untyped_storage().nbytes() + 8 * batch * len(layer.bias)
    )
    assert evaluate(live + 4 * sites * (batch + 1)) is None
    split = spatial._digits
    panels = []

    def record(tensor):
        panels.append(len(tensor))
        return split(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(spatial, "_digits", record)
        actual = evaluate(1 << 28)
        assert panels == [len(layer.bias), batch]
        panels.clear()
        narrow = evaluate(live + (12 << 20))
        assert panels == [len(layer.bias), 8192, batch - 8192]
        torch.testing.assert_close(narrow, actual, rtol=0, atol=0, equal_nan=True)
    ref = torch.where(occ[:, None, :, None] != 0, reshape(layer(x)), 0)
    torch.testing.assert_close(actual, ref, rtol=2e-12, atol=2e-13, equal_nan=True)
    torch.testing.assert_close(actual, evaluate(1 << 28), rtol=0, atol=0, equal_nan=True)
    assert actual[7, 0, 0, 1] == 2.0**-50
    exact = Fraction(float(layer.bias[0])) + sum(
        Fraction(a) * Fraction(b)
        for a, b in zip(x[0].tolist(), layer.weight[0].tolist(), strict=True)
    )
    assert abs(float(actual[0, 0, 0, 0]) - float(exact)) <= 4 * ulp(float(exact))

    def small(n):
        return _occupied_projection(layer, reshape, x[:n], occ[:n], order, 1 << 28)

    assert small(512) is None
    with initial_moment_scope(True):
        assert small(1024) is None
        with graph_kernels():
            assert small(255) is None
            torch.testing.assert_close(small(256), actual[:256], atol=0, rtol=0, equal_nan=True)


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_projection_cancellation_across_retry_quadrants(distributed_device):
    from fractions import Fraction

    from nqs_torch._backend import nvidia_arch

    if nvidia_arch(distributed_device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models.spatial import occupied_projection

    gen = torch.Generator(device=distributed_device).manual_seed(101)
    rows, sites, order, sets = 67, 13, 5, 5
    occupied = torch.ones((rows, sites), device=distributed_device, dtype=torch.int64)
    occupied[1::2, 1:] = 0
    for width in (128, 320, 512):
        x = torch.empty(rows, width, dtype=torch.float64, device=distributed_device).uniform_(
            0.125, 0.375, generator=gen
        )
        w = torch.empty(
            sets * sites * order, width, dtype=torch.float64, device=distributed_device
        ).uniform_(0.125, 0.375, generator=gen)
        bias = torch.zeros(len(w), dtype=torch.float64, device=distributed_device)
        x[:, 0] = w[:, 0] = 0.3125  # Both row scales are exactly one.
        threshold = 12288 * width * 2.0**-40
        exact = {}
        for i, j in ((0, 0), (17, 9), (33, 17), (63, 24)):
            col = (j // order * sites) * order + j % order
            dot = sum(
                Fraction(a) * Fraction(b)
                for a, b in zip(x[i].tolist(), w[col].tolist(), strict=True)
            )
            bias[col] = -float(dot) + 1.01 * threshold
            exact[i, col] = dot + Fraction(float(bias[col]))
            # Force the other half of this tile to retry without changing accepted dots.
            x[i ^ 16, 3] = 2.0**-80
        actual = occupied_projection(x, w, bias, occupied, order, 1 << 26)
        assert actual is not None
        for pos, expected in exact.items():
            assert expected > threshold
            assert abs(Fraction(float(actual[pos])) - expected) <= 4 * 2**-53 * float(expected)
        dense = torch.nn.functional.linear(x, w, bias).view(rows, sets, sites, order)
        ref = dense.masked_fill(occupied[:, None, :, None] == 0, 0)
        torch.testing.assert_close(actual.view_as(dense), ref, rtol=2e-13, atol=2e-13)


@pytest.mark.distributed
@torch.no_grad()
def test_occupied_projection_dispatch_and_fallback(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch.models._ops import _spatial_factors
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    # Exercise the direct FP64 fallback independently of the wider integer expansion.
    monkeypatch.setattr(_spatial_factors, "use_spatial_products", lambda *_: False)
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada spatial projection")
    native = _native.native_operator
    op = native(device, "occupied_projection")
    if op is None:
        pytest.skip("requires native occupied projection")
    calls = []

    def lookup(device, name):
        if name != "occupied_projection":
            return native(device, name)

        def project(*args):
            calls.append(len(args[0]))
            return op(*args)

        return project

    torch.manual_seed(711)
    sites, order, sets = 24, 8, 4
    model = SpinAdaptedNNBF(
        _sz(sites, order, 0),
        two_s=0,
        n_orbital_sets=sets,
        hidden_sizes=(512,),
        decomposition="singlet_quadrature",
    ).to(device)
    x = torch.randint(3, (4177, sites), device=device)
    net = model.backbone
    assert isinstance(net, nn.Sequential)
    ref = net(x)
    monkeypatch.setattr(_native, "native_operator", lookup)
    out = spatial_forward(net, x, "auto", order=order, budget=1 << 30)
    assert calls == [len(x)]
    torch.testing.assert_close(
        out, torch.where(x[:, None, :, None] != 0, ref, 0), atol=2e-13, rtol=1e-13
    )
    for execution, limit in (("torch", 1 << 30), ("auto", 1)):
        torch.testing.assert_close(
            spatial_forward(net, x, execution, order=order, budget=limit), ref, atol=0, rtol=0
        )
    with net[-2].register_forward_hook(output_hook(lambda v: v * 2)):
        torch.testing.assert_close(
            spatial_forward(net, x, "auto", order=order, budget=1 << 30), 2 * ref
        )
    assert calls == [len(x)]
    ada = torch.cuda.get_device_capability(device) == (8, 9)
    for count in (255, 256, 1023, 2047, 2048, 2713):
        values = spatial_forward(net, x[:count], "auto", order=order, budget=1 << 30)
        dense = net(x[:count])
        if count >= (256 if ada else 2048):
            dense = torch.where(x[:count, None, :, None] != 0, dense, 0)
        torch.testing.assert_close(values, dense, atol=2e-13, rtol=2e-13)
    assert calls == ([len(x), 256, 1023, 2047, 2048, 2713] if ada else [len(x), 2048, 2713])
    # Compare the complete spin sum with dense execution on these same physical states.
    gen = torch.Generator(device=device).manual_seed(501)
    ids = torch.randint(model.space.index.dimension, (7103,), generator=gen, device=device)
    rows = model.space.index.unrank(ids)
    calls.clear()
    y = model.amplitude(rows)
    assert calls
    monkeypatch.setattr(
        _native,
        "native_operator",
        lambda dev, name: None if name == "occupied_projection" else native(dev, name),
    )
    z = model.amplitude(rows)
    torch.testing.assert_close(y, z, atol=1e-15, rtol=2e-11)
    assert torch.equal(y == 0, z == 0)


@pytest.mark.distributed
@torch.no_grad()
def test_short_spatial_panels_preserve_spin_sums_and_workspace(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels
    from nqs_torch.memory import _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial panels")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import spatial

    native = _native.native_operator
    op = native(device, "occupied_projection")
    if op is None:
        pytest.skip("requires native projection")
    calls = []

    def track(name, kernel):
        def call(*args):
            calls.append((name, len(args[0])))
            return kernel(*args)

        return call

    monkeypatch.setattr(
        _native,
        "native_operator",
        lambda d, n: track("native", op) if n == "occupied_projection" else native(d, n),
    )
    monkeypatch.setattr(
        spatial, "occupied_projection", track("triton", spatial.occupied_projection)
    )

    gen = torch.Generator(device=device).manual_seed(158)
    torch.manual_seed(81)
    for electrons, width in ((10, 128), (30, 128), (30, 256)):
        model = SpinAdaptedNNBF(
            _sz(20, electrons, 0),
            two_s=0,
            hidden_sizes=(width,),
            decomposition="singlet_quadrature",
        ).to(device)
        ids = torch.randint(model.space.index.dimension, (321,), generator=gen, device=device)
        rows = model.space.index.unrank(ids)
        calls.clear()
        with _inference_workspace(1):
            dense = model.amplitude(rows)
        eager = model.amplitude(rows)
        assert calls == ([("native", len(rows))] if width == 256 else [])
        torch.testing.assert_close(eager, dense, atol=1e-15, rtol=2e-11)
        assert torch.equal(eager == 0, dense == 0)
        with graph_kernels():
            for size, kernel in ((255, "native"), (256, "triton"), (321, "triton")):
                calls.clear()
                actual = model.amplitude(rows[:size])
                assert calls == [(kernel, size)]
                with _inference_workspace(1):
                    dense = model.amplitude(rows[:size])
                assert calls == [(kernel, size)]
                torch.testing.assert_close(actual, dense, atol=1e-15, rtol=2e-11)
                assert torch.equal(actual == 0, dense == 0)
