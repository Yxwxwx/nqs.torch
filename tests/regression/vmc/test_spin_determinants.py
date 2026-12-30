"""Device spin products, cofactor identities and grouped determinant tiles."""

import numpy as np
import pytest
import torch
from torch.func import jacrev, vmap

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient._log_derivatives import LogDerivatives
from nqs_torch.hamiltonian._rows import Connections
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import SpinExpansion, prepare_spin_expansion
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures import required
from tests._fixtures.spin import _sector, _Spatial, _sz


@pytest.mark.gpu
@torch.no_grad()
def test_spin_product_matches_strided_orbitals_and_spin_tables():
    from nqs_torch._dispatch import use_nvidia_triton

    if not torch.cuda.is_available() or not use_nvidia_triton(torch.device("cuda")):
        pytest.skip("requires NVIDIA Triton")
    from nqs_torch._kernels.triton.models.spin_product import spin_product

    gen = torch.Generator(device="cuda").manual_seed(591)
    for order in (8, 11, 16):
        rows = torch.randn(17, 5, order, order, dtype=torch.float64, device="cuda", generator=gen)[
            :, 1::2
        ].mT
        spins = torch.randint(2, (order, len(rows)), device="cuda", generator=gen).T
        factors = torch.randn(5, order, 2, dtype=torch.float64, device="cuda", generator=gen)[1:].mT
        expected = torch.stack([factor[spins] for factor in factors], dim=1)
        product = (rows[:, :, None] * expected[:, None]).flatten(1, 2)
        actual = spin_product(rows, spins, factors)
        assert actual.is_contiguous() and torch.equal(actual, product)


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("sets", [1, 2])
def test_disposable_real_spin_tiles_preserve_nodes_and_inputs(monkeypatch, sets):
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    from nqs_torch.models._ops import _determinant, _spin_slater

    consumed = []
    consume = _determinant._consume_real_tile

    def observe(tile):
        consumed.append(tile.shape)
        return consume(tile)

    monkeypatch.setattr(_determinant, "_consume_real_tile", observe)
    generator = torch.Generator().manual_seed(397)
    batch, terms = 1024 // sets + 1, 4
    for order in (8, 11, 16):
        spatial = torch.randn(batch, sets, order, order, dtype=torch.float64, generator=generator)
        spatial[:, :, range(order), range(order)] += order
        spatial[0, :, 0] = 0
        spatial[1, :, [0, 1]] = spatial[1, :, [1, 0]]
        factors = torch.ones(terms, 2, order, dtype=torch.float64)
        factors[:, 1] *= 0.5
        spins = torch.arange(order).expand(batch, -1) % 2
        weights = torch.tensor([1, -0.5, 0.25, 0.25], dtype=torch.float64)
        inputs = (spatial, spins, factors, weights)
        gpu = [t.cuda() for t in inputs]
        result = _spin_slater.spin_slater(
            gpu[0].squeeze(1),
            gpu[1],
            gpu[2],
            gpu[3],
            None,
            terms,
            "auto",
            False,
            None,
            batch * sets * terms,
        )
        for a, b in zip(gpu, inputs, strict=True):
            assert torch.equal(a.cpu(), b)
        # Every term scales the same rows by 1/2. The signed weights sum to 1.
        expected = np.linalg.det(spatial.numpy()).sum(axis=1) * 0.5 ** (order // 2)
        assert result[0].real.isneginf() and result[0].imag == 0
        np.testing.assert_allclose(result.cpu().exp().numpy(), expected, atol=0, rtol=2e-12)
    target = (7, 0) if sets == 1 else (8, 9)
    assert len(consumed) == (3 if torch.cuda.get_device_capability() == target else 0)


@pytest.mark.gpu
def test_cuda_spin_adapted_auto_matches_portable(monkeypatch, native_namespace):
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    torch.manual_seed(40)
    space = _sz(6, 5, 1)
    all_x = _sector(space)
    x = all_x[:14]
    from nqs_torch import linalg

    selected = []
    dispatch = linalg.use_warp_slogdet

    def observe(matrix):
        use_warp = dispatch(matrix)
        selected.append(use_warp)
        return use_warp

    monkeypatch.setattr(linalg, "use_warp_slogdet", observe)
    for complex_output in (False, True):
        model = SpinAdaptedNNBF(space, two_s=1, backbone=_Spatial(6, 5, complex_output))
        want = model.amplitude(x)
        gradient = torch.autograd.grad(want.real.sum(), tuple(model.parameters()))
        model.to("cuda")
        with torch.no_grad():
            auto = model(all_x.cuda())
        model.execution = "torch"
        torch.testing.assert_close(model(all_x.cuda()).exp(), auto.exp(), atol=1e-11, rtol=1e-11)
        value = model.amplitude(x.cuda())
        torch.testing.assert_close(value.cpu(), want, atol=1e-12, rtol=1e-12)
        actual = torch.autograd.grad(value.real.sum(), tuple(model.parameters()))
        torch.testing.assert_close(tuple(g.cpu() for g in actual), gradient, atol=1e-11, rtol=1e-11)
    if native_namespace and torch.cuda.get_device_capability() == (7, 0):
        assert selected and all(selected)


@pytest.mark.gpu
@torch.no_grad()
def test_volta_spin_inference_uses_the_warp_workspace(monkeypatch, native_namespace):
    if native_namespace is None or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires the Volta native operators")
    space = _sz(20, 34, 0)
    plan = prepare_spin_expansion(2, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=2)
    x = space.random_states(40, generator=torch.Generator().manual_seed(831)).cuda()
    for complex_output in (False, True):
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            n_core_pairs=16,
            representation="electron",
            decomposition="projected_cp",
            spin_expansion=plan,
            backbone=_Spatial(20, 18, complex_output),
            memory_budget_bytes=8 << 20,
        ).cuda()
        original = model._tile_sizes(len(x))[0]
        with monkeypatch.context() as patch:
            from nqs_torch.models._ops import _spin_slater

            rows = []
            evaluate = _spin_slater._SpinSum.forward

            def track(spatial, *args):
                rows.append(len(spatial))
                return evaluate(spatial, *args)

            patch.setattr(_spin_slater._SpinSum, "forward", staticmethod(track))
            result = model.amplitude(x, log_scale=-70)
            assert max(rows) == (original if complex_output else len(x))
        model.execution = "torch"
        torch.testing.assert_close(result, model.amplitude(x, log_scale=-70), atol=1e-10, rtol=1e-9)


@pytest.mark.gpu
def test_gpu_real_spin_cofactors_and_custom_hamiltonian(monkeypatch):
    from nqs_torch._backend import has_triton, is_nvidia

    device = torch.device("cuda")
    if (
        not is_nvidia(device)
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in {(7, 0), (8, 9)}
        or not has_triton()
    ):
        pytest.skip("requires qualified NVIDIA hardware and Triton")
    from nqs_torch._kernels.triton.models import cofactors as kernel

    rng = np.random.default_rng(72)
    # Include two singular ranks, a pivot-column swap and a wide FP64 scale range.
    matrices = rng.normal(size=(4, 9, 9))
    matrices[1, :, 0] = matrices[1, :, 2]
    matrices[2, [0, 4]] = 0
    matrices[3] *= np.geomspace(1e-110, 1e110, 9)[:, None]
    weight = np.array([0.4, -0.2, 0.7, 0.9])
    scale = rng.normal(size=4)
    positions = np.arange(9)
    expected = np.empty_like(matrices)
    for i in positions:
        for j in positions:
            minor = matrices[:, positions != i, :][:, :, positions != j]
            sign, logabs = np.linalg.slogdet(minor)
            expected[:, i, j] = (-1) ** (i + j) * sign * weight * np.exp(logabs - scale)
    actual = kernel.cofactors(
        *(torch.as_tensor(x, device=device) for x in (matrices, weight, scale))
    )
    torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected), atol=1e-10, rtol=1e-10)

    # An independent operator and nn.Module backbone can use the normal VMC interfaces.
    class Flip:
        dtype = torch.float64

        def connections(self, states, *, execution="auto"):
            offsets = torch.arange(len(states) + 1, device=device)
            return Connections(
                torch.full((len(states),), 0.75, device=device, dtype=torch.float64),
                offsets,
                states.flip((1,)),
                torch.full((len(states),), -0.5, device=device, dtype=torch.float64),
            )

    torch.manual_seed(39)
    space = _sz(10, 8, 8)
    x = _sector(space)[[0, 12, 26, 37]].to(device)
    exact = prepare_spin_expansion(8, two_s=8, two_sz=8)
    plan = SpinExpansion(
        exact.tree,
        8,
        torch.ones((1, 8, 2), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
    )
    model = SpinAdaptedNNBF(
        space, two_s=8, decomposition="projected_cp", spin_expansion=plan, backbone=_Spatial(10, 8)
    ).to(device)
    calls = []
    launch = kernel.cofactors

    def observe(matrix, weight, scale):
        calls.append(matrix.shape)
        return launch(matrix, weight, scale)

    monkeypatch.setattr(kernel, "cofactors", observe)
    estimator = LocalEnergyEstimator()
    state = MCState(model, None, n_samples=len(x), chunk_size=2)
    estimate = state.estimate(Flip(), estimator=estimator, samples=SampleBatch(x))
    with torch.no_grad():
        expected_energy = 0.75 - 0.5 * model.amplitude(x.flip((1,))) / model.amplitude(x)
    torch.testing.assert_close(estimate.values, expected_energy.to(torch.complex128))
    derivative = LogDerivatives(model, x, chunk_size=2)
    jacobian = derivative.jacobian()
    _, force = state.expectation_gradient(estimate)
    assert any(len(shape) == 4 for shape in calls)
    assert any(len(shape) > 4 for shape in calls)
    model.execution = "torch"
    torch.testing.assert_close(jacobian, derivative.jacobian(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        force, state.expectation_gradient(estimate)[1], atol=1e-10, rtol=1e-10
    )


@pytest.mark.gpu
@torch.no_grad()
def test_large_complex_spin_tile_matches_triangular_reference():
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    from nqs_torch.models._ops._spin_slater import spin_slater

    order, batch = 10, 4096
    spatial = torch.eye(order, dtype=torch.float64, device="cuda").expand(batch, order, order)
    spins = torch.arange(batch, device="cuda")[:, None] % 2
    factors = torch.ones((4, 2, order), dtype=torch.complex128, device="cuda")
    factors[:, 1, 0] = factors.new_tensor(1j)
    factors[2, :, -1] = 0
    weights = factors.new_tensor([1, -0.5, 3, 0.25j])
    result = spin_slater(
        spatial, spins.expand(-1, order), factors, weights, 0.0, 4, "auto", False, None, 0
    )
    expected = weights.new_tensor([0.5 + 0.25j, -0.25 + 0.5j])
    torch.testing.assert_close(result, expected[spins[:, 0]], rtol=1e-12, atol=1e-12)


@pytest.mark.distributed
@pytest.mark.parametrize("order", [8, 10, 16])
def test_complex_spin_cofactors_and_nodal_derivatives(distributed_device, order, monkeypatch):
    from nqs_torch._backend import has_triton, nvidia_arch

    if nvidia_arch(distributed_device) not in {(7, 0), (8, 9)} or not has_triton():
        pytest.skip("requires Volta or Ada with Triton")
    from nqs_torch._kernels.triton.models import cofactors as kernel
    from nqs_torch.models._ops._spin_slater import spin_slater

    complex_cofactors = kernel.complex_cofactors

    device = distributed_device
    gen = torch.Generator(device=device).manual_seed(7)
    a = torch.randn(4, 2, order, order, device=device, dtype=torch.complex128, generator=gen)
    a[1, :, 0] = a[1, :, 1]
    a[2, :, :2] = 0
    a[3, :, 0] *= 1e-11
    w = a.new_tensor([1.3 + 0.4j, -0.1j])
    scale = a.real.new_tensor([1.0, -1.0, 0.0, 2.0])[:, None]
    expected = torch.empty_like(a)
    rows = torch.arange(order, device=device)
    for i in range(order):
        for j in range(order):
            minor = a[..., rows != i, :][..., rows != j]
            expected[..., i, j] = (-1) ** (i + j) * torch.linalg.det(minor) * w * (-scale).exp()
    torch.testing.assert_close(
        complex_cofactors(a, w.expand(4, -1), scale), expected, atol=1e-7, rtol=1e-9
    )
    spins = rows.expand(4, -1) % 2
    factors = torch.randn(2, 2, order, device=device, dtype=a.dtype, generator=gen)

    def evaluate(x, execution):
        return spin_slater(x, spins, factors, w, scale[:, 0], 2, execution, True, None, 0)

    x = a.real.contiguous().requires_grad_()

    def derivatives(mode):
        gradient = torch.autograd.grad(evaluate(x, mode).sum(), x)[0]
        jac = vmap(jacrev(lambda z: evaluate(z, mode).sum()))(torch.stack((x, 2 * x)))
        return gradient, jac

    calls = []

    def record(matrix, weight, scale):
        calls.append(matrix.shape)
        return complex_cofactors(matrix, weight, scale)

    monkeypatch.setattr(kernel, "complex_cofactors", record)
    reference = derivatives("torch")
    assert not calls
    torch.testing.assert_close(derivatives("auto"), reference, atol=1e-7, rtol=1e-9)
    assert calls

    # A one-element conjugate imaginary view can be contiguous with a lazy sign.
    shift = a.new_tensor([0.75j]).conj().imag
    assert shift.is_contiguous() and shift.is_neg()
    for dtype in (torch.float64, torch.complex128):
        eye = torch.eye(order, dtype=dtype, device=device)[None, None]
        sweep = complex_cofactors if eye.is_complex() else kernel.cofactors
        got = sweep(eye, eye.new_ones(1, 1), shift)
        torch.testing.assert_close(got, eye * (-shift).exp(), rtol=1e-12, atol=1e-12)


@pytest.mark.distributed
def test_grouped_complex_inference(distributed_device):
    from nqs_torch.models._ops._spin_slater import spin_slater

    gen = torch.Generator(device=distributed_device).manual_seed(926)

    def random(*shape, dtype=torch.float64):
        return torch.randn(*shape, device=distributed_device, dtype=dtype, generator=gen)

    spatial = random(57, 5, 10, 10)
    spins = (random(57, 10) > 0).long()
    factors = random(5, 2, 10, dtype=torch.complex128)
    weights = random(5, dtype=torch.complex128)
    with torch.no_grad():
        for real in (True, False):

            def value(mode, budget):
                return spin_slater(
                    spatial, spins, factors, weights, 0.0, 3, mode, real, None, budget
                )

            expected = value("torch", 0)
            for sets in (1, 2, 5):
                torch.testing.assert_close(
                    value("auto", 57 * 3 * sets), expected, atol=1e-8, rtol=1e-10
                )


@pytest.mark.gpu
@torch.no_grad()
def test_half_warp_spin_pivots(native_namespace):
    if native_namespace is None or not hasattr(native_namespace, "spin_slogdet"):
        pytest.skip("requires the spin_slogdet CUDA operator")
    from nqs_torch.models._ops._spin_slater import spin_slater

    gen = torch.Generator(device="cuda").manual_seed(1437)
    for n in range(8, 17):
        b = 3301
        a = torch.randn(b, n, n, generator=gen, dtype=torch.float64, device="cuda")
        a.diagonal(dim1=1, dim2=2).add_(n)
        a[::2, [0, 1]] = a[::2, [1, 0]]
        a[0, 0] = 0.0
        spins = torch.randint(2, (b, n), generator=gen, device="cuda")
        f = torch.rand(5, 2, n, generator=gen, dtype=a.dtype, device="cuda") + 0.5
        w = a.new_tensor([0.25, -0.01, 0.5, 0.2, 0.125])
        signs, logs = native_namespace.spin_slogdet(a, spins, f)
        matrix = a[:, None] * f[torch.arange(5, device=a.device)[None, :, None], spins[:, None, :]]
        expected = torch.linalg.slogdet(matrix)
        torch.testing.assert_close(signs, expected.sign, atol=0, rtol=0)
        torch.testing.assert_close(logs, expected.logabsdet, atol=1e-11, rtol=1e-12)

        def evaluate(mode):
            return spin_slater(a, spins, f, w, None, 5, mode, False, None, b * 5)

        torch.testing.assert_close(evaluate("auto"), evaluate("torch"), atol=1e-10, rtol=1e-11)
        if n == 16:
            with pytest.raises(RuntimeError):
                native_namespace.spin_slogdet(a, spins[:, :-1].contiguous(), f)


@pytest.mark.distributed
@torch.no_grad()
def test_fused_orbital_sets(distributed_device):
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    gen = torch.Generator(device=device).manual_seed(643)
    b, n = 2077, 9
    a = torch.randn(b, 5, n, n, device=device, dtype=torch.float64, generator=gen)
    a.diagonal(dim1=-2, dim2=-1).add_(n)
    a[::2, 1, [0, 1]] = a[::2, 1, [1, 0]]
    a[0, :, 0] = 0
    spins = torch.randint(2, (b, n), device=device, generator=gen)
    factors = torch.rand(5, 2, n, dtype=a.dtype, device=device, generator=gen) + 0.5
    weights = a.new_tensor([0.25, -0.23, 0.50, 0.2, 0.125])
    # Three sets fit at once, leaving a noncontiguous tail. The last term is alone.
    got = spin_slater(a, spins, factors, weights, 19.0, 4, "auto", False, None, b * 4 * 3)
    spin = factors[torch.arange(len(factors), device=device)[None, :, None], spins[:, None]]
    det = torch.linalg.det(a[:, :, None] * spin[:, None])
    expected = (det @ weights).sum(1) * a.new_tensor(-19.0).exp()
    torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.gpu
def test_indexed_spin_pivot_quotients(native_namespace):
    from fractions import Fraction

    if native_namespace is None or not hasattr(native_namespace, "indexed_spin_slogdet"):
        pytest.skip("requires indexed spin inference")
    # The next pivot subtracts the rounded quotient from an independently rounded
    # rational. An error of one ulp changes a zero pivot to a nonzero one.
    values = (2.0**-400, 1.0, 1.0 + 2.0**-52, 1.5, 2.0 - 2.0**-52, 2.0**400)
    blocks = []
    for i, d in enumerate(values):
        for x in values[: i + 1]:
            for sign in (-1, 1):
                q = float(Fraction(sign * x) / Fraction(d))
                blocks.append([[d, sign * x], [1.0, q]])
                blocks.append([[sign * x, -d], [q, -1.0]])
    a = torch.eye(8, device="cuda", dtype=torch.float64).repeat(len(blocks), 1, 1, 1)
    a[:, 0, :2, :2] = a.new_tensor(blocks)
    factors = a.new_ones(1, 2, 8)
    wave = 3 * 128 * torch.cuda.get_device_properties(a.device).multi_processor_count
    for count in (len(a) + 1, 3071, 3072, 3073, 12287, 12288, 12289, wave - 1, wave, wave + 1):
        src = torch.arange(count, device=a.device) % len(a)
        modes = (2 * torch.arange(8, device=a.device)).repeat(count, 1)
        signs, logs = native_namespace.indexed_spin_slogdet(a, modes, factors, src)
        assert (signs == 0).all() and logs.isneginf().all()


@pytest.mark.gpu
def test_indexed_spin_log_products_cover_extreme_scales(native_namespace):
    import math
    from decimal import Decimal

    if native_namespace is None or not hasattr(native_namespace, "indexed_spin_slogdet"):
        pytest.skip("requires indexed spin inference")
    op = native_namespace.indexed_spin_slogdet
    for n in range(2, 12):
        diagonals = [[2.0**e] * n for e in (-400, -77, -76, 76, 77, 400)] + [
            [(-1.25 if j == 0 else 1.125) * 2.0 ** (76 if j % 2 else -76) for j in range(n)],
            [1.0 + 2.0**-52, 1.0 - 2.0**-52] + [1.0] * (n - 2),
        ]
        a = torch.tensor(diagonals, dtype=torch.float64, device="cuda").diag_embed()[:, None]
        expected = a.new_tensor(
            [float(abs(math.prod(map(Decimal, row), start=Decimal(1))).ln()) for row in diagonals]
        )
        signs = a[:, 0, 0, 0].sign()
        factors = a.new_ones(1, 2, n)
        for rows in (len(a), 3072, 12289):
            src = torch.arange(rows, device=a.device) % len(a)
            modes = (2 * torch.arange(n, device=a.device)).repeat(rows, 1)
            sign, logabs = op(a, modes, factors, src)
            assert torch.equal(sign[:, 0], signs[src])
            torch.testing.assert_close(logabs[:, 0], expected[src], rtol=2e-15, atol=2e-13)


@pytest.mark.gpu
@torch.no_grad()
def test_indexed_spin_tiles(native_namespace):
    from nqs_torch.models._ops._spin_slater import indexed_spin_slater

    if native_namespace is None or not hasattr(native_namespace, "indexed_spin_slogdet"):
        pytest.skip("requires indexed spin inference")
    op = native_namespace.indexed_spin_slogdet
    gen = torch.Generator(device="cuda").manual_seed(284)
    for n in (*range(2, 13), 16):
        a = torch.randn(13, 3, n + 3, n, generator=gen, dtype=torch.float64, device="cuda")
        a[:, :, :n].diagonal(dim1=-2, dim2=-1).add_(n)
        a[0].zero_()
        src = torch.arange(39, device=a.device) % 13
        order = torch.rand(len(src), n, device=a.device, generator=gen).argsort(1)
        spin = torch.randint(2, order.shape, device=a.device, generator=gen)
        modes = 2 * order + spin
        factors = torch.rand(5, 2, n, device=a.device, generator=gen, dtype=a.dtype) + 0.5
        w = a.new_tensor([0.1, -0.2, 0.4, 0.2, 0.8])
        gathered = a[src].gather(2, order[:, None, :, None].expand(-1, 3, -1, n))
        selected = factors[torch.arange(len(w), device=a.device)[None, :, None], spin[:, None]]
        matrix = gathered[:, :, None] * selected[:, None]
        sign, logabs = op(a, modes, factors, src)
        expected = torch.linalg.slogdet(matrix)
        torch.testing.assert_close(sign, expected.sign.flatten(1), rtol=0, atol=0)
        torch.testing.assert_close(logabs, expected.logabsdet.flatten(1), rtol=1e-12, atol=1e-11)
        phase = 1 - 2 * (src & 1)
        minimum = 128 * sign.numel() + factors.nbytes
        assert indexed_spin_slater(a, modes, src, factors, w, 0.0, phase, minimum - 1) is None
        values = indexed_spin_slater(a, modes, src, factors, w, 24.0, phase, 1 << 17)
        if torch.cuda.get_device_capability() == (8, 9) or (
            n >= 8 and torch.cuda.get_device_capability() == (7, 0)
        ):
            direct = (torch.linalg.det(matrix) @ w).sum(1) * phase * a.new_tensor(-24.0).exp()
            torch.testing.assert_close(values, direct, rtol=1e-10, atol=1e-11)
        if (
            n >= 8
            and torch.cuda.get_device_capability() == (8, 9)
            and hasattr(native_namespace, "indexed_complex_slogdet")
        ):
            plan = torch.complex(factors, factors.flip(1) - 1)
            coeff = torch.complex(w, w.flip(0))
            chosen = plan[torch.arange(len(w), device=a.device)[None, :, None], spin[:, None]]
            z = (gathered[:, :, None] * chosen[:, None]).cpu()
            ref = (torch.linalg.det(z) @ coeff.cpu()).sum(1).real * phase.cpu()
            bound = 256 * sign.numel() + plan.nbytes
            args = a, modes, src, plan, coeff, 24.0, phase
            assert indexed_spin_slater(*args, bound) is None
            assert indexed_spin_slater(*args, bound - 1, real_projection=True) is None
            actual = indexed_spin_slater(*args, bound, real_projection=True)
            assert actual is not None
            torch.testing.assert_close(
                actual.cpu(), ref * ref.new_tensor(-24.0).exp(), rtol=1e-10, atol=1e-10
            )
            if n == 16:
                single = indexed_spin_slater(
                    a[:, :1].contiguous(),
                    modes,
                    src,
                    plan,
                    coeff,
                    24.0,
                    phase,
                    bound,
                    real_projection=True,
                )
                assert single is not None
                one = (torch.linalg.det(z[:, 0]) @ coeff.cpu()).real * phase.cpu()
                torch.testing.assert_close(
                    single.cpu(), one * one.new_tensor(-24.0).exp(), rtol=1e-10, atol=1e-10
                )
            complex_lu = native_namespace.indexed_complex_slogdet
            signs, logs = complex_lu(a, modes, plan.conj(), src)
            reference = torch.linalg.slogdet(z.conj())
            torch.testing.assert_close(
                (signs.cpu(), logs.cpu()),
                tuple(t.flatten(1) for t in reference),
                rtol=1e-11,
                atol=1e-11,
            )
            with pytest.raises(RuntimeError):
                complex_lu(a, modes, factors, src)
        if n <= 11:
            # Cover both block sizes of the indexed row kernel on Ada.
            for trial in (factors, torch.ones_like(factors)):
                if trial is not factors:
                    a[1, :, 0, 1] = a[1, :, 0, 0]
                    a[2].mul_(1e-150)
                    a[3].mul_(1e150)
                    a[4, :, 0, 0] = 16.0
                    a[4, :, 0, 1] = -(16.0 + 2.0**-48)
                    a[5, :, 1, 1] = -0.0
                    a[6].mul_(2.0**-400)
                    a[7].mul_(2.0**397)
                    a[8, :, 0, 1] = 2.0**-1040
                    a[9, :, 0, :2] = a.new_tensor([2.0**400, -(2.0**-400)])
                small = op(a, modes, trial, src)
                for repeat in (6, 23):
                    large = op(a, modes.repeat(repeat, 1), trial, src.repeat(repeat))
                    for x, y in zip(small, large, strict=True):
                        torch.testing.assert_close(x.repeat(repeat, 1), y, rtol=0, atol=0)
            modes = modes.repeat(23, 1)
            src = src.repeat(23)
            a[10].fill_(float("nan"))
            a[11].fill_(float("inf"))
            _, nonfinite = op(a, modes, factors, src)
            assert nonfinite[(src == 10) | (src == 11)].isnan().all()
        src[0] = -1
        modes[-2, -1] = 1 << 32
        modes[-1, 0] = 2 * a.size(2)
        _, bad = op(a, modes, factors, src)
        assert bad[[0, -2, -1]].isnan().all()
        with pytest.raises(RuntimeError):
            op(a, modes, factors, src[:-1])


@pytest.mark.distributed
def test_grouped_spin_vjp_keeps_nodes_and_matrix_cap(distributed_device, monkeypatch):
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    torch.manual_seed(72)
    b, d, t, n = 9, 3, 4, 8
    a = torch.randn(b, d, n, n, device=device, dtype=torch.float64)
    a[0, :, 0] = 0
    a[1, :, :2] = 0
    f = torch.randn(t, 2, n, device=device, dtype=torch.float64)
    w = torch.randn(t, device=device, dtype=torch.float64)
    spins = torch.randint(2, (b, n), device=device)
    bits = f[torch.arange(t, device=device)[None, :, None], spins[:, None]]
    matrices = a[:, :, None] * bits[:, None]
    ids = torch.arange(n, device=device)
    indices = ids.expand(n, n)[~torch.eye(n, device=device, dtype=torch.bool)].reshape(n, n - 1)
    minors = matrices[..., indices[:, None, :, None], indices[None, :, None, :]]
    signed = (1 - 2 * ((ids[:, None] + ids) % 2)) * torch.linalg.det(minors)
    calls = []
    original = cofactors.cofactors

    def track(m, *args):
        calls.append(m.shape[:-2])
        return original(m, *args)

    monkeypatch.setattr(cofactors, "cofactors", track)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    a.requires_grad_()
    for scale in (a.new_tensor(1.0), torch.linspace(-2, 3, b, device=device, dtype=torch.float64)):
        factor = torch.exp(-scale).reshape(-1, 1, 1) * w
        value = (torch.linalg.det(matrices) * factor).sum((1, 2))
        grad = (signed * bits[:, None] * factor[..., None, None]).sum(2)
        assert grad[0].abs().max() > 0 and grad[1].count_nonzero() == 0
        for cap in (b * d * t, b * d * t - 1):
            calls.clear()
            out = spin_slater(a, spins, f, w, scale, t, "auto", False, None, cap)
            actual = torch.autograd.grad(out.sum(), a)[0]
            assert calls == ([(b, d, t)] if cap == b * d * t else [(b, t)] * d)
            torch.testing.assert_close(out, value, atol=1e-10, rtol=1e-11)
            torch.testing.assert_close(actual, grad, atol=1e-10, rtol=1e-11)


@pytest.mark.distributed
def test_factor_scratch_groups_orbitals_without_overriding_the_model_cap(
    distributed_device, monkeypatch
):
    from nqs_torch.memory import _inference_budget, _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    torch.manual_seed(813)
    space = _sz(10, 8, 8)
    x = _sector(space)[:16].to(device)
    plan = SpinExpansion(
        prepare_spin_expansion(8, two_s=8, two_sz=8).tree,
        8,
        torch.ones((1, 8, 2), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
    )
    calls = []
    original = cofactors.cofactors

    def record(m, *args, **kwargs):
        calls.append(m.shape[:-2])
        return original(m, *args, **kwargs)

    monkeypatch.setattr(cofactors, "cofactors", record)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    energy = torch.linspace(-1, 1, len(x), device=device, dtype=torch.float64)
    weights = torch.full_like(energy, 1 / len(x))
    estimate = MonteCarloEstimate(SampleBatch(x), energy, weights, weights @ energy)
    for cap in (None, 1 << 18):
        model = SpinAdaptedNNBF(
            space,
            two_s=8,
            decomposition="projected_cp",
            spin_expansion=plan,
            n_orbital_sets=4,
            hidden_sizes=(12,),
            memory_budget_bytes=cap,
        ).to(device)
        # Exercise the default with a small fixture instead of allocating 256 MiB.
        monkeypatch.setattr(model, "_operator_budget", 1 << 18)
        layout = model.log_derivative_factors()
        calls.clear()
        assert layout is not None
        narrow = layout.evaluate(x)
        assert calls == [(16, 1)] * 4
        calls.clear()
        with _inference_workspace(4 << 20):
            wide = layout.evaluate(x)
        assert calls == ([(16, 4, 1)] if cap is None else [(16, 1)] * 4)
        assert wide is not None and narrow is not None
        torch.testing.assert_close(wide[0], narrow[0], rtol=0, atol=0)
        calls.clear()
        result = MinSR(0.1, memory_budget_bytes=4 << 20)._direction_with_force(
            model, estimate, chunk_size=len(x), parallel=SampleParallel()
        )
        assert calls == ([(16, 4, 1)] if cap is None else [(16, 1)] * 4)
        assert result is not None and result[0].direction.isfinite().all()
        assert model._operator_budget == 1 << 18 and _inference_budget.get() is None


@pytest.mark.distributed
def test_ada_cofactor_grouping_preserves_weighted_nodes(distributed_device, monkeypatch):
    from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jvp_functional
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    generator = torch.Generator(device=device).manual_seed(1827)
    original = cofactors.cofactors
    calls = []

    def track(m, w, scale):
        assert cofactors.cofactor_warps(m) == 1
        calls.append(m.numel() // m.shape[-1] ** 2)
        return original(m, w, scale)

    monkeypatch.setattr(cofactors, "cofactors", track)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    b, d, t = 513, 4, 2
    for n in (9, 10, 15, 16):
        spatial = torch.randn(b, d, n, n, dtype=torch.float64, device=device, generator=generator)
        spatial[::3, :, 0].zero_()
        spatial[1::5, :, :2].zero_()
        spatial[::7, :, :, 0] *= 1e-120
        spatial[::7, :, :, 2] *= 1e120
        spatial.requires_grad_()
        spins = torch.randint(2, (b, n), device=device, generator=generator)
        factors = torch.randn(t, 2, n, dtype=torch.float64, device=device, generator=generator)
        weights = torch.randn(t, dtype=torch.float64, device=device, generator=generator)
        scales = torch.randn(b, dtype=torch.float64, device=device, generator=generator)
        results = []
        for cap in (b * d * t - 1, b * d * t):
            calls.clear()
            out = spin_slater(spatial, spins, factors, weights, scales, t, "auto", False, None, cap)
            results.append((out, torch.autograd.grad(out.sum(), spatial)[0]))
            assert calls == ([b * d * t] if cap == b * d * t else [b * t] * d)
        torch.testing.assert_close(*results, rtol=0, atol=0)
        assert results[1][1][0].abs().max() > 0 and results[1][1][1].count_nonzero() == 0

        model = torch.nn.Module()
        model.register_parameter("spatial", torch.nn.Parameter(spatial))
        layout = RealParameterLayout(model)
        direction = torch.randn(
            spatial.shape, dtype=spatial.dtype, device=device, generator=generator
        )
        calls.clear()
        actual = parameter_jvp_functional(
            lambda m: spin_slater(
                m.spatial,
                spins,
                factors,
                weights,
                scales,
                t,
                "auto",
                False,
                None,
                b * d * t,
            ),
            layout,
            direction.flatten(),
        )
        assert calls == [b * d * t]
        expected = (results[0][1] * direction).sum((-1, -2)).sum(1)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=1e-10)
        assert model.spatial is layout.parameters[0]
        constant = parameter_jvp_functional(lambda _: weights, layout, direction.flatten())
        assert not constant.count_nonzero()


@pytest.mark.distributed
@torch.no_grad()
def test_indexed_spin_dispatch(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._kernels.native.cuda.local_energy import unique

    device = distributed_device
    original = _native.native_operator
    if (
        device.type != "cuda"
        or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}
        or original(device, "indexed_spin_slogdet") is None
    ):
        pytest.skip("requires Volta or Ada indexed spin inference")
    torch.manual_seed(179)
    calls = []
    enabled = True

    def lookup(dev, name):
        if name != "indexed_spin_slogdet":
            return original(dev, name)
        if not enabled:
            return None

        def capture(*args):
            calls.append(len(args[1]))
            return required(original(dev, name))(*args)

        return capture

    hashed = []
    native_unique = unique.try_unique_codes

    def pack(codes):
        if not enabled:
            return None
        result = native_unique(codes)
        assert result is not None
        hashed.append(len(codes))
        return result

    monkeypatch.setattr(unique, "try_unique_codes", pack)
    monkeypatch.setattr(_native, "native_operator", lookup)
    for rep, sets in (("electron", 3), ("hole", 3), ("electron", 1), ("hole", 1)):
        space = _sz(12, 10 if rep == "electron" else 14, 0)
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            representation=rep,
            n_orbital_sets=sets,
            hidden_sizes=(16,),
            decomposition="singlet_quadrature",
            memory_budget_bytes=512 << 20,
        ).to(device)
        ids = torch.randint(space.index.dimension, (2301 if sets == 1 else 1621,), device=device)
        x = space.index.unrank(ids)
        x = torch.cat((x, ((x & 1) << 1) | (x >> 1)))
        shift = torch.linspace(-3, 1, len(x), device=device, dtype=torch.float64)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
        hashed.clear()
        enabled = False
        reference = model.amplitude(x, log_scale=shift)
        calls.clear()
        enabled = True
        actual = model.amplitude(x, log_scale=shift)
        assert sum(hashed) == sum(calls) == len(x)
        torch.testing.assert_close(actual, reference, atol=1e-13, rtol=1e-10)
        calls.clear()
        enabled = False
        expected = model.amplitude(x[:311], log_scale=shift[:311])
        enabled = True
        result = model.amplitude(x[:311], log_scale=shift[:311])
        ada = torch.cuda.get_device_capability(device) == (8, 9)
        assert calls == ([311] if ada or sets > 1 else [])
        torch.testing.assert_close(result, expected, atol=2e-15 if ada and calls else 0, rtol=0)
        if sets == 1:
            # Graph capture cannot collapse repeated keys. Compare to the ordinary
            # indexed LU on the same rows and the independent gathered reference.
            calls.clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = model.amplitude(x, log_scale=shift)
            graph.replay()
            assert calls == [len(x)]
            torch.testing.assert_close(result, actual, atol=0, rtol=0)
            torch.testing.assert_close(result, reference, atol=1e-13, rtol=1e-10)
            continue
        # The gathered path splits these three orbital sets as two plus one.
        budget = len(x) * model.n_spin_terms * 192 * model.n_effective_electrons**2
        monkeypatch.setattr(model, "_operator_budget", budget)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        enabled = False
        grouped = model.amplitude(x, log_scale=shift)
        enabled = True
        calls.clear()
        hashed.clear()
        repeated = model.amplitude(x, log_scale=shift)
        assert not hashed
        assert sum(calls) == (0 if ada else len(x))
        torch.testing.assert_close(repeated, grouped, atol=0, rtol=0)


@pytest.mark.distributed
@torch.no_grad()
def test_fused_spin_reduction_retains_fp64_nodes(distributed_device):
    from nqs_torch.models._ops._spin_slater import _weighted_sum

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(4122)
    n = 2051
    for sets, terms in ((1, 6), (4, 3), (3, 5), (4, 8)):
        width = sets * terms
        w = torch.randn((terms, 2), dtype=torch.float64, device=device, generator=gen)[:, 0]
        if terms > 4:
            w[-1] = 0
        v = torch.randn((n, width), dtype=torch.float64, device=device, generator=gen)
        signs, logs = v.sign(), v.abs().log()
        signs[0], logs[0] = 0, -torch.inf
        logs[1, 0] = torch.nan
        logs[2, 0] = torch.inf
        logs[3:6] += 800
        logs[6:10] -= 800
        if sets % 2 == 0:
            signs[10::3, width // 2 :] = -signs[10::3, : width // 2]
            logs[10::3, width // 2 :] = logs[10::3, : width // 2]
        phase = 1 - 2 * (torch.arange(n, device=device) & 1)
        weights = w.repeat(sets)
        magnitudes = logs + weights.abs().log()
        peak = magnitudes.amax(1)
        peak = peak.masked_fill(peak.isneginf(), 0)
        values = (signs * weights.sgn() * (magnitudes - peak[:, None]).exp()).sum(1) * phase
        expected_log = values.abs().log() + peak
        reference = torch.complex(expected_log, (values < 0).double() * torch.pi)
        y = _weighted_sum(signs, logs, w, phase, None)
        torch.testing.assert_close(y, reference, atol=0, rtol=0, equal_nan=True)
        assert y is not None
        torch.testing.assert_close(y.real.isneginf(), values == 0)
        for shift in (peak.nan_to_num(), peak.new_zeros(())):
            expected = values.sign() * (expected_log - shift).exp()
            scaled = _weighted_sum(signs, logs, w, phase, shift)
            torch.testing.assert_close(scaled, expected, atol=0, rtol=0, equal_nan=True)
