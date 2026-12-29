"""Relative damping versus independent complex, weighted normal equations."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR
from nqs_torch.optimizer._excited_solver import solve_natural_gradient
from nqs_torch.sampler import SampleBatch
from nqs_torch.vqs._mc_state import MonteCarloEstimate
from tests._fixtures import required


@pytest.mark.distributed
@torch.no_grad()
def test_principal_submatrix_uses_column_major_storage(distributed_device):
    from nqs_torch._dispatch import use_gram_reductions

    if not use_gram_reductions(distributed_device):
        pytest.skip("requires Ada")
    from nqs_torch._kernels.triton.linalg.gram import principal_submatrix

    a = torch.arange(197**2, dtype=torch.float64, device=distributed_device).view(197, 197)
    rows = torch.arange(191, 5, -3, device=distributed_device)
    result = principal_submatrix(a, rows)
    assert result.stride() == (1, len(rows))
    assert torch.equal(result, a.index_select(0, rows).index_select(1, rows))


@pytest.mark.distributed
@torch.no_grad()
def test_repeated_gram_keeps_independent_rhs_and_retries(distributed_device, monkeypatch):
    from nqs_torch.optimizer import _ntk

    parallel = SampleParallel(dist.group.WORLD)
    x = torch.tensor(
        [[1, 0], [0, 1], [1, 0], [2, 1], [2, 1], [1, 0]],
        dtype=torch.float64,
        device=distributed_device,
    )
    rhs = torch.tensor([0, 1, -3, 2, -4, 7], dtype=torch.float64, device=distributed_device)
    gram = x @ x.T
    eye = torch.eye(len(x), dtype=torch.float64, device=distributed_device)
    solve = _ntk.solve_repeated_gram
    assert solve(eye, rhs, 0.1, 1e-8) is None
    answer = solve(gram, rhs, 0.1, 1e-8)
    torch.testing.assert_close(
        answer, torch.linalg.solve(gram + 0.1 * eye, rhs), atol=1e-12, rtol=1e-13
    )
    inconsistent = gram.clone()
    inconsistent[0, 3] += 0.001
    assert solve(inconsistent, rhs, 0.1, 1e-8) is None

    def decline(*args):
        return None if parallel.rank == 0 else torch.zeros_like(rhs)

    monkeypatch.setattr(_ntk, "solve_repeated_gram", decline)
    w = torch.arange(1, len(x) + 1, dtype=torch.float64, device=distributed_device)
    w /= w.sum()
    design = (x - w @ x) * w.sqrt()[:, None]
    expected = torch.linalg.solve(design @ design.T + 0.1 * eye, rhs)
    actual, steps = _ntk._sample_coefficients(
        gram, w, rhs, 0.1, 1, parallel, replica=MinSR(), compact=True
    )
    assert steps == 1
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-13)


@pytest.mark.distributed
@torch.no_grad()
def test_refine_gram_preserves_fp64_system_and_retries_together(distributed_device, monkeypatch):
    from nqs_torch._dispatch import initial_moment_scope
    from nqs_torch.optimizer import _gram_solve, _ntk

    for build in (
        lambda: MinSR(solver="refine32", preconditioner="jacobi"),
        lambda: MinSR(solver="refine32", gram_storage="sharded"),
        lambda: MinSR(solver="refine32", gram_storage="auto"),
    ):
        with pytest.raises(ValueError, match="refine32"):
            build()
    parallel = SampleParallel(dist.group.WORLD)
    x = torch.arange(17 * 4, dtype=torch.float64, device=distributed_device).view(17, 4).cos()
    weights = torch.arange(1, 18, dtype=torch.float64, device=distributed_device)
    weights /= weights.sum()
    rhs = x[:, 0]
    design = (x - weights @ x) * weights.sqrt()[:, None]
    matrix = (
        design @ design.T + torch.eye(len(x), dtype=torch.float64, device=distributed_device) * 0.17
    )
    ref = torch.linalg.solve(matrix, rhs)
    saved = matrix.clone()
    assert _gram_solve.refine_gram(matrix, rhs, 1e-8, 8) is None
    wide = rhs.new_empty(22528)
    assert _gram_solve.use_gram_refinement(wide) == _gram_solve.use_gram_refinement(wide[:8192])
    assert not _gram_solve.use_gram_refinement(rhs.new_empty(22529))
    with initial_moment_scope(True):
        assert not _gram_solve.use_gram_refinement(wide)
    monkeypatch.setattr(_gram_solve, "use_gram_refinement", lambda _: True)
    assert _gram_solve.refine_gram(matrix, rhs, 1e-8, 1) is None
    singular = torch.ones((2, 2), dtype=torch.float64, device=distributed_device)
    singular.diagonal().add_(1e-12)
    assert _gram_solve.refine_gram(singular, rhs[:2], 1e-8, 8) is None
    for scale in (1.0, 1e-200, 0.0):
        direction, iterations = required(_gram_solve.refine_gram(matrix, rhs * scale, 1e-8, 8))
        assert 1 <= iterations <= 8
        torch.testing.assert_close(
            direction / (scale or 1), ref if scale else ref * 0, rtol=2e-12, atol=2e-12
        )
    assert torch.equal(matrix, saved)
    for reject in (False, True):
        if reject and parallel.rank:
            monkeypatch.setattr(_gram_solve, "refine_gram", lambda *_: None)
        actual, steps = _ntk._sample_coefficients(
            x @ x.T, weights, rhs, 0.17, 1, parallel, replica=MinSR(solver="refine32"), compact=True
        )
        assert (steps == 1) == (reject and parallel.size > 1)
        torch.testing.assert_close(actual, ref, rtol=2e-12, atol=2e-12)


@pytest.mark.distributed
@torch.no_grad()
def test_weighted_gram_and_single_rhs_solve(distributed_device, monkeypatch):
    from nqs_torch._dispatch import use_triangular_solve, use_triton_gram_center
    from nqs_torch._precision.failure import NumericalSolverError
    from nqs_torch.optimizer import _ntk, solver

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(3457)
    n = 1057
    w = torch.rand(n, device=device, generator=gen, dtype=torch.float64)
    w[::13] = 0
    w /= w.sum()
    for c in (1, 2):
        x = torch.randn(n, c, 15, device=device, generator=gen, dtype=w.dtype)
        sample = x.flatten(0, 1)
        g = sample @ sample.T
        assert use_triton_gram_center(g, w, c)
        centered = x - (x * w[:, None, None]).sum(0)
        design = (w.sqrt()[:, None, None] * centered).flatten(0, 1)
        portable = g.clone()
        _ntk._center_gram(g, w, c)
        torch.testing.assert_close(g, design @ design.T, atol=4e-16, rtol=2e-13)
        with monkeypatch.context() as patch:
            patch.setattr(_ntk, "use_triton_gram_center", lambda *args: False)
            _ntk._center_gram(portable, w, c)
        assert torch.equal(g, portable)
        g.diagonal().add_(0.125)
        answer = sample[:, 0]
        rhs = (g @ sample[:, :2])[:, 0]
        assert use_triangular_solve(g, rhs)
        old_g, old_rhs = g.clone(), rhs.clone()
        result = solver.positive_definite(g, rhs)
        torch.testing.assert_close(result, answer, rtol=3e-13, atol=2e-13)
        assert (g @ result - rhs).norm() < 1e-13 * rhs.norm()
        assert torch.equal(g, old_g) and torch.equal(old_rhs, rhs)
    g[0, 0] = -1
    with pytest.raises(NumericalSolverError, match="pivot 1"):
        solver.positive_definite(g, rhs)


@pytest.mark.gpu
def test_native_cholesky_uses_only_the_strided_lower_panel(native_namespace):
    if native_namespace is None or not hasattr(native_namespace, "cholesky_panel_"):
        pytest.skip("requires the native panel operator")
    op = native_namespace.cholesky_panel_
    gen = torch.Generator().manual_seed(118)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1, 17, 32, 33, 63, 64):
            rows = torch.randn(n, 11, dtype=torch.float64, generator=gen)
            matrix = rows @ rows.T + 0.5 * torch.eye(n, dtype=torch.float64)
            work = torch.full((87, 80), torch.nan, device="cuda", dtype=torch.float64).T
            part = work[3 : n + 3, 5 : n + 5]
            part.copy_(matrix.masked_fill(torch.ones_like(matrix).triu(1).bool(), torch.nan))
            status = torch.full((3,), -1, dtype=torch.int32, device="cuda")
            op(part, status[1])
            assert status.tolist() == [-1, 0, -1]
            assert int(work.isfinite().sum()) == n * (n + 1) // 2
            torch.testing.assert_close(
                part.cpu().tril(), torch.linalg.cholesky(matrix), rtol=2e-13, atol=2e-13
            )
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            part.copy_(torch.eye(64))
            part[19, 19] = bad
            op(part, status[0])
            assert status[0] == 20
        for invalid in (part.T, part.float(), work[:65, :65], part[:, :-1]):
            with pytest.raises(RuntimeError, match="panel"):
                op(invalid, status[0])
        with pytest.raises(RuntimeError, match="status"):
            op(part, status)

        # Known lower factor, including a partial last group of right-hand sides.
        for extra in (1, 4, 35, 3073):
            expected = torch.randn(64 + extra, 64, dtype=torch.float64, generator=gen) / 8
            top = expected[:64].tril_()
            top.diagonal().add_(2.0)
            storage = torch.full((71, 72 + extra), torch.nan, device="cuda", dtype=top.dtype)
            block = storage.T[3 : 67 + extra, 5:69]
            block.copy_(expected @ top.T)
            block[:64].masked_fill_(torch.ones_like(top, device="cuda").triu(1).bool(), torch.nan)
            op(block, status[1])
            assert status[1] == 0
            assert int(storage.isfinite().sum()) == 64 * extra + 64 * 65 // 2
            torch.testing.assert_close(block.cpu().tril(), expected, rtol=2e-13, atol=2e-13)


@pytest.mark.gpu
def test_lower_gram_preserves_strided_features_and_unused_triangle(native_namespace):
    if native_namespace is None or not hasattr(native_namespace, "syrk_lower_"):
        pytest.skip("requires the native triangular Gram operator")
    op = native_namespace.syrk_lower_
    gen = torch.Generator(device="cuda").manual_seed(74)
    matrix = torch.randn(73, 58, generator=gen, device="cuda", dtype=torch.float64)
    rows = matrix[:, 3:37]
    before = matrix.clone()
    out = rows.new_full((73, 73), torch.nan)
    op(out, rows)
    expected = (rows[:, None] * rows[None]).sum(-1)
    torch.testing.assert_close(out.tril(), expected.tril(), atol=4e-14, rtol=1e-13)
    assert torch.equal(matrix, before)
    assert torch.isnan(out).sum().item() == 73 * 72 // 2
    if hasattr(native_namespace, "syrk_upper_"):
        saved = out.tril(-1)
        upper = matrix[:, 11:55]
        native_namespace.syrk_upper_(out, upper)
        expected = (upper[:, None] * upper[None]).sum(-1)
        assert torch.equal(out.tril(-1), saved)
        torch.testing.assert_close(out.triu(), expected.triu(), atol=4e-14, rtol=1e-13)
    with pytest.raises(RuntimeError, match="separate"):
        op(out, out)
    with pytest.raises(RuntimeError, match="strides"):
        op(out, rows[:, ::2])
    with pytest.raises(RuntimeError, match="FP64"):
        op(out, rows.float())


@pytest.mark.distributed
@torch.no_grad()
def test_replicated_factor_products_below_the_large_syrk_threshold(distributed_device):
    from nqs_torch._dispatch import use_gram_reductions, use_triangular_factors

    device = distributed_device
    if not use_gram_reductions(device):
        pytest.skip("Ada factor products")
    from nqs_torch._kernels.triton.linalg.gram import add_factor_gram

    n = 768
    assert use_triangular_factors(device, n)
    rng = torch.Generator(device=device).manual_seed(530)
    packet = torch.randn(n, 1344, dtype=torch.float64, device=device, generator=rng)
    a, d = packet[:, :512], packet[:, 512:1312]
    d[:, ::3] *= 2.0**-51
    d[:2].zero_()
    d[0, 0], d[0, 1], d[1, 1] = 1.0, 2.0**-180, 1.0
    gram = a.new_zeros(n, n)

    def unexpected_syrk(*args):
        pytest.fail("both panels fit")

    assert not add_factor_gram(unexpected_syrk, gram, a, d, 1)
    assert not add_factor_gram(unexpected_syrk, gram, None, d[:, :9], 1, panel_bytes=1 << 26)
    assert add_factor_gram(unexpected_syrk, gram, a, d, 1, panel_bytes=1 << 26)
    expected = (a @ a.T + 1) * (d @ d.T)
    torch.testing.assert_close(gram, expected, rtol=5e-12, atol=1e-10)
    torch.testing.assert_close(gram[0, 1], expected[0, 1], rtol=5e-13, atol=0)
    torch.testing.assert_close(gram, gram.T, rtol=0, atol=0)


@pytest.mark.distributed
@torch.no_grad()
def test_guarded_gram_panels_keep_exact_inputs_and_respect_scratch(distributed_device):
    from fractions import Fraction
    from math import ulp

    from nqs_torch._backend import nvidia_arch

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada integer products")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.linalg.products import _digits, lower_product_

    # Reconstruct base-256 digits at signed half-way ties, including a carry.
    values = [1.0, -1.0, *(n * 2.0**-79 for n in (1, 3, 5, -1, -3, -5, 255, -255))]
    digits, scale = _digits(
        torch.tensor([values], device=device, dtype=torch.float64), rounded=True
    )
    assert scale.item() == 2
    for value, column in zip(values, digits[:, 0].T.tolist(), strict=True):
        actual = sum(d << (8 * i) for i, d in enumerate(reversed(column)))
        assert actual == round(Fraction(value) * 2**78)

    generator = torch.Generator(device=device).manual_seed(2992)
    for n, width in ((65, 61), (64, 192), (79, 800), (64, 1024)):
        rows = torch.randn((n, width + 7), dtype=torch.float64, generator=generator, device=device)[
            :, 3 : 3 + width
        ]
        rows[:2].uniform_(0.1, 1, generator=generator)
        rows[2].zero_()
        rows[3, 1] = 2.0**-1040
        rows[4, 2] = 2.0**-59
        rows[5].fill_(1)
        rows[6].fill_(-1)
        rows[6, ::2] = 1
        rows[6, -1] -= width % 2
        rows[6, 0] += 2.0**-42
        rows[7].mul_(2.0**465)
        rows[8, 1] = float("nan")
        before = rows.clone()
        out = rows.new_full((n, n), -923.0)
        flags = ((n + 31) // 32) * ((n + 15) // 16)
        budget = n * (18 * ((width + 63) // 64 * 64) + 4) + flags
        assert not lower_product_(out, rows, budget - 1)
        assert not lower_product_(out, rows[:-1], budget)
        assert not lower_product_(out, rows[:, :31], budget)
        assert (out == -923.0).all()
        assert lower_product_(out, rows, budget)
        expected = (rows[None] * rows[:, None]).sum(-1)
        torch.testing.assert_close(rows, before, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(
            out.tril(), expected.tril(), rtol=3e-12, atol=1e-12, equal_nan=True
        )
        assert (out.triu(1) == torch.full_like(out, -923.0).triu(1)).all()
        assert out[6, 5] == 2.0**-42
        exact = sum(Fraction(x) * Fraction(y) for x, y in zip(*rows[:2].tolist(), strict=True))
        assert abs(float(out[1, 0]) - float(exact)) <= 4 * ulp(float(exact))

        # One rejected dot must leave the entire live tile available for a single retry.
        backing = rows.new_full((n + 13, n + 13), 1.0)
        lower = backing.T[13:, 13:]
        assert not lower_product_(out, rows, budget, subtract=True)
        assert not lower_product_(lower, rows, budget - 1, subtract=True)
        assert (backing == 1).all()
        assert lower_product_(lower, rows, budget, subtract=True)
        torch.testing.assert_close(
            lower, 1 - expected.tril(), rtol=3e-12, atol=2e-12, equal_nan=True
        )
        assert lower[6, 5] == 1 - 2.0**-42
        assert (backing[:13] == 1).all() and (backing[:, :13] == 1).all()


@pytest.mark.distributed
@torch.no_grad()
def test_replicated_cholesky_panels_verify_original_shift_and_retry(
    distributed_device, monkeypatch
):
    from nqs_torch.optimizer import _gram_solve

    parallel = SampleParallel(dist.group.WORLD)
    n = 3617  # Both the first and last panels are short.
    positions = torch.arange(n, dtype=torch.float64, device=distributed_device)
    rhs = positions.sin()
    if not _gram_solve.use_panel_cholesky(rhs[:, None].expand(n, n), rhs):
        pytest.skip("Ada panel Cholesky")
    generator = torch.Generator(device=distributed_device).manual_seed(179)
    design = (
        torch.randn((n, 47), dtype=torch.float64, device=distributed_device, generator=generator)
        / 8
    )
    matrix = design @ design.T
    shift = 0.125
    matrix.diagonal().add_(shift)
    saved = matrix.clone()
    # Solve the equivalent small parameter-space equation independently.
    normal = design.T @ design
    normal.diagonal().add_(shift)
    expected = (rhs - design @ torch.linalg.solve(normal, design.T @ rhs)) / shift
    width = _gram_solve.cholesky_panel_width(n)
    assert width == 128
    assert _gram_solve.cholesky_panel_width(8224) == _gram_solve.cholesky_panel_width(22528) == 256
    assert _gram_solve.cholesky_panel_width(8225) == 256
    assert _gram_solve.cholesky_panel_width(22529) == _gram_solve.cholesky_panel_width(8191) == 0
    result = _gram_solve._checked_panel_solve(matrix, rhs, width, 1e-8)
    torch.testing.assert_close(result, expected, atol=1e-11, rtol=1e-11)
    diagonal = _gram_solve.panel_operator(parallel, matrix, rhs)
    if diagonal is not None:
        native = _gram_solve._checked_panel_solve(matrix, rhs, width, 1e-8, diagonal)
        torch.testing.assert_close(native, expected, atol=1e-11, rtol=1e-11)
        assert _gram_solve._checked_panel_solve(matrix.T, rhs, width, 1e-18, diagonal) is None
    with monkeypatch.context() as patch:
        from nqs_torch import _native

        patch.setattr(
            _native, "native_operator", lambda *_: None if not parallel.rank else pytest.fail
        )
        assert _gram_solve.panel_operator(parallel, matrix, rhs) is None
    assert _gram_solve._checked_panel_solve(matrix.T, rhs, width, 1e-18) is None
    assert torch.equal(matrix, saved) and torch.equal(rhs, positions.sin())
    # Removing repeated centers changes the row count between updates.
    shorter = design[:-31]
    target = rhs[:-31]
    normal = shorter.T @ shorter
    normal.diagonal().add_(shift)
    expected_short = (target - shorter @ torch.linalg.solve(normal, shorter.T @ target)) / shift
    actual = _gram_solve._checked_panel_solve(matrix[:-31, :-31], target, 256, 1e-8)
    torch.testing.assert_close(actual, expected_short, atol=1e-11, rtol=1e-11)
    private = matrix.T.clone()
    private[0, 0] = -1
    assert _gram_solve._solve_workspace(private, rhs) is None

    def decline(*args):
        return None if parallel.rank == 0 else torch.zeros_like(rhs)

    monkeypatch.setattr(_gram_solve, "_checked_panel_solve", decline)
    result, steps = _gram_solve.solve_shifted(matrix, rhs, parallel, "cholesky", 1e-8, 1)
    assert steps == 1 and torch.equal(matrix, saved)
    torch.testing.assert_close(result, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.distributed
@torch.no_grad()
def test_balanced_affine_adjoint_preserves_samples_and_retry_inputs(distributed_device):
    from nqs_torch._backend import nvidia_arch

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada integer products")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.linalg.products import adjoint_product_

    gen = torch.Generator(device=device).manual_seed(931)
    m, n = 160, 144
    for h in (512, 960, 1920, 2048):
        # The unscaled integers and their sums fit exactly in binary64.
        values = torch.randint(-128, 128, (h, m + n + 3), device=device, generator=gen).double()
        left, right = values[:, :m], values[:, m + 3 :]
        powers = torch.randint(-300, 301, (h, 1), device=device, generator=gen)
        delta = torch.ldexp(left, powers)
        activations = right.clone()
        right.copy_(torch.ldexp(activations, -powers))
        expected = left.T @ activations
        # Flattened parameter views can begin at an odd FP64 offset.
        pad = 1 if h in (960, 2048) else 2
        storage = delta.new_full((m * n + 2 * pad,), -913)
        out = storage[pad:-pad].view(m, n)
        budget = (m + n) * (18 * h + 4) + 16 * h + m * n // 512
        assert not adjoint_product_(out, delta, right, budget - 1)
        assert not adjoint_product_(out, delta[:-1], right[:-1], budget)
        assert not adjoint_product_(out.T, delta, right, budget)
        assert not adjoint_product_(out, delta.float(), right, budget)
        assert (out == -913).all()
        assert adjoint_product_(out, delta, right, budget)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert (storage[:pad] == -913).all() and (storage[-pad:] == -913).all()

    # One nonzero vanishes under equilibration. Retry using the original inputs.
    delta[:, 0] = 0
    delta[0, 0], delta[0, 1], right[0, 0] = 2.0**-1070, 2.0**590, 2.0**400
    before = delta.clone(), right.clone()
    assert adjoint_product_(out, delta, right, budget)
    assert out[0, 0] == 2.0**-670
    assert torch.equal(delta, before[0]) and torch.equal(right, before[1])


@pytest.mark.distributed
def test_replicated_affine_gram_matches_explicit_jacobian(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import initial_moment_scope
    from nqs_torch._wavefunction_factors import _factor_gram_kernel

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    n = 1792
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    if _native.native_operator(device, "syrk_lower_") is None:
        pytest.skip("requires cuBLAS SYRK")
    kernel = _factor_gram_kernel(n, device, parallel)
    assert kernel is not None
    ada = torch.cuda.get_device_capability(device) == (8, 9)
    assert (_factor_gram_kernel(22528, device, parallel) is not None) == ada
    assert _factor_gram_kernel(22656, device, parallel) is None
    with initial_moment_scope(True):
        assert _factor_gram_kernel(16384, device, parallel) is None
    gen = torch.Generator(device=device).manual_seed(3279)
    data = torch.randn(n, 23, generator=gen, device=device, dtype=torch.float64)
    gram = torch.randn(n, n, generator=gen, device=device, dtype=data.dtype)
    reference = gram.clone()
    for width, count in ((7, 0), (3, 2), (0, 1)):
        a = data[:, 1 : 1 + width]
        d = data[:, 13:18]
        design = torch.cat([(a[:, :, None] * d[:, None]).flatten(1)] + [d] * count, dim=1)
        reference.addmm_(design, design.T)
        assert kernel(gram, a, d, count)
        torch.testing.assert_close(gram, reference, atol=2e-12, rtol=4e-13)
    before = gram.clone()
    assert not kernel(gram, a, data[:, ::2], 1)
    assert not kernel(gram, a, data.float(), 1)
    assert torch.equal(gram, before)
    assert _factor_gram_kernel(n - 1, device, parallel) is None
    native = _native.native_operator
    with monkeypatch.context() as patch:
        if parallel.rank == 0:
            patch.setattr(
                _native,
                "native_operator",
                lambda d, k: None if k == "syrk_upper_" else native(d, k),
            )
        previous = _factor_gram_kernel(n, device, parallel)
        assert previous is not None
        a = data[:, :7]
        assert previous(before, a, d, 2) and kernel(gram, a, d, 2)
        torch.testing.assert_close(gram, before, atol=2e-12, rtol=4e-13)
    if torch.cuda.get_device_capability(device) == (8, 9):
        from nqs_torch._dispatch import initial_moment_scope
        from nqs_torch._kernels.triton.linalg import products

        # Compressed chains change the leading dimension at every step.
        rows = 3599
        sample = torch.randn(rows, 155, generator=gen, device=device, dtype=torch.float64)
        left, right = sample[:, 1:61], sample[:, 61:146]
        reference = ((left @ left.T) + 2) * (right @ right.T) + 0.5
        with initial_moment_scope(True):
            assert _factor_gram_kernel(rows, device, parallel) is None
        for scratch in (0, 8 * rows**2):
            product = required(_factor_gram_kernel(rows, device, parallel, panel_bytes=scratch))
            storage = left.new_full((rows**2 + 2,), 0.5)
            target = storage[1:-1].view(rows, rows)
            assert product(target, left, right, 2)
            torch.testing.assert_close(target, reference, atol=2e-12, rtol=1e-12)
            assert storage[0] == storage[-1] == 0.5

        live = n * (18 * 64 + 4) + n * n // 512
        data = torch.randn(n, 153, generator=gen, device=device, dtype=torch.float64)
        a, d = data[:, 1:61], data[:, 61:146]
        expected = ((a @ a.T) + 1) * (d @ d.T)
        calls = []
        lower = products.lower_product_

        def record(out, rows, budget):
            result = lower(out, rows, budget)
            calls.append((budget, result))
            return result

        monkeypatch.setattr(products, "lower_product_", record)
        for initial in (True, False):
            with initial_moment_scope(initial):
                combined = _factor_gram_kernel(
                    n, device, parallel, panel_bytes=live + parallel.rank * live
                )
            assert combined is not None and combined(gram.zero_(), a, d, 1)
            assert calls == ([] if initial else [(live, True), (live, False)])
            torch.testing.assert_close(gram, expected, atol=1e-12, rtol=1e-12)
    if parallel.rank == 0:
        monkeypatch.setattr(_native, "native_operator", lambda *args: None)
    assert _factor_gram_kernel(n, device, parallel) is None


class Linear(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table
        self.theta = nn.Parameter(torch.ones_like(table[0].real))

    def forward(self, x):
        return (self.table[x[:, 0]] * self.theta).sum(1)


class _DenseTangent:
    def __init__(self, design, parallel, sizes=None):
        self.design = design
        self.parallel = parallel
        self.design_rows_local, self.n_parameters = design.shape
        self.residual_shape = (len(design) // 2,) if sizes is None else (len(design),)
        self.layout = SimpleNamespace(sizes=sizes)

    def design_matrix(self):
        return self.design

    def matvec(self, vector):
        return self.parallel.sum_(self.design.T @ (self.design @ vector))


def check_relative(device, parallel):
    gen = torch.Generator().manual_seed(480)
    n, p = 9, 5
    j = torch.randn(n, p, dtype=torch.complex128, generator=gen).to(device)
    energy = torch.randn(n, dtype=torch.complex128, generator=gen).to(device)
    rows = torch.arange(n, device=device)
    w = (rows + 1).double() / 45
    mean = w @ energy.real + 1j * (w @ energy.imag)
    index = rows[parallel.rank :: parallel.size]
    estimate = MonteCarloEstimate(
        SampleBatch(index[:, None]), energy[index], w[index], mean, energy[index] - mean
    )
    centered = j - (w[:, None] * j).sum(0)
    g = ((centered.mH * w) @ centered).real
    rhs = 2 * ((centered.mH * w) @ energy).real
    expected = torch.linalg.solve(
        g + 0.23 * g.trace() / n * torch.eye(p, device=device, dtype=g.dtype), rhs
    )
    x = (w.sqrt()[:, None] * centered)[index]
    y = (2 * w.sqrt() * (energy - mean))[index]
    design = torch.cat((x.real, x.imag))
    tangent = _DenseTangent(design, parallel)
    for solver in (
        SR(0.23, damping_mode="relative"),
        SR(0.23, damping_mode="relative", solver="lsmr", tolerance=1e-11),
        MinSR(0.23, damping_mode="relative"),
        MatrixFreeSR(0.23, tolerance=1e-11, damping_mode="relative"),
    ):
        single = solver.direction(Linear(j), estimate, (rhs,), chunk_size=4, parallel=parallel)
        multi = solve_natural_gradient(
            solver,
            force=rhs,
            tangent=tangent,
            target=torch.cat((y.real, y.imag)),
            parallel=parallel,
        )
        for result in (single, multi):
            torch.testing.assert_close(result.direction, expected, rtol=1e-9, atol=1e-10)


def test_relative():
    check_relative("cpu", SampleParallel())


@pytest.mark.distributed
def test_relative_uneven_shards(distributed_device):
    check_relative(distributed_device, SampleParallel(dist.group.WORLD))


def check_groups(device, parallel):
    gen = torch.Generator().manual_seed(9)
    n, p = 7, 12
    x = torch.randn(n, p, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(n, generator=gen, dtype=torch.float64).to(device)
    local = slice(parallel.rank, None, parallel.size)
    tangent = _DenseTangent(x[local], parallel, (3, 2, 7))

    def solve(groups):
        return solve_natural_gradient(
            SR(0.4, damping_mode="relative", layer_groups=groups),
            force=x.T @ y,
            tangent=tangent,
            target=y[local],
            parallel=parallel,
        )

    result = solve(((2, 0), (1,)))
    expected = x.new_empty(p)
    for cols in ([0, 1, 2, *range(5, 12)], [3, 4]):
        block = x[:, cols]
        g = block.T @ block
        expected[cols] = torch.linalg.solve(
            g + 0.4 * g.trace() / n * torch.eye(len(cols), device=device, dtype=g.dtype),
            block.T @ y,
        )
    torch.testing.assert_close(result.direction, expected, rtol=1e-9, atol=1e-10)
    for bad in (((0,), (0, 1, 2)), ((0,), (1,)), ((0, 1, 2), ()), ((0, 1, 2, 3),)):
        with pytest.raises(ValueError, match="layer_groups"):
            solve(bad)


def test_groups():
    check_groups("cpu", SampleParallel())


@pytest.mark.distributed
def test_groups_uneven_shards(distributed_device):
    check_groups(distributed_device, SampleParallel(dist.group.WORLD))


@pytest.mark.distributed
def test_external_solver_coordinates_invalid_result(distributed_device):
    from nqs_torch.optimizer.solver import SolveResult

    parallel = SampleParallel(dist.group.WORLD)
    force = torch.ones(2, device=distributed_device, dtype=torch.float64)

    class External:
        def solve_tangent(self, *, force, **kwargs):
            return SolveResult(force[:1] if parallel.rank else force, 0.0, 1)

    with pytest.raises((ValueError, RuntimeError), match="(invalid direction|another rank)"):
        solve_natural_gradient(
            External(), tangent=SimpleNamespace(), force=force, target=None, parallel=parallel
        )


@pytest.mark.distributed
def test_factored_relative_trace(distributed_device, monkeypatch):
    from nqs_torch.gradient._log_derivatives import LogDerivatives
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import NNBF

    parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(43)
    basis = [(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * 5
    space = Space(basis, sector={0: 2})
    model = NNBF(space, hidden_sizes=(4,)).to(distributed_device)
    rows = torch.arange(9, device=distributed_device)
    x = space.index.unrank(rows)
    w = (rows.double() + 1) / 45
    values = rows.double().cos()
    mean = w @ values
    start, n = parallel.partition(len(x))
    shard = slice(start, start + n)
    est = MonteCarloEstimate(SampleBatch(x[shard]), values[shard], w[shard], mean)
    j = LogDerivatives(model, x, chunk_size=2).jacobian().real
    d = j - w @ j
    gram = (d.T * w) @ d
    rhs = 2 * (d.T * w) @ values
    gram.diagonal().add_(0.1 * gram.trace() / len(w))
    expected = torch.linalg.solve(gram, rhs)

    def fail(*args, **kwargs):
        pytest.fail("expected factored derivatives")

    monkeypatch.setattr(LogDerivatives, "jacobian", fail)
    for solver in (
        MinSR(0.1, damping_mode="relative"),
        MinSR(0.1, damping_mode="relative", gram_storage="sharded", solver="cg", tolerance=1e-10),
    ):
        result, force = required(
            solver._direction_with_force(model, est, chunk_size=2, parallel=parallel)
        )
        torch.testing.assert_close(force, rhs, rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(result.direction, expected, rtol=1e-8, atol=1e-9)


@pytest.mark.distributed
def test_probe_cache(distributed_device):
    import io

    parallel = SampleParallel(dist.group.WORLD)
    device = distributed_device
    rows = torch.arange(7, device=device)
    local = rows[parallel.rank :: parallel.size]
    w = (rows + 1).double() / 28
    table = torch.stack((rows + 1j * rows.square(), rows.square() - 1j * rows), 1).to(
        torch.complex128
    )
    est = MonteCarloEstimate(
        SampleBatch(local[:, None]), w[local].new_zeros(len(local)), w[local], w.new_zeros(())
    )
    model = Linear(table)
    solver = MatrixFreeSR(0.03, damping_mode="relative")
    design = w.sqrt()[:, None] * (table - w @ table.real - 1j * (w @ table.imag))
    order = torch.cat([rows[i :: parallel.size] for i in range(parallel.size)])

    def reference(seed):
        z = torch.randint(2, (8, 7), generator=torch.Generator().manual_seed(seed))
        return ((2 * z - 1).to(table) @ design[order]).abs().square().sum() / 56

    def propose(step, cache=None, seed=0):
        return solver.propose_damping(
            model, est, step=step, state=cache, parallel=parallel, seed=seed
        )

    locked, cache = propose(0)
    assert locked.diag_shift == pytest.approx(float(0.03 * reference(0)), rel=1e-12)
    buffer = io.BytesIO()
    torch.save(cache, buffer)
    buffer.seek(0)
    cached, next_state = propose(1, torch.load(buffer, weights_only=True))
    assert cached == locked and cache["step"] == 0
    updated, proposal = propose(10, next_state)
    assert proposal["refreshes"] == 2
    assert updated.diag_shift == pytest.approx(
        float(0.03 * (reference(0) * reference(1)).sqrt()), rel=1e-12
    )
    assert propose(10, next_state) == (updated, proposal)
    assert propose(11, proposal, seed=2)[1]["refreshes"] == 1
    with pytest.raises(ValueError, match="cache"):
        propose(10, proposal)
    altered = cache.copy()
    if not parallel.rank:
        altered["scale"] *= 2
    with pytest.raises(ValueError, match="all ranks"):
        propose(1, altered)
    with pytest.raises(ValueError, match="all ranks"):
        propose(1, cache, seed=parallel.rank)
    assert propose(1, cache) == (cached, next_state)
