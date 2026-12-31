"""Independent inclusion probabilities, row gauges and marginal fit limits."""

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective._marginal import _newton_fit, marginal_rows
from tests._fixtures import required


def test_tuple_gram_scales_before_squaring():
    from nqs_torch.objective._affine_gram import _tuple_gram

    # Squaring the last inverse before multiplying by its probability would overflow.
    rng = torch.Generator().manual_seed(701)
    weights = torch.tensor([0.6, 0.3, 0.1, 1e-300], dtype=torch.float64)
    inverse = torch.randn(4, 3, 3, generator=rng, dtype=torch.float64)
    inverse[-1] *= 1e155
    jac = torch.randn(3, 12, 5, generator=rng, dtype=torch.float64)
    scores = torch.einsum("bih,hbip->bhp", inverse, jac.view(3, 4, 3, 5)).flatten(1)
    design = (scores - weights @ scores) * (weights[:, None] / 3).sqrt()
    gram, lift = _tuple_gram(jac @ jac.mT, inverse.flatten(0, 1), weights, 1 / 3)
    torch.testing.assert_close(gram, design @ design.T, rtol=2e-13, atol=1e-12)
    v = torch.randn(4, generator=rng, dtype=torch.float64)
    raised = torch.einsum("ih,hip->hp", lift(v), jac).flatten()
    torch.testing.assert_close(raised, design.T @ v, rtol=2e-13, atol=1e-12)


@pytest.mark.distributed
def test_mixed_marginal_gram_matches_explicit_derivatives(distributed_device):
    from nqs_torch._dispatch import use_triton_gram_mix
    from nqs_torch.objective._affine_gram import _mix_gram

    device = distributed_device
    torch.manual_seed(918)
    for k in (2, 3, 4, 5):
        n = 1024 // k + 3
        derivatives = torch.randn(k, n, 7, dtype=torch.float64, device=device)
        whitening = torch.randn(k, k, dtype=derivatives.dtype, device=device).T
        grams = derivatives @ derivatives.mT
        design = torch.einsum("hip,hj->ijhp", derivatives, whitening).reshape(n * k, -1)
        expected = (design @ design.T) / k
        fused = use_triton_gram_mix(derivatives, n, k)
        actual = _mix_gram(grams, whitening, 1 / k, fused)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)
        assert not use_triton_gram_mix(derivatives, 1 << 16, k)
        if fused:
            portable = _mix_gram(grams, whitening, 1 / k, False)
            torch.testing.assert_close(actual, portable, rtol=2e-14, atol=2e-14)
            if torch.cuda.device_count() > 1:
                with torch.cuda.device((device.index + 1) % torch.cuda.device_count()):
                    other = _mix_gram(grams, whitening, 1 / k, fused)
                torch.testing.assert_close(other, actual, rtol=0, atol=0)


@pytest.mark.gpu
def test_column_pivot_inverse_on_current_stream(monkeypatch):
    from nqs_torch import _native
    from nqs_torch.optimizer._gram_solve import _inverse_pivot, pivot_operator

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("requires Ada")
    op = _native.native_operator(device, "potri_lower_")
    if op is None:
        pytest.skip("requires modern native extension")
    n = 1031
    calls = []

    def run(t):
        info = op(t)
        assert info is not None
        calls.append(True)
        return info

    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        g = torch.Generator(device=device).manual_seed(6633)
        x = torch.randn(n, 29, dtype=torch.float64, device=device, generator=g)
        gram = x @ x.T
        gram.diagonal().add_(0.5)
        factor = torch.linalg.cholesky(gram)
        with pytest.raises(RuntimeError, match="column-major"):
            op(factor.T.contiguous())
        with pytest.raises(RuntimeError, match="FP64"):
            op(factor.float())
        monkeypatch.setattr(_native, "native_operator", lambda device, name: run)
        inv = _inverse_pivot(factor, pivot_operator(gram[None]))
        assert calls == [True]
        assert inv is not None
        torch.testing.assert_close(inv, inv.T, rtol=0, atol=0)
        torch.testing.assert_close(
            gram @ inv, torch.eye(n, device=device, dtype=gram.dtype), rtol=1e-11, atol=1e-11
        )


@pytest.mark.gpu
def test_blocked_pivot_against_low_rank_inverse():
    from nqs_torch._dispatch import initial_moment_scope, use_column_gram
    from nqs_torch.optimizer._gram_solve import _blocked_potri, _inverse_pivot, pivot_operator

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(618)
    with torch.no_grad():
        for n in (1024, 1056, 1920):
            k = 4 if n < 1920 else 3
            x = torch.randn(n, 31, dtype=torch.float64, device=device, generator=g) / n**0.5
            if not use_column_gram(x, n, k):
                pytest.skip("requires Ada and Triton")
            eye = torch.eye(n, device=device, dtype=x.dtype)
            gram = x @ x.T + 0.5 * eye
            blocks = gram.expand(k, -1, -1)
            with initial_moment_scope(True):
                assert pivot_operator(blocks) is not _blocked_potri
            assert pivot_operator(blocks) is _blocked_potri
            factor = torch.linalg.cholesky(gram)
            factor.masked_fill_(torch.ones_like(gram, dtype=torch.bool).triu_(1), torch.nan)
            inv = _inverse_pivot(factor, pivot_operator(blocks))
            small = x.T @ x
            small.diagonal().add_(0.5)
            expected = 2 * (eye - x @ torch.linalg.solve(small, x.T))
            assert inv is not None
            torch.testing.assert_close(inv, inv.T, rtol=0, atol=0)
            torch.testing.assert_close(inv, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.distributed
def test_column_elimination_matches_explicit_design(distributed_device):
    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.optimizer._gram_solve import solve_column_gram

    torch.manual_seed(894)
    n, shift = 19, 0.04
    for k in (2, 3, 4, 5):
        scale = 1 / (k + 1)
        eye = torch.eye(k, dtype=torch.float64, device=distributed_device)
        w = (eye + torch.randn_like(eye) / 8).T
        d = torch.randn(k, n, 11, device=eye.device, dtype=eye.dtype)
        gram = ColumnGram(d @ d.mT, w, scale, lambda: pytest.fail("dense Gram"))
        design = torch.einsum("hip,hj->ijhp", d, w).reshape(n * k, -1) * scale**0.5
        matrix = design @ design.T
        torch.testing.assert_close(gram.trace(), matrix.trace(), rtol=1e-13, atol=1e-13)
        peak = matrix.diagonal().amax()
        matrix.diagonal().add_(shift)
        rhs = torch.randn_like(matrix[0])
        ref = torch.linalg.solve(matrix, rhs)
        for amplitude in (1.0, 1e-200):
            maximum, result, square, steps = required(
                solve_column_gram(gram, rhs * amplitude, shift, 1e-8)
            )
            assert steps == 1
            torch.testing.assert_close(result / amplitude, ref, rtol=2e-11, atol=2e-11)
            torch.testing.assert_close(maximum, peak, rtol=1e-13, atol=1e-13)
            assert abs(square) < 1e-21
        assert solve_column_gram(gram, rhs, shift, 1e-25) is None
        w[:, 0] *= 1e-12
        assert solve_column_gram(gram, rhs, shift, 1e-8) is None


@pytest.mark.distributed
def test_column_correction_keeps_small_rhs_and_iteration_cap(distributed_device):
    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.optimizer._gram_solve import solve_column_gram

    g = torch.Generator(device=distributed_device).manual_seed(8901)
    n, k, shift = 17, 4, 0.002
    d = torch.randn(k, n, 7, device=distributed_device, dtype=torch.float64, generator=g)
    w = torch.eye(k, device=distributed_device, dtype=torch.float64)
    w[0, 1] = 0.125
    w[3, 2] = -0.075
    gram = ColumnGram(d @ d.mT, w, 1 / k, lambda: pytest.fail("dense Gram"))
    rhs = torch.randn(n * k, device=distributed_device, dtype=torch.float64, generator=g)
    design = torch.einsum("hip,hj->ijhp", d, w).reshape(n * k, -1) / k**0.5
    a = design @ design.T + shift * torch.eye(n * k, device=distributed_device, dtype=torch.float64)
    expected = torch.linalg.solve(a, rhs)
    assert solve_column_gram(gram, rhs, shift, 1e-8, max_steps=2) is None
    for amplitude in (1.0, 1e-200):
        _, result, _, steps = required(
            solve_column_gram(gram, rhs * amplitude, shift, 1e-8, max_steps=20)
        )
        assert 2 < steps <= 20
        torch.testing.assert_close(result / amplitude, expected, atol=2e-9, rtol=2e-11)
    w[0, 1] = 0.6
    assert solve_column_gram(gram, rhs, shift, 1e-8, max_steps=20) is None


@pytest.mark.distributed
def test_column_solve_falls_back_together_with_empty_rank(distributed_device, monkeypatch):
    from types import SimpleNamespace

    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.optimizer import MinSR, _excited_solver, _gram_solve

    parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(15)
    d = torch.randn(3, 7, 9, dtype=torch.float64, device=distributed_device)
    w = torch.eye(3, dtype=d.dtype, device=d.device)
    w[2, 1] = -0.08
    design = torch.einsum("hip,hj->ijhp", d, w).reshape(21, -1)
    matrix = design @ design.T
    rhs = torch.randn_like(matrix[0])
    local = rhs if not parallel.rank else rhs[:0]
    counts = parallel.row_counts(len(local), d.device)
    dense_calls = []

    def materialize():
        dense_calls.append(True)
        return matrix.clone()

    gram = ColumnGram(d @ d.mT, w, 1.0, materialize)
    monkeypatch.setattr(_gram_solve, "use_gram_refinement", lambda _: True)
    if parallel.rank:
        monkeypatch.setattr(_excited_solver, "pivot_operator", lambda _: pytest.fail)
    tangent = SimpleNamespace(
        matvec=lambda v: design.T @ (design @ v), residual_shape=(len(local) // 3, 3)
    )
    for mode, solver, reject in (
        ("absolute", "cholesky", False),
        ("relative", "auto", False),
        ("absolute", "refine32", False),
        ("relative", "refine32", True),
        ("relative", "auto", True),
        ("relative", "cholesky", True),
    ):
        assert mode in ("absolute", "relative") and solver in ("cholesky", "auto", "refine32")
        shift = 0.05 if mode == "absolute" else 0.05 * matrix.trace() / 7
        ref = design.T @ torch.linalg.solve(
            matrix + shift * torch.eye(21, device=d.device, dtype=d.dtype), rhs
        )
        if reject and parallel.rank:
            from nqs_torch.optimizer._gram_solve import solve_column_gram

            def decline(*args, max_steps=0, **kwargs):
                return None if max_steps or solver == "cholesky" else solve_column_gram(*args)

            monkeypatch.setattr(_excited_solver, "solve_column_gram", decline)
        actual = _excited_solver._bounded_minsr(
            MinSR(diag_shift=0.05, solver=solver, damping_mode=mode, verify_blocked_residual=True),
            tangent,
            local,
            design.T @ rhs,
            parallel,
            counts,
            gram=gram,
            gram_lift=design.T.mv,
        )
        assert len(dense_calls) == int(reject and solver == "cholesky")
        assert (actual.iterations > 1) == (solver != "cholesky" and not reject)
        assert actual.independently_recomputed_residual is not None
        assert actual.independently_recomputed_residual < 1e-11
        torch.testing.assert_close(actual.direction, ref, rtol=1e-11, atol=1e-11)


def test_nearly_orthogonal_tyler_frames():
    # After undoing the column stretch each tuple is an orthonormal basis.
    # The trace-two metric is diag(1,25)/13, even at very small mixing angles.
    eps = 1e-6
    x = torch.tensor([[1, 0], [0, 1], [1, eps], [-eps, 1]], dtype=torch.float64)
    f = x / x.norm(dim=1, keepdim=True) * x.new_tensor([5, 1])
    mass = x.new_full((len(x),), 0.5)
    for rows in (f, f * torch.tensor([1j, 1], dtype=torch.complex128)):
        stats = {}
        weights, _, error = _newton_fit(rows, mass, SampleParallel(), stats)
        assert error <= 1e-11
        assert 0 < stats["marginal_tyler_curvature"] < 1e-10
        torch.testing.assert_close(weights, mass * (13 / 25), atol=0, rtol=1e-8)


@pytest.mark.distributed
def test_weakly_mixed_columns(distributed_device):
    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    # Almost separate supports give a very slow fixed-point contraction.
    f = torch.tensor(
        [[1, 0], [0, 2], [1.1, 0.02j], [0.03, 1.6]], device=device, dtype=torch.complex128
    )
    pairs = torch.combinations(torch.arange(4, device=device))
    prob = torch.linalg.det(f[pairs]).abs().square()
    prob /= prob.sum()
    hv = torch.roll(f, 1, 0) + torch.roll(f, -1, 0)
    part = slice(parallel.rank, None, parallel.size)
    ids = pairs[part]
    offsets = f.real.new_tensor([125.0, -104.0]) * torch.arange(len(ids), device=device)[:, None]
    scales = offsets[:, None, :] + f.real.new_tensor([-300.0, 260.0])[None, :, None]
    a, b, gauge, info = marginal_rows(
        f[ids] * (-scales).exp(),
        hv[ids] * (-scales).exp(),
        scales,
        offsets,
        prob[part],
        parallel,
        diagnostic_rows=ids.reshape(-1, 1),
    )
    # Independent Pauli coordinates on traceless Hermitian 2 x 2 directions.
    u = torch.linalg.qr(f).Q
    inc = u.abs().square().sum(1)
    r, t = (u / inc.sqrt()[:, None]).unbind(1)
    xy = 2 * r * t.conj()
    axes = torch.stack([xy.real, xy.imag, r.abs().square() - t.abs().square()], 1)
    spectrum = torch.linalg.eigvalsh(
        torch.eye(3, device=device) - 0.5 * axes.T @ (inc[:, None] * axes)
    )
    assert info["marginal_tyler_curvature"] == pytest.approx(float(spectrum[0]), rel=1e-6)
    assert info["marginal_tyler_condition"] == pytest.approx(
        float(spectrum[-1] / spectrum[0]), rel=1e-6
    )
    assert info["marginal_unique_rows"] == 4
    assert info["marginal_max_inclusion"] == pytest.approx(float(inc.max()))
    assert info["marginal_effective_rows"] == pytest.approx(float(4 / inc.square().sum()))
    assert info["marginal_iterations"] < 32
    assert info["marginal_residual"] <= 1e-11
    torch.testing.assert_close(a, f[ids.flatten()] * (-gauge).exp(), atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(b, hv[ids.flatten()] * (-gauge).exp(), atol=1e-11, rtol=1e-11)
    gram = parallel.sum_(a.mH @ a)
    ham = parallel.sum_(a.mH @ b)
    scale = gram.trace() / f.abs().square().sum()
    torch.testing.assert_close(gram / scale, f.mH @ f, atol=2e-8, rtol=2e-8)
    torch.testing.assert_close(ham / scale, f.mH @ hv, atol=2e-8, rtol=2e-8)


@pytest.mark.distributed
def test_marginal_fit_workspace(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    for k in (1, 17):
        # Two bases have unit total covariance and connect all coordinates.
        eye = torch.eye(k, dtype=torch.float64, device=distributed_device)
        frames = torch.stack((eye, torch.linalg.qr(eye + 1 / k).Q))
        a = frames[parallel.rank :: parallel.size]
        mass = a.new_full((len(a),), 0.5)
        rows = torch.arange(2 * k, device=a.device).reshape(2, k)[parallel.rank :: parallel.size]
        result, _, _, info = marginal_rows(
            a, a, a.new_zeros(k), None, mass, parallel, diagnostic_rows=rows.reshape(-1, 1)
        )
        assert info["marginal_unique_rows"] == 2 * k
        if k == 1:
            assert info["marginal_tyler_condition"] is None
        else:
            assert info["marginal_tyler_method"] == "krylov_estimate"
            # The nontrivial response eigenvalues are shared by the Gram of
            # the row projectors. One eigenvalue is the discarded scale.
            response = 0.5 * (frames.flatten(0, 1) @ frames.flatten(0, 1).T).square()
            expected = 1 - float(torch.linalg.eigvalsh(response)[-2])
            assert info["marginal_tyler_curvature"] == pytest.approx(expected, rel=0.02)
        torch.testing.assert_close(parallel.sum_(result.T @ result), eye)
        if k > 1:
            a = eye[None].clone()
            a[0, 0] = a[0, 1]
            with pytest.raises(ValueError, match="invalid"):
                marginal_rows(a, a, a.new_zeros(k), None, mass, parallel)


@pytest.mark.distributed
def test_unidentified_marginal_scale(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    # Each non-singular tuple contains one row from each line. Mixing columns
    # hides the split from an entry-wise zero check but cannot fix the two scales.
    basis = torch.tensor([[1.0, 2.0], [2.0, -1.0]], device=distributed_device, dtype=torch.float64)
    for f in (
        basis[None],
        torch.stack((basis, basis.flip(0) * basis.new_tensor([2.0, 3.0])[:, None])),
    ):
        x = f[parallel.rank :: parallel.size]
        mass = x.new_full((len(x),), 1 / len(f))
        with pytest.raises(ValueError, match="relative scales"):
            marginal_rows(x, x, x.new_zeros(2), None, mass, parallel)


@pytest.mark.distributed
def test_saturated_marginal_plane(distributed_device):
    parallel = SampleParallel(dist.group.WORLD)
    eye = torch.eye(3, dtype=torch.complex128, device=distributed_device)
    # Both bases have two rows on a common plane but no common line.
    # The remaining rows mix this plane with the third direction.
    second = eye.new_tensor([[1, 1, 0], [1, -1, 0], [1j, 1, 1]])
    transform = eye.new_tensor([[1, 2, 0], [0, 1, -2j], [3, 0, -1]])

    def fit(frame):
        x = torch.stack((eye, frame))[parallel.rank :: parallel.size] @ transform
        return marginal_rows(
            x, x, x.real.new_zeros(3), None, x.real.new_full((len(x),), 0.5), parallel
        )

    with pytest.raises(ValueError, match="relative scales"):
        fit(second)
    # A cycle connects all three axes without requiring a dense row.
    a, b, _, info = fit(eye + eye.roll(1, 1))
    assert info["marginal_residual"] <= 1e-11
    torch.testing.assert_close(a, b)
