"""Independent inclusion probabilities, row gauges and marginal fit limits."""

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective._marginal import marginal_rows


@pytest.mark.distributed
def test_mixed_marginal_gram_matches_explicit_derivatives(distributed_device):
    from nqs_torch._dispatch import use_triton_gram_mix
    from nqs_torch.objective._marginal import _mix_gram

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
        f[ids] * (-scales).exp(), hv[ids] * (-scales).exp(), scales, offsets, prob[part], parallel
    )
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
        result, _, _, _ = marginal_rows(a, a, a.new_zeros(k), None, mass, parallel)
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
