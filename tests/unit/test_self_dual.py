"""Independent FP64 shape and support checks for complete Kramers frames."""

from itertools import combinations

import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective._marginal import _check_row_span
from nqs_torch.objective._self_dual import _basis, self_dual_fit


def _population(x, k):
    ids = torch.tensor(list(combinations(range(len(x)), k)))
    frames = x[ids].flatten(1, 2)
    t = (x[:, 0].norm(dim=1).square() + 1e-8) ** (-0.85)
    mass = frames.det().abs() * t[ids].prod(1)
    return (
        frames,
        mass / mass.sum(),
        x.flatten(0, 1).mH @ (t.repeat_interleave(2)[:, None] * x.flatten(0, 1)),
    )


def _iterate(f, m):
    d = f.size(-1)
    eye = torch.eye(d, dtype=f.dtype)
    g = eye
    x = f.unflatten(1, (-1, 2))
    a = x.mH @ x
    for _ in range(2048):
        ell = torch.linalg.solve(g, a).diagonal(dim1=-2, dim2=-1).real.sum(-1) / 2
        nxt = ((m[:, None] / ell)[:, :, None, None] * a).sum((0, 1))
        nxt = nxt * d / nxt.trace().real
        if (nxt - g).norm() < 2e-13:
            return nxt
        g = nxt
    raise ArithmeticError("independent fixed point did not converge")


def test_pair_saturation_is_not_complex_saturation():
    v = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.complex128)
    x = torch.kron(v, torch.eye(2)).reshape(3, 2, 4)
    frames, m, g = _population(x, 2)
    p = SampleParallel()
    with pytest.raises(ValueError, match="saturated"):
        _check_row_span(frames.flatten(0, 1), frames.det().abs().log(), p)
    b, info = self_dual_fit(frames, m, p)
    assert info["marginal_tyler_curvature"] == pytest.approx(0.35682414722, abs=1e-10)
    z = b.mH @ g @ b
    torch.testing.assert_close(z / z[0, 0], torch.eye(4, dtype=z.dtype), atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="saturated"):
        self_dual_fit(frames[:1], m.new_ones(1), p)
    # A different physical label for a parallel row still saturates the same span.
    with pytest.raises(ValueError, match="saturated"):
        self_dual_fit(frames[:2], m[:2] / m[:2].sum(), p)
    near = frames[:2].clone()
    near[1, :2] += 1.0e-10 * frames[0, 2:]
    with pytest.raises(ValueError, match="near-saturated"):
        self_dual_fit(near, m[:2] / m[:2].sum(), p)
    for bad in (frames * 0, frames[:, :, :2].repeat(1, 1, 2)):
        with pytest.raises(ValueError, match="frame"):
            self_dual_fit(bad, m, p)


def test_self_dual_newton_matches_independent_fixed_point():
    rng = torch.Generator().manual_seed(617)
    for k in (2, 3):
        d = k * 2
        J = torch.kron(
            torch.eye(k, dtype=torch.complex128), torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        )
        E = _basis(k)
        assert len(E) == 2 * k * k - k - 1
        torch.testing.assert_close(E, J @ E.conj() @ J.T)
        torch.testing.assert_close(E, E.mH)
        torch.testing.assert_close(
            E.flatten(1) @ E.flatten(1).mH / 2, torch.eye(len(E), dtype=E.dtype)
        )
        a = torch.randn(7, d, dtype=E.dtype, generator=rng)
        f = torch.stack((a, a.conj() @ J.T), 1)
        frames, m, g = _population(f, k)
        p = SampleParallel()
        for mass in (m, m.sqrt() / m.sqrt().sum()):
            ref = _iterate(frames, mass)
            if mass is m:
                torch.testing.assert_close(ref, g * d / g.trace(), rtol=1.0e-10, atol=1.0e-10)
            U = torch.matrix_exp(E[1] @ E[2] - E[2] @ E[1])
            for A in (U, U * torch.linspace(0.1, 2, k).repeat_interleave(2)):
                b, info = self_dual_fit(frames @ A, mass, p)
                y = b.mH @ A.mH @ ref @ A @ b
                torch.testing.assert_close(
                    y / y[0, 0], torch.eye(d, dtype=y.dtype), rtol=0, atol=1.0e-9
                )
                residual = info["marginal_residual"]
                assert isinstance(residual, float) and residual < 1.0e-10
