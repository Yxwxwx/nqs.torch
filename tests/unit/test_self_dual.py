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


def test_physical_integral_after_column_and_representative_changes():
    """Recompute the sampling law for every new gauge, including nonunitary ones."""
    from nqs_torch.objective._paired import PairedRows, fit_directions, paired_marginal

    p = SampleParallel()
    rng = torch.Generator().manual_seed(19043)
    dtype = torch.complex128
    k, n = 3, 6
    J = torch.kron(torch.eye(k, dtype=dtype), torch.tensor([[0, -1], [1, 0]]))
    y = torch.randn(n, 2 * k, generator=rng, dtype=dtype)
    y[0, 0] = 0
    x = torch.stack((y, y.conj() @ J.T), 1)
    a = torch.randn(n, n, dtype=torch.float64, generator=rng)
    h = torch.kron(a + a.T, torch.eye(2)).to(dtype)
    action = (h @ x.flatten(0, 1)).reshape_as(x)
    # Project a generic skew-Hermitian generator to the symplectic algebra.
    z = torch.randn(2 * k, 2 * k, dtype=dtype, generator=rng)
    skew = z - z.mH
    rot = torch.matrix_exp((skew + J @ skew.conj() @ J.T) / 2)
    ids = torch.tensor(list(combinations(range(n), k)))
    identity = torch.eye(2 * k, dtype=dtype)
    base = None
    for change, c in (
        (identity, 1.0),
        (rot, 1.0),
        (rot * torch.tensor([0.2, 1.0, 3.0]).repeat_interleave(2), 1.0),
        (identity, 3.0e4),
    ):
        A, B = c * (x @ change), c * (action @ change)
        # Choose the time reverse as representative for every second pair.
        A[::2] = A[::2].flip(1)
        B[::2] = B[::2].flip(1)
        r = A[:, 0].abs().square().sum(-1)
        tilt = -0.85 * (r + 1.0e-8 * c**2).log()
        raw = A[ids].flatten(1, 2)
        mass = (torch.linalg.slogdet(raw).logabsdet + tilt[ids].sum(-1)).softmax(0)
        if base is None:
            base = mass
        elif change is identity or change is rot:
            torch.testing.assert_close(mass, base, atol=1e-13, rtol=1e-12)
        else:
            assert (mass - base).norm() > 1.0e-4
        scale = 0.5 * r[ids].repeat_interleave(2, dim=1).log().unsqueeze(2)
        rows = PairedRows(
            raw * (-scale).exp(),
            B[ids].flatten(1, 2) * (-scale).exp(),
            scale.expand_as(raw),
            tilt[ids],
        )
        fit = fit_directions(rows, mass, p, solver="self_dual")
        phi, b, gauge, _ = paired_marginal(rows, mass, p, fit=fit)
        torch.testing.assert_close(phi, raw.flatten(0, 1) * (-gauge).exp(), atol=1e-12, rtol=1e-12)
        u, v = A.flatten(0, 1), B.flatten(0, 1)
        factor = u.norm().square() / phi.norm().square()
        for got, expected in ((phi.mH @ phi, u.mH @ u), (phi.mH @ b, u.mH @ v)):
            assert (got * factor - expected).norm() <= 1.0e-9 * expected.norm()
