"""Check stratified estimation against exact joint probabilities, including nodes."""

from types import SimpleNamespace

import pytest
import torch

from nqs_torch.estimator._product_guard import _core_moments, observe
from nqs_torch.hamiltonian.vibronic import PeierlsChain
from nqs_torch.models.vibronic import orbital_frame
from nqs_torch.sampler.vibronic import DeterminantGuide, ProductGuide, ProductPanels


def _fixture():
    op = PeierlsChain(2, nmax=1)
    d = torch.tensor([[a, 1 - a, b, 1 - b] for a in range(2) for b in range(2)])
    y = torch.tensor([[a, b] for a in range(2) for b in range(2)])

    def left(x):
        return torch.stack((x[:, 0], x[:, 2]), 1).to(torch.complex128)

    def right(x):
        return torch.stack(
            (x[:, 0] + 0.25j * x[:, 1].double(), x[:, 1] + 0.5j * x[:, 0].double()), 1
        )

    def amplitude(x):
        return (left(x[:, :4]) * right(x[:, 4:])).sum(1)

    model = SimpleNamespace(
        n_electronic=4,
        amplitude=amplitude,
        factor_values=lambda d, y: (left(d), right(y), left, right),
    )
    return op, d, y, model


def test_core_and_unconditioned_draw_match_exact_full_joint_action():
    op, d, y, model = _fixture()
    tau = 0.41
    E = -0.37
    i, j = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
    x = torch.cat((d[i], y[j]), 1)
    diag, offsets, ket, h = op.connections(x, tau)
    psi = model.amplitude(x)
    image = diag * psi
    for row, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        image[row] += (h[a:b] * model.amplitude(ket[a:b])).sum()
    assert image[psi == 0].abs().max() > 0
    p = torch.tensor([0.4, 0.2, 0.3, 0.1], dtype=torch.float64)[i]
    q = torch.tensor([0.05, 0.15, 0.3, 0.5], dtype=torch.float64)[j]
    pools = ((d[i], p.log()), (y[j], q.log()))
    for core in (y[:0], y[[1, 0, 1]], y):
        for center in (None, E):
            ref = (
                (psi.conj() * image).real
                if center is None
                else (image - center * psi).abs().square()
            )
            expected = torch.stack((ref.sum(), psi.abs().square().sum()))
            for m in (model, SimpleNamespace(amplitude=model.amplitude)):
                actual = _core_moments(op, m, tau, pools, core, center, 5)
                torch.testing.assert_close(
                    torch.stack(actual) @ (p * q), expected, rtol=1e-12, atol=1e-12
                )
    with pytest.raises(ValueError, match="core"):
        _core_moments(op, model, tau, pools, y + 1, None, 4)


def test_complete_core_is_invariant_to_vibration_law_without_rng_reuse():
    op, d, y, m = _fixture()
    e = DeterminantGuide(orbital_frame(2))

    def run(table, core):
        p = ProductPanels(e, ProductGuide(torch.ones(1), table), 64, 73517)
        out = observe(op, m, 0.73, p, core=core, chunk=11)
        assert p.cursor == 4
        return out

    a = torch.ones((1, 2, 2), dtype=torch.double)
    b = torch.tensor([[[0.99, 0.01], [0.85, 0.15]]], dtype=torch.double)
    assert run(a, y) == pytest.approx(run(b, y), rel=1e-12, abs=1e-12)
    assert run(a, None) == pytest.approx(run(a, y[:0]), rel=1e-12, abs=1e-12)
