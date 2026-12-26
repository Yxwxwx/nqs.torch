import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import stochastic_pt2


@pytest.mark.distributed
def test_independent_actions(distributed_device):
    par = SampleParallel(dist.group.WORLD)

    def vec(x):
        return torch.tensor(x, dtype=torch.float64, device=distributed_device)

    e = vec([-4.0, -1.0, 2.0])
    d = vec([2.0, 3.0, 4.0])
    w = vec([4.0, 2.0, 1.0])
    ref = (e @ w) / w.sum()

    def value(x):
        return w @ ((e - x).square() / (x - d)) / w.sum()

    sign = vec([-1.0, 1.0, -1.0, 1.0])
    a = (e[:, None] + sign).flatten()
    b = (e[:, None] + sign.roll(1).view(2, 2).T.flatten()).flatten()
    rows = slice(par.rank, None, par.size)
    result = stochastic_pt2(
        a[rows],
        d.repeat_interleave(4)[rows],
        w.repeat_interleave(4)[rows],
        replica=b[rows],
        parallel=par,
        project=True,
    )
    torch.testing.assert_close(result.correction, value(ref))
    torch.testing.assert_close(result.reference, ref)
    slope = (value(ref + 1e-5) - value(ref - 1e-5)) / 2e-5
    torch.testing.assert_close(result.derivative, slope, atol=1e-9, rtol=1e-8)
    centered = e - ref
    inv = w / (d - ref)
    centered -= inv @ centered / inv.sum()
    torch.testing.assert_close(result.projected, -inv @ centered.square() / w.sum())
    with pytest.raises(ArithmeticError):
        stochastic_pt2(e, d, w, reference=2.0)
    with pytest.raises(ValueError):
        stochastic_pt2(e, d, -w)
