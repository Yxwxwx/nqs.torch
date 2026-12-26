import copy

import pytest
import torch

from nqs_torch.optimizer import DIIS


@pytest.mark.distributed
def test_pulay_history_restart_and_rejection(distributed_device):
    gen = torch.Generator(device=distributed_device).manual_seed(971)
    x, e = torch.randn(2, 11, 7, dtype=torch.float64, generator=gen, device=distributed_device)
    mixer = DIIS(x[0], history=4, beta=0.2)
    for j in range(11):
        if j == 6:
            state = copy.deepcopy(mixer.state_dict())
            mixer = DIIS(x[0], history=4)
            mixer.load_state_dict(state)
        actual = mixer(x[j], e[j])
        if j < 4:
            torch.testing.assert_close(actual, x[j])
            continue
        # Eliminate the affine constraint before least squares.
        slopes = e[j - 3 : j] - e[j]
        c = torch.linalg.lstsq(slopes.T, -e[j]).solution
        y = x[j - 3 : j + 1] + 0.2 * e[j - 3 : j + 1]
        torch.testing.assert_close(actual, y[-1] + c @ (y[:-1] - y[-1]), rtol=1e-11, atol=1e-12)
    with pytest.raises(ValueError, match="finite"):
        mixer(x[-1], e[-1] * torch.nan)
    assert int(mixer.steps) == 11
    mixer = DIIS(x[0], history=4)
    for row in x:
        torch.testing.assert_close(mixer(row, e[0]), row)
