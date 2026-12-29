"""Independent moments of repeated, independently estimated rows."""

import pytest
import torch

from nqs_torch.estimator import observe_counts
from nqs_torch.sampler import SampleBatch


def _check_observations(device):
    x = torch.arange(4, device=device)[:, None]
    counts = torch.tensor([3, 0, 5, 2], device=device)
    samples = SampleBatch(x, counts=counts)
    offset = torch.tensor(
        [0, 0, 0, 0, 2 + 2j, 4, 6 + 2j, 8, 0, 0], device=device, dtype=torch.complex128
    )
    parent = torch.tensor([0, 0, 0, 2, 2, 2, 2, 2, 3, 3], device=device)
    base = offset.new_tensor([1e200, 0, 2**53, -1e200j])
    draws = base[parent] + offset
    for chunk in (10, 4, 2, 1):
        cursor = 0

        def read(_, __, rows, *, generator):
            nonlocal cursor
            stop = cursor + len(rows)
            assert torch.equal(rows[:, 0], parent[cursor:stop])
            values = draws[cursor:stop]
            cursor = stop
            return values

        result = observe_counts(read, None, None, samples, None, chunk)
        assert cursor == len(draws)
        torch.testing.assert_close(
            result.values, base + base.new_tensor([0, 0, 4 + 0.8j, 0]), rtol=0, atol=1e-15
        )
        # Center the five small offsets directly so the reference is independent of the merge.
        torch.testing.assert_close(
            result.m2_real, base.real.new_tensor([0, 0, 40, 0]), rtol=1e-15, atol=0
        )
        torch.testing.assert_close(
            result.m2_abs, base.real.new_tensor([0, 0, 44.8, 0]), rtol=1e-15, atol=0
        )


def test_counted_observations_ignore_constant_offsets():
    _check_observations("cpu")


def test_counted_observations_validate_the_window_before_drawing():
    x = torch.zeros(2, 1, dtype=torch.int64)

    def unexpected_draw(*args, **kwargs):
        pytest.fail("invalid or empty counts cannot consume estimator draws")

    for counts, chunk in ((None, 2), ((1, 0), 0), ((-1, 2), 1), ((2**63 - 1, 1), 2)):
        samples = SampleBatch(x, counts=None if counts is None else torch.tensor(counts))
        with pytest.raises(ValueError, match="counts"):
            observe_counts(unexpected_draw, None, None, samples, None, chunk)
    for rows in (0, 2):
        samples = SampleBatch(x[:rows], counts=x[:rows, 0])
        result = observe_counts(unexpected_draw, None, None, samples, None, 2)
        assert result.values.shape == (rows,) and not result.values.count_nonzero()


@pytest.mark.gpu
def test_counted_observations_ignore_constant_offsets_cuda():
    _check_observations("cuda")
