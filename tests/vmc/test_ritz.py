"""Physical subspace diagnostics and direct spectrum ordering."""

import numpy as np
import torch

from nqs_torch.estimator import estimate_subspace, solve_generalized_ritz
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.sampler import ExactSum, MeasureBatch

from ._dense import _DenseOp, _TableState


def test_stationary_chains_can_give_exactly_wrong_ritz_roots():
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.diag([0.0, 0.0, 20.0, 20.0]))
    family = StateCollection([_TableState(space, [1, 0, 1, 0]), _TableState(space, [0, 1, 0, 1])])
    exact = estimate_subspace(h, states=family, sampling=ExactSum())
    torch.testing.assert_close(exact.energies, torch.full_like(exact.energies, 10.0))
    assert exact.sampling_diagnostics["statistical_status"] == "exact_sum"
    ids = torch.arange(8).repeat(32)
    batch = MeasureBatch(
        (ids % 2)[:, None],
        torch.zeros(len(ids), dtype=torch.float64),
        chain_ids=ids,
        time_ids=torch.arange(32).repeat_interleave(8),
    )
    result = estimate_subspace(h, states=family, sampling=batch, n_jackknife_blocks=8)
    assert (
        result.energies.eq(0).all()
        and result.energy_errors is not None
        and result.energy_errors.eq(0).all()
    )
    info = result.sampling_diagnostics
    assert info["n_static_chains"] == info["n_chains_with_multiple_draws"] == 8


def test_direct_spectrum_keeps_each_imaginary_part_with_its_root():
    roots = torch.tensor([4 + 5j, -1 + 6j, 2 - 8j], dtype=torch.complex128)
    result = solve_generalized_ritz(torch.eye(3, dtype=roots.dtype), torch.diag(roots))
    torch.testing.assert_close(result.nes_direct_eigenvalues, roots[[1, 2, 0]])
