"""Exact RNG, changed replicas and range recovery under Born proposal replay."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nqs_torch.distributed import SampleParallel
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler.rules import CompositeRule, SpinExchangeRule, UniformExcitationRule


class Orbital(nn.Module):
    real_amplitudes = True

    def __init__(self, i, device, zeros):
        super().__init__()
        self.layer = nn.Linear(4, 1, device=device, dtype=torch.float64)
        self.zeros = zeros

    def amplitude(self, x, *, log_scale=0.0):
        a = (self.layer(x.double())[:, 0] - log_scale).exp()
        return a.masked_fill(x[:, 0] == 3, 0) if self.zeros else a

    def forward(self, x):
        return self.amplitude(x).log()


@pytest.mark.distributed
def test_born_step_preserves_retries_and_accepted_nulls(distributed_device):
    from nqs_torch._dispatch import use_triton_born_step

    n, k, sites = 19, 5, 37
    device = distributed_device
    x = torch.zeros((n, k, sites), device=device, dtype=torch.int64)
    if not use_triton_born_step(x):
        pytest.skip("requires Volta or Ada with Triton")
    from nqs_torch._kernels.triton.sampler.metropolis import advance_born

    replica = torch.arange(n, device=device) % k
    row = x.new_ones(n, sites)
    row[0].zero_()
    phi = x.new_ones((n, k, k), dtype=torch.float64)
    trial = 2 * phi
    trial[2, -1, -1] = 0
    lu = phi.new_zeros(n)
    logdet = lu.clone()
    logdet[2:4] = -torch.inf
    new_lu = logdet.clone()
    new_lu[4:7] = lu.new_tensor([torch.nan, torch.inf, -torch.inf])
    peak = phi.new_ones(n)
    peak[7:10] = lu.new_tensor([0, torch.inf, torch.nan])
    legal = x.new_ones(n, dtype=torch.bool)
    legal[9] = False
    u = phi.new_full((n,), 0.5)
    u[10] = 0
    correction = lu.clone()
    correction[10:12] = lu.new_tensor([-701, -2])
    accepted = legal & new_lu.isfinite() & (u.clamp_min(1e-300).log() < new_lu + correction)
    tally = x.new_full((3, n), 3)
    advance_born(x, lu, phi, replica, row, new_lu, trial, logdet, peak, legal, correction, u, tally)
    expected = torch.zeros_like(x)
    expected[accepted, replica[accepted]] = row[accepted]
    assert torch.equal(x, expected)
    assert torch.equal(lu, torch.where(accepted, new_lu, 0))
    assert torch.equal(phi, torch.where(accepted[:, None, None], trial, 1))
    assert torch.equal(tally[0] - 3, accepted.long())
    assert torch.equal(tally[1] - 3, expected.any((1, 2)).long())
    assert (tally[2] != 3).nonzero().flatten().tolist() == [2, 4, 5, 7, 8]


@pytest.mark.distributed
def test_born_trial_matrix_matches_signed_node_checks(distributed_device):
    from nqs_torch._dispatch import use_triton_born_step

    device = distributed_device
    if not use_triton_born_step(torch.empty((1, 2, 5), device=device)):
        pytest.skip("requires Volta or Ada with Triton")
    from nqs_torch._kernels.triton.sampler.metropolis import prepare_born

    n = 37
    generator = torch.Generator(device=device).manual_seed(393)
    for k in (2, 3, 4, 5, 8):
        phi = torch.randn(n, k, k, generator=generator, device=device, dtype=torch.float64)
        rows = torch.randn(k, n, generator=generator, device=device, dtype=torch.float64).T
        selected = torch.arange(n, device=device) % k
        rows[0] = -phi[0, 1]
        rows[1] = phi[1, 0]
        rows[2, 0] = torch.nan
        rows[3, 0] = torch.inf
        rows[4].zero_()
        if k > 2:
            phi[5, (5 + 1) % k] = -phi[5, (5 + 2) % k]
        peak = rows.abs().amax(1)
        expected = phi.clone()
        expected[torch.arange(n, device=device), selected] = torch.where(
            peak.isfinite()[:, None], rows, 0
        )
        det = torch.linalg.slogdet(expected).logabsdet
        for i in range(k):
            for j in range(i):
                for sign in (-1, 1):
                    det[(expected[:, i] == sign * expected[:, j]).all(1)] = -torch.inf
        actual = prepare_born(phi, rows, selected)
        torch.testing.assert_close(actual, (expected, peak, det), atol=0, rtol=0, equal_nan=True)
        with pytest.raises(ValueError, match="one amplitude"):
            prepare_born(phi, rows[:, :-1], selected)


@pytest.mark.distributed
def test_replay_random_born(distributed_device):
    from nqs_torch._kernels.native.cuda.sampler_graph import RowAmplitudeGraph

    device = distributed_device
    if device.type != "cuda":
        pytest.skip("CUDA graph")
    parallel = SampleParallel(dist.group.WORLD)
    space = Space([(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * 4, target=Q(4, 0, 0))
    torch.manual_seed(321)
    for k, zeros in ((2, False), (3, False), (2, True)):
        model = StateCollection([Orbital(i, device, zeros) for i in range(k)])
        model.cuda_graph_safe = True
        rule = UniformExcitationRule(include_doubles=False)
        if k > 2:
            rule = CompositeRule((rule, SpinExchangeRule()), probabilities=(0.8, 0.2))
        sampler = NESMetropolis(
            mode="born",
            replica_order="random",
            guide_jump_prob=0.0,
            rule=rule,
            n_chains=32,
            n_discard=5,
            n_rethermalize=4,
        )
        graph = RowAmplitudeGraph()
        rng = torch.Generator(device=device).manual_seed(401 + parallel.rank)
        prev = None
        for _ in range(2):
            old = rng.get_state()
            batch, st = sampler.sample_tuples(
                space,
                model,
                generator=rng,
                _row_graph=graph,
                n_tuples=32,
                state=prev,
                parallel=parallel,
            )
            info = sampler.diagnostics.copy()
            other = torch.Generator(device=device).set_state(old)
            ref, expected = sampler.sample_tuples(
                space, model, generator=other, n_tuples=32, state=prev, parallel=parallel
            )
            assert info.pop("trajectory_graph") == (not zeros)
            expected_info = sampler.diagnostics.copy()
            assert not expected_info.pop("trajectory_graph")
            assert info == expected_info
            torch.testing.assert_close(batch.configurations, ref.configurations, atol=0, rtol=0)
            torch.testing.assert_close(batch.log_measure, ref.log_measure, atol=1e-12, rtol=1e-12)
            assert st is not None and expected is not None
            assert st.accepted == expected.accepted and st.attempts == expected.attempts
            assert torch.equal(rng.get_state(), other.get_state())
            prev = st
            with torch.no_grad():
                next(model.parameters()).mul_(1.35)
        if not zeros:
            assert graph.captures == 1
