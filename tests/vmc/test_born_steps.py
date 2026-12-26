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
            kw = dict(n_tuples=32, state=prev, parallel=parallel)
            batch, st = sampler.sample_tuples(space, model, generator=rng, _row_graph=graph, **kw)
            info = sampler.diagnostics.copy()
            other = torch.Generator(device=device).set_state(old)
            ref, expected = sampler.sample_tuples(space, model, generator=other, **kw)
            assert info.pop("trajectory_graph") == (not zeros)
            expected_info = sampler.diagnostics.copy()
            assert not expected_info.pop("trajectory_graph")
            assert info == expected_info
            torch.testing.assert_close(batch.configurations, ref.configurations, atol=0, rtol=0)
            torch.testing.assert_close(batch.log_measure, ref.log_measure, atol=1e-12, rtol=1e-12)
            assert st.accepted == expected.accepted and st.attempts == expected.attempts
            assert torch.equal(rng.get_state(), other.get_state())
            prev = st
            with torch.no_grad():
                next(model.parameters()).mul_(1.35)
        if not zeros:
            assert graph.captures == 1
