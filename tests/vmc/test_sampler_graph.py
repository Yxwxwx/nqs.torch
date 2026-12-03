"""Match persistent CUDA Graph trajectories to eager mixed execution."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from nqs_torch._kernels.native.cuda import sampler_graph
from nqs_torch.hilbert import Q, Space
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState


@pytest.mark.gpu
def test_sampler_graph_replays_live_parameters_rng_and_owns_outputs():
    if torch.cuda.get_device_capability() != (7, 0) or not "2.14" <= torch.__version__ < "2.15":
        pytest.skip("CUDA Graph RNG qualification requires Volta and PyTorch 2.14")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.layers(x.to(torch.float64)).squeeze(-1)

    def draw(state):
        return state._precision_call("value", state.sample)

    model = Model().double().cuda()
    space = Space([(Q(), Q())] * 8)
    sampler = MetropolisSampler(space, n_chains=64, n_discard=1)
    captured = MCState(model, sampler, n_samples=192, precision="mixed", seed=61)
    eager = MCState(deepcopy(model), sampler, n_samples=192, precision="mixed", seed=61)
    execution = captured._precision_execution
    held = None
    for step in range(5):
        if step:
            with torch.no_grad():
                model.layers[0].weight.add_(0.01)
                if step == 3:
                    model.layers[0].weight.data = model.layers[0].weight.detach().clone()
            eager.model.load_state_dict(model.state_dict())
        old_graph = execution.sampler_graph
        got = draw(captured)
        with patch.object(sampler_graph, "replay_trajectory", return_value=None):
            expected = draw(eager)
        torch.testing.assert_close(got.configurations, expected.configurations, rtol=0, atol=0)
        torch.testing.assert_close(got.log_psi, expected.log_psi, rtol=0, atol=0)
        torch.testing.assert_close(
            captured.sampler_state.configurations,
            eager.sampler_state.configurations,
            rtol=0,
            atol=0,
        )
        assert captured.sampler_state.accepted == eager.sampler_state.accepted
        assert torch.equal(captured.sampler_rng.get_state(), eager.sampler_rng.get_state())
        if step:
            assert execution.sampler_graph is not None
        if step in (2, 4):
            assert execution.sampler_graph is old_graph
        if step == 3:
            assert execution.sampler_graph is not old_graph
        if step == 1:
            held = (got, got.configurations.clone(), got.log_psi.clone())
        if held is not None:
            batch, configurations, logs = held
            assert torch.equal(batch.configurations, configurations)
            assert torch.equal(batch.log_psi, logs)
