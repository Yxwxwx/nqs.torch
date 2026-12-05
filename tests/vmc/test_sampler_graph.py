"""Match persistent CUDA Graph trajectories to eager mixed execution."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from nqs_torch._kernels.native.cuda import sampler_graph
from nqs_torch._native import native_operator
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import NNBF
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.sampler.rules import CompositeRule, DoubleExcitationRule, FermionHopRule
from nqs_torch.vqs import MCState


@pytest.mark.gpu
def test_sampler_graph_replays_live_parameters_rng_and_owns_outputs():
    if torch.cuda.get_device_capability() != (8, 9) or not "2.14" <= torch.__version__ < "2.15":
        pytest.skip("CUDA Graph RNG qualification requires Ada and PyTorch 2.14")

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
                layer = model.layers[0]
                assert isinstance(layer, nn.Linear)
                layer.weight.add_(0.01)
                if step == 3:
                    layer.weight.data = layer.weight.detach().clone()
            eager.model.load_state_dict(model.state_dict())
        assert execution is not None
        old_graph = execution.sampler_graph
        got = draw(captured)
        with patch.object(sampler_graph, "replay_trajectory", return_value=None):
            expected = draw(eager)
        torch.testing.assert_close(got.configurations, expected.configurations, rtol=0, atol=0)
        torch.testing.assert_close(got.log_psi, expected.log_psi, rtol=0, atol=0)
        actual_chains, eager_chains = captured.sampler_state, eager.sampler_state
        assert isinstance(actual_chains, SamplerState) and isinstance(eager_chains, SamplerState)
        torch.testing.assert_close(
            actual_chains.configurations,
            eager_chains.configurations,
            rtol=0,
            atol=0,
        )
        assert actual_chains.accepted == eager_chains.accepted
        assert torch.equal(captured.sampler_rng.get_state(), eager.sampler_rng.get_state())
        if step:
            assert execution is not None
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


@pytest.mark.gpu
def test_fp64_burn_in_graph_preserves_rng_samples_and_counters():
    device = torch.device("cuda", torch.cuda.current_device())
    if (
        not sampler_graph.use_modern_inference_graph(device)
        or native_operator(device, "cublas_lu") is None
    ):
        pytest.skip("FP64 burn-in graphs require the qualified Ampere or Ada runtime and native LU")

    torch.manual_seed(92)
    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 16, sector={0: 8})
    model = NNBF(space, hidden_sizes=(16,), device=device)
    rule = CompositeRule((FermionHopRule(), DoubleExcitationRule()), (0.75, 0.25))
    sampler = MetropolisSampler(space, rule=rule, n_chains=64, n_discard=259)
    captured = MCState(model, sampler, n_samples=151, seed=71)
    eager = MCState(deepcopy(model), sampler, n_samples=151, seed=71)

    for supplied_state in (False, True):
        if supplied_state:
            rows = space.random_states(64, generator=torch.Generator().manual_seed(918)).to(device)
            captured.sampler_state = eager.sampler_state = SamplerState(rows)
        with patch.object(sampler_graph, "_capture", wraps=sampler_graph._capture) as capture:
            got = captured.sample()
            assert capture.call_count == 1
        with patch.object(sampler_graph, "replay_burn_in", return_value=None):
            expected = eager.sample()
        assert torch.equal(got.configurations, expected.configurations)
        assert torch.equal(got.chain_ids, expected.chain_ids)
        assert torch.equal(got.time_ids, expected.time_ids)
        torch.testing.assert_close(got.log_psi, expected.log_psi, rtol=0, atol=1e-13)
        actual_state, expected_state = captured.sampler_state, eager.sampler_state
        assert isinstance(actual_state, SamplerState) and isinstance(expected_state, SamplerState)
        assert torch.equal(actual_state.configurations, expected_state.configurations)
        assert (actual_state.sweeps, actual_state.accepted, actual_state.attempts) == (
            expected_state.sweeps,
            expected_state.accepted,
            expected_state.attempts,
        )
        assert torch.equal(captured.sampler_rng.get_state(), eager.sampler_rng.get_state())


@pytest.mark.gpu
@torch.no_grad()
def test_native_precision_neighbor_graph_replays_live_parameters_on_caller_stream():
    from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
        neighbor_graph_workspace,
        replay_neighbors,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(762)
    empty, occupied = (Q(n, groups=("U1Fermi",)) for n in (0, 1))
    space = Space([(empty, occupied)] * 16, sector={0: 8})
    model = NNBF(space, hidden_sizes=(32,), device=device)
    workspace = neighbor_graph_workspace(None, model, device, 128 << 20)
    if workspace is None or native_operator(device, "cublas_lu") is None:
        pytest.skip("requires the qualified CUDA native inference graph backend")
    x = space.index.unrank(torch.arange(557)).to(device)
    stream = torch.cuda.Stream(device=device)
    caller = torch.cuda.current_stream(device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        held = replay_neighbors(model, x, 256, workspace=workspace)
        assert held is not None and workspace.capture is not None
        original = workspace.capture
        before = held.clone()
        torch.testing.assert_close(held, model(x), atol=2e-11, rtol=1e-10)
        model.orbitals.add_(0.01)
        after = replay_neighbors(model, x, 256, workspace=workspace)
        torch.testing.assert_close(after, model(x), atol=2e-11, rtol=1e-10)
        torch.testing.assert_close(held, before, atol=0, rtol=0)
        assert workspace.capture is original and workspace.charged_bytes > 0
        with model.register_forward_hook(lambda _model, _args, out: out):
            assert replay_neighbors(model, x, 256, workspace=workspace) is None
        assert workspace.capture is None and workspace.charged_bytes == 0
    caller.wait_stream(stream)
