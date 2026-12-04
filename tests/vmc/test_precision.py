"""Value and derivative precision at the ordinary wavefunction boundary."""

from copy import deepcopy

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._precision.runtime import precision_identity, uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch._wavefunction_factors import _factor_adjoint, _parameter_layout
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient import vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import _api
from nqs_torch.models import NNBF, Transformer
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope
from nqs_torch.sampler import AutoregressiveSampler, MetropolisSampler
from nqs_torch.vqs import MCState
from nqs_torch.wavefunction import log_derivative_factors


def fp32_policy():
    return PrecisionPolicy.mixed(forward_dtype=torch.float32, on_unsupported="error")


class External(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 3, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(3, 3, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(3, 1, dtype=torch.float64),
        )
        self.layers[2].weight = self.layers[0].weight
        self.layers[0].bias.requires_grad_(False)

    def forward(self, x):
        return self.layers(2 * x.to(torch.float64) - 1).squeeze(-1)


class Contextual(External):
    def __init__(self, condition, autocast_device="cpu"):
        super().__init__()
        self.condition = condition
        self.autocast_device = autocast_device

    def forward(self, states):
        values = super().forward(states)
        if self.condition == "mode":
            enabled = self.training
        elif self.condition == "child":
            enabled = self.layers.training
        elif self.condition == "inference":
            enabled = torch.is_inference_mode_enabled()
        elif self.condition == "autocast":
            enabled = torch.is_autocast_enabled(self.autocast_device)
        elif self.condition == "combined":
            enabled = torch.is_inference_mode_enabled() and torch.is_autocast_enabled(
                self.autocast_device
            )
        else:
            enabled = torch.is_grad_enabled()
        return values if enabled else 2 * values


def test_policy_rules_fallback_and_serialization():
    model = External()
    x = torch.tensor([[0, 1, 0]])
    policy = fp32_policy().with_module("layers.4", forward_dtype="reference")
    assert PrecisionPolicy.from_dict(policy.to_dict()) == policy
    torch.testing.assert_close(evaluate(model, x, precision="mixed"), model(x))
    with pytest.raises(ValueError, match="unknown precision module path"):
        evaluate(model, x, precision=policy.with_module("missing", forward_dtype="reference"))
    with pytest.raises(ValueError, match="conflicting precision for tied parameter"):
        evaluate(model, x, precision=policy.with_module("layers.2", forward_dtype="reference"))
    with pytest.raises(ValueError, match="derivative_dtype"):
        PrecisionPolicy.mixed(derivative_dtype=torch.float16)


def test_external_network_master_identity_and_functional_replay():
    torch.manual_seed(10)
    model = External()
    params = tuple(model.parameters())
    original = deepcopy(model.state_dict())
    x = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 0, 1]])
    expected = deepcopy(model).float().layers((2 * x - 1).float()).squeeze(-1).double()
    policy = fp32_policy()
    with precision_scope(model, policy, role="derivative") as report:
        assert report["effective"]["layers.0"] == ["torch.float32", "torch.float32"]
        torch.testing.assert_close(wavefunction_values(model, x), expected)
        derivatives = LogDerivatives(model, x, chunk_size=3)
        jacobian = derivatives.jacobian()
        vector = torch.linspace(-1, 1, derivatives.n_parameters, dtype=torch.float64)
        torch.testing.assert_close(
            derivatives.jvp(vector), jacobian @ vector.to(jacobian.dtype), atol=1e-7, rtol=1e-6
        )
        u = torch.tensor([1.0, -0.2, 0.4], dtype=torch.float64)
        torch.testing.assert_close(
            flatten(derivatives.adjoint(u)),
            (jacobian.mH @ u.to(jacobian.dtype)).real,
            atol=1e-7,
            rtol=1e-6,
        )
    with torch.no_grad(), precision_scope(model, policy):
        before = wavefunction_values(model, x)
        model.layers[-1].bias.add_(1)
        torch.testing.assert_close(wavefunction_values(model, x), before + 1, atol=1e-7, rtol=1e-6)
        model.load_state_dict(original)
        torch.testing.assert_close(wavefunction_values(model, x), before)
    assert tuple(model.parameters()) == params
    assert model.layers[0].weight is model.layers[2].weight
    assert all(p.dtype == torch.float64 for p in params)

    fallback = PrecisionPolicy.mixed(forward_dtype=torch.float32)
    for condition in ("mode", "child", "grad"):
        model = Contextual(condition)
        with precision_scope(model, fallback) as report:
            assert report["effective"] == {} and report["fallback"]
            assert model.training and model.layers.training
            torch.testing.assert_close(wavefunction_values(model, x), model(x), atol=0, rtol=0)
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(wavefunction_values(model, x), model(x), atol=0, rtol=0)
                expected = model(x)
        torch.testing.assert_close(evaluate(model, x, precision=fallback), expected, atol=0, rtol=0)
        with pytest.raises(ValueError, match="no eligible wavefunction regions"):
            evaluate(model, x, precision=policy)

    for condition in ("inference", "autocast", "combined"):
        model = Contextual(condition)
        with precision_scope(model, fallback) as report:
            assert report["effective"] == {} and report["fallback"]
            with torch.inference_mode(), torch.autocast("cpu"):
                torch.testing.assert_close(wavefunction_values(model, x), model(x), atol=0, rtol=0)
        with pytest.raises(ValueError, match="no eligible wavefunction regions"):
            evaluate(model, x, precision=policy)


def test_complex_nnbf_replay_keeps_slater_precision_and_factored_adjoint():
    torch.manual_seed(13)
    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    model = NNBF(space, hidden_sizes=(7, 5), complex_phase=True)
    x = space.index.unrank(torch.arange(6))
    u = torch.randn(len(x), dtype=torch.complex128)
    policy = fp32_policy().with_module(
        "phase", forward_dtype="reference", derivative_dtype="reference"
    )
    with precision_scope(model, policy, role="derivative") as report:
        assert report["effective"]["phase"] == ["reference", "reference"]
        slaters, angle = model._slaters(x)
        assert slaters.dtype == angle.dtype == torch.float64
        log = model(x)
        assert log.dtype == torch.complex128
        expected = flatten(
            torch.autograd.grad((log * u.conj()).real.sum(), tuple(model.parameters()))
        )
        layout = log_derivative_factors(model)
        factors, products = layout.evaluate(x, retain_products=True)
        offsets = _parameter_layout(model.parameters(), layout.parameters, layout.widths)
        assert offsets[-1][0] is None
        blocks = [(a, d, w, b) for (a, d), (w, b) in zip(factors, offsets, strict=True)]
        found = _factor_adjoint(blocks, torch.view_as_real(u), len(expected))
        torch.testing.assert_close(found, expected, atol=3e-7, rtol=3e-6)
        torch.testing.assert_close(products.vjp(u), expected, atol=3e-7, rtol=3e-6)
    torch.testing.assert_close(evaluate(model, x, precision=policy), model(x), atol=2e-6, rtol=1e-6)


def test_transformer_sampling_and_evaluation_share_mixed_values():
    torch.manual_seed(31)
    groups = ("U1",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 5, sector={0: 2})
    model = Transformer(
        space, d_model=8, n_heads=2, n_layers=1, dim_feedforward=16, neighbor_cache_bytes=1 << 20
    )
    rows = space.index.unrank(torch.arange(10))
    policy = fp32_policy()
    logs = evaluate(model, rows, precision=policy)
    assert logs.dtype == torch.complex128
    reference_derivative = PrecisionPolicy.mixed(
        forward_dtype=torch.float32, derivative_dtype="reference"
    )
    torch.testing.assert_close(
        evaluate(model, rows, precision=reference_derivative, role="derivative"),
        model(rows),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close((2 * logs.real).exp().sum(), torch.ones((), dtype=torch.float64))
    with precision_scope(model, policy) as report:
        effective = report["effective"]
        assert effective["amplitude_model.blocks.0.mlp.1"] == ["torch.float32", "torch.float32"]
        assert effective["amplitude_model.blocks.0.qkv"] == ["reference", "reference"]
        assert effective["amplitude_model.head.1"] == ["reference", "reference"]
        assert model.amplitude_model.activation_dtype() == torch.float64
        plan = model.prepare_neighbors(rows[:1], n_neighbors=9)
        neighbors = plan.evaluate(torch.zeros(9, dtype=torch.int64), rows[1:])
        torch.testing.assert_close(neighbors, logs[1:], atol=2e-6, rtol=2e-6)
    for method in ("tree", "iid"):
        sampler = AutoregressiveSampler(space, method=method, cache="shared_prefix", validate=True)
        state = MCState(model, sampler, n_samples=256, precision=policy)
        samples = state.sample()
        expected = evaluate(model, samples.configurations, precision=policy)
        torch.testing.assert_close(samples.log_psi, expected, atol=2e-6, rtol=2e-6)
        assert space.contains(samples.configurations).all()


def _vmc(precision=None, *, estimator=None, parallel=None, device="cpu"):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(3)
    operators = {"": np.eye(2), "X": np.array([[0, 1], [1, 0]])}
    driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * 3, [operators] * 3)
    h = driver.get_hamiltonian(driver.expr_builder().add_term("X", [0, 1, 2], -0.2).finalize())
    model = External().to(device)
    kwargs = {} if parallel is None else {"parallel": parallel}
    sampler = MetropolisSampler(h.space, n_chains=4, n_discard=3, sampling_power=1.7, **kwargs)
    state = MCState(model, sampler, n_samples=24, precision=precision, **kwargs)
    return VMC(
        h, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.03), estimator=estimator
    )


def test_failed_mixed_step_resamples_and_commits_once():
    class SometimesInvalid(LocalEnergyEstimator):
        def __call__(self, h, model, x, *, generator=None):
            if uses_precision(model):
                raise NumericalValueError("injected mixed energy failure")
            return super().__call__(h, model, x, generator=generator)

    vmc = _vmc(fp32_policy(), estimator=SometimesInvalid())
    vmc.state.sample()
    sweep = vmc.state.sampler_state.sweeps
    original = vmc.state.sampler_rng.get_state()
    calls = []
    vmc.optimizer.register_step_post_hook(lambda *_: calls.append(1))
    result = vmc.step(diagnostics=False)
    assert result.iteration == 1 and calls == [1]
    assert result.precision_fallback["retries"] == 1
    assert vmc.state.precision_report()["effective"] == {}
    assert vmc.state.sampler_state.sweeps == sweep
    assert not torch.equal(original, vmc.state.sampler_rng.get_state())
    vmc.step(diagnostics=False)
    assert vmc.state.sampler_state.sweeps > sweep and calls == [1, 1]


def test_hdf5_policy_continuation_override_and_legacy_metadata(tmp_path):
    original = _vmc(fp32_policy())
    original.step(diagnostics=False)
    path = tmp_path / "state.chk"
    save_checkpoint(original, path, fingerprint="precision")
    restored = _vmc()
    load_checkpoint(restored, path, fingerprint="precision")
    assert restored.state.precision == original.state.precision
    assert restored.state.precision_report()["resume"]["changed_policy"] is False
    assert restored.state.sampler_state.sweeps == original.state.sampler_state.sweeps
    torch.testing.assert_close(
        restored.state.sample().configurations, original.state.sample().configurations
    )
    override = _vmc("reference")
    load_checkpoint(override, path, fingerprint="precision")
    assert override.state.precision_report()["resume"]["changed_policy"] is True
    assert override.state.sampler_state is None
    with h5py.File(path, "a") as file:
        del file["ranks/0/precision"]
    legacy = _vmc()
    load_checkpoint(legacy, path, fingerprint="precision")
    assert legacy.state.precision_report()["requested"]["forward_dtype"] == "reference"
    assert legacy.state.sampler_state is not None


@pytest.mark.distributed
def test_rank_local_replay_failure_retries_before_reduction(distributed_device, monkeypatch):
    import torch.distributed as dist

    from nqs_torch import gradient
    from nqs_torch.distributed import SampleParallel

    parallel = SampleParallel(dist.group.WORLD)
    if parallel.size not in (2, 4):
        pytest.skip("run with two or four workers")
    if distributed_device.type == "cuda" and torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("CUDA mixed precision requires SM89")
    torch.manual_seed(81)
    vmc = _vmc(fp32_policy(), parallel=parallel, device=distributed_device)
    with pytest.raises(ValueError, match="same requested and effective precision"):
        vmc.state.set_precision("reference" if parallel.rank == 0 else fp32_policy())
    original = gradient.vjp

    def injected(model, *args, **kwargs):
        if parallel.rank == 0 and uses_precision(model):
            raise NumericalValueError("rank zero failed derivative replay")
        return original(model, *args, **kwargs)

    monkeypatch.setattr(gradient, "vjp", injected)
    results = vmc.step(diagnostics=False)
    assert results.iteration == 1 and results.precision_fallback["retries"] == 1
    values = flatten(tuple(vmc.state.model.parameters())).detach().clone()
    expected = values.clone()
    dist.broadcast(expected, src=0)
    torch.testing.assert_close(values, expected, atol=0, rtol=0)


@pytest.mark.gpu
def test_cuda_mixed_and_explicit_fp32_use_lower_precision():
    capability = torch.cuda.get_device_capability()
    if capability not in {(7, 0), (8, 0), (8, 9)}:
        pytest.skip("requires SM70, SM80 or SM89")
    torch.manual_seed(46)
    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    model = NNBF(space, hidden_sizes=(8, 8), device="cuda")
    x = space.index.unrank(torch.arange(6, device="cuda"))
    reference = evaluate(model, x)
    if capability == (7, 0):
        with pytest.raises(ValueError, match="unavailable"):
            evaluate(model, x, precision=fp32_policy())
        with torch.no_grad(), precision_scope(model, "mixed") as report:
            assert report["fallback"] and report["effective"] == {}
            torch.testing.assert_close(wavefunction_values(model, x), reference)
        fp32 = nn.Sequential(
            nn.Embedding(4, 2), nn.Flatten(), nn.Linear(8, 1), nn.Flatten(0)
        ).cuda()
        assert evaluate(fp32, x, precision="reference").dtype == torch.float32
        return
    for policy, value_dtype in (("mixed", "torch.float16"), (fp32_policy(), "torch.float32")):
        with torch.no_grad(), precision_scope(model, policy) as report:
            assert report["fallback"] is None
            assert report["backend"]["compute_capability"] == list(capability)
            assert report["effective"]["features.0"] == [value_dtype, "torch.float32"]
            found = wavefunction_values(model, x)
        assert not torch.equal(found, reference)
        torch.testing.assert_close(found, reference, atol=2e-3, rtol=2e-3)


@pytest.mark.gpu
def test_cuda_fp16_value_fp32_replay_keep_master_parameters(monkeypatch):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires SM89 mixed precision")
    torch.manual_seed(46)
    model = External().cuda()
    x = torch.randint(2, (257, 3), device="cuda")
    master = tuple(model.parameters())
    with torch.no_grad(), precision_scope(model, "mixed") as protected:
        assert protected["effective"]["layers.0"] == ["torch.float32", "torch.float32"]
    untied = deepcopy(model)
    untied.layers[2].weight = nn.Parameter(untied.layers[2].weight.detach().clone())
    with torch.no_grad(), precision_scope(untied, "mixed") as protected:
        assert protected["effective"]["layers.0"] == ["torch.float32", "torch.float32"]
        default_untied = wavefunction_values(untied, x)
    torch.testing.assert_close(
        default_untied, evaluate(untied, x, precision=fp32_policy()), atol=0, rtol=0
    )
    contextual = Contextual("combined", "cuda").cuda()
    with precision_scope(contextual, "mixed") as report:
        assert report["effective"] == {} and report["fallback"]
        with torch.inference_mode(), torch.autocast("cuda"):
            torch.testing.assert_close(
                wavefunction_values(contextual, x), contextual(x), atol=0, rtol=0
            )
    policy = PrecisionPolicy.mixed()
    for path in ("layers.0", "layers.2"):
        policy = policy.with_module(path, forward_dtype=torch.float16)
    matmul = torch.backends.cuda.matmul
    original_fp32 = matmul.fp32_precision
    previous = (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_accumulation)
    try:
        matmul.fp32_precision = "tf32"
        with torch.no_grad(), precision_scope(model, policy) as report:
            assert report["effective"]["layers.0"] == ["torch.float16", "torch.float32"]
            assert matmul.fp32_precision == "ieee"
            assert (
                not matmul.allow_fp16_reduced_precision_reduction
                and not matmul.allow_fp16_accumulation
            )
            mixed = wavefunction_values(model, x)
            chunked = torch.cat([wavefunction_values(model, chunk) for chunk in x.split(17)])
        assert previous == (
            matmul.allow_fp16_reduced_precision_reduction,
            matmul.allow_fp16_accumulation,
        )
        assert matmul.fp32_precision == "tf32"
    finally:
        matmul.fp32_precision = original_fp32
    torch.testing.assert_close(chunked, mixed, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mixed, model(x), atol=2e-4, rtol=2e-3)
    trainable = [p for p in master if p.requires_grad]
    with precision_scope(model, "mixed", role="derivative"):
        found = torch.autograd.grad(wavefunction_values(model, x).sum(), trainable)
    expected = torch.autograd.grad(model(x).sum(), trainable)
    torch.testing.assert_close(found, expected, atol=2e-5, rtol=5e-6)
    assert tuple(model.parameters()) == master

    from nqs_torch._kernels.native.cuda import vjp_graph
    from nqs_torch._kernels.native.cuda.local_energy import wavefunction_graph
    from nqs_torch._kernels.native.cuda.vjp_graph import replay_vjp

    # Exercise live operands in the existing graph implementations on Ada.
    monkeypatch.setattr(vjp_graph, "is_volta", lambda device: True)
    monkeypatch.setattr(wavefunction_graph, "is_volta", lambda device: True)

    configs = x[:256]
    cotangent = torch.randn(len(configs), dtype=torch.complex128, device=x.device)

    def covector(rows, target):
        return flatten(vjp(model, trainable, rows, target, chunk_size=256))

    with precision_scope(model, "mixed", role="derivative"):
        replayed = replay_vjp(model, configs, cotangent, 256, covector)
        assert replayed is not None
        saved = replayed.clone()
        torch.testing.assert_close(replayed, covector(configs, cotangent), atol=2e-12, rtol=0)
        with torch.no_grad():
            model.layers[4].bias.add_(0.01)
        changed = replay_vjp(model, configs, cotangent * 0.5, 256, covector)
        torch.testing.assert_close(changed, covector(configs, cotangent * 0.5), atol=2e-12, rtol=0)
        assert torch.equal(saved, replayed)

    states = x.repeat((3, 1))
    with torch.no_grad(), precision_scope(model, "mixed"):
        logs = _api._evaluate_states(model, states, 256, None, "auto")
        assert precision_identity()[0].neighbor_graph is not None
        expected_logs = _api._evaluate_states(model, states, 256, None, "torch")
        torch.testing.assert_close(logs, expected_logs, atol=2e-12, rtol=0)

    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    backflow = NNBF(space, hidden_sizes=(8, 8), device="cuda")
    configs = space.index.unrank(torch.arange(6, device="cuda"))
    one_affine = fp32_policy().with_module("features.0", forward_dtype=torch.float16)
    with torch.no_grad(), precision_scope(backflow, "mixed") as report:
        assert report["effective"] == {
            "features.0": ["torch.float16", "torch.float32"],
            "features.2": ["torch.float32", "torch.float32"],
            "backflow": ["torch.float32", "torch.float32"],
        }
        default = wavefunction_values(backflow, configs)
    torch.testing.assert_close(
        default, evaluate(backflow, configs, precision=one_affine), atol=0, rtol=0
    )


@pytest.mark.gpu
def test_volta_mixed_checkpoint_invalidates_old_chains(tmp_path, monkeypatch):
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires SM70")
    from nqs_torch._precision import runtime

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "use_wavefunction_compute", lambda device, dtype: True)
        old = _vmc("mixed", device="cuda")
        assert old.state.precision_report()["effective"]
        old.step(diagnostics=False)
        assert old.state.sampler_state.sweeps > 0
        path = tmp_path / "sm70-mixed.chk"
        save_checkpoint(old, path, fingerprint="precision")
    with h5py.File(path, "a") as file:
        del file["ranks/0/precision/backend/fp32_matmul"]
    restored = _vmc(device="cuda")
    load_checkpoint(restored, path, fingerprint="precision")
    report = restored.state.precision_report()
    assert report["fallback"] and report["effective"] == {}
    assert report["resume"]["changed_policy"] and restored.state.sampler_state is None
    restored.step(diagnostics=False)
    assert restored.state.sampler_state.sweeps > 0
