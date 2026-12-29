"""Value and derivative precision at the ordinary wavefunction boundary."""

from copy import deepcopy

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._precision import runtime
from nqs_torch._precision.failure import NumericalValueError
from nqs_torch._precision.runtime import precision_identity, uses_precision
from nqs_torch._wavefunction import wavefunction_values
from nqs_torch._wavefunction_factors import _factor_adjoint, _parameter_layout
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import VMC, benchmark_updates
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient import vjp
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import _values
from nqs_torch.models import NNBF, Transformer
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope
from nqs_torch.sampler import AutoregressiveSampler, MetropolisSampler, SamplerState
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

    def forward(self, x):
        values = super().forward(x)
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


def test_policy_rules_fallback_and_serialization(monkeypatch):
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

    certified = PrecisionPolicy.certified_projection()
    assert PrecisionPolicy.from_dict(certified.to_dict()) == certified
    with precision_scope(model, certified) as report:
        assert report["effective"] == {} and report["fallback"]
        torch.testing.assert_close(model(x), evaluate(model, x), atol=0, rtol=0)
    with pytest.raises(ValueError, match="certified Slater projection is unavailable"):
        evaluate(model, x, precision=PrecisionPolicy.certified_projection(on_unsupported="error"))

    monkeypatch.setattr(runtime, "use_certified_projection_runtime", lambda device: True)
    groups = ("U1Fermi",)
    basis = [(Q(0, groups=groups), Q(1, groups=groups))] * 100
    for order, dtype, eligible in (
        (48, torch.float64, True),
        (47, torch.float64, False),
        (65, torch.float64, False),
        (48, torch.float32, False),
    ):
        space = Space(basis, sector={0: order})
        nnbf = NNBF(space, hidden_sizes=(128,), dtype=dtype)
        with precision_scope(nnbf, certified) as report:
            if eligible:
                assert report["effective"]["backflow"] == ["certified_projection", "reference"]
            else:
                assert report["effective"] == {} and report["fallback"]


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
        output = model.layers[-1]
        assert isinstance(output, nn.Linear) and output.bias is not None
        output.bias.add_(1)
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
        assert angle is not None
        assert slaters.dtype == angle.dtype == torch.float64
        log = model(x)
        assert log.dtype == torch.complex128
        expected = flatten(
            torch.autograd.grad((log * u.conj()).real.sum(), tuple(model.parameters()))
        )
        layout = log_derivative_factors(model)
        assert layout is not None
        result = layout.evaluate(x, retain_products=True)
        assert result is not None
        factors, products = result
        assert products is not None and products.vjp is not None
        offsets = _parameter_layout(model.parameters(), layout.parameters, layout.widths)
        assert offsets is not None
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
        assert plan is not None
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


def _chains(vmc):
    chains = vmc.state.sampler_state
    assert isinstance(chains, SamplerState)
    return chains


def test_failed_mixed_step_resamples_and_commits_once():
    class SometimesInvalid(LocalEnergyEstimator):
        def __call__(self, h, model, x, *, generator=None):
            if uses_precision(model):
                raise NumericalValueError("injected mixed energy failure")
            return super().__call__(h, model, x, generator=generator)

    vmc = _vmc(fp32_policy(), estimator=SometimesInvalid())
    vmc.state.sample()
    sweep = _chains(vmc).sweeps
    original = vmc.state.sampler_rng.get_state()
    calls = []
    vmc.optimizer.register_step_post_hook(lambda *_: calls.append(1))
    result = vmc.step(diagnostics=False)
    assert result.iteration == 1 and calls == [1]
    assert result.precision_fallback is not None
    assert result.precision_fallback["retries"] == 1
    assert vmc.state.precision_report()["effective"] == {}
    assert _chains(vmc).sweeps == sweep
    assert not torch.equal(original, vmc.state.sampler_rng.get_state())
    vmc.step(diagnostics=False)
    assert _chains(vmc).sweeps > sweep and calls == [1, 1]

    fresh = _vmc(fp32_policy(), estimator=SometimesInvalid())
    for expected in (1, 0):
        report = benchmark_updates(
            fresh, workload="injected fallback", warmup=1, steps_per_window=1, windows=1
        )
        assert report["retries"] == expected
        assert report["precision_fallback_steps"] == 2


def test_pretraining_switch_preserves_masters_optimizer_and_rng(tmp_path):
    vmc = _vmc(fp32_policy())
    parameters = tuple(vmc.state.model.parameters())
    vmc.optimizer = torch.optim.Adam(parameters, lr=0.01)
    for _ in range(2):
        vmc.step(diagnostics=False)
    old_sweeps = _chains(vmc).sweeps
    masters = [p.detach().clone() for p in parameters]
    moments = deepcopy(vmc.optimizer.state_dict())
    assert len(moments["state"]) == sum(p.requires_grad for p in parameters)
    sampler_rng = vmc.state.sampler_rng.get_state()
    estimator_rng = vmc.state.estimator_rng.get_state()
    checkpoint = tmp_path / "pretraining.chk"
    save_checkpoint(vmc, checkpoint, fingerprint="pretraining")

    vmc.state.set_precision("reference")

    assert vmc.iteration == 2 and vmc.state.sampler_state is None
    assert vmc.state.precision_report()["effective"] == {}
    assert torch.equal(vmc.state.sampler_rng.get_state(), sampler_rng)
    assert torch.equal(vmc.state.estimator_rng.get_state(), estimator_rng)
    for p, master in zip(parameters, masters, strict=True):
        assert p.dtype == torch.float64 and torch.equal(p, master)
    current = vmc.optimizer.state_dict()
    for key, tensors in moments["state"].items():
        for name, expected in tensors.items():
            assert torch.equal(current["state"][key][name], expected)

    continued = vmc.step(diagnostics=False)
    assert vmc.iteration == 3 and _chains(vmc).sweeps < old_sweeps
    assert all(vmc.optimizer.state[p]["step"] == 3 for p in parameters if p.requires_grad)

    restored = _vmc("reference")
    restored.optimizer = torch.optim.Adam(restored.state.model.parameters(), lr=0.01)
    load_checkpoint(restored, checkpoint, fingerprint="pretraining")
    assert restored.iteration == 2 and restored.state.sampler_state is None
    assert restored.state.precision_report()["resume"] == {
        "changed_policy": True,
        "rng_reinitialized": False,
    }
    assert restored.step(diagnostics=False).energy == continued.energy
    assert torch.equal(_chains(restored).configurations, _chains(vmc).configurations)
    assert torch.equal(
        restored.state.estimator_rng.get_state(), vmc.state.estimator_rng.get_state()
    )
    assert torch.equal(restored.state.sampler_rng.get_state(), vmc.state.sampler_rng.get_state())
    torch.testing.assert_close(
        restored.state.model.state_dict(), vmc.state.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored.optimizer.state_dict()["state"],
        vmc.optimizer.state_dict()["state"],
        rtol=0,
        atol=0,
    )


def test_hdf5_policy_continuation_override_and_legacy_metadata(tmp_path):
    original = _vmc(fp32_policy())
    original.step(diagnostics=False)
    path = tmp_path / "state.chk"
    save_checkpoint(original, path, fingerprint="precision")
    restored = _vmc()
    load_checkpoint(restored, path, fingerprint="precision")
    assert restored.state.precision == original.state.precision
    assert restored.state.precision_report()["resume"]["changed_policy"] is False
    assert _chains(restored).sweeps == _chains(original).sweeps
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
    if distributed_device.type == "cuda" and torch.cuda.get_device_capability() not in (
        (7, 0),
        (8, 0),
        (8, 9),
    ):
        pytest.skip("FP32 replay requires SM70, SM80 or SM89")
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
    assert results.precision_fallback is not None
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
        fp32_value = evaluate(model, x, precision=fp32_policy())
        assert not torch.equal(fp32_value, reference)
        torch.testing.assert_close(fp32_value, reference, atol=2e-3, rtol=2e-3)
        with torch.no_grad(), precision_scope(model, "mixed") as report:
            assert report["fallback"] and report["effective"] == {}
            torch.testing.assert_close(wavefunction_values(model, x), reference)
        fp32 = nn.Sequential(
            nn.Embedding(4, 2), nn.Flatten(), nn.Linear(8, 1), nn.Flatten(0)
        ).cuda()
        assert evaluate(fp32, x, precision="reference").dtype == torch.float32
        return
    fp16_affine = fp32_policy().with_module("features.0", forward_dtype=torch.float16)
    for policy, value_dtype in (("mixed", "torch.float32"), (fp16_affine, "torch.float16")):
        with torch.no_grad(), precision_scope(model, policy) as report:
            assert report["fallback"] is None
            assert report["backend"]["compute_capability"] == list(capability)
            assert report["effective"]["features.0"] == [value_dtype, "torch.float32"]
            found = wavefunction_values(model, x)
        assert not torch.equal(found, reference)
        torch.testing.assert_close(found, reference, atol=2e-3, rtol=2e-3)
        if policy == "mixed":
            with torch.no_grad():
                explicit = evaluate(model, x, precision=fp32_policy())
            torch.testing.assert_close(found, explicit, atol=0, rtol=0)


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
    layer = untied.layers[2]
    assert isinstance(layer, nn.Linear)
    layer.weight = nn.Parameter(layer.weight.detach().clone())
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
    capture_supported = "2.14" <= torch.__version__ < "2.15"

    configs = x[:256]
    cotangent = torch.randn(len(configs), dtype=torch.complex128, device=x.device)

    def covector(rows, target):
        return flatten(vjp(model, trainable, rows, target, chunk_size=256))

    with precision_scope(model, "mixed", role="derivative"):
        replayed = replay_vjp(model, configs, cotangent, 256, covector)
        assert (replayed is not None) == capture_supported
        if replayed is not None:
            saved = replayed.clone()
            torch.testing.assert_close(replayed, covector(configs, cotangent), atol=2e-12, rtol=0)
            with torch.no_grad():
                output = model.layers[4]
                assert isinstance(output, nn.Linear) and output.bias is not None
                output.bias.add_(0.01)
            changed = replay_vjp(model, configs, cotangent * 0.5, 256, covector)
            torch.testing.assert_close(
                changed, covector(configs, cotangent * 0.5), atol=2e-12, rtol=0
            )
            assert torch.equal(saved, replayed)

    states = x.repeat((3, 1))
    with torch.no_grad(), precision_scope(model, "mixed"):
        logs = _values._evaluate_states(model, states, 256, None, "auto")
        identity = precision_identity()
        assert identity is not None
        assert (identity[0].neighbor_graph is not None) == capture_supported
        expected_logs = _values._evaluate_states(model, states, 256, None, "torch")
        torch.testing.assert_close(logs, expected_logs, atol=2e-12, rtol=0)

    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 4, sector={0: 2})
    backflow = NNBF(space, hidden_sizes=(8, 8), device="cuda")
    configs = space.index.unrank(torch.arange(6, device="cuda"))
    with torch.no_grad(), precision_scope(backflow, "mixed") as report:
        assert report["effective"] == {
            "features.0": ["torch.float32", "torch.float32"],
            "features.2": ["torch.float32", "torch.float32"],
            "backflow": ["torch.float32", "torch.float32"],
        }
        default = wavefunction_values(backflow, configs)
    with torch.no_grad():
        explicit = evaluate(backflow, configs, precision=fp32_policy())
    torch.testing.assert_close(default, explicit, atol=0, rtol=0)


@pytest.mark.gpu
def test_modern_mixed_nnbf_neighbor_graph_reads_live_orbitals(native_namespace, monkeypatch):
    from nqs_torch._dispatch import use_modern_inference_graph
    from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import replay_neighbors
    from nqs_torch.models import nnbf

    device = torch.device("cuda")
    if native_namespace is None or not use_modern_inference_graph(device):
        pytest.skip("requires the qualified modern CUDA Graph runtime and native LU")
    basis = [Q(*v, groups=("U1Fermi", "U1")) for v in ((0, 0), (1, 1), (1, -1), (2, 0))]
    space = Space([basis] * 12, sector={0: 16, 1: 0})
    x = space.random_states(793, generator=torch.Generator().manual_seed(624)).to(device)
    model = NNBF(space, hidden_sizes=(24, 32), device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream), precision_scope(model, "mixed"):
        before = replay_neighbors(model, x, 256)
        assert before is not None
        saved = before.clone()
        expected = torch.cat([model(chunk) for chunk in x.split(256)])
        torch.testing.assert_close(before, expected, atol=2e-11, rtol=0)
        model.orbitals.mul_(1.02)
        after = replay_neighbors(model, x.flip(0), 256)
        assert after is not None and not torch.equal(before, after)
        expected = torch.cat([model(chunk) for chunk in x.flip(0).split(256)])
        torch.testing.assert_close(after, expected, atol=2e-11, rtol=0)
        torch.testing.assert_close(before, saved, atol=0, rtol=0)
        with monkeypatch.context() as patch:
            patch.setattr(nnbf, "use_triton_nnbf_occupations", lambda *_: False)
            patch.setattr(nnbf, "use_triton_slater_gather", lambda *_: False)
            eager = torch.cat([model(chunk) for chunk in x.flip(0).split(256)])
        torch.testing.assert_close(after, eager, atol=2e-11, rtol=0)
    stream.synchronize()


@pytest.mark.gpu
def test_fp64_feature_fusion_preserves_values_and_module_hooks(monkeypatch):
    from nqs_torch._kernels.triton.models import affine
    from nqs_torch.models import nnbf

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("the fused FP64 affine tile requires Ada")

    groups = ("U1Fermi",)
    space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * 97, sector={0: 48})
    model = NNBF(space, hidden_sizes=(128, 128), device="cuda")
    x = space.random_states(257, generator=torch.Generator().manual_seed(6197)).cuda()
    fused = affine.fp64_linear_gelu
    calls = []

    def counted(inputs, weight, bias):
        calls.append(inputs.shape)
        return fused(inputs, weight, bias)

    monkeypatch.setattr(affine, "fp64_linear_gelu", counted)
    with torch.no_grad():
        actual = model(x)
        assert calls == [(257, 97), (257, 128)]
        with monkeypatch.context() as control:
            control.setattr(nnbf, "use_triton_fp64_features", lambda _: False)
            expected = model(x)
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=0)
        assert torch.equal(actual.imag, expected.imag)

        observed = []

        def hook(_layer, _arguments, output):
            observed.append(output.shape)
            return output + 0.01

        with model.features[0].register_forward_hook(hook):
            modified = model(x)
            assert observed == [(257, 128)] and len(calls) == 2
            with monkeypatch.context() as control:
                control.setattr(nnbf, "use_triton_fp64_features", lambda _: False)
                expected = model(x)
            torch.testing.assert_close(modified, expected, atol=0, rtol=0)

    model(x[:128]).real.sum().backward()
    assert len(calls) == 2 and model.features[0].weight.grad is not None


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("modes", "order", "batch", "width"),
    ((50, 23, 145, 97), (83, 48, 257, 129), (128, 64, 512, 256)),
)
def test_fp64_occupied_projection_matches_dense_head(monkeypatch, modes, order, batch, width):
    from nqs_torch._kernels.triton.models import slater
    from nqs_torch.models import nnbf

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("occupied FP64 projection is qualified on Ada")

    device = torch.device("cuda")
    space = Space(
        [(Q(0, groups=("U1Fermi",)), Q(1, groups=("U1Fermi",)))] * modes, sector={0: order}
    )
    x = space.random_states(batch, generator=torch.Generator().manual_seed(92)).to(device)
    model = NNBF(space, hidden_sizes=(width,), complex_phase=True, device=device)
    original = slater.project_occupied
    calls = []

    def capture(*args):
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(slater, "project_occupied", capture)
    with torch.no_grad():
        assert model.backflow is not None and model.backflow.bias is not None
        model.backflow.bias.copy_(
            torch.linspace(-0.02, 0.02, model.orbitals.numel(), device=device)
        )
        actual, phase = model._slaters(x)
        assert len(calls) == 1
        with monkeypatch.context() as patch:
            patch.setattr(nnbf, "use_triton_occupied_slater", lambda *_: False)
            expected, phase_expected = model._slaters(x)
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
        assert phase is not None and phase_expected is not None
        assert torch.equal(phase, phase_expected)

        with torch.nn.modules.module.register_module_forward_hook(lambda *_: None):
            hooked, _ = model._slaters(x)
        assert len(calls) == 1 and torch.equal(hooked, expected)

        linear_forward = nn.Linear.forward

        def modified_forward(layer, inputs):
            output = linear_forward(layer, inputs)
            return output + 0.01 if layer is model.backflow else output

        with monkeypatch.context() as patch:
            patch.setattr(nn.Linear, "forward", modified_forward)
            modified, _ = model._slaters(x)
        assert len(calls) == 1
        torch.testing.assert_close(modified, expected + 0.01, atol=1e-14, rtol=0)

        invalid = x.clone()
        invalid[0].zero_()
        slaters, _ = model._slaters(invalid)
        assert torch.isnan(slaters[0]).all()
        torch.testing.assert_close(slaters[1:], expected[1:], atol=1e-14, rtol=1e-14)


@pytest.mark.gpu
def test_certified_projection_matches_reference_values(monkeypatch):
    from nqs_torch._dispatch import use_certified_projection_runtime
    from nqs_torch._kernels.triton.models import slater

    device = torch.device("cuda")
    if not use_certified_projection_runtime(device):
        pytest.skip("requires the qualified Ada runtime")

    torch.manual_seed(93)
    calls = []
    original = slater.certified_projection_log

    def capture(hidden, *args):
        calls.append(len(hidden))
        return original(hidden, *args)

    monkeypatch.setattr(slater, "certified_projection_log", capture)
    policy = PrecisionPolicy.certified_projection(on_unsupported="error")
    groups = ("U1Fermi",)
    for modes, order, determinants, width in [(100, 50, 2, 128), (128, 64, 1, 129)]:
        space = Space([(Q(0, groups=groups), Q(1, groups=groups))] * modes, sector={0: order})
        x = space.random_states(1025, generator=torch.Generator().manual_seed(93)).to(device)
        model = NNBF(space, hidden_sizes=(width,), n_determinants=determinants, device=device)
        expected = evaluate(model, x, precision="reference")
        default = evaluate(model, x)
        torch.testing.assert_close(default, expected, atol=1e-9, rtol=0)
        state = MCState(model, None, n_samples=len(x))
        assert state.memory is not None
        assert state.precision_report()["value_gemm"] == (
            "int8_certified_projection" if width == 128 else None
        )
        with precision_scope(model) as report:
            if width == 128:
                assert model._memory_forward_chunk(x.device, 8192) == 2048
                assert model._memory_forward_chunk(x.device, 512) == 512
        assert len(calls) == (1 if width == 128 else 2)
        with precision_scope(model, policy) as report:
            assert report["effective"]["backflow"] == ["certified_projection", "reference"]
        actual = evaluate(model, x.flip(0), precision=policy).flip(0)
        matched = torch.cat([evaluate(model, batch, precision=policy) for batch in x.split(513)])
        derivative = evaluate(model, x, precision=policy, role="derivative")
        reference_split = torch.cat([evaluate(model, batch) for batch in x.split(513)])
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)
        torch.testing.assert_close(matched, reference_split, atol=0, rtol=0)
        torch.testing.assert_close(actual, matched, atol=1e-9, rtol=0)
        torch.testing.assert_close(
            derivative, evaluate(model, x, role="derivative"), atol=0, rtol=0
        )
        assert torch.equal(actual.imag, expected.imag)
    invalid = x.clone()
    invalid[0].zero_()
    with torch.no_grad(), precision_scope(model, policy):
        observed = model(invalid)
    assert not torch.isfinite(observed[0])
    torch.testing.assert_close(observed[1:], expected[1:], atol=1e-9, rtol=0)
    assert calls == [1025] * 4

    delta = torch.tensor([2.0**-32, 0, -(2.0**-32)], dtype=torch.float64, device=device)
    signs = torch.tensor([[1.0, -1.0]], dtype=delta.dtype, device=device).expand(len(delta), -1)
    logs = torch.stack((torch.zeros_like(delta), torch.log1p(-delta)), dim=1)
    cancellation = slater.signed_logsum(signs, logs, stable_subtraction=True)
    torch.testing.assert_close(cancellation.real, delta.abs().log(), atol=1e-12, rtol=0)
    assert torch.equal(cancellation.imag, (delta < 0).to(delta.dtype) * torch.pi)


@pytest.mark.gpu
def test_nnbf_checkpoint_rethermalizes_when_the_mixed_preset_changes(tmp_path, monkeypatch):
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 9)}:
        pytest.skip("requires SM80 or SM89")
    torch.manual_seed(46)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(4, target=driver.Q(2))
    basis = [(driver.Q(0), 1), (driver.Q(1), 1)]
    operators = {"": np.eye(2), "n": np.diag([0.0, 1.0])}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * 4, [operators] * 4)
    H = driver.get_hamiltonian(driver.expr_builder().add_term("n", [0], -0.2).finalize())

    def vmc(precision=None):
        model = NNBF(H.space, hidden_sizes=(8, 8), device="cuda")
        sampler = MetropolisSampler(H.space, n_chains=4, n_discard=3)
        state = MCState(model, sampler, n_samples=24, precision=precision)
        return VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))

    default_regions = NNBF.precision_regions

    def previous_regions(model):
        regions = default_regions(model)
        assert regions is not None
        return regions | {"features.0": True}

    path = tmp_path / "legacy-nnbf-mixed.chk"
    with monkeypatch.context() as patch:
        patch.setattr(NNBF, "precision_regions", previous_regions)
        old = vmc("mixed")
        old.step(diagnostics=False)
        assert _chains(old).sweeps > 0
        assert old.state.precision_report()["effective"]["features.0"][0] == "torch.float16"
        save_checkpoint(old, path, fingerprint="precision")

    restored = vmc()
    load_checkpoint(restored, path, fingerprint="precision")
    assert restored.iteration == old.iteration == 1
    assert restored.state.precision == old.state.precision
    report = restored.state.precision_report()
    assert report["effective"]["features.0"] == ["torch.float32", "torch.float32"]
    assert report["resume"] == {"changed_policy": True, "rng_reinitialized": False}
    assert restored.state.sampler_state is None
    for name in ("sampler_rng", "estimator_rng"):
        assert torch.equal(
            getattr(old.state, name).get_state(), getattr(restored.state, name).get_state()
        )
    torch.testing.assert_close(
        restored.state.model.state_dict(), old.state.model.state_dict(), atol=0, rtol=0
    )
    torch.testing.assert_close(
        restored.optimizer.state_dict(), old.optimizer.state_dict(), atol=0, rtol=0
    )
    restored.step(diagnostics=False)
    assert _chains(restored).sweeps > restored.state.sampler.n_discard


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
        assert _chains(old).sweeps > 0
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
    assert _chains(restored).sweeps > 0
