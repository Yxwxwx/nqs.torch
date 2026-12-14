"""Independent oracles for variational states and the first complete update."""

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch._backend import is_nvidia
from nqs_torch.driver import VMC
from nqs_torch.gradient._log_derivatives import LogDerivatives
from nqs_torch.hilbert import Q, Space, pack_configurations, unpack_configurations
from nqs_torch.models import NNBF
from nqs_torch.models._slater_adjoint import SlaterAdjoint
from nqs_torch.sampler import ExactSampler, SampleBatch
from nqs_torch.vqs import FullSumState


@pytest.mark.gpu
def test_sector_mask_matches_portable_for_heterogeneous_strided_states():
    groups = ("U1", "Z3", "AbelianPG")
    dims = (2, 3, 4) * 15
    local = [
        [Q(k, -k, (k * (1 + i % 2)) % 4, groups=groups) for k in range(n)]
        for i, n in enumerate(dims)
    ]
    space = Space(local, sector={0: 2, 1: 1, 2: 0})
    states = torch.zeros((65, 2 * len(dims)), device="cuda", dtype=torch.int32)[:, ::2]
    states[1::3, 0] = states[1::3, 2] = 1
    states[2::3, 0] = 2
    valid = torch.arange(65, device=states.device) % 3 == 1
    for execution in ("auto", "torch"):
        assert torch.equal(space.contains(states, execution=execution), valid)
        assert not space.contains(states[:0], execution=execution).numel()
    torch.testing.assert_close(space.check(states[valid], execution="auto"), states[valid].long())
    with pytest.raises(ValueError, match="out-of-range"):
        space.check(states, execution="auto")
    with pytest.raises(ValueError, match="charge sector"):
        space.check(states[::3], execution="auto")


def single_site(matrix):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups()
    driver.initialize_system(1)
    n = len(matrix)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(driver.Q(), n)]], [{"": np.eye(n), "A": matrix.numpy()}]
    )
    b = driver.expr_builder().add_term("A", [0], 1)
    return driver.get_hamiltonian(b.finalize())


def test_plain_wavefunction_sampled_gradient_on_custom_mixed_sites():
    from nqs_torch.vqs import MCState

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1", "Z3")
    driver.initialize_system(2, sector={0: 0})
    q = driver.Q(0, 1)
    flip = np.array([[0, 1j], [-1j, 0]])
    ladder = np.diag([1.0, 2.0], 1) + np.diag([1.0, 2.0], -1)
    driver.ghamil = driver.get_custom_hamiltonian(
        [[(q, 2)], [(q, 3)]],
        [{"": np.eye(2), "X": flip}, {"": np.eye(3), "T": ladder}],
    )
    expr = driver.expr_builder().add_term("XT", [0, 1], 0.7).add_const(0.31)
    h = driver.get_hamiltonian(expr.finalize())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor(0.17, dtype=torch.float64))

        def forward(self, x):
            return self.theta * (x[:, 0] - 2 * x[:, 1]) * (1 + 0.4j)

    model = Model()
    state = MCState(model, ExactSampler(h.space), n_samples=41, seed=83, chunk_size=7)
    samples = state.sample()
    estimate = state.estimate(h, samples=samples)
    mean, (grad,) = state.expectation_gradient(estimate)
    rows = torch.cartesian_prod(torch.arange(2), torch.arange(3))
    psi = model(rows).detach().exp()
    matrix = torch.from_numpy(0.7 * np.kron(flip, ladder) + 0.31 * np.eye(6))
    x = samples.configurations
    expected = ((matrix @ psi) / psi)[3 * x[:, 0] + x[:, 1]]
    derivative = (x[:, 0] - 2 * x[:, 1]).double() * (1 + 0.4j)
    torch.testing.assert_close(estimate.values, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(mean, expected.mean())
    torch.testing.assert_close(grad, 2 * (derivative.conj() * (expected - mean)).real.mean())


def test_full_sum_custom_model_log_adjoint():
    matrix = torch.tensor([[0.3, 0.4j], [-0.4j, -0.2]], dtype=torch.complex128)
    h = single_site(matrix)

    class Operator:
        space, dtype = h.space, h.dtype
        connections = staticmethod(h.connections)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
            self.decline = False
            self.calls = []

        def forward(self, x):
            return self.weight * (1 + x[:, 0]) * (0.2 + 0.3j)

        def prepare_log_adjoint(self, x, *, chunk_size, memory_budget_bytes):
            self.calls.append("prepare")
            assert chunk_size == 2 and memory_budget_bytes > 0
            if self.decline:
                return None
            features = (1 + x[:, 0].double()) * (0.2 + 0.3j)

            def adjoint(target):
                self.calls.append("adjoint")
                return (target.conj() * features).real.sum().reshape(1)

            return self(x), adjoint, x.new_zeros(())

    model = Model()
    psi = model(torch.arange(2)[:, None]).exp()
    energy = psi.vdot(matrix @ psi) / psi.abs().square().sum()
    gradient = torch.autograd.grad(energy.real, model.weight)
    auto = FullSumState(h.space, model, chunk_size=2)
    portable = FullSumState(h.space, model, chunk_size=2, execution="torch")
    for state, decline in ((auto, False), (auto, True), (portable, False)):
        model.decline = decline
        result = state.expect_and_grad(Operator())
        torch.testing.assert_close(result, (energy, gradient), rtol=0, atol=1e-14)
    assert model.calls == ["prepare", "adjoint", "prepare"]


def test_constrained_proposal_normalizes_over_heterogeneous_partial_sector():
    groups = ("AbelianPG", "Z3", "U1")
    q = lambda *v: Q(*v, groups=groups)  # noqa: E731
    space = Space(
        [[q(0, 0, 2), q(1, 1, 0), q(1, 2, 1)], [q(), q(1, 1, 4)], [q(), q(1, 1, 1)]],
        sector={0: 1},
    )
    x = torch.tensor(list(product(range(3), range(2), range(2))))
    legal = x[space.contains(x)]
    assert len(legal) == 6
    weights = space.constrained_proposal.log_probability(legal).exp()
    torch.testing.assert_close(weights.sum(), torch.ones((), dtype=torch.float64))
    sampled, log_prob = space.constrained_proposal.sample(
        90, generator=torch.Generator().manual_seed(123)
    )
    assert space.contains(sampled).all()
    torch.testing.assert_close(space.constrained_proposal.log_probability(sampled), log_prob)


def test_large_space_draw_and_pack_without_global_ranks():
    site = [Q(0, groups=("U1",)), Q(1, groups=("U1",))]
    space = Space([site] * 160, sector={0: 80})
    sampled = space.random_states(12, generator=torch.Generator().manual_seed(61))
    assert "index" not in vars(space)
    assert (sampled.sum(1) == 80).all()
    encoded = pack_configurations(space, sampled)
    assert encoded.shape == (12, 3)
    torch.testing.assert_close(unpack_configurations(space, encoded), sampled)
    with pytest.raises(MemoryError, match="enumeration"):
        ExactSampler(space)


def test_nnbf_matches_native_determinants_forward_and_backward():
    torch.manual_seed(82)
    groups = ("U1Fermi",)
    space = Space([[Q(0, groups=groups), Q(1, groups=groups)]] * 4, sector={0: 2})
    model = NNBF(space, hidden_sizes=(3,), n_determinants=2, complex_phase=True)
    x = space.index.unrank(torch.arange(6))
    hidden = model.features(2 * x.double() - 1)
    expected = []
    for bits, features in zip(x, hidden, strict=True):
        assert model.backflow is not None
        orbitals = model.orbitals + model.backflow(features).view(model.orbitals.shape)
        amplitude = orbitals[:, bits != 0].det().sum()
        assert model.phase is not None
        angle = model.phase(features).squeeze()
        expected.append(amplitude * torch.exp(1j * angle))
    amplitudes = torch.stack(expected)
    log_psi = model(x)
    with torch.no_grad():
        value = model(x)
    torch.testing.assert_close(log_psi.exp(), amplitudes, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(value.exp(), amplitudes, atol=1e-13, rtol=1e-13)
    params = tuple(model.parameters())
    actual = torch.autograd.grad((log_psi.exp() * (1 + 1j)).real.sum(), params)
    reference = torch.autograd.grad((amplitudes * (1 + 1j)).real.sum(), params)
    torch.testing.assert_close(actual, reference, atol=2e-12, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_spin_restricted_nnbf_matches_dense_fock_determinants_and_gradient(device, monkeypatch):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    h1e = np.array(
        [[0.2, -0.3, 0.05, 0], [-0.3, 0.4, -0.2, 0.1], [0.05, -0.2, 0, -0.1], [0, 0.1, -0.1, 0.3]]
    )
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=np.zeros((4,) * 4), ecore=0.3)
    x = H.index.unrank(torch.arange(H.index.dimension, device=device))
    matrix = torch.as_tensor(H.to_scipy_csr().toarray(), dtype=torch.complex128, device=device)
    torch.manual_seed(1538)
    model = NNBF(
        H.space, hidden_sizes=(5, 3), spin_restricted=True, complex_phase=True, device=device
    )
    masks = torch.stack(((x & 1) != 0, (x & 2) != 0), dim=-1).flatten(1)
    h = model.features((masks.reshape(-1, 4, 2).sum(-1) - 1).to(torch.float64))
    assert model.backflow is not None
    spatial = model.orbitals + model.backflow(h).reshape(len(x), *model.orbitals.shape)
    spin_orbitals = spatial.new_zeros((len(x), 2, 8, 4))
    spin_orbitals[:, :, ::2, :2] = spatial
    spin_orbitals[:, :, 1::2, 2:] = spatial
    reference = torch.stack(
        [orbitals[:, mask].det().sum() for orbitals, mask in zip(spin_orbitals, masks, strict=True)]
    )
    assert model.phase is not None
    reference = reference * torch.exp(1j * model.phase(h).squeeze(1))
    with torch.no_grad():
        torch.testing.assert_close(model(x).exp(), reference)
        torch.testing.assert_close(model(x[:0]), reference[:0])
    torch.testing.assert_close(model.amplitude(x, log_scale=0.7), reference * np.exp(-0.7))

    # S+ moves a beta single to alpha. The two same-site Fock signs cancel.
    driver.initialize_system(4, target=driver.Q(4, 2))
    raised = driver.get_qc_hamiltonian(h1e=h1e, g2e=np.zeros((4,) * 4))
    y = raised.index.unrank(torch.arange(raised.index.dimension))
    indices = {tuple(row): i for i, row in enumerate(x.tolist())}
    for row in y.tolist():
        parents = [
            indices[tuple(row[:i] + [2] + row[i + 1 :])]
            for i, value in enumerate(row)
            if value == 1
        ]
        torch.testing.assert_close(
            reference[parents].sum(), reference.new_zeros(()), atol=6e-14, rtol=0
        )

    valid = []
    original = SlaterAdjoint.prepare

    def observe(self):
        logs, invalid = original(self)
        valid.append(not bool(invalid))
        return logs, invalid

    monkeypatch.setattr(SlaterAdjoint, "prepare", observe)
    expected = reference.vdot(matrix @ reference) / reference.abs().square().sum()
    gradient = torch.autograd.grad(expected.real, tuple(model.parameters()))
    for execution in ("auto", "torch"):
        state = FullSumState(H.space, model, chunk_size=8, execution=execution)
        energy, derivative = state.expect_and_grad(H)
        torch.testing.assert_close(energy, expected, atol=2e-13, rtol=0)
        torch.testing.assert_close(derivative, gradient, atol=2e-12, rtol=0)
    if device == "cpu" or is_nvidia(x.device):
        assert valid == [True]
    derivatives = LogDerivatives(model, x, chunk_size=7)
    direction = torch.linspace(
        -0.1, 0.3, derivatives.n_parameters, device=device, dtype=torch.float64
    )
    expected_jvp = derivatives.jvp(direction)
    derivatives.prepare(1 << 20)
    torch.testing.assert_close(derivatives.jvp(direction), expected_jvp, atol=2e-10, rtol=1e-11)


def test_spin_restricted_nnbf_requires_a_fixed_balanced_sz_sector():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    for sector in ({0: 2}, {0: 2, 1: 2}):
        driver.initialize_system(3, sector=sector)
        H = driver.get_qc_hamiltonian(h1e=np.eye(3), g2e=np.zeros((3,) * 4))
        with pytest.raises(ValueError, match="fixed balanced SZ"):
            NNBF(H.space, spin_restricted=True)
    for n_electrons in (0, 6):
        driver.initialize_system(3, target=driver.Q(n_electrons, 0))
        H = driver.get_qc_hamiltonian(h1e=np.eye(3), g2e=np.zeros((3,) * 4))
        model = NNBF(H.space, hidden_sizes=(), spin_restricted=True)
        x = H.index.unrank(torch.arange(1))
        torch.testing.assert_close(model(x).exp(), model.amplitude(x).to(torch.complex128))

    groups = ("U1Fermi", "U1", "U1")
    site = [
        Q(0, 0, 0, groups=groups),
        Q(1, 1, 1, groups=groups),
        Q(1, -1, 0, groups=groups),
        Q(2, 0, 1, groups=groups),
    ]
    spin_invariant = Space([site] * 3, sector={0: 2, 1: 0, 2: 1})
    assert NNBF(spin_invariant, spin_restricted=True).spin_restricted
    spin_asymmetric = Space(
        [site, site, [Q(*q.values[:2], 0, groups=groups) for q in site]],
        sector={0: 2, 1: 0, 2: 1},
    )
    with pytest.raises(ValueError, match="invariant under spin exchange"):
        NNBF(spin_asymmetric, spin_restricted=True)


@pytest.mark.gpu
def test_nnbf_triton_gather_matches_unfused_projection(monkeypatch):
    from nqs_torch._kernels.triton.models import slater
    from nqs_torch.models import nnbf

    torch.manual_seed(902)
    groups = ("U1Fermi",)
    space = Space([[Q(0, groups=groups), Q(1, groups=groups)]] * 96, sector={0: 48})
    configurations = space.random_states(513, generator=torch.Generator().manual_seed(71)).cuda()
    model = NNBF(space, hidden_sizes=(24,), complex_phase=True).cuda()
    original = slater.add_gather
    calls = []

    def observe(*args):
        calls.append(args[0].shape[0])
        return original(*args)

    monkeypatch.setattr(slater, "add_gather", observe)
    with torch.no_grad():
        model._slaters(configurations[:128])
        observed, phase = model._slaters(configurations)
        with monkeypatch.context() as scope:
            scope.setattr(nnbf, "use_triton_slater_gather", lambda *_: False)
            expected, expected_phase = model._slaters(configurations)
    assert calls == ([513] if torch.cuda.get_device_capability() == (7, 0) else [])
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    torch.testing.assert_close(phase, expected_phase, atol=0, rtol=0)


def test_full_sum_complex_rayleigh_and_gradient():
    matrix = torch.tensor([[0, -0.41j], [0.41j, 0.3]], dtype=torch.complex128)
    H = single_site(matrix)

    class Wavefunction(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.4, -0.8], dtype=torch.float64))

        def forward(self, x):
            return torch.complex(x[:, 0] * self.theta[0], x[:, 0] * self.theta[1])

    model = Wavefunction()
    state = FullSumState(H.space, model, chunk_size=1)
    ansatz = torch.stack(
        (
            torch.ones((), dtype=torch.complex128),
            model.theta.view(2)
            .dot(torch.tensor([1.0, 0.0], dtype=torch.float64))
            .to(torch.complex128)
            + 1j * model.theta[1],
        )
    ).clone()
    ansatz = torch.cat((ansatz[:1], ansatz[1:].exp()))
    reference = (ansatz.vdot(matrix @ ansatz) / ansatz.abs().square().sum()).real
    expected = torch.autograd.grad(reference, model.theta)
    energy, grad = state.expect_and_grad(H)
    torch.testing.assert_close(energy.real, reference.detach())
    torch.testing.assert_close(grad, expected)
    assert abs(grad[0][1]) > 0.1
    second_H = single_site(torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float64))
    torch.testing.assert_close(state.expect(second_H).real, torch.tensor(2.0, dtype=torch.float64))
    first = energy.real.item()
    vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.05))
    last = vmc.run(6)
    assert last is not None and last.energy.real < first


def test_full_sum_evicts_csr_before_assembling_another_operator(monkeypatch):
    from nqs_torch.exact._operator import _bytes_per_row, _csr_budget
    from nqs_torch.hamiltonian._sector_rows import SectorRows
    from nqs_torch.vqs import _full_sum_state

    a = single_site(torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64))
    b = single_site(torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=torch.float64))
    rows = SectorRows(a, torch.device("cpu"), "auto")
    assembly = _csr_budget(rows) + _bytes_per_row(rows)
    budget = assembly + 2 * (8 + 128)
    state = FullSumState(
        a.space, lambda x: x[:, 0].to(torch.float64) * 0, memory_budget_bytes=budget
    )
    build = _full_sum_state.build_csr
    builds = []

    def checked(H, start, count, device, available, chunk):
        assert state._csr_bytes + available <= assembly
        assert available >= _csr_budget(H, count) + _bytes_per_row(H)
        builds.append(H._source)
        return build(H, start, count, device, available, chunk)

    monkeypatch.setattr(_full_sum_state, "build_csr", checked)
    assert state.expect(a).item() == state.expect(a).item() == 1.0
    assert state.expect(b).item() == 2.0
    assert state.expect(a).item() == 1.0
    assert builds == [a, b, a]


def test_full_sum_amplitude_vjp_includes_moving_nodes():
    H = single_site(torch.tensor([[0, -2.0], [-2.0, 0.0]], dtype=torch.float64))

    class Wavefunction(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.zeros((), dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            return (
                torch.where(x[:, 0] == 0, 1.0, self.theta)
                * torch.as_tensor(log_scale, device=x.device, dtype=self.theta.dtype).neg().exp()
            )

        def forward(self, x):
            x = self.amplitude(x, log_scale=x.new_zeros((), dtype=torch.float64))
            return x.abs().log()

    state = FullSumState(H.space, Wavefunction())
    energy, (derivative,) = state.expect_and_grad(H)
    assert energy.item() == 0 and derivative.item() == -4


def _check_shared_slater_lu(device, monkeypatch):
    device = torch.device(device)
    shared = device.type == "cpu" or is_nvidia(device)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(3, target=driver.Q(2))
    h1e = np.array([[0.2, 0.3j, -0.2], [-0.3j, 0.4, 0.1j], [-0.2, -0.1j, 0.9]])
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=np.zeros((3,) * 4))
    x = H.index.unrank(torch.arange(H.index.dimension, device=device))
    matrix = torch.as_tensor(H.to_scipy_csr().toarray(), device=device)
    prepared = []
    original = SlaterAdjoint.prepare

    def observe(self):
        logs, invalid = original(self)
        prepared.append(bool(invalid))
        return logs, invalid

    monkeypatch.setattr(SlaterAdjoint, "prepare", observe)
    for complex_phase in (False, True):
        model = NNBF(H.space, hidden_sizes=(3,), complex_phase=complex_phase, device=device)
        with torch.no_grad():
            model.orbitals.fill_(1)
            model.orbitals[0, :, 1] = torch.arange(3, device=device)
            model.orbitals[1, :, 1] = 3 * torch.arange(3, device=device)
            assert model.backflow is not None
            model.backflow.weight.zero_()
            model.backflow.bias.zero_()
        auto = FullSumState(H.space, model, chunk_size=3)
        reference = FullSumState(H.space, model, chunk_size=3, execution="torch")

        def check(state):
            amplitude = model.amplitude(x).to(torch.complex128)
            rayleigh = torch.vdot(amplitude, matrix @ amplitude) / amplitude.abs().square().sum()
            expected = torch.autograd.grad(rayleigh.real, tuple(model.parameters()))
            energy, grad = state.expect_and_grad(H)
            torch.testing.assert_close(energy, rayleigh.detach(), atol=2e-13, rtol=0)
            torch.testing.assert_close(grad, expected, atol=2e-12, rtol=0)

        n = len(prepared)
        check(reference)
        check(auto)
        assert prepared[n:] == ([False] if shared else [])
        with model.register_forward_hook(lambda *_: None):
            check(auto)
        assert auto._gradient_states is None
        assert prepared[n:] == ([False] if shared else [])
        # A singular term, followed by a shared moving node in both terms.
        for term in (1, 0):
            with torch.no_grad():
                model.orbitals[term, 1, 1] = 0
            check(auto)
        assert prepared[n:] == ([False, True, True] if shared else [])
        # An exact fit for the row workspace leaves no room for saved LU coefficients.
        budget = len(x) * (8 * 3 + 128 + 3 * (8 * 3 + 72))
        check(FullSumState(H.space, model, chunk_size=3, memory_budget_bytes=budget))
        assert len(prepared) == n + (3 if shared else 0)


def test_full_sum_shared_slater_lu_cpu(monkeypatch):
    _check_shared_slater_lu("cpu", monkeypatch)


@pytest.mark.gpu
def test_full_sum_shared_slater_lu_gpu(monkeypatch):
    _check_shared_slater_lu("cuda", monkeypatch)


@pytest.mark.gpu
def test_full_sum_volta_uses_budgeted_adjoint_chunks(monkeypatch):
    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("Volta exact-gradient dispatch")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi")
    driver.initialize_system(12, target=driver.Q(4))
    h1e = np.diag(np.linspace(-1.0, 1.0, 12))
    h1e[0, 1] = h1e[1, 0] = 0.2
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=np.zeros((12,) * 4))
    model = NNBF(H.space, hidden_sizes=(8,), complex_phase=True, device="cuda")
    observed = []
    prepare = SlaterAdjoint.prepare

    def observe(self):
        observed.append(self.chunk_size)
        return prepare(self)

    monkeypatch.setattr(SlaterAdjoint, "prepare", observe)
    automatic = FullSumState(H.space, model)
    explicit = FullSumState(H.space, model, chunk_size=256)
    enumerations = []
    configurations = automatic._configurations

    def enumerate_once(device):
        enumerations.append(device)
        return configurations(device)

    monkeypatch.setattr(automatic, "_configurations", enumerate_once)
    auto = automatic.expect_and_grad(H)
    baseline = explicit.expect_and_grad(H)
    torch.testing.assert_close(auto, baseline, atol=2e-10, rtol=1e-8)
    assert observed == [1024, 256]
    limited = SlaterAdjoint.create(model, configurations(model.orbitals.device), None, 7 << 20)
    assert limited is not None and limited.chunk_size == 256
    device = model.orbitals.device
    with torch.no_grad():
        model.orbitals.add_(0.001)
    updated = automatic.expect_and_grad(H)
    assert enumerations == [device]
    torch.testing.assert_close(updated, explicit.expect_and_grad(H), atol=2e-10, rtol=1e-8)
    automatic.sample().configurations.zero_()
    assert automatic._gradient_states is None
    torch.testing.assert_close(automatic.expect_and_grad(H), updated, atol=2e-10, rtol=1e-8)
    # sample() allocates public mutable configurations and invalidates the cached slice.
    assert enumerations == [device, device, device]


def test_sample_counts_and_weights_represent_occurrences():
    x = torch.zeros((3, 1), dtype=torch.int64)
    sample = SampleBatch(x, weights=torch.tensor([1.0, 0.5, 2.0]), counts=torch.tensor([1, 2, 0]))
    assert sample.normalized_weights().tolist() == [0.5, 0.5, 0.0]
