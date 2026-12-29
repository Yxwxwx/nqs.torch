"""Sector constraints, determinants and exact wavefunction derivatives."""

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.hilbert import Q, Space, pack_configurations, unpack_configurations
from nqs_torch.models import NNBF
from nqs_torch.sampler import ExactSampler, SampleBatch
from nqs_torch.vqs import FullSumState
from tests._fixtures.dense import single_site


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
            if (x < 0).any():
                raise ValueError("negative amplitude has no real logarithm")
            return x.log()

    model = Wavefunction()
    state = FullSumState(H.space, model)
    energy, (derivative,) = state.expect_and_grad(H)
    assert energy.item() == 0 and derivative.item() == -4
    with torch.no_grad():
        model.theta.fill_(-0.5)
    samples = state.sample()
    assert samples.log_psi is not None
    torch.testing.assert_close(
        samples.log_psi.exp(), torch.tensor([1, -0.5], dtype=torch.complex128)
    )
    energy, (derivative,) = state.expect_and_grad(H)
    ref = -4 * model.theta / (1 + model.theta.square())
    torch.testing.assert_close(energy.real, ref)
    torch.testing.assert_close(derivative, torch.autograd.grad(ref, model.theta)[0])


def test_sample_counts_and_weights_represent_occurrences():
    x = torch.zeros((3, 1), dtype=torch.int64)
    sample = SampleBatch(x, weights=torch.tensor([1.0, 0.5, 2.0]), counts=torch.tensor([1, 2, 0]))
    assert sample.normalized_weights().tolist() == [0.5, 0.5, 0.0]
