"""Independent small-space oracles for constrained autoregressive wavefunctions."""

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import PrefixConstraint, Q, Space
from nqs_torch.models import Autoregressive
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import FullSumState
from nqs_torch.wavefunction import conditional_log_probs


def spin_space(n):
    return Space([(Q(), Q())] * n)


class Table(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.logits = nn.Parameter(
            torch.arange((dim + 1) * dim, dtype=torch.float64).reshape(dim + 1, dim).sin()
        )

    def forward(self, tokens):
        return self.logits[tokens]


class Phase(nn.Module):
    def forward(self, x):
        return 0.31 * x.double().sum(1)


def transverse_field(n):
    d = HamiltonianDriver()
    d.set_symmetry_groups()
    d.initialize_system(n)
    d.ghamil = d.get_custom_hamiltonian(
        [[(d.Q(), 2)]] * n, [{"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]])}] * n
    )
    return d.get_hamiltonian(d.expr_builder().add_term("X", range(n), -1).finalize())


def test_prefix_automaton_and_proposal_against_independent_enumeration():
    groups = ("U1", "Z3", "AbelianPG")
    a, b, c = (Q(*v, groups=groups) for v in [(-1, 2, 3), (0, 0, 0), (1, 1, 5)])
    sites = [(a, b, c), (c, a), (b, c, a)]
    for sector in ({}, {0: 0}, {1: 0, 2: 6}):
        space = Space(sites, sector=sector)
        rows = list(product(*[range(len(s)) for s in sites]))

        def legal(x):
            v = [s[i].values for s, i in zip(sites, x, strict=True)]
            total = [sum(q[0] for q in v), sum(q[1] for q in v) % 3, v[0][2] ^ v[1][2] ^ v[2][2]]
            return all(total[i] == t for i, t in sector.items())

        rows = [x for x in rows if legal(x)]
        constraint = space.prefix_constraint
        for x in rows:
            node = constraint.initial(1, device="cpu")
            logp = 0.0
            for i, xi in enumerate(x):
                choices = {r[i] for r in rows if r[:i] == x[:i]}
                assert constraint.allowed(node, site=i)[0].tolist() == [
                    k in choices for k in range(len(sites[i]))
                ]
                logp -= np.log(len(choices))
                node = constraint.advance(node, site=i, values=torch.tensor([xi]))
            assert space.constrained_proposal.log_probability(
                torch.tensor([x])
            ).item() == pytest.approx(logp)
    with pytest.raises(ValueError, match="empty"):
        PrefixConstraint(Space(sites, sector={0: 100}))
    with pytest.raises(MemoryError):
        PrefixConstraint(space, memory_budget_bytes=16)
    large = Space([(b, c)] * 150, sector={0: 75})
    assert large.index.dimension > 2**127
    assert large.prefix_constraint.nbytes < 2**20


def test_iid_conditionals_normalization_phase_and_registered_model():
    space = Space(
        [(Q(), Q(1, 0, 0)), (Q(), Q(1, 0, 0), Q(2, 0, 0)), (Q(), Q(1, 0, 0))], sector={0: 2}
    )
    model = Autoregressive(space, Table(3), Phase())
    x = space.index.unrank(torch.arange(space.index.dimension))
    logs = model(x)
    chosen = [
        conditional_log_probs(model, x[:, :i], site=i).gather(1, x[:, i : i + 1])[:, 0]
        for i in range(3)
    ]
    torch.testing.assert_close(torch.stack(chosen).sum(0), 2 * logs.real)
    torch.testing.assert_close((2 * logs.real).exp().sum(), logs.real.new_ones(()))

    class User(nn.Module):
        def forward(self, x):
            return model(x)

    @conditional_log_probs.register(User)
    def external(user, prefix, *, site):
        return model.conditional_log_probs(prefix, site=site)

    rng = torch.Generator().manual_seed(185)
    sampler = AutoregressiveSampler(space, method="iid", validate=True)
    state, chains = sampler.sample(User(), generator=rng, n_samples=4096)
    assert chains is None and state.counts is None
    torch.testing.assert_close(state.log_psi, model(state.configurations))
    expected = (2 * logs.real).exp()
    actual = torch.bincount(space.index.rank(state.configurations), minlength=len(x))
    assert (
        (actual - 4096 * expected).abs() < 6 * (4096 * expected * (1 - expected)).sqrt() + 1
    ).all()
    saved = rng.get_state()
    assert sampler.sample(User(), generator=rng, n_samples=0)[0].configurations.shape == (0, 3)
    assert torch.equal(rng.get_state(), saved)
    with pytest.raises(TypeError, match="conditional"):
        sampler.sample(Phase(), generator=rng, n_samples=1)
    with pytest.raises(ValueError, match="illegal"):
        model(torch.zeros((1, 3), dtype=torch.long))
    with torch.no_grad():
        model.amplitude_model.logits.fill_(-torch.inf)
    with pytest.raises(ValueError, match="logits"):
        model(x)


def test_fullsum_force_matches_dense_rayleigh_finite_differences():
    h = transverse_field(3)
    model = Autoregressive(h.space, Table(2), Phase())
    x = h.index.unrank(torch.arange(8))
    matrix = torch.from_numpy(h.to_scipy_csr().toarray()).to(torch.complex128)
    param = model.amplitude_model.logits
    direction = torch.arange(6, dtype=torch.float64).cos().reshape_as(param)

    def rayleigh():
        psi = model(x).exp()
        return (psi.conj() @ (matrix @ psi) / psi.abs().square().sum()).real

    energy, (grad,) = FullSumState(h.space, model).expect_and_grad(h)
    torch.testing.assert_close(energy.real, rayleigh())
    initial = param.detach().clone()
    with torch.no_grad():
        for eps in (1e-4, 1e-5):
            param.copy_(initial + eps * direction)
            plus = rayleigh()
            param.copy_(initial - eps * direction)
            minus = rayleigh()
            torch.testing.assert_close(
                (plus - minus) / (2 * eps), (grad * direction).sum(), rtol=1e-5, atol=1e-7
            )
        param.copy_(initial)
