"""Direct-event accounting and general signed-path lowering."""

from typing import TypedDict

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.hamiltonian import ConnectionEvents, prepare_connections
from nqs_torch.local_energy import apply_operator
from nqs_torch.local_energy._action import ActionMethod


class Options(TypedDict):
    method: ActionMethod
    threshold: float
    n_draws: int


@torch.no_grad()
def test_registered_direct_action_counts_and_noncontiguous_bras():
    class External:
        dtype = torch.float64

        def deterministic(self, x):
            row = torch.arange(len(x)).flip(0)
            value = (row + 1).double()
            return torch.zeros_like(value), ConnectionEvents(row, x[row] + 1, value)

        def draw(self, x, *, n_draws, generator):
            if not n_draws:
                return None
            row = torch.arange(len(x))
            return ConnectionEvents(
                row, x + 2, row.double() + 0.25, row.double() * 0, row * 0 + n_draws
            )

    @prepare_connections.register(External)
    def prepare(operator, *, threshold, device, execution):
        assert device.type == "cpu" and threshold == 0.5
        return operator

    x = torch.arange(5)[:, None]
    h = External()

    def model(y):
        return y[:, 0].double().log1p()

    for draws in (0, 7):
        opts = Options(method="direct", threshold=0.5, n_draws=draws)
        j = x[:, 0].double()
        expected = (j + 1) * (j + 2)
        if draws:
            expected += (j + 0.25) * (j + 3)
        torch.testing.assert_close(local_energy(h, model, x, **opts), expected / (j + 1))
        torch.testing.assert_close(apply_operator(h, model, x, **opts), expected)


@pytest.mark.gpu
@torch.no_grad()
def test_signed_hopping_paths_match_portable_rows_and_draws():
    from nqs_torch.hamiltonian._row_proposal import RowProposal

    # Long Jordan-Wigner strings, strong and weak hops, projectors, and a 64th bit.
    for n in (12, 64):
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi")
        driver.initialize_system(n, target=driver.Q(n // 2))
        c = np.array([[0, 0], [1, 0]])
        basis = [(driver.Q(i), 1) for i in range(2)]
        ops = {"": np.eye(2), "c": c, "d": c.T}
        driver.ghamil = driver.get_custom_hamiltonian([basis] * n, [ops] * n)
        terms = driver.expr_builder().add_const(-0.125)
        for offset, value in ((0, 0.5), (1, 1.0), (5, -0.125)):
            terms.add_term("cd", [[i, (i + offset) % n] for i in range(n)], value)
        h = driver.get_hamiltonian(terms.finalize(fermionic_ops="cd"))
        x = torch.arange(n, device="cuda")
        x = ((x[None, :] + torch.arange(69, device="cuda")[:, None]) % n < n // 2).long()
        plan = h.prepare_connections(threshold=0.25, device=x.device)
        assert isinstance(plan, RowProposal) and plan.packed_slots > 0

        def model(y):
            return 0.2j * y[:, :3].sum(1, dtype=torch.float64)

        methods: tuple[ActionMethod, ...] = ("exact", "semistochastic", "direct")
        for method in methods:
            generators = [torch.Generator(device=x.device).manual_seed(191) for _ in range(3)]
            opts = Options(method=method, threshold=0.25, n_draws=17)
            expected = local_energy(h, model, x, execution="torch", generator=generators[0], **opts)
            actual = local_energy(h, model, x, generator=generators[1], **opts)
            torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
            assert torch.equal(generators[0].get_state(), generators[1].get_state())
            torch.testing.assert_close(
                apply_operator(h, model, x, chunk_size=64, generator=generators[2], **opts),
                expected * model(x).exp(),
                atol=2e-12,
                rtol=2e-12,
            )


@pytest.mark.gpu
def test_heat_bath_uneven_prefix_matches_independent_full_rows():
    from nqs_torch.hamiltonian._packed import unpack
    from nqs_torch.hamiltonian._qc_proposal import MolecularProposal

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    n = 12
    driver.initialize_system(n, target=driver.Q(n, 0))
    # Many large double excitations share one orbital pair, most pairs have none.
    pairs = n * (n + 1) // 2
    raw = np.random.default_rng(23).normal(0, 0.0001, (pairs, pairs))
    g = raw + raw.T
    targets = np.arange(n // 2, n)
    idx = targets * (targets + 1) // 2
    g[np.ix_(idx, idx + 1)] = g[np.ix_(idx + 1, idx)] = 0.125
    h = driver.get_qc_hamiltonian(h1e=np.eye(n), g2e=g)
    x = torch.tensor([[3] * 6 + [0] * 6, [0] * 6 + [3] * 6, [3, 0] * 6], device="cuda")
    plan = h.prepare_connections(threshold=0.125, device=x.device)
    assert isinstance(plan, MolecularProposal)
    assert plan.head_slots < plan.max_head * len(plan.occupied_pairs)
    assert plan.screen > 16
    ref = h.connections(x, execution="torch")
    _, diagonal, offsets, keys, values, multiplier, _ = plan.sample_packed(
        x, n_draws=128, generator=torch.Generator(device=x.device).manual_seed(861), max_events=None
    )
    torch.testing.assert_close(diagonal, ref.diagonal)
    states = unpack(keys, n, 2)

    def events(s, v):
        return {tuple(row): value for row, value in zip(s.tolist(), v.tolist(), strict=True)}

    for i in range(len(x)):
        a, b = offsets[i : i + 2].tolist()
        c, d = ref.row_offsets[i : i + 2].tolist()
        all_terms = events(ref.states[c:d], ref.values[c:d])
        strong = {key: value for key, value in all_terms.items() if abs(value) >= plan.threshold}
        assert b - a == len(strong) + 128
        assert events(states[a : b - 128], values[a : b - 128]) == pytest.approx(
            strong, abs=1e-13, rel=0
        )
        assert torch.all(multiplier[a : b - 128] == 0)
        for key, value in events(states[b - 128 : b], values[b - 128 : b]).items():
            assert value == pytest.approx(all_terms.get(key, 0), abs=1e-13, rel=0)
