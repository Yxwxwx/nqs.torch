"""Numerical checks of coalesced and path-based local-energy sampling."""

from typing import Literal, TypedDict

import numpy as np
import pytest
import torch
from test_local_energy import one_site

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.hamiltonian import ConnectionEvents
from nqs_torch.hamiltonian._proposal import RNG_STEPS, categorical, quantile_levels, static_cdf
from nqs_torch.local_energy._sampling import row_events


class _Options(TypedDict, total=False):
    method: str
    n_draws: int
    execution: str
    threshold: float
    chunk_size: int


def constant_log(x):
    return torch.zeros(len(x), device=x.device, dtype=torch.float64)


def rng(seed=17, device: str | torch.device = "cpu"):
    return torch.Generator(device=device).manual_seed(seed)


def test_external_exact_rows_threshold_and_sampling_moments():
    # Even a contribution below the FP64 relative rounding grid can be drawn.
    cdf = quantile_levels(
        torch.tensor([[1.0, 1e-300, 0.0]], dtype=torch.float64), torch.tensor([[True, True, False]])
    )
    np.testing.assert_array_equal(cdf[0, :2].numpy(), static_cdf(np.array([0.0, -700])))
    k, log_p = categorical(cdf, torch.tensor([[RNG_STEPS - 1]]))
    assert k.item() == 1
    torch.testing.assert_close(log_p.exp(), log_p.new_full((1, 1), 1 / RNG_STEPS))

    matrix = np.array([[2, 0.2, 0.07j], [0.2, -1, -0.03], [-0.07j, -0.03, 0.5]])
    h = one_site(matrix)

    class Rows:
        dtype = h.dtype

        def connections(self, x, *, execution):
            return h.connections(x, execution=execution)

    external = Rows()
    psi = torch.tensor([1, 1 + 0.3j, -0.3 + 1.7j], dtype=torch.complex128)
    x = torch.tensor([[0], [1], [2], [0]], dtype=torch.int32)
    options: _Options = _Options(method="semistochastic", n_draws=17, execution="torch")

    def model(configurations):
        return psi[configurations[:, 0]].log()

    exact = (torch.as_tensor(matrix) @ psi / psi)[x[:, 0]]
    torch.testing.assert_close(local_energy(external, model, x), exact)
    state = rng()
    before = state.get_state().clone()
    torch.testing.assert_close(local_energy(external, model, x, **options, generator=state), exact)
    assert torch.equal(state.get_state(), before)
    torch.testing.assert_close(
        local_energy(external, model, x, method="semistochastic", threshold=0.03, n_draws=0),
        exact,
    )
    with pytest.raises(ValueError, match="weak tail"):
        local_energy(external, model, x, method="semistochastic", threshold=0.2, n_draws=0)
    with pytest.raises(ValueError, match="semistochastic"):
        local_energy(external, model, x, method="direct", threshold=0.2)
    assert local_energy(external, model, x[:0], **options).shape == (0,)

    _, strong, weak = row_events(h.connections(x[:1]), 0.2, 3, rng())
    assert strong.states[:, 0].tolist() == [1]
    assert weak is not None and weak.log_probability is not None
    assert weak.states[:, 0].tolist() == [2, 2, 2]
    torch.testing.assert_close(weak.log_probability, torch.zeros_like(weak.log_probability))

    x = x[:1].repeat(4096, 1)
    weak_h = torch.as_tensor(matrix[0, 1:])
    probability = weak_h.abs() / weak_h.abs().sum()
    raw = weak_h * psi[1:] / psi[0]
    for n in (1, 4):
        result = local_energy(
            external, model, x, method="semistochastic", threshold=1, n_draws=n, generator=rng()
        )
        for sample, contribution in ((result.real, raw.real), (result.imag, raw.imag)):
            variance = ((contribution.square() / probability).sum() - contribution.sum() ** 2) / n
            torch.testing.assert_close(sample.var(), variance, rtol=0.12, atol=1e-14)
        delta = result.mean() - exact[0]
        assert delta.abs() < 5 * result.std() / len(x) ** 0.5


def test_direct_external_probabilities_counts_and_large_effective_weight(monkeypatch):
    batches = []

    class Direct:
        dtype = torch.float64

        def connections(self, x, *, execution):
            raise AssertionError("direct must not enumerate rows")

        def prepare_connections(self, *, threshold, device):
            assert threshold == 1.0 and device.type == "cpu"
            return self

        def deterministic(self, x):
            empty = x.new_empty(0)
            diagonal = torch.full((len(x),), 0.25, dtype=self.dtype)
            return diagonal, ConnectionEvents(empty, x[:0], diagonal[:0])

        def draw(self, x, *, n_draws, generator):
            assert n_draws == 4 and generator is not None
            values = torch.full((len(x),), 1e300, dtype=self.dtype)
            return ConnectionEvents(
                torch.arange(len(x)),
                x + 1,
                values,
                values.new_full(values.shape, -80),
                torch.full_like(x[:, 0], 2),
            )

    def model(x):
        batches.append(len(x))
        return -100 * x[:, 0].to(torch.float64)

    def inference_chunk_size(*, device, chunk_size):
        assert device.type == "cpu" and chunk_size == 4096
        return 1

    setattr(model, "inference_chunk_size", inference_chunk_size)
    # A native prepare callback can accept only its two documented keywords.
    monkeypatch.setattr(Direct.prepare_connections, "__signature__", object(), raising=False)
    x = torch.tensor([[0], [0]])
    for execution, max_batch in (("auto", 1), ("torch", 2)):
        estimator = LocalEnergyEstimator(
            method="direct", threshold=1.0, n_draws=4, execution=execution
        )
        batches.clear()
        torch.testing.assert_close(
            estimator(Direct(), model, x, generator=rng()),
            torch.full((2,), 0.5e300 * np.exp(-20), dtype=torch.float64),
            rtol=1e-13,
            atol=0,
        )
        assert max(batches) == max_batch


def test_custom_direct_paths_replay_and_nulls():
    d = HamiltonianDriver()
    d.set_symmetry_groups("Z3", "Z3", "U1")
    q = d.Q(0, 1, 2)
    d.initialize_system(1, sector={1: 1})
    a = np.array([[1, 0.1j, 0.3], [-0.1j, 0, 0], [0.3, 0, 0]])
    b = np.array([[0, 0, -0.2], [0, 0, 0], [-0.2, 0, 0]])
    d.ghamil = d.get_custom_hamiltonian([[(q, 3)]], [{"": np.eye(3), "A": a, "B": b}])
    h = d.get_hamiltonian(
        d.expr_builder().add_const(0.5).add_term("A", [0], 1).add_term("B", [0], 1).finalize()
    )
    x = torch.zeros((8192, 1), dtype=torch.int64)
    psi = torch.tensor([1, 2 + 1j, -0.2 + 0.6j], dtype=torch.complex128)

    def model(y):
        assert not torch.is_grad_enabled()
        return psi[y[:, 0]].log()

    plan = h.prepare_connections(threshold=0.5, device=x.device)
    diagonal, strong = plan.deterministic(x[:1])
    assert diagonal.item() == 1.5
    assert not len(strong.values)  # The strong mixed slot is diagonal for this center.
    options: _Options = _Options(method="direct", threshold=0.5, n_draws=2)
    z = local_energy(h, model, x, **options, generator=rng(19))
    torch.testing.assert_close(z, local_energy(h, model, x, **options, generator=rng(19)))
    expected = local_energy(h, model, x[:1])[0]
    assert len(z.imag.unique()) > 1
    assert (z.mean() - expected).abs() < 5 * z.std() / len(x) ** 0.5
    with pytest.raises(ValueError, match="weak tail"):
        local_energy(h, model, x[:1], method="direct", threshold=0.5, n_draws=0)


def test_sampling_nodes_and_reused_conjugate_view():
    h = one_site(np.array([[0, 0.1, 0.3], [0.1, 0, 0], [0.3, 0, 0]]))
    values = torch.tensor([0, -torch.inf, 0.5j], dtype=torch.complex128)
    buffer = torch.empty((4, 2), dtype=torch.complex128)

    def model(x):
        view = buffer[: len(x), 0]
        view.copy_(values[x[:, 0]].conj())
        return view.conj()

    x = torch.tensor([[0, -1], [2, -1], [0, -1], [1, -1]])[:, :1]
    reference = local_energy(h, model, x[:3], chunk_size=2)
    for method in ("semistochastic", "direct"):
        torch.testing.assert_close(
            local_energy(h, model, x[:3], chunk_size=2, method=method, threshold=0.01, n_draws=0),
            reference,
        )
        with pytest.raises(ValueError, match=r"rows \[3\]"):
            local_energy(h, model, x, chunk_size=2, method=method, threshold=0.01)


@pytest.mark.gpu
def test_sampling_replay_on_nondefault_stream(monkeypatch):
    from nqs_torch._backend import has_triton, nvidia_arch
    from nqs_torch.hamiltonian._qc_proposal import MolecularProposal
    from nqs_torch.local_energy import _api

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        h = one_site(np.array([[1, 0.2, -0.3], [0.2, 2, 0], [-0.3, 0, 3]]))
        x = torch.zeros((256, 1), device="cuda", dtype=torch.int64)
        for method in ("semistochastic", "direct"):
            generator = rng(device=x.device)
            options: _Options = _Options(method=method, threshold=0.6, n_draws=4)
            a = local_energy(h, constant_log, x, **options, generator=generator)
            generator.manual_seed(17)
            b = local_energy(h, constant_log, x, **options, generator=generator)
            torch.testing.assert_close(a, b)
            assert (a.mean() - 0.9).abs() <= 5 * a.std() / len(a) ** 0.5 + 1e-13
        rng_host = np.random.default_rng(43)
        g = rng_host.uniform(-0.2, 0.2, size=(10, 10))
        qc = rhf(4, np.diag([0.5, 0.75, 1.0, 1.25]), g + g.T)
        x = torch.tensor([[3, 0, 1, 2], [3, 3, 0, 0], [1, 2, 2, 1]], device="cuda")
        exact = local_energy(qc, constant_log, x, execution="torch")
        x = x.repeat(512, 1)
        if nvidia_arch(x.device) in ((7, 0), (8, 0), (8, 9)) and has_triton():
            proposal = qc.prepare_connections(threshold=0.4, device=x.device)
            assert isinstance(proposal, MolecularProposal) and proposal.packed_slots > 0
        for method in ("direct", "semistochastic"):
            options: _Options = _Options(method=method, threshold=0.4, n_draws=17, chunk_size=257)
            generator = rng(29, x.device)
            with monkeypatch.context() as patch:
                patch.setattr(_api, "packed_direct_value_budget", lambda device: 1 << 12)
                a = local_energy(qc, constant_log, x, **options, generator=generator)
                state = generator.get_state()
                generator.manual_seed(29)
                patch.setattr(_api, "_PACKED_STOCHASTIC_EVENTS", 1)
                b = local_energy(qc, constant_log, x, **options, generator=generator)
            assert torch.equal(generator.get_state(), state)
            torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
            samples = a.reshape(-1, len(exact))
            error = (samples.mean(0) - exact).abs()
            assert (error < 6 * samples.std(0) / len(samples) ** 0.5 + 1e-12).all()
    stream.synchronize()


@pytest.mark.gpu
def test_occupation_proposal_preserves_complex_coefficients_and_probabilities():
    from nqs_torch._kernels.triton.local_energy.sample import occupation_mass, sample_rows
    from nqs_torch.local_energy._packed_sampling import _site_amplitudes

    x = torch.zeros((8, 32), dtype=torch.int64, device="cuda")
    x[:6, 0] = 1
    x[:2, -1] = 3
    values = torch.zeros((2, 1025), device=x.device, dtype=torch.complex128)
    values[0, 0], values[0, 35], values[0, -1] = values.new_tensor(0.5j), 1.0, -0.25
    keys = torch.zeros_like(values, dtype=torch.int64)
    keys[0, 0], keys[0, -1] = 1, -(1 << 62)
    proposal = occupation_mass(values, keys, _site_amplitudes(x, 2), 1.0)
    # Two weak kets have different first and last site frequencies.
    p = torch.tensor([2.0, 1.0], dtype=torch.float64, device=x.device) / 3
    q = p * p.new_tensor([6.5, 2.5])
    expected = 0.5 * (p + q / q.sum())
    torch.testing.assert_close(proposal[0, [0, -1]] / proposal.sum(), expected)
    draws = 256
    generator = rng(42, x.device)
    offsets, selected, events, log_weights, _ = sample_rows(
        values, 1.0, draws, generator, RNG_STEPS, proposal=proposal
    )
    assert offsets.tolist() == [0, 257, 513]
    assert selected[0] == 35 and events[0] == 1 and log_weights[0] == 0
    assert (selected[257:] == -2).all() and not events[257:].any()
    pick = selected[1:257].long()
    assert set(pick.tolist()) == {0, 1024}
    torch.testing.assert_close(events[1:257], values[0, pick])
    actual = torch.exp(-log_weights[1:257]) / draws
    torch.testing.assert_close(actual, expected[pick // 1024], atol=1e-13, rtol=1e-13)
    control = rng(42, x.device)
    sample_rows(values, 1.0, draws, control, RNG_STEPS)
    assert torch.equal(generator.get_state(), control.get_state())


@pytest.mark.gpu
def test_packed_sampling_threshold_empty_rows_and_multiple_tiles(monkeypatch):
    from math import nextafter

    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    threshold = 1 + 2**-33
    values = torch.zeros((3, 2051), device="cuda", dtype=torch.float64)
    values[0, 0] = nextafter(threshold, 0)
    values[0, 1] = threshold
    values[0, -1] = nextafter(threshold, 2)
    values[2, 1023] = 0.25
    values[2, 2050] = 0.75
    offsets, selected, weights, multiplier, capacity = sample_rows(
        values, threshold, 32, rng(11, values.device), RNG_STEPS
    )
    assert offsets.tolist() == [0, 34, 66, 98]
    assert capacity == 34
    assert selected[:2].tolist() == [1, 2050]
    assert (selected[2:34] == 0).all()
    assert (selected[34:66] == -2).all() and (weights[34:66] == 0).all()
    assert set((selected[66:] - 2 * values.shape[1]).tolist()) == {1023, 2050}
    weighted = weights * multiplier.exp()
    shifted = torch.stack(tuple(weighted[a:b].sum() for a, b in zip([0, 34, 66], [34, 66, 98])))
    torch.testing.assert_close(shifted, values.sum(1), atol=1e-13, rtol=1e-13)

    tiny = 2.0**-900
    values = values.new_zeros((1, 2051))
    values[0, 0], values[0, 1], values[0, 2050] = 1.0, tiny, tiny
    levels = torch.tensor([[[0, 0, RNG_STEPS - 1], [0, RNG_STEPS - 1, 0]]], device=values.device)

    def levels_at(grid, shape, *, device, generator):
        assert grid == RNG_STEPS and shape == levels.shape and device == values.device
        return levels

    with monkeypatch.context() as patch:
        patch.setattr(torch, "randint", levels_at)
        _, slots, _, reweight, _ = sample_rows(values, 2.0, 3, rng(11, values.device), RNG_STEPS)
    # The small events get one tick, including the small tile in the row CDF.
    large, tick = 1 - 1 / RNG_STEPS, 1 / RNG_STEPS
    q = values.new_tensor([large * large, large * tick, tick])
    assert slots.tolist() == [0, 1, 2050]
    torch.testing.assert_close(reweight, -(3 * q).log(), rtol=1e-14, atol=1e-14)


def rhf(n, h1, g2, *, sector=None, labels=None):
    d = HamiltonianDriver()
    d.set_symmetry_groups("U1Fermi", "U1", *(() if labels is None else ("AbelianPG",)))
    d.initialize_system(n, sector={0: n, 1: 0} if sector is None else sector, orb_sym=labels)
    return d.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=0.65)


def test_rhf_probability_sum_sign_and_point_group(monkeypatch):
    from nqs_torch.hamiltonian import _qc_proposal

    monkeypatch.setattr(_qc_proposal, "_WEAK_DOUBLE_SCREEN", 2)
    n = 6
    pair = np.arange(n * (n + 1) // 2)
    scales = np.random.default_rng(29).uniform(-0.06, 0.06, (len(pair), len(pair)))
    labels = np.array([0, 1, 0, 1, 0, 1])
    p, q = np.tril_indices(n)
    same_pg = (labels[p] ^ labels[q])[:, None] == (labels[p] ^ labels[q])[None, :]
    g = (scales + scales.T) * same_pg
    h = rhf(n, np.diag(np.arange(n) * 0.12), g, labels=labels)
    x = torch.tensor([[3, 0, 3, 0, 3, 0]])
    from nqs_torch.hamiltonian._qc_proposal import MolecularProposal

    plan = h.prepare_connections(threshold=0.2, device=x.device)
    assert isinstance(plan, MolecularProposal)
    phase = torch.tensor([0.08, -0.21, 0.38, 0.7, -0.17, 0.4], dtype=torch.float64)

    def model(y):
        return (y.to(torch.float64) @ phase) * 1j

    diagonal, strong = plan.deterministic(x)
    occ = plan._occupied(x)
    i, j, key = plan._sources(occ)
    _, cut, end = plan.bounds[key[0]].unbind(1)
    begin = torch.minimum(cut + plan.screen, end)
    mass = plan.source_mass[key[0]]
    ref = h.connections(x, execution="torch")
    ref_doubles, probabilities, contributions = {}, [], []
    for y, value in zip(ref.states, ref.values):
        if abs(value) >= 0.2:
            continue
        if sum((int(a) ^ int(b)).bit_count() for a, b in zip(y, x[0])) == 4:
            ref_doubles[tuple(y.tolist())] = value.item()
        else:
            probabilities.append(value.abs() / 0.2)
            contributions.append(value.item() * (model(y[None]) - model(x)).exp().item())

    def contribution(k, slot):
        a, b = plan.targets[slot]
        if occ[0, a] or occ[0, b]:
            return None
        y = x.clone()
        for mode in (i[0, k], j[0, k], a, b):
            y[0, mode // 2] ^= 1 << int(mode & 1)
        value = ref_doubles.pop(tuple(y[0].tolist()))
        return value * (model(y) - model(x)).exp().item()

    for k, (lo, hi) in enumerate(zip(cut.tolist(), begin.tolist())):
        for slot in range(lo, hi):
            term = contribution(k, slot)
            if term is not None:
                probabilities.append(plan.values[slot].abs() / 0.2)
                contributions.append(term)
    z = mass.sum() + sum(probabilities)
    probabilities = [p / z for p in probabilities]

    # Enumerate all represented events, including occupied-target null attempts.
    for k, (lo, hi) in enumerate(zip(begin.tolist(), end.tolist())):
        if lo == hi:
            continue
        cdf = plan.cdf[lo:hi]
        p = torch.diff(cdf, prepend=cdf.new_zeros(1)).flip(0).double() / cdf[-1] * (mass[k] / z)
        for slot, pk in zip(range(lo, hi), p):
            probabilities.append(pk)
            term = contribution(k, slot)
            if term is None:
                contributions.append(0j)
                continue
            torch.testing.assert_close(
                pk * z,
                plan.values[slot].abs() / 0.2,
            )
            contributions.append(term)
    assert not ref_doubles
    probability = torch.stack(probabilities)
    raw = torch.tensor(contributions, dtype=torch.complex128)
    assert (probability[raw == 0].sum() > 0).item()
    torch.testing.assert_close(probability.sum(), z.new_tensor(1.0))
    deterministic = diagonal.sum() + (strong.values * (model(strong.states) - model(x)).exp()).sum()
    expected = local_energy(h, model, x)[0]
    torch.testing.assert_close(deterministic + raw.sum(), expected, atol=1e-12, rtol=1e-12)
    y = local_energy(
        h, model, x.repeat(4096, 1), method="direct", threshold=0.2, n_draws=3, generator=rng()
    )
    for samples, component in ((y.real, raw.real), (y.imag, raw.imag)):
        variance = ((component.square() / probability).sum() - component.sum() ** 2) / 3
        torch.testing.assert_close(samples.var(), variance, atol=1e-14, rtol=0.12)
    assert (y.mean() - expected).abs() < 5 * y.std() / len(y) ** 0.5


def test_rhf_direct_uses_full_occupation_across_word_boundary(monkeypatch):
    n = 34
    h1 = np.zeros((n, n))
    h1[31, 32] = h1[32, 31] = -0.25
    g = np.zeros((n * (n + 1) // 2,) * 2)
    pq = 32 * 33 // 2 + 31
    g[pq, pq] = 0.2
    h = rhf(n, h1, g, sector={0: 2, 1: 0})
    x = torch.zeros((2, n), dtype=torch.int64)
    x[0, 31] = 3
    x[1, 32] = 3
    assert "_doubles" not in vars(h._plan)

    def cannot_enumerate(*args, **kwargs):
        raise AssertionError("direct accessed exact rows")

    with monkeypatch.context() as patch:
        patch.setattr(h, "_rows_checked", cannot_enumerate)
        patch.setattr(h._plan, "rows", cannot_enumerate)
        plan = h.prepare_connections(threshold=0.1, device=x.device)
        _, events = plan.deterministic(x)
        assert x[0, 31].item() == 3 and x[1, 32].item() == 3
        assert {tuple(y[31:33].tolist()) for y in events.states} == {(0, 3), (3, 0), (1, 2), (2, 1)}
        exact_strong = local_energy(h, constant_log, x, method="direct", threshold=0.1, n_draws=0)
        assert "_doubles" not in vars(h._plan)
        assert "logical" not in vars(h._plan)
    torch.testing.assert_close(
        exact_strong, local_energy(h, constant_log, x), atol=1e-12, rtol=1e-12
    )


def test_zero_axis_mixed_parity_direct_and_concurrent_generators():
    from concurrent.futures import ThreadPoolExecutor

    d = HamiltonianDriver()
    d.set_symmetry_groups()
    d.initialize_system(3)
    q = d.Q()
    creation = np.array([[0, 0], [1, 0]])
    fermion = {"": np.eye(2), "c": creation, "d": creation.T}
    number = np.diag([0, 1, 2])
    d.ghamil = d.get_custom_hamiltonian(
        [[(q, 2)], [(q, 3)], [(q, 2)]],
        [fermion, {"": np.eye(3), "N": number}, fermion],
        site_parity=[[0, 1], [0, 1, 0], [0, 1]],
    )
    builder = d.expr_builder().add_term("N", [1], 0.2)
    builder.add_term("cd", [0, 2], 0.08).add_term("cd", [2, 0], 0.08)
    h = d.get_hamiltonian(builder.finalize(fermionic_ops="cd"))
    x = torch.tensor([[1, 1, 0], [1, 2, 0]]).repeat_interleave(1024, dim=0)
    options: _Options = _Options(method="direct", threshold=0.1, n_draws=2)

    def run(seed):
        return local_energy(h, constant_log, x, **options, generator=rng(seed))

    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = list(pool.map(run, (19, 23)))
    for result, seed in zip(parallel, (19, 23)):
        torch.testing.assert_close(result, run(seed))
    assert not torch.equal(*parallel)
    y = parallel[0].reshape(2, -1)
    # The spectator at site 1 reverses the hopping sign only in its odd state.
    oracle = torch.tensor([0.2 - 0.08, 0.4 + 0.08], dtype=torch.float64)
    assert ((y.mean(1) - oracle).abs() < 5 * y.std(1) / y.shape[1] ** 0.5).all()


def test_action_weak_sum_overflow_and_nodal_gradient():
    from nqs_torch.local_energy import apply_operator

    h = one_site(np.array([[1, 1.2e308, 1.1e308], [1.2e308, 0, 0], [1.1e308, 0, 0]]))
    x = torch.zeros((4, 1), dtype=torch.int64)

    class NodalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, y):
            return torch.where(y[:, 0] == 0, -torch.inf, self.gain - 710)

        def amplitude(self, y, *, log_scale):
            return (self(y) - log_scale).exp()

    model = NodalModel()
    expected = x.new_full((len(x),), 2.3 * np.exp(np.log(1e308) - 710), dtype=torch.float64)
    options = {"threshold": 1.6e308, "n_draws": 3}
    action = apply_operator(h, model, x, method="semistochastic", generator=rng(), **options)
    torch.testing.assert_close(action, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(torch.autograd.grad(action.sum(), model.gain)[0], expected.sum())
    with torch.no_grad():
        sampled = apply_operator(h, model, x, method="semistochastic", generator=rng(), **options)
        torch.testing.assert_close(sampled, action, rtol=1e-12, atol=0)
        with pytest.raises(ValueError, match="weak tail"):
            apply_operator(h, model, x, method="semistochastic", threshold=1.6e308, n_draws=0)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            apply_operator(h, model, x, method="semistochastic", threshold=np.nan)


@pytest.mark.gpu
def test_packed_action_complex_moments_and_rng_replay(monkeypatch):
    from nqs_torch._dispatch import use_nvidia_triton
    from nqs_torch.hamiltonian._qc_occupations import OccupationTemplates
    from nqs_torch.local_energy import apply_operator, apply_operator_pair

    if not use_nvidia_triton(torch.device("cuda")):
        pytest.skip("packed molecular action requires NVIDIA Triton")
    random = np.random.default_rng(119)
    g = random.uniform(-0.1, 0.1, size=(10, 10))
    h = rhf(4, np.diag([0.3, 0.7, 1.0, 1.4]), g + g.T)
    x = torch.tensor([[3, 0, 1, 2]], device="cuda").repeat(4096, 1)
    powers = torch.arange(1, 5, device=x.device, dtype=torch.float64)

    def model(y):
        phase = (y * powers).sum(dim=-1) * 0.11
        logabs = 0.07 * phase
        return torch.complex(logabs.masked_fill((x[0] == y).all(1), -torch.inf), phase)

    calls = []
    sample_data = OccupationTemplates.sample_data

    def counted(self, rows):
        calls.append(len(rows))
        return sample_data(self, rows)

    monkeypatch.setattr(OccupationTemplates, "sample_data", counted)
    generator = rng(seed=117, device=x.device)
    with torch.no_grad():
        exact = apply_operator(h, model, x[:1], execution="torch")
        assert exact.abs().item() > 0
        options = {"threshold": 0.4, "n_draws": 4, "generator": generator, "chunk_size": 512}
        a, b = apply_operator_pair(h, model, x, **options)
        assert len(calls) > 1 and sum(calls) == 2 * len(x)
        final_state = generator.get_state()
        generator.manual_seed(117)
        a_replay = apply_operator(h, model, x, method="semistochastic", **options)
        b_replay = apply_operator(h, model, x, method="semistochastic", **options)
        assert torch.equal(generator.get_state(), final_state)
        torch.testing.assert_close(a, a_replay)
        torch.testing.assert_close(b, b_replay)
        assert not torch.equal(a, b)
        for result, expected in ((a, exact), (b, exact), (a.conj() * b, exact.abs().square())):
            assert (result.real.mean() - expected.real).abs() <= 6 * result.real.std() / len(
                x
            ) ** 0.5 + 1e-12
            if expected.is_complex():
                assert (result.imag.mean() - expected.imag).abs() <= 6 * result.imag.std() / len(
                    x
                ) ** 0.5 + 1e-12
        generator.manual_seed(117)
        initial = generator.get_state()
        torch.testing.assert_close(
            apply_operator(
                h, model, x[:4], method="semistochastic", threshold=0, generator=generator
            ),
            exact.expand(4),
        )
        assert torch.equal(generator.get_state(), initial)

        single = rhf(2, np.array([[0, 0.2], [0.2, 0]]), np.zeros((3, 3)), sector={0: 1, 1: 1})
        center = torch.tensor([[1, 0]], device=x.device)
        exact = apply_operator(single, constant_log, center, execution="torch")
        for draws, uses_packed in ((4096, True), (4097, False)):
            calls.clear()
            sampled = apply_operator(
                single,
                constant_log,
                center,
                method="semistochastic",
                threshold=0.3,
                n_draws=draws,
                generator=generator,
            )
            torch.testing.assert_close(sampled, exact)
            assert bool(calls) is uses_packed


@pytest.mark.gpu
def test_emit_packed_events_matches_slot_selection_and_rng():
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    for dtype, complex_rows in ((torch.int32, True), (torch.int64, False)):
        slots = 1133
        h = torch.zeros((4, slots), device="cuda", dtype=torch.float64)
        h[0, 17::103] = -0.4
        h[1, ::13] = 1
        h[2, 3::7] = 0.7
        h[2, 1023:1025] = -2
        if complex_rows:
            h = 1j * h
        bras = torch.tensor([9, -1, 44, -28], dtype=dtype, device=h.device)
        kets = torch.arange(h.numel(), dtype=dtype, device=h.device) + torch.iinfo(dtype).min
        for draws, systematic in ((535, False), (1024, True)):
            control = rng(23, h.device)
            trial = rng(23, h.device)
            offsets, ids, v, logs, cap = sample_rows(
                h, 1.0, draws, control, RNG_STEPS, systematic=systematic
            )
            expected = torch.where(ids < 0, bras[(-ids - 1).clamp_min(0)], kets[ids.clamp_min(0)])
            direct = sample_rows(
                h, 1.0, draws, trial, RNG_STEPS, systematic=systematic, packed=(bras, kets)
            )
            torch.testing.assert_close(direct, (offsets, expected, v, logs, cap), rtol=0, atol=0)
            assert torch.equal(control.get_state(), trial.get_state())


@pytest.mark.gpu
def test_occupation_proposal_is_invariant_to_candidate_slicing(monkeypatch):
    from nqs_torch.hamiltonian._local_rows import semistochastic_rows
    from nqs_torch.local_energy import _api, _packed_sampling
    from nqs_torch.local_energy._action import _packed_action_blocks
    from nqs_torch.local_energy._packed_sampling import (
        _join_sampled_rows,
        _sample_packed_block,
        _site_amplitudes,
    )

    h1 = np.array([[0, 0.1, 0.2], [0.1, 0, 1], [0.2, 1, 0]])
    h = rhf(3, h1, np.zeros((3,) * 4), sector={0: 1, 1: 1})
    x = torch.eye(3, dtype=torch.long, device="cuda")[[0, 1, 1, 1, 2]]
    _, _, provider = semistochastic_rows(h, x, "auto", True)
    assert provider is not None
    prior = _site_amplitudes(x, provider.bits)

    def sample(width, max_events=None):
        generator = rng(7, x.device)
        result = _sample_packed_block(
            provider,
            x,
            0.5,
            64,
            generator,
            site_amplitudes=prior,
            candidate_budget=width * provider.slots * 40,
            max_events=max_events,
        )
        return result, generator.get_state()

    whole, state = sample(len(x))
    events = len(whole[4])
    split, split_state = sample(2, events)
    torch.testing.assert_close(split, whole, rtol=0, atol=0)
    assert torch.equal(split_state, state)
    with pytest.raises(MemoryError):
        sample(2, events - 1)

    # A single-state estimate must use the same frozen prior across all chunks.
    seen = []

    def capture(*args, **kwargs):
        seen.append(kwargs["site_amplitudes"])
        return _sample_packed_block(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_api, "_sample_packed_block", capture)
        options: _Options = _Options(
            method="semistochastic", threshold=0.5, n_draws=64, chunk_size=2
        )
        a = local_energy(h, constant_log, x, generator=rng(7, x.device), **options)
        assert len(seen) > 1 and all(item is seen[0] for item in seen)
        torch.testing.assert_close(seen[0], prior)
        patch.setattr(_packed_sampling, "_STOCHASTIC_CANDIDATE_BYTES", provider.slots * 40)
        b = local_energy(h, constant_log, x, generator=rng(7, x.device), **options)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-14)

    # A previous CUDA allocation can also split the outer action window.
    # Keep the next estimator call reproducible, including the final partial chunk.
    rows = x.repeat(3, 1)

    def energy(budget):
        generator = rng(11, x.device)
        result = _api._packed_stochastic(
            provider,
            constant_log,
            rows,
            8,
            0.5,
            64,
            generator,
            direct=False,
            evaluation=_api._Values(8, None, budget, None, None, None, share=None),
            coefficient_size=8,
        )
        return result, generator.get_state()

    full_energy, state = energy(1 << 20)
    small_energy, split_state = energy(64 << 10)
    assert torch.equal(split_state, state)
    torch.testing.assert_close(small_energy, full_energy, atol=1e-14, rtol=0)
    with pytest.raises(MemoryError, match="stochastic proposal block"):
        energy(1024)

    # Spare workspace joins complete draws, even if the legacy window is smaller.
    windows = []
    evaluate = _api._evaluate_packed

    def observe(model, centers, *args, **kwargs):
        windows.append(centers.shape[-1])
        return evaluate(model, centers, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_api, "_evaluate_packed", observe)
        patch.setattr(_api, "_PACKED_STOCHASTIC_EVENTS", 1)
        separate, separate_state = energy(1 << 20)
        assert windows == [8, len(rows) - 8]
        windows.clear()
        with _api._inference_workspace(1 << 20):
            joined, joined_state = energy(1 << 20)
        assert windows == [len(rows)]
        assert torch.equal(separate_state, joined_state)
        torch.testing.assert_close(joined, separate, rtol=0, atol=1e-14)
        for budget in (64 << 10, 160 << 10):
            with _api._inference_workspace(budget):
                partial, partial_state = energy(budget)
            assert torch.equal(separate_state, partial_state)
            torch.testing.assert_close(partial, separate, rtol=0, atol=1e-14)

    from nqs_torch.local_energy import _action

    sizes = []
    sample_block = _action._sample_packed_block

    def record_block(provider, batch, *args, **kwargs):
        sizes.append(len(batch))
        return sample_block(provider, batch, *args, **kwargs)

    monkeypatch.setattr(_action, "_sample_packed_block", record_block)

    def action(budget, *, joined, extra=0):
        sizes.clear()
        generator = rng(11, x.device)
        blocks = [
            block
            for _, _, block in _packed_action_blocks(
                provider, rows, 8, 0.5, 64, generator, 2, budget, extra_bytes=extra
            )
        ]
        assert (len(blocks) == 1) == joined
        return _join_sampled_rows(blocks), generator.get_state()

    whole, state = action(1 << 20, joined=True)
    # The last partial proposal fits once we release its lookahead reserve.
    for budget, extra, joined in ((96, 0, False), (96, 168, True), (248, 0, True)):
        split, split_state = action(budget << 10, joined=joined, extra=extra << 10)
        assert sum(sizes) == len(rows)
        if extra:
            assert sizes == [8, 7]
        elif budget == 96:
            assert max(sizes) < 8
        assert torch.equal(split_state, state)
        torch.testing.assert_close(split, whole, rtol=0, atol=0)


@pytest.mark.distributed
def test_ragged_row_batching_preserves_draws_and_denominators(distributed_device):
    from nqs_torch._dispatch import use_nvidia_triton
    from nqs_torch.hamiltonian import Connections
    from nqs_torch.local_energy import apply_operator
    from nqs_torch.memory import MemoryPolicy

    device = distributed_device
    lengths = torch.tensor([0, 1, 7, 3, 16, 2, 4, 8, 5] * 23, device=device)
    lengths[64:128] = 0
    lengths[120] = 16
    batches = []

    class Ragged:
        dtype = torch.complex128
        row_capacity = 17

        def connections(self, x):
            batches.append(len(x))
            i, j = torch.where(torch.arange(17, device=device) <= lengths[x[:, 0], None])
            values = (0.01 + 0.005j) * j.double() + 0.002j * x[i, 0].double()
            values[j == 0] = 1.0j
            offsets = torch.cat((i.new_zeros(1), (lengths[x[:, 0]] + 1).cumsum(0)))
            return Connections(values.new_zeros(len(x)), offsets, x[i] + j[:, None] + 1, values)

    x = torch.arange(len(lengths), device=device)[:, None]
    h = Ragged()

    def run(execution, draws, memory: MemoryPolicy | Literal["auto"] = "auto"):
        batches.clear()
        g = rng(172, device)
        result = local_energy(
            h,
            lambda y: y[:, 0].double() * (0.001 + 0.1j),
            x,
            execution=execution,
            chunk_size=151,
            memory=memory,
            generator=g,
            method="semistochastic",
            threshold=0.65,
            n_draws=draws,
        )
        return result, g.get_state()

    for draws in (31, 512):
        reference, state = run("torch", draws)
        assert batches == [64, 64, 64, 15]
        result, final = run("auto", draws)
        if use_nvidia_triton(device) and not torch.are_deterministic_algorithms_enabled():
            assert batches == [128, 79]
        assert torch.equal(state, final)
        torch.testing.assert_close(result, reference, rtol=2e-13, atol=2e-13)
        small, final = run("auto", draws, MemoryPolicy(12 << 20, tune=False))
        assert batches == [64, 64, 64, 15]
        assert torch.equal(state, final)
        torch.testing.assert_close(small, reference, rtol=2e-13, atol=2e-13)

    class Family(torch.nn.Module):
        n_states = 2

        def forward(self, y):
            z = y[:, 0].double() * (0.001 + 0.1j)
            return torch.stack((z, -z), dim=1)

    with torch.no_grad():
        for method in ("semistochastic", "systematic"):
            g = rng(171, device)
            assert method in ("semistochastic", "systematic")
            expected = apply_operator(
                h,
                Family(),
                x,
                execution="torch",
                method=method,
                threshold=0.65,
                n_draws=512,
                generator=g,
            )
            state = g.get_state()
            g.manual_seed(171)
            actual = apply_operator(
                h, Family(), x, method=method, threshold=0.65, n_draws=512, generator=g
            )
            assert torch.equal(state, g.get_state())
            torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)


@pytest.mark.distributed
def test_compressed_tail_counts_match_integer_draws(distributed_device):
    from nqs_torch.hamiltonian import Connections

    device = distributed_device
    g = rng(71, device)
    levels = torch.cat(
        [torch.randint(RNG_STEPS, (3, 255), generator=g, device=device) for _ in range(2)]
    )
    final = g.get_state()
    v = torch.ones(12, dtype=torch.float64, device=device)
    ids = torch.arange(12, device=device)
    rows = Connections(v[:6], torch.arange(0, 13, 2, device=device), ids[:, None], v)
    grid = torch.arange(255, device=device) * (RNG_STEPS // 255)
    for systematic in (False, True):
        expected = (levels[:, :1] + grid) % RNG_STEPS if systematic else levels
        first = (expected < RNG_STEPS // 2).sum(1)
        _, _, sample = row_events(
            rows, 2.0, 255, g.manual_seed(71), draw_rows=3, compress=True, systematic=systematic
        )
        assert torch.equal(final, g.get_state())
        assert sample is not None and sample.count is not None
        assert torch.equal(sample.states[:, 0], ids)
        assert torch.equal(sample.rows, ids // 2)
        assert torch.equal(sample.count, torch.stack((first, 255 - first), dim=1).flatten())
        torch.testing.assert_close(
            sample.log_probability, torch.full_like(v, -np.log(2.0)), atol=1e-14, rtol=0
        )


@pytest.mark.distributed
def test_draw_histogram_matches_integer_boundaries(distributed_device):
    from nqs_torch._dispatch import use_triton_draw_counts

    device = distributed_device
    g = rng(717, device)
    levels = torch.randint(RNG_STEPS, (257, 257), device=device, generator=g)
    if not use_triton_draw_counts(levels, 1):
        pytest.skip("Ada histogram")
    from nqs_torch._kernels.triton.local_energy.sample import draw_counts

    for width in (1, 31, 32, 65, 128):
        cdf = torch.arange(1, width + 1, device=device) * (RNG_STEPS // width)
        cdf[-1] = RNG_STEPS
        levels[:, :width] = cdf - 1
        levels[:, width : 2 * width - 1] = cdf[:-1]
        observed = draw_counts(cdf.expand(len(levels), -1).contiguous(), levels)
        bins = torch.searchsorted(cdf, levels, right=True)
        expected = torch.zeros_like(observed).scatter_add_(1, bins, torch.ones_like(levels))
        assert torch.equal(observed, expected)


@pytest.mark.distributed
def test_power_of_two_tails_keep_last_edge(distributed_device, monkeypatch):
    from nqs_torch.hamiltonian import Connections
    from nqs_torch.local_energy._sampling import row_events

    def maximum(high, shape, *, device, generator):
        return torch.full(shape, high - 1, dtype=torch.int64, device=device)

    monkeypatch.setattr(torch, "randint", maximum)
    lengths = torch.tensor([8, 1, 16, 3, 7, 32, 4, 2, 9], device=distributed_device)
    end = lengths.cumsum(0)
    v = torch.ones(int(end[-1]), device=end.device, dtype=torch.float64)
    states = torch.arange(len(v), device=v.device)[:, None]
    rows = Connections(v[: len(end)], torch.cat((end.new_zeros(1), end)), states, v)
    _, _, events = row_events(rows, 2.0, 1, None)
    assert events is not None and events.log_probability is not None
    order = events.rows.argsort()
    torch.testing.assert_close(events.states[order, 0], end - 1)
    torch.testing.assert_close(
        events.log_probability[order], -lengths.double().log(), atol=1e-12, rtol=1e-12
    )


@pytest.mark.distributed
@torch.no_grad()
def test_polar_rows_retain_sub_ulp_edges(distributed_device):
    from nqs_torch.local_energy._polar import _reduce_polar_rows

    device = distributed_device
    n = 4096
    offsets = torch.tensor([0, n, n, n + 3, n + 3], device=device)
    real = torch.ones(n + 3, device=device, dtype=torch.float64)
    tiny = 2.0**-57
    for phase in (1.0, 1j):
        diagonal = real.new_tensor([1, -1, 0, 0]) * phase
        centers = (real[:4, None] * phase).expand(4, 2)
        edges = real * tiny
        edges[n:] = real.new_tensor([1, -2, 3])
        signs = real.new_tensor([1, -1])
        neighbor = phase * phase * signs.expand(n + 3, 2)
        args = (
            diagonal,
            offsets,
            edges,
            centers,
            centers.real * 0.0,
            neighbor,
            torch.zeros_like(neighbor.real),
            real.log(),
        )
        z, peak = _reduce_polar_rows(*args)
        actual = z * peak.exp()
        expected = diagonal[:, None] * centers
        expected[0] += n * tiny * phase * phase * signs
        expected[2] += 2 * phase * phase * signs
        torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-15)
        assert (actual[0] != centers[0] * diagonal[0]).all()
        torch.testing.assert_close(_reduce_polar_rows(*args), (z, peak), rtol=0, atol=0)


@pytest.mark.parametrize("invalid", [1, 0])
def test_adaptive_draws_rejects_integer_flags(invalid):
    from nqs_torch.objective import NES

    with pytest.raises(TypeError, match="bool"):
        NES(born_estimator="marginal", adaptive_draws=invalid)


@pytest.mark.distributed
@torch.no_grad()
def test_nes_weak_draw_allocation(distributed_device, monkeypatch):
    from nqs_torch.local_energy import _action
    from nqs_torch.objective import NES

    with pytest.raises(ValueError, match="marginal"):
        NES(adaptive_draws=True)
    plain = NES(born_estimator="marginal")
    opt = NES(born_estimator="marginal", adaptive_draws=True)
    assert plain.checkpoint_config() == {"born_estimator": "marginal"}
    assert opt.checkpoint_config() == {"born_estimator": "marginal", "adaptive_draws": True}

    # One weak and one strong hop per row. Every draw count must yield
    # the exact signed action, even for unequal complex column scales.
    one = np.array(
        [[0.1, -0.05, 0.7, 0], [-0.05, 0.2, 0, -0.8], [0.7, 0, -0.1, 0.09], [0, -0.8, 0.09, 0.3]]
    )
    h = rhf(4, one, np.zeros((4,) * 4), sector={0: 1, 1: 1})
    v = torch.tensor(
        [[1, 0.4j], [0.2j, 0.1], [2, 1j], [-0.5, 0.3j]],
        dtype=torch.complex128,
        device=distributed_device,
    )

    class Family:
        n_states = 2

        def __call__(self, x):
            return v[x.argmax(1)].log()

    ids = torch.tensor([1, 2, 0, 3, 1, 0, 3, 2, 3, 1], device=v.device)
    x = torch.eye(4, device=v.device, dtype=torch.long)[ids]
    scales = v.real.new_tensor([0.1, -0.2])
    a = v * (-scales).exp()
    expected = (torch.as_tensor(one + 0.65 * np.eye(4), device=v.device, dtype=v.dtype) @ a)[ids]
    seen = []
    original = _action._draw_ranges

    def record(*args):
        for start, stop, m in original(*args):
            seen.append((stop - start, m))
            yield start, stop, m

    monkeypatch.setattr(_action, "_draw_ranges", record)
    for execution in ("auto", "torch"):
        seen.clear()
        phi, action, rows, cols = _action.nes_operator_rows(
            h,
            Family(),
            x,
            a[ids],
            scales,
            8,
            method="systematic",
            n_draws=17,
            threshold=0.2,
            execution=execution,
            adaptive_draws=True,
            generator=rng(67, x.device),
        )
        assert seen == [(2, 9), (2, 13), (2, 17), (2, 19), (2, 27)]
        assert sum(n * m for n, m in seen) == len(x) * 17
        assert rows is cols is None
        torch.testing.assert_close(phi, a[ids], rtol=0, atol=0)
        torch.testing.assert_close(action, expected, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.gpu
@torch.no_grad()
def test_indexed_polar_terms_match_ordered_reference_across_tiles():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada FP64 polar rows")
    from nqs_torch._kernels.triton.local_energy.reduce import indexed_polar_rows
    from nqs_torch.local_energy._polar import _reduce_polar_rows

    g = rng(951, "cuda")
    n = 131
    diag = torch.randn(n, device="cuda", generator=g, dtype=torch.float64)
    diag[::5] = 0
    for k, length in ((1, 331), (3, 762), (5, 2053)):
        count = torch.full((n,), length, device="cuda")
        count[:3] = count.new_tensor([0, 4189, 17])
        ptr = torch.cat((count.new_zeros(1), count.cumsum(0)))
        values = torch.randn(int(ptr[-1]), device="cuda", generator=g, dtype=diag.dtype)
        values[::71] = 0
        idx = torch.randint(n, (n + len(values),), generator=g, device="cuda")
        unit = torch.sign(torch.randn(n, k, device="cuda", dtype=diag.dtype, generator=g))
        unit[::7] = 0
        scale = torch.randn(n, k, 2, generator=g, device="cuda", dtype=diag.dtype)[:, :, 1]
        scale[1::9] = 1280
        scale[2::11] = -1280
        multiplier = values.sin() if k > 1 else None
        u, s = unit[idx], scale[idx]
        ref = _reduce_polar_rows(diag, ptr, values, u[:n], s[:n], u[n:], s[n:], multiplier)
        result = indexed_polar_rows(diag, ptr, values, unit, scale, idx, multiplier)
        torch.testing.assert_close(result, ref, rtol=0, atol=0)
    assert (
        indexed_polar_rows(diag, ptr, values, unit.to(torch.complex128), scale, idx, None) is None
    )
    assert indexed_polar_rows(diag, ptr, values, unit, scale, idx, values[:-1]) is None
    ptr[6] = -1
    with pytest.raises(ValueError, match="offsets"):
        indexed_polar_rows(diag, ptr, values, unit, scale, idx, None)
