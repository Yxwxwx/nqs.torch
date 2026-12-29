"""Weak-edge probabilities and estimates against finite sums."""

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.hamiltonian import ConnectionEvents
from nqs_torch.hamiltonian._proposal import RNG_STEPS, categorical, quantile_levels, static_cdf
from nqs_torch.local_energy._sampling import row_events
from tests._fixtures.local_energy import _Options, one_site, rhf, rng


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
