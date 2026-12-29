"""Sampling moments, systematic resampling and independent device streams."""

from typing import Literal

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.hamiltonian import Connections
from nqs_torch.hamiltonian._proposal import RNG_STEPS
from nqs_torch.local_energy._sampling import row_events
from tests._fixtures.local_energy import _Options, constant_log, one_site, rhf, rng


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
def test_all_circular_shifts(distributed_device):
    if distributed_device.type != "cuda":
        pytest.skip("Triton")
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    # Enumerate the product of two independent shifts. A single second shift
    # shared by all tiles suffices for the marginal of every single edge.
    g = 32
    t = torch.arange(g, device=distributed_device)
    base = torch.cartesian_prod(t, t)
    row = torch.zeros(2053, device=t.device, dtype=torch.complex128)
    row[[0, 4, 1025, 1901, 2048, 2049, 2051]] = row.new_tensor(
        [0.125, 0.25j, -0.03, -0.14j, 0.1875, -0.23, 1.25j]
    )
    rows = row.expand(len(base), -1).contiguous()
    for m in (1, 5, 8):
        levels = base[:, :, None].expand(-1, -1, m).contiguous()
        _, ids, values, logs, _ = sample_rows(rows, 1.0, m, None, g, levels=levels, systematic=True)
        recovered = torch.zeros_like(rows).flatten().scatter_add_(0, ids, values * logs.exp())
        torch.testing.assert_close(recovered.view_as(rows).mean(0), row, rtol=1e-12, atol=1e-12)


@pytest.mark.distributed
def test_randomized_grid_order(distributed_device):
    device = distributed_device
    if device.type != "cuda":
        pytest.skip("Triton")
    from nqs_torch._kernels.triton.local_energy.sample import sample_rows

    # Two equal masses at both levels. The integer scheme assigns rounding
    # remainder to the first maximum, five extra ticks for two valid slots.
    g = RNG_STEPS
    split = g // 2 + 5
    values = torch.zeros((41, 1026), dtype=torch.float64, device=device)
    values[:, [0, 1, 1024, 1025]] = 0.125
    for m in (7, 32, 257):
        rng = torch.Generator(device=device).manual_seed(143)
        levels = torch.randint(g, (len(values), 2, m), generator=rng, device=device)
        next_state = rng.get_state()
        rng.manual_seed(143)
        _, ids, _, _, _ = sample_rows(values, 1.0, m, rng, g, systematic=True)
        assert torch.equal(next_state, rng.get_state())
        first = (levels[:, 0, :1] + torch.arange(m, device=device) * (g // m)) % g
        tile = (first >= split).long()
        n = tile.sum(-1, keepdim=True)
        count = torch.where(tile == 1, n, m - n)
        order = first.argsort().argsort() - tile * (m - n)
        second = (
            levels[:, 1].gather(1, tile) + order * torch.div(g, count, rounding_mode="floor")
        ) % g
        expected = tile * 1024 + (second >= split).long()
        torch.testing.assert_close(
            ids.long().view_as(expected) % values.shape[1], expected, atol=0, rtol=0
        )


@pytest.mark.distributed
def test_systematic_portable(distributed_device):
    device = distributed_device
    g = torch.Generator(device=device).manual_seed(42)
    x = torch.arange(8, device=device)
    v = torch.full((8,), 0.125, device=device, dtype=torch.float64)
    row = Connections(v[:1], x.new_tensor([0, 8]), x[:, None], v)
    _, _, sample = row_events(row, 1.0, 8, g, systematic=True)
    assert sample is not None and sample.log_probability is not None
    torch.testing.assert_close(sample.states[:, 0].sort().values, x)
    torch.testing.assert_close(sample.values * (-sample.log_probability).exp(), torch.ones_like(v))
    after = g.get_state()
    g.manual_seed(42)
    row_events(row, 1.0, 8, g)
    assert torch.equal(g.get_state(), after)


@pytest.mark.distributed
def test_capped_occupation_grid(distributed_device):
    if distributed_device.type != "cuda":
        pytest.skip("Triton")
    from nqs_torch._kernels.triton.local_energy.sample import occupation_mass, sample_rows

    g = 128
    device = distributed_device
    values = torch.tensor([0.7, 0.1j, -0.2, 0.02j, 0.0, 1.1], device=device, dtype=torch.complex128)
    rows = values.expand(g, -1).contiguous()
    keys = torch.arange(len(values), device=device).expand_as(rows).contiguous()
    prior = rows.real.new_tensor([[1, 0.1, 0.2, 0.5], [0.9, 0.01, 0.1, 1.0]])
    mass = occupation_mass(rows, keys, prior, 1.0, systematic_draws=3)
    # Solve sum min(w_i / c, 1) = 3 by bisection, independently of the kernel.
    h = values.abs() * (values.abs() < 1)
    q = h * prior[0, keys[0] % 4] * prior[1, keys[0] // 4]
    w = 0.05 * h / h.sum() + 0.95 * q / q.sum()
    lo, hi = w.new_zeros(()), w.new_ones(())
    for _ in range(60):
        mid = (lo + hi) / 2
        up = (w / mid).clamp_max(1).sum() > 3
        lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
    expected = w.minimum(hi)
    torch.testing.assert_close(
        mass[0] / mass[0].sum(), expected / expected.sum(), atol=1e-13, rtol=1e-12
    )
    levels = torch.arange(g, device=device)[:, None, None].expand(-1, 2, 3).contiguous()
    _, ids, coeff, logs, _ = sample_rows(
        rows, 1.0, 3, None, g, levels=levels, proposal=mass, systematic=True
    )
    recovered = torch.zeros_like(rows).flatten().scatter_add_(0, ids, coeff * logs.exp())
    torch.testing.assert_close(recovered.view_as(rows).mean(0), values, rtol=1e-12, atol=1e-12)
    empty = occupation_mass(rows, keys, prior, 0.001, systematic_draws=256)
    assert not empty.any()
