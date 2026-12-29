"""Signed path counts, stochastic action, polar reductions and RNG replay."""

from typing import TypedDict

import numpy as np
import pytest
import torch

from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.hamiltonian import ConnectionEvents, prepare_connections
from nqs_torch.hamiltonian._proposal import RNG_STEPS
from nqs_torch.local_energy import apply_operator
from nqs_torch.local_energy._action import ActionMethod
from nqs_torch.local_energy._sampling import row_events
from tests._fixtures.local_energy import constant_log, rhf, rng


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
