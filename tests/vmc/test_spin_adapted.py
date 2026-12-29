"""Independent spin and Fock-space oracles for spin-adapted wavefunctions."""

from itertools import combinations
from typing import Literal

import numpy as np
import pytest
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, load_model_state, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.gradient._log_derivatives import LogDerivatives, flatten
from nqs_torch.hamiltonian._rows import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler, SampleBatch
from nqs_torch.vqs import MCState
from nqs_torch.vqs._mc_state import MonteCarloEstimate

from . import output_hook, required


def _sz(sites, electrons, ms2):
    return Space(
        [(Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0))] * sites,
        target=Q(electrons, ms2, 0),
    )


def _sector(space):
    return space.index.unrank(torch.arange(space.index.dimension))


@torch.no_grad()
def test_packed_spatial_order_restores_signed_multistate_rows():
    from nqs_torch.local_energy._polar import _packed_polar
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.wavefunction import packed_spatial_order

    torch.manual_seed(31)
    # Exercise both sign bits of the packed integer, unequal and repeated rows,
    # and a reversed pair spanning different forward tiles.
    for sites, dtype in ((16, torch.int32), (32, torch.int64)):
        space = _sz(sites, 2 * sites - 4, 0)
        x = torch.nn.functional.pad(_sector(_sz(6, 8, 0)), (sites - 6, 0), value=3)
        x = x.repeat(6, 1)[torch.randperm(len(x) * 6)]
        codes = (x << (2 * torch.arange(sites))).sum(1).to(dtype)
        assert codes.min() < 0 < codes.max()
        states = [
            SpinAdaptedNNBF(space, two_s=s, hidden_sizes=(8,), decomposition="real_interpolation")
            for s in (0, 2)
        ]
        assert packed_spatial_order(StateCollection(states)) is None
        for state in states:
            family = StateCollection([state, state])
            plan = packed_spatial_order(family)
            assert plan is not None
            ordered, _, _ = plan(codes)
            assert len(ordered) < len(codes.unique())
            for (keys, inverse), tile in zip(
                plan.groups(ordered, 13), ordered.split(13), strict=True
            ):
                shift = 2 * torch.arange(sites)
                rows = (tile.long()[:, None] >> shift) & 3
                expected_charge = (rows & 1) + (rows >> 1)
                torch.testing.assert_close(
                    (keys[inverse].long()[:, None] >> shift) & 3, expected_charge
                )
            expected = family.amplitude(x)
            for budget in (1024, 32 << 20):
                with _inference_workspace(budget):
                    unit, scale = _packed_polar(family, codes, 1024, (sites, 2))
                torch.testing.assert_close(unit * scale.exp(), expected, atol=1e-13, rtol=1e-11)
            state.execution = "torch"
            assert packed_spatial_order(family) is None
        assert packed_spatial_order(StateCollection([states[0], nn.Identity()])) is None


@pytest.mark.distributed
@torch.no_grad()
def test_compact_spin_order_preserves_the_full_fock_word(distributed_device):
    from nqs_torch._dispatch import use_compact_spin_keys
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(77)
    for sites, dtype in ((10, torch.int32), (21, torch.int64)):
        x = torch.randint(4, (65537, sites), device=device, generator=gen)
        x[0] = 3
        x[1] = 0
        x[2, -1] = 2
        x[3] = x[2]
        bits = 2 * torch.arange(sites, device=device)
        codes = (x << bits).sum(1).to(dtype)
        assert use_compact_spin_keys(codes, sites)
        assert not use_compact_spin_keys(codes, 22)
        assert not use_compact_spin_keys(codes, 4 * codes.element_size())
        swapped = (((x % 2) * 2 + x // 2) << bits).sum(1).to(dtype)
        reps = torch.minimum(codes, swapped)
        for parity, partitions in ((0, 1), (1, 2)):
            plan = SpatialOrder(parity)
            ordered, restore, phase = plan(codes, sites=sites, partitions=partitions)
            assert torch.equal(ordered[restore], reps)
            assert len(ordered) == len(reps.unique())
            negative = (swapped < codes) & ((x == 3).sum(1) % 2 != parity)
            assert phase is not None
            assert torch.equal(phase, 1 - 2 * negative.to(torch.int8))
            torch.testing.assert_close(
                (ordered, restore, phase), plan(codes, partitions=partitions), atol=0, rtol=0
            )


@pytest.mark.distributed
@torch.no_grad()
def test_ordered_charge_tiles_keep_electron_and_hole_rows(distributed_device, monkeypatch):
    from nqs_torch.local_energy import _polar, _values
    from nqs_torch.memory import _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    torch.manual_seed(3241)
    space = _sz(9, 8, 0)
    x = space.index.unrank(torch.arange(11161, device=device))
    codes = (x << (2 * torch.arange(9, device=device))).sum(1).int()
    models = [
        SpinAdaptedNNBF(
            space,
            two_s=0,
            hidden_sizes=(16,),
            representation=rep,
            n_orbital_sets=2,
            memory_budget_bytes=88 << 20,
            decomposition="real_interpolation",
        ).to(device)
        for rep in ("hole", "electron")
    ]
    expected = torch.stack([head.amplitude(x) for head in models], 1)
    family = StateCollection(models)
    original, seen = SpinAdaptedNNBF._prepare_rows, []

    def record(self, batch, fast, deduplicate, budget, groups=None):
        if groups is not None:
            seen.append(self)
            assert len(groups[1]) == len(batch)
        return original(self, batch, fast, deduplicate, budget, groups)

    monkeypatch.setattr(SpinAdaptedNNBF, "_prepare_rows", record)
    with _inference_workspace(128 << 20):
        units, scales = _polar._packed_polar(family, codes, 1024, (9, 2))
    assert all(seen.count(head) >= 4 for head in models)
    torch.testing.assert_close(units * scales.exp(), expected, rtol=2e-10, atol=1e-12)
    seen.clear()
    logs, inverse = _values._evaluate_packed(models[1], codes[:1], codes[1:], 9, 2, 1024)
    assert len(seen) >= 4
    torch.testing.assert_close(logs[inverse].exp().real, expected[:, 1], rtol=2e-10, atol=1e-12)


@pytest.mark.gpu
@torch.no_grad()
def test_packed_single_state_restores_phases_and_cache_keys():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.hamiltonian.packed import pack_cuda
    from nqs_torch.local_energy._amplitudes import AmplitudeCache
    from nqs_torch.local_energy._values import _evaluate_packed, _packed_order

    torch.manual_seed(456)
    space = _sz(8, 6, 0)
    x = space.index.unrank(torch.arange(space.index.dimension, device="cuda"))
    codes = pack_cuda(x, 2)
    for spin in (0, 2):
        model = SpinAdaptedNNBF(
            space, two_s=spin, hidden_sizes=(12,), decomposition="real_interpolation"
        ).cuda()
        assert _packed_order(model, codes, 2, 1024, 64) is None
        with model.register_forward_hook(lambda *args: None):
            assert _packed_order(model, codes, 2, 1024, 1 << 23) is None
        (ordered, _, sign), _ = required(_packed_order(model, codes, 2, 1024, 1 << 23))
        assert sign is not None
        assert len(ordered) < len(codes) and (sign < 0).any()
        model.execution = "torch"
        expected = model.amplitude(x)
        model.execution = "auto"
        cache = AmplitudeCache(space, 1 << 20)
        for ids in (torch.arange(len(x), device=x.device), torch.randperm(len(x), device=x.device)):
            states = codes[ids]
            logs, inverse = _evaluate_packed(model, states[:10], states[10:], 8, 2, 1024, cache)
            actual = logs[inverse].exp()
            torch.testing.assert_close(actual.real, expected[ids], atol=1e-12, rtol=1e-10)
            torch.testing.assert_close(
                actual.imag, torch.zeros_like(actual.imag), atol=1e-12, rtol=0
            )
        assert cache.hits == len(codes)


@pytest.mark.distributed
@torch.no_grad()
def test_shared_spin_inputs_are_batch_and_convention_local(distributed_device, monkeypatch):
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires a supported NVIDIA device")
    pytest.importorskip("triton")
    space = _sz(9, 10, 0)
    torch.manual_seed(714)
    states = [
        SpinAdaptedNNBF(
            space,
            two_s=s,
            hidden_sizes=(16,),
            n_orbital_sets=2,
            representation=rep,
            decomposition="real_interpolation",
        ).to(device)
        for s, rep in ((0, "hole"), (0, "hole"), (2, "hole"), (0, "electron"))
    ]
    family = StateCollection(states)
    x = space.index.unrank(torch.arange(1063, device=device))
    original, calls = SpinAdaptedNNBF._prepare_rows, []

    def count(self, batch, *args):
        calls.append(self)
        return original(self, batch, *args)

    monkeypatch.setattr(SpinAdaptedNNBF, "_prepare_rows", count)
    for batch in (x, x.flip(0)):
        expected = torch.stack([state(batch) for state in states], 1)
        calls.clear()
        torch.testing.assert_close(family(batch), expected, rtol=0, atol=0)
        assert calls == [states[0], *states[2:]]
        calls.clear()
        with states[1].register_forward_hook(output_hook(lambda out: out + 0.5)):
            expected[:, 1] += 0.5
            torch.testing.assert_close(family(batch), expected, rtol=0, atol=0)
            assert calls == states


@pytest.mark.distributed
@torch.no_grad()
def test_static_sampler_rows_replay_with_default_scale(distributed_device):
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    space = _sz(11, 14, 0)
    torch.manual_seed(914)
    heads = [
        SpinAdaptedNNBF(
            space, two_s=0, hidden_sizes=(16,), n_orbital_sets=2, decomposition="singlet_quadrature"
        ).to(device)
        for _ in range(2)
    ]
    family = StateCollection(heads)
    x = space.index.unrank(torch.arange(129, device=device))
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            family.amplitude(x)
            heads[0].amplitude(x, log_scale=0.5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = family.amplitude(x)
            scaled = heads[0].amplitude(x, log_scale=0.5)
    torch.cuda.current_stream(device).wait_stream(stream)
    x.copy_(x.flip(0))
    graph.replay()
    expected = family.amplitude(x, log_scale=x.new_zeros((), dtype=torch.float64))
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(scaled, expected[:, 0] * np.exp(-0.5), atol=1e-14, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_spin_row_scan_preserves_original_fermionic_basis():
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models.occupations import spin_rows, spin_words

    for sites in (5, 16, 17, 32, 64):
        for ms, spin in ((0, 0), (0, 2), (2, 2)):
            x = torch.nn.functional.pad(_sector(_sz(5, 4, ms)), (sites - 5, 0))
            for holes in (False, True):
                rows = 3 - x if holes else x
                space = _sz(sites, 2 * sites - 4 if holes else 4, -ms if holes else ms)
                model = SpinAdaptedNNBF(space, two_s=spin, hidden_sizes=(8,)).cuda()
                batch = rows.cuda().T.contiguous().T
                expected = model._encode_rows(batch, False)
                charge, modes, phase = spin_rows(batch, 4, holes, ms == 0, spin // 2)
                torch.testing.assert_close((charge, modes), expected[:2], rtol=0, atol=0)
                sign = torch.ones_like(phase) if expected[2] is None else expected[2]
                torch.testing.assert_close(phase, sign, rtol=0, atol=0)
                if sites <= 32 and torch.cuda.get_device_capability(batch.device) in {
                    (7, 0),
                    (8, 9),
                }:
                    keys, rows, p = spin_words(batch, 4, holes, ms == 0, spin // 2)
                    offsets = 2 * torch.arange(sites, device=batch.device)
                    assert expected[0] is not None
                    packed = (expected[0] << offsets).sum(1).to(keys.dtype)
                    torch.testing.assert_close(
                        (keys, rows, p), (packed, modes, sign), rtol=0, atol=0
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sites", [7, 37])
def test_frozen_charge_reuse_preserves_spin_and_row_scales(sites):
    pytest.importorskip("triton")
    torch.manual_seed(19)
    space = _sz(sites, 3, 1)
    configs = torch.nn.functional.pad(_sector(_sz(7, 3, 1)), (sites - 7, 0))
    configs = configs.repeat((11, 1)).cuda()
    scales = torch.linspace(-0.5, 0.5, len(configs), device=configs.device, dtype=torch.float64)
    for sets in (1, 3):
        model = SpinAdaptedNNBF(space, two_s=1, n_orbital_sets=sets, device=configs.device)
        backbone = model.backbone
        assert backbone is not None
        counts = []
        hook = backbone.register_forward_pre_hook(lambda _, inputs: counts.append(len(inputs[0])))
        with torch.no_grad():
            actual = model.amplitude(configs, log_scale=scales)
            reused = sum(counts)
            counts.clear()
            object.__setattr__(backbone, "rowwise_occupations", False)
            expected = model.amplitude(configs, log_scale=scales)
        hook.remove()
        assert reused < sum(counts) == len(configs)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-10)


def _spin_tensor(plan):
    slots = plan.tree.slots
    beta = (slots - plan.two_sz) // 2
    strings = []
    for positions in combinations(range(slots), beta):
        strings.append(tuple(int(j in positions) for j in range(slots)))
    factor = plan.factors.numpy()
    result = [
        plan.coefficients.numpy() @ factor[:, range(slots), string].prod(1) for string in strings
    ]
    return dict(zip(strings, result, strict=True))


def _fermionic_step(bits, mode, create):
    if bool(bits & (1 << mode)) == create:
        return None
    sign = (-1) ** ((bits & ((1 << mode) - 1)).bit_count())
    return bits ^ (1 << mode), sign


def _ladder(x, sites, up):
    result = {}
    for orbital in sites:
        alpha, beta = 2 * orbital, 2 * orbital + 1
        annihilate, create = (beta, alpha) if up else (alpha, beta)
        first = _fermionic_step(x, annihilate, False)
        if first is not None:
            second = _fermionic_step(first[0], create, True)
            if second is not None:
                result[second[0]] = first[1] * second[1]
    return result


def _spin_square(x, sites):
    bits = [sum(n << (2 * j) for j, n in enumerate(row)) for row in x.tolist()]
    position = {row: i for i, row in enumerate(bits)}
    mat = np.zeros((len(x), len(x)))
    for i, (row, value) in enumerate(zip(x.tolist(), bits, strict=True)):
        mz = sum((n & 1) - (n >> 1) for j, n in enumerate(row) if j in sites) / 2
        mat[i, i] = mz**2
        for up in (True, False):
            for mid, a in _ladder(value, sites, up).items():
                for out, b in _ladder(mid, sites, not up).items():
                    mat[position[out], i] += 0.5 * a * b
    return mat


def _spin_residual(x, value, two_s):
    value = value.detach().cpu().numpy()
    operator = _spin_square(x.cpu(), range(x.shape[1]))
    return np.linalg.norm(
        operator @ value - (two_s / 2) * (two_s / 2 + 1) * value
    ) / np.linalg.norm(value)


class _Spatial(nn.Module):
    def __init__(self, sites, columns, complex_output=False):
        super().__init__()
        self.real = nn.Parameter(torch.randn(sites, columns, dtype=torch.float64))
        self.imag = nn.Parameter(torch.randn_like(self.real)) if complex_output else None

    def forward(self, x):
        values = self.real if self.imag is None else torch.complex(self.real, self.imag)
        return values * (1 + 0.1 * x[..., None])


def test_fourier_reconstructs_singlet_and_intermediate_spin():
    singlet = prepare_spin_expansion(2, two_s=0, two_sz=0)
    small = _spin_tensor(singlet)
    np.testing.assert_allclose([small[0, 1], small[1, 0]], np.array([1, -1]) / np.sqrt(2))
    left = Couple(Spin(1), Spin(1), 0)
    tree = Couple(left, Spin(2), 2)
    plan = prepare_spin_expansion(4, two_s=2, two_sz=0, spin_tree=tree)
    dense = _spin_tensor(plan)
    x = torch.tensor([tuple(1 + s for s in string) for string in dense])
    value = np.array(list(dense.values()))
    np.testing.assert_allclose(np.linalg.norm(value), 1, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(4)) @ value, 2 * value, atol=1e-14)
    np.testing.assert_allclose(_spin_square(x, range(2)) @ value, 0, atol=1e-14)
    for slots, terms in ((12, 7), (50, 26)):
        assert len(prepare_spin_expansion(slots, two_s=0, two_sz=0).coefficients) == terms
    with pytest.raises(MemoryError, match="exact Fourier"):
        prepare_spin_expansion(50, two_s=0, two_sz=0, max_spin_terms=25)
    with pytest.raises(ValueError, match="triangle"):
        Couple(Spin(1), Spin(1), 4)


def test_projected_cp_rechecks_objective_for_a_nondefault_tree():
    tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(1), 1)
    options = {"two_s": 1, "two_sz": -1, "spin_tree": tree}
    plan = prepare_spin_expansion(
        3, **options, decomposition="projected_cp", spin_rank=2, spin_tol=1e-12
    )
    exact = _spin_tensor(prepare_spin_expansion(3, **options))
    fitted = _spin_tensor(plan)
    dense_loss = sum(abs(exact[k] - fitted[k]) ** 2 for k in exact)
    assert dense_loss <= 1e-12
    space = _sz(4, 3, -1)
    model = SpinAdaptedNNBF(
        space, **options, decomposition="projected_cp", spin_expansion=plan, spin_tol=1e-12
    )
    assert model.spin_loss == pytest.approx(dense_loss, abs=1e-15)
    assert model.n_spin_terms == 2
    x = _sector(space)
    assert _spin_residual(x, model.amplitude(x), 1) < 1e-5
    corrupted = SpinExpansion(tree, -1, plan.factors, plan.coefficients * 0)
    with pytest.raises(ValueError, match="projected CP loss"):
        SpinAdaptedNNBF(space, two_s=1, decomposition="projected_cp", spin_expansion=corrupted)
    with pytest.raises(ValueError, match="did not reach"):
        prepare_spin_expansion(6, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=1)
    # A minimal-spin pair of unequal blocks, largest on the right, also has
    # a beta-integral product expansion. Compare it with the independent DFT.
    two_blocks = Couple(Spin(2), Spin(3), 1)
    reference = _spin_tensor(prepare_spin_expansion(5, two_s=1, two_sz=-1, spin_tree=two_blocks))
    quadrature = prepare_spin_expansion(
        5, two_s=1, two_sz=-1, spin_tree=two_blocks, decomposition="projected_cp", spin_rank=2
    )
    np.testing.assert_allclose(
        list(_spin_tensor(quadrature).values()), list(reference.values()), atol=1e-14, rtol=0
    )


def test_exact_spin_square_for_arbitrary_spatial_backbones():
    torch.manual_seed(103)
    custom_tree = Couple(Couple(Spin(1), Spin(1), 0), Spin(2), 2)
    for sites, particles, two_s, two_sz, core, tree in (
        (4, 4, 2, 0, 0, custom_tree),
        (4, 3, 3, -1, 0, None),
        (4, 4, 0, 0, 1, None),
        (4, 3, 1, 1, 1, None),
    ):
        space = _sz(sites, particles, two_sz)
        x = _sector(space)
        for complex_output in (False, True):
            backbone = _Spatial(sites, particles - core, complex_output)
            model = SpinAdaptedNNBF(
                space, two_s=two_s, backbone=backbone, spin_tree=tree, n_core_pairs=core
            )
            value = model.amplitude(x)
            torch.testing.assert_close(
                model(x).exp(), value.to(torch.complex128), atol=1e-12, rtol=1e-12
            )
            assert _spin_residual(x, value, two_s) <= 1e-10
            assert model(x[:0]).shape == (0,)
            assert model.spin_loss < 1e-26


def test_hole_phase_and_spin_in_original_fock_basis():
    torch.manual_seed(54)
    sites = 4
    space = _sz(sites, 5, -1)
    x = _sector(space)
    backbone = _Spatial(sites, 3, complex_output=True)
    model = SpinAdaptedNNBF(space, two_s=1, backbone=backbone, determinant_chunk_size=1)
    complement = SpinAdaptedNNBF(_sz(sites, 3, 1), two_s=1, backbone=backbone)
    assert (model.representation, model.n_effective_electrons, model.two_sz_effective) == (
        "hole",
        3,
        1,
    )
    signs = []
    for holes in (3 - x).tolist():
        filled, sign = (1 << (2 * sites)) - 1, 1
        for p in reversed(range(2 * sites)):
            if holes[p // 2] & (1 << (p % 2)):
                filled_result = _fermionic_step(filled, p, False)
                assert filled_result is not None
                filled, parity = filled_result
                sign *= parity
        signs.append(sign)
    expect = torch.as_tensor(signs) * complement.amplitude(3 - x)
    torch.testing.assert_close(model.amplitude(x), expect, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(model(x).exp(), expect, atol=1e-12, rtol=1e-12)
    assert _spin_residual(x, expect, 1) < 1e-10


def test_sa_transforms_and_adjoint_match_finite_differences():
    torch.manual_seed(11)
    space = _sz(4, 3, 1)
    x = _sector(space)[:5]
    model = SpinAdaptedNNBF(
        space,
        two_s=1,
        backbone=_Spatial(4, 3, complex_output=True),
        determinant_chunk_size=1,
        execution="torch",
    )
    params = dict(model.named_parameters())
    direction = {key: torch.randn_like(p) for key, p in params.items()}
    deriv = LogDerivatives(model, x, chunk_size=2)
    vector = flatten(direction.values())
    differential = deriv.jvp(vector)

    def call(p, row):
        return torch.view_as_real(functional_call(model, p, (row[None],))[0])

    jacobian = vmap(jacrev(call), in_dims=(None, 0))(params, x)
    compiled = torch.stack([(jacobian[k] * direction[k]).flatten(2).sum(2) for k in params]).sum(0)
    torch.testing.assert_close(differential, torch.view_as_complex(compiled.contiguous()))
    eps = 1e-6
    hi = functional_call(model, {k: p + eps * direction[k] for k, p in params.items()}, (x,))
    lo = functional_call(model, {k: p - eps * direction[k] for k, p in params.items()}, (x,))
    torch.testing.assert_close(differential, (hi - lo) / (2 * eps), atol=1e-8, rtol=1e-8)
    test = torch.randn_like(differential)
    torch.testing.assert_close(
        torch.vdot(test, differential).real, flatten(deriv.adjoint(test)) @ vector
    )


def test_spatial_factors_match_independent_log_derivatives():
    torch.manual_seed(904)
    space = _sz(4, 4, 0)
    x = _sector(space)[[1, 2, 3, 2, 7]]

    class Encode(nn.Module):
        def forward(self, occupations):
            return 2 * (occupations.double() - 1)

    centered = nn.Sequential(
        Encode(),
        nn.Sequential(
            nn.Linear(4, 5, dtype=torch.float64, bias=False),
            nn.SiLU(),
            nn.Linear(5, 32, dtype=torch.float64),
            nn.Unflatten(-1, (2, 4, 4)),
        ),
    )
    object.__setattr__(centered, "real_orbitals", True)
    object.__setattr__(centered, "rowwise_occupations", True)
    for backbone in (None, centered):
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            backbone=backbone,
            hidden_sizes=(5,),
            n_orbital_sets=2,
            determinant_chunk_size=1,
        )
        layout = model.log_derivative_factors()
        assert layout is not None
        deriv = LogDerivatives(model, x, chunk_size=3)
        blocks = deriv.factors(layout, retain_products=False)
        assert blocks is not None
        columns = []
        for a, delta, bias in blocks:
            if a.shape[1]:
                columns.append((delta[:, :, None] * a[:, None, :]).flatten(1))
            if bias:
                columns.append(delta)
        expected = torch.stack(
            [
                flatten(torch.autograd.grad(model(row[None]).real.sum(), tuple(model.parameters())))
                for row in x
            ]
        )
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(torch.cat(columns, dim=1), expected, rtol=2e-11, atol=2e-11)
        weights = torch.arange(1, len(x) + 1, dtype=torch.float64)
        weights /= weights.sum()
        energy = torch.linspace(-1, 1, len(x), dtype=torch.float64)
        estimate = MonteCarloEstimate(SampleBatch(x), energy, weights, weights @ energy)
        solved = MinSR(0.1)._direction_with_force(
            model, estimate, chunk_size=3, parallel=SampleParallel()
        )
        assert solved is not None
        jac = expected - weights @ expected
        force = 2 * jac.T @ (weights * (energy - weights @ energy))
        metric = jac.T @ (weights[:, None] * jac)
        metric.diagonal().add_(0.1)
        torch.testing.assert_close(solved[1], force, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            solved[0].direction, torch.linalg.solve(metric, force), atol=1e-9, rtol=1e-9
        )
        assert model.backbone is not None
        with model.backbone.register_forward_hook(lambda *args: None):
            assert model.log_derivative_factors() is None
        next(model.parameters()).requires_grad_(False)
        assert model.log_derivative_factors() is None


def test_batched_cofactors_keep_rank_deficient_derivatives():
    from nqs_torch.models._ops._determinant import _cofactors, _svd_cofactors

    generator = torch.Generator().manual_seed(72)
    for dtype in (torch.float64, torch.complex128):
        matrix = torch.randn((4, 2, 8, 8), dtype=dtype, generator=generator)
        matrix[1, 0, 0] = matrix[1, 0, 1]  # Rank seven: some cofactors are nonzero.
        matrix[2, 1, :2] = 0  # Rank six: all cofactors are zero.
        weight = torch.tensor((0.6, -0.3), dtype=dtype)
        scale = torch.tensor((1.3, -0.4, 0.0, 2.5), dtype=torch.float64)

        def cofactor(rows, log_scale):
            return _cofactors(rows, weight, log_scale)

        rows = np.arange(8)
        expected = np.empty(matrix.shape, dtype=matrix.numpy().dtype)
        for i in rows:
            for j in rows:
                minor = matrix.numpy()[..., rows != i, :][..., rows != j]
                expected[..., i, j] = (-1) ** (i + j) * np.linalg.det(minor)
        expected *= (weight[None, :] * (-scale[:, None]).exp()).numpy()[..., None, None]
        actual = vmap(cofactor)(matrix, scale)
        torch.testing.assert_close(actual, torch.from_numpy(expected), atol=1e-10, rtol=1e-10)
        nested = vmap(vmap(cofactor))(matrix.reshape(2, 2, 2, 8, 8), scale.reshape(2, 2))
        torch.testing.assert_close(nested.flatten(0, 1), actual, atol=1e-10, rtol=1e-10)

        # Reverse-over-vmap must still differentiate the cofactor expression.
        def contracted(operation, x):
            return vmap(lambda a, s: operation(a, weight, s))(x, scale).real.sum()

        regular = matrix[[0, 3]]
        scale = scale[[0, 3]]
        autodiff = jacrev(lambda x: contracted(_cofactors, x))
        reference = jacrev(lambda x: contracted(_svd_cofactors, x))
        if dtype == torch.float64:
            torch.testing.assert_close(autodiff(regular), reference(regular), atol=1e-9, rtol=1e-9)


def test_sa_minsr_and_hdf5_restart_without_fitting(tmp_path, monkeypatch):
    torch.manual_seed(5)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(2, target=driver.Q(2, 0))
    H = driver.get_qc_hamiltonian(h1e=np.array([[0.0, -1.0], [-1.0, 0.0]]), g2e=np.zeros((2,) * 4))
    plan = prepare_spin_expansion(2, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=2)

    def vmc(expansion):
        model = SpinAdaptedNNBF(
            H.space,
            two_s=0,
            hidden_sizes=(2,),
            decomposition="projected_cp",
            spin_expansion=expansion,
        )
        sampler = MetropolisSampler(H.space, n_chains=4, n_discard=2)
        state = MCState(model, sampler, n_samples=16, seed=1)
        return VMC(
            H,
            state=state,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            preconditioner=MinSR(diag_shift=0.01),
        )

    original = vmc(plan)
    residual = original.step().solver_residual
    assert residual is not None and residual < 1e-8
    path = tmp_path / "sa.chk"
    save_checkpoint(original, path, fingerprint=plan.fingerprint)
    monkeypatch.setattr(
        "nqs_torch.models.spin.projected_cp", lambda *args: pytest.fail("unexpected refit")
    )
    restored = vmc(SpinExpansion.from_state_dict(load_model_state(path)))
    load_checkpoint(restored, path, fingerprint=plan.fingerprint)
    assert restored.iteration == 1
    assert restored.step().energy == original.step().energy
    x = _sector(H.space)
    torch.testing.assert_close(restored.state.model(x), original.state.model(x))


def test_sa_rejects_incompatible_spin_charges_and_plans():
    space = _sz(2, 2, 0)
    with pytest.raises(ValueError, match="two_sz"):
        SpinAdaptedNNBF(space, two_s=0, two_sz=2)
    unequal = Space(
        [
            (Q(0, 0, 0), Q(1, 1, 1), Q(1, -1, 0), Q(2, 0, 1)),
            (Q(0, 0, 0), Q(1, 1, 0), Q(1, -1, 0), Q(2, 0, 0)),
        ],
        target=Q(2, 0, 0),
    )
    with pytest.raises(ValueError, match="invariant"):
        SpinAdaptedNNBF(unequal, two_s=0)
    real_plan = prepare_spin_expansion(2, two_s=0, two_sz=0)
    fake = SpinExpansion(
        real_plan.tree, 0, real_plan.factors, real_plan.coefficients * 0, "fourier"
    )
    with pytest.raises(ValueError, match="canonical"):
        SpinAdaptedNNBF(space, two_s=0, spin_expansion=fake)
    singlet = SpinAdaptedNNBF(space, two_s=0)
    triplet = SpinAdaptedNNBF(space, two_s=2)
    with pytest.raises(ValueError, match="metadata"):
        singlet.load_state_dict(triplet.state_dict())
    state = singlet.state_dict()
    state["_spin_weights"] = -state["_spin_weights"]
    with pytest.raises(ValueError, match="fingerprint"):
        singlet.load_state_dict(state)


@pytest.mark.gpu
@torch.no_grad()
def test_spin_product_matches_strided_orbitals_and_spin_tables():
    from nqs_torch._dispatch import use_nvidia_triton

    if not torch.cuda.is_available() or not use_nvidia_triton(torch.device("cuda")):
        pytest.skip("requires NVIDIA Triton")
    from nqs_torch._kernels.triton.models.spin_product import spin_product

    gen = torch.Generator(device="cuda").manual_seed(591)
    for order in (8, 11, 16):
        rows = torch.randn(17, 5, order, order, dtype=torch.float64, device="cuda", generator=gen)[
            :, 1::2
        ].mT
        spins = torch.randint(2, (order, len(rows)), device="cuda", generator=gen).T
        factors = torch.randn(5, order, 2, dtype=torch.float64, device="cuda", generator=gen)[1:].mT
        expected = torch.stack([factor[spins] for factor in factors], dim=1)
        product = (rows[:, :, None] * expected[:, None]).flatten(1, 2)
        actual = spin_product(rows, spins, factors)
        assert actual.is_contiguous() and torch.equal(actual, product)


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("sets", [1, 2])
def test_disposable_real_spin_tiles_preserve_nodes_and_inputs(monkeypatch, sets):
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    from nqs_torch.models._ops import _determinant, _spin_slater

    consumed = []
    consume = _determinant._consume_real_tile

    def observe(tile):
        consumed.append(tile.shape)
        return consume(tile)

    monkeypatch.setattr(_determinant, "_consume_real_tile", observe)
    generator = torch.Generator().manual_seed(397)
    batch, terms = 1024 // sets + 1, 4
    for order in (8, 11, 16):
        spatial = torch.randn(batch, sets, order, order, dtype=torch.float64, generator=generator)
        spatial[:, :, range(order), range(order)] += order
        spatial[0, :, 0] = 0
        spatial[1, :, [0, 1]] = spatial[1, :, [1, 0]]
        factors = torch.ones(terms, 2, order, dtype=torch.float64)
        factors[:, 1] *= 0.5
        spins = torch.arange(order).expand(batch, -1) % 2
        weights = torch.tensor([1, -0.5, 0.25, 0.25], dtype=torch.float64)
        inputs = (spatial, spins, factors, weights)
        gpu = [t.cuda() for t in inputs]
        result = _spin_slater.spin_slater(
            gpu[0].squeeze(1),
            gpu[1],
            gpu[2],
            gpu[3],
            None,
            terms,
            "auto",
            False,
            None,
            batch * sets * terms,
        )
        for a, b in zip(gpu, inputs, strict=True):
            assert torch.equal(a.cpu(), b)
        # Every term scales the same rows by 1/2. The signed weights sum to 1.
        expected = np.linalg.det(spatial.numpy()).sum(axis=1) * 0.5 ** (order // 2)
        assert result[0].real.isneginf() and result[0].imag == 0
        np.testing.assert_allclose(result.cpu().exp().numpy(), expected, atol=0, rtol=2e-12)
    target = (7, 0) if sets == 1 else (8, 9)
    assert len(consumed) == (3 if torch.cuda.get_device_capability() == target else 0)


@pytest.mark.gpu
def test_cuda_spin_adapted_auto_matches_portable(monkeypatch, native_namespace):
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    torch.manual_seed(40)
    space = _sz(6, 5, 1)
    all_x = _sector(space)
    x = all_x[:14]
    from nqs_torch import linalg

    selected = []
    dispatch = linalg.use_warp_slogdet

    def observe(matrix):
        use_warp = dispatch(matrix)
        selected.append(use_warp)
        return use_warp

    monkeypatch.setattr(linalg, "use_warp_slogdet", observe)
    for complex_output in (False, True):
        model = SpinAdaptedNNBF(space, two_s=1, backbone=_Spatial(6, 5, complex_output))
        want = model.amplitude(x)
        gradient = torch.autograd.grad(want.real.sum(), tuple(model.parameters()))
        model.to("cuda")
        with torch.no_grad():
            auto = model(all_x.cuda())
        model.execution = "torch"
        torch.testing.assert_close(model(all_x.cuda()).exp(), auto.exp(), atol=1e-11, rtol=1e-11)
        value = model.amplitude(x.cuda())
        torch.testing.assert_close(value.cpu(), want, atol=1e-12, rtol=1e-12)
        actual = torch.autograd.grad(value.real.sum(), tuple(model.parameters()))
        torch.testing.assert_close(tuple(g.cpu() for g in actual), gradient, atol=1e-11, rtol=1e-11)
    if native_namespace and torch.cuda.get_device_capability() == (7, 0):
        assert selected and all(selected)


@pytest.mark.gpu
@torch.no_grad()
def test_volta_spin_inference_uses_the_warp_workspace(monkeypatch, native_namespace):
    if native_namespace is None or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires the Volta native operators")
    space = _sz(20, 34, 0)
    plan = prepare_spin_expansion(2, two_s=0, two_sz=0, decomposition="projected_cp", spin_rank=2)
    x = space.random_states(40, generator=torch.Generator().manual_seed(831)).cuda()
    for complex_output in (False, True):
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            n_core_pairs=16,
            representation="electron",
            decomposition="projected_cp",
            spin_expansion=plan,
            backbone=_Spatial(20, 18, complex_output),
            memory_budget_bytes=8 << 20,
        ).cuda()
        original = model._tile_sizes(len(x))[0]
        with monkeypatch.context() as patch:
            from nqs_torch.models._ops import _spin_slater

            rows = []
            evaluate = _spin_slater._SpinSum.forward

            def track(spatial, *args):
                rows.append(len(spatial))
                return evaluate(spatial, *args)

            patch.setattr(_spin_slater._SpinSum, "forward", staticmethod(track))
            result = model.amplitude(x, log_scale=-70)
            assert max(rows) == (original if complex_output else len(x))
        model.execution = "torch"
        torch.testing.assert_close(result, model.amplitude(x, log_scale=-70), atol=1e-10, rtol=1e-9)


@pytest.mark.gpu
def test_gpu_real_spin_cofactors_and_custom_hamiltonian(monkeypatch):
    from nqs_torch._backend import has_triton, is_nvidia

    device = torch.device("cuda")
    if (
        not is_nvidia(device)
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in {(7, 0), (8, 9)}
        or not has_triton()
    ):
        pytest.skip("requires qualified NVIDIA hardware and Triton")
    from nqs_torch._kernels.triton.models import cofactors as kernel

    rng = np.random.default_rng(72)
    # Include two singular ranks, a pivot-column swap and a wide FP64 scale range.
    matrices = rng.normal(size=(4, 9, 9))
    matrices[1, :, 0] = matrices[1, :, 2]
    matrices[2, [0, 4]] = 0
    matrices[3] *= np.geomspace(1e-110, 1e110, 9)[:, None]
    weight = np.array([0.4, -0.2, 0.7, 0.9])
    scale = rng.normal(size=4)
    positions = np.arange(9)
    expected = np.empty_like(matrices)
    for i in positions:
        for j in positions:
            minor = matrices[:, positions != i, :][:, :, positions != j]
            sign, logabs = np.linalg.slogdet(minor)
            expected[:, i, j] = (-1) ** (i + j) * sign * weight * np.exp(logabs - scale)
    actual = kernel.cofactors(
        *(torch.as_tensor(x, device=device) for x in (matrices, weight, scale))
    )
    torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected), atol=1e-10, rtol=1e-10)

    # An independent operator and nn.Module backbone can use the normal VMC interfaces.
    class Flip:
        dtype = torch.float64

        def connections(self, states, *, execution="auto"):
            offsets = torch.arange(len(states) + 1, device=device)
            return Connections(
                torch.full((len(states),), 0.75, device=device, dtype=torch.float64),
                offsets,
                states.flip((1,)),
                torch.full((len(states),), -0.5, device=device, dtype=torch.float64),
            )

    torch.manual_seed(39)
    space = _sz(10, 8, 8)
    x = _sector(space)[[0, 12, 26, 37]].to(device)
    exact = prepare_spin_expansion(8, two_s=8, two_sz=8)
    plan = SpinExpansion(
        exact.tree,
        8,
        torch.ones((1, 8, 2), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
    )
    model = SpinAdaptedNNBF(
        space, two_s=8, decomposition="projected_cp", spin_expansion=plan, backbone=_Spatial(10, 8)
    ).to(device)
    calls = []
    launch = kernel.cofactors

    def observe(matrix, weight, scale):
        calls.append(matrix.shape)
        return launch(matrix, weight, scale)

    monkeypatch.setattr(kernel, "cofactors", observe)
    estimator = LocalEnergyEstimator()
    state = MCState(model, None, n_samples=len(x), chunk_size=2)
    estimate = state.estimate(Flip(), estimator=estimator, samples=SampleBatch(x))
    with torch.no_grad():
        expected_energy = 0.75 - 0.5 * model.amplitude(x.flip((1,))) / model.amplitude(x)
    torch.testing.assert_close(estimate.values, expected_energy.to(torch.complex128))
    derivative = LogDerivatives(model, x, chunk_size=2)
    jacobian = derivative.jacobian()
    _, force = state.expectation_gradient(estimate)
    assert any(len(shape) == 4 for shape in calls)
    assert any(len(shape) > 4 for shape in calls)
    model.execution = "torch"
    torch.testing.assert_close(jacobian, derivative.jacobian(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        force, state.expectation_gradient(estimate)[1], atol=1e-10, rtol=1e-10
    )


@pytest.mark.gpu
@torch.no_grad()
def test_large_complex_spin_tile_matches_triangular_reference():
    if not torch.cuda.is_available():
        pytest.skip("requires an allocated CUDA device")
    from nqs_torch.models._ops._spin_slater import spin_slater

    order, batch = 10, 4096
    spatial = torch.eye(order, dtype=torch.float64, device="cuda").expand(batch, order, order)
    spins = torch.arange(batch, device="cuda")[:, None] % 2
    factors = torch.ones((4, 2, order), dtype=torch.complex128, device="cuda")
    factors[:, 1, 0] = factors.new_tensor(1j)
    factors[2, :, -1] = 0
    weights = factors.new_tensor([1, -0.5, 3, 0.25j])
    result = spin_slater(
        spatial, spins.expand(-1, order), factors, weights, 0.0, 4, "auto", False, None, 0
    )
    expected = weights.new_tensor([0.5 + 0.25j, -0.25 + 0.5j])
    torch.testing.assert_close(result, expected[spins[:, 0]], rtol=1e-12, atol=1e-12)


@pytest.mark.distributed
@pytest.mark.parametrize("order", [8, 10, 16])
def test_complex_spin_cofactors_and_nodal_derivatives(distributed_device, order):
    from nqs_torch._backend import has_triton, nvidia_arch

    if nvidia_arch(distributed_device) != (7, 0) or not has_triton():
        pytest.skip("requires Volta and Triton")
    from nqs_torch._kernels.triton.models.cofactors import complex_cofactors
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    gen = torch.Generator(device=device).manual_seed(7)
    a = torch.randn(4, 2, order, order, device=device, dtype=torch.complex128, generator=gen)
    a[1, :, 0] = a[1, :, 1]
    a[2, :, :2] = 0
    a[3, :, 0] *= 1e-11
    w = a.new_tensor([1.3 + 0.4j, -0.1j])
    scale = a.real.new_tensor([1.0, -1.0, 0.0, 2.0])[:, None]
    expected = torch.empty_like(a)
    rows = torch.arange(order, device=device)
    for i in range(order):
        for j in range(order):
            minor = a[..., rows != i, :][..., rows != j]
            expected[..., i, j] = (-1) ** (i + j) * torch.linalg.det(minor) * w * (-scale).exp()
    torch.testing.assert_close(
        complex_cofactors(a, w.expand(4, -1), scale), expected, atol=1e-7, rtol=1e-9
    )
    spins = rows.expand(4, -1) % 2
    factors = torch.randn(2, 2, order, device=device, dtype=a.dtype, generator=gen)

    def evaluate(x, execution):
        return spin_slater(x, spins, factors, w, scale[:, 0], 2, execution, True, None, 0)

    x = a.real.contiguous().requires_grad_()

    def derivatives(mode):
        gradient = torch.autograd.grad(evaluate(x, mode).sum(), x)[0]
        jac = vmap(jacrev(lambda z: evaluate(z, mode).sum()))(torch.stack((x, 2 * x)))
        return gradient, jac

    torch.testing.assert_close(derivatives("auto"), derivatives("torch"), atol=1e-7, rtol=1e-9)


@pytest.mark.distributed
def test_grouped_complex_inference(distributed_device):
    from nqs_torch.models._ops._spin_slater import spin_slater

    gen = torch.Generator(device=distributed_device).manual_seed(926)

    def random(*shape, dtype=torch.float64):
        return torch.randn(*shape, device=distributed_device, dtype=dtype, generator=gen)

    spatial = random(57, 5, 10, 10)
    spins = (random(57, 10) > 0).long()
    factors = random(5, 2, 10, dtype=torch.complex128)
    weights = random(5, dtype=torch.complex128)
    with torch.no_grad():
        for real in (True, False):

            def value(mode, budget):
                return spin_slater(
                    spatial, spins, factors, weights, 0.0, 3, mode, real, None, budget
                )

            expected = value("torch", 0)
            for sets in (1, 2, 5):
                torch.testing.assert_close(
                    value("auto", 57 * 3 * sets), expected, atol=1e-8, rtol=1e-10
                )


@pytest.mark.gpu
@torch.no_grad()
def test_half_warp_spin_pivots(native_namespace):
    if native_namespace is None or not hasattr(native_namespace, "spin_slogdet"):
        pytest.skip("requires the spin_slogdet CUDA operator")
    from nqs_torch.models._ops._spin_slater import spin_slater

    gen = torch.Generator(device="cuda").manual_seed(1437)
    for n in range(8, 17):
        b = 3301
        a = torch.randn(b, n, n, generator=gen, dtype=torch.float64, device="cuda")
        a.diagonal(dim1=1, dim2=2).add_(n)
        a[::2, [0, 1]] = a[::2, [1, 0]]
        a[0, 0] = 0.0
        spins = torch.randint(2, (b, n), generator=gen, device="cuda")
        f = torch.rand(5, 2, n, generator=gen, dtype=a.dtype, device="cuda") + 0.5
        w = a.new_tensor([0.25, -0.01, 0.5, 0.2, 0.125])
        signs, logs = native_namespace.spin_slogdet(a, spins, f)
        matrix = a[:, None] * f[torch.arange(5, device=a.device)[None, :, None], spins[:, None, :]]
        expected = torch.linalg.slogdet(matrix)
        torch.testing.assert_close(signs, expected.sign, atol=0, rtol=0)
        torch.testing.assert_close(logs, expected.logabsdet, atol=1e-11, rtol=1e-12)

        def evaluate(mode):
            return spin_slater(a, spins, f, w, None, 5, mode, False, None, b * 5)

        torch.testing.assert_close(evaluate("auto"), evaluate("torch"), atol=1e-10, rtol=1e-11)
        if n == 16:
            with pytest.raises(RuntimeError):
                native_namespace.spin_slogdet(a, spins[:, :-1].contiguous(), f)


@pytest.mark.distributed
def test_singlet_quadrature(distributed_device):
    from math import comb, sqrt

    dev = distributed_device
    for n in (1, 2, 3, 4, 5, 6, 11, 19):
        plan = prepare_spin_expansion(2 * n, two_s=0, two_sz=0, decomposition="singlet_quadrature")
        assert len(plan.coefficients) == n // 2 + 1
        # One representative string for each beta count of the left block.
        i = torch.arange(2 * n, device=dev)
        b = i[None, :] < torch.arange(n + 1, device=dev)[:, None]
        spin = torch.cat((b[:, :n], ~b[:, :n]), 1)
        values = plan.factors.to(dev)[:, i, spin.long()].prod(-1)
        ref = torch.tensor(
            [(-1) ** k / (sqrt(n + 1) * comb(n, k)) for k in range(n + 1)],
            device=dev,
            dtype=torch.float64,
        )
        torch.testing.assert_close(plan.coefficients.to(dev) @ values, ref, rtol=1e-12, atol=0)
        with pytest.raises(MemoryError):
            prepare_spin_expansion(
                2 * n, memory_budget_bytes=1, two_s=0, two_sz=0, decomposition="singlet_quadrature"
            )
    with pytest.raises(ValueError, match="singlet"):
        prepare_spin_expansion(6, two_s=2, two_sz=0, decomposition="singlet_quadrature")
    torch.manual_seed(159)
    for rep in ("electron", "hole"):
        space = _sz(8, 6 if rep == "electron" else 10, 0)
        a = SpinAdaptedNNBF(
            space, two_s=0, hidden_sizes=(10,), n_orbital_sets=2, representation=rep
        ).to(dev)
        b = SpinAdaptedNNBF(
            space,
            decomposition="singlet_quadrature",
            two_s=0,
            hidden_sizes=(10,),
            n_orbital_sets=2,
            representation=rep,
        ).to(dev)
        assert a.backbone is not None and b.backbone is not None
        b.backbone.load_state_dict(a.backbone.state_dict())
        x = space.index.unrank(torch.arange(121, device=dev))

        def run(m):
            values = m.amplitude(x)
            return values, torch.autograd.grad(values.real.sum(), tuple(m.parameters()))

        torch.testing.assert_close(run(a), run(b), rtol=1e-9, atol=1e-12)
        with torch.no_grad():
            torch.testing.assert_close(a.amplitude(x), b.amplitude(x), rtol=1e-9, atol=1e-12)


@pytest.mark.distributed
def test_marginal_sample_gram(distributed_device, monkeypatch):
    import torch.distributed as dist

    from nqs_torch.gradient._amplitude import ColumnGram
    from nqs_torch.objective import NES, _marginal
    from nqs_torch.optimizer import solve_natural_gradient
    from nqs_torch.sampler import NESMetropolis, TupleBatch
    from nqs_torch.vqs import MultiState
    from nqs_torch.wavefunction import state_columns

    device = distributed_device
    parallel = SampleParallel(dist.group.WORLD)
    space = _sz(3, 2, 0)

    class Potential:
        dtype = torch.float64
        space: Space

        def connections(self, x, *, execution="auto"):
            return Connections(
                x[:, 0].double(), x.new_zeros(len(x) + 1), x[:0], x.new_empty(0, dtype=self.dtype)
            )

    op = Potential()
    op.space = space

    class ExternalFamily(StateCollection):
        enabled = True

    @state_columns.register(ExternalFamily)
    def columns(model):
        return model.states if model.enabled else None

    torch.manual_seed(23)
    for k in (2, 3):
        heads = [
            SpinAdaptedNNBF(
                space,
                two_s=0,
                hidden_sizes=(4 + i,),
                n_orbital_sets=2,
                decomposition="singlet_quadrature",
            ).to(device)
            for i in range(k)
        ]
        family = StateCollection(heads) if k == 2 else ExternalFamily(heads)
        state = MultiState(
            space,
            model=family,
            sampling=NESMetropolis(mode="born"),
            n_samples=80,
            parallel=parallel,
            chunk_size=8,
        )
        x = space.index.unrank(torch.arange(9, device=device))
        combos = torch.combinations(torch.arange(len(x), device=device), r=k)
        masses = torch.linalg.det(family.amplitude(x).detach()[combos]).square()
        take = (masses > masses.max() * 1e-20).nonzero().flatten()
        take = take[parallel.rank :: parallel.size]
        state.set_fixed_batch(TupleBatch(x[combos[take]], masses[take].log(), weights=masses[take]))
        obj = NES(born_estimator="marginal", energy_reduction="mean")
        ev = obj.evaluate(op, state, need_tangent=True)
        t = ev.tangent
        assert t is not None and t.replicated_gram_fn is not None
        prepare = getattr(t.replicated_gram_fn, "prepare")
        xlocal = t.design_matrix()
        counts = parallel.row_counts(len(xlocal), device)
        width = xlocal.shape[1]
        design = parallel.gather_vector(xlocal.flatten(), [c * width for c in counts]).reshape(
            -1, width
        )
        assert t.replicated_gram_fn(counts, 1) is None
        monkeypatch.setattr(_marginal, "use_column_gram", lambda *a: k == 3)
        g = t.replicated_gram_fn(counts, 1 << 28)
        torch.testing.assert_close(g, design @ design.T, atol=1e-10, rtol=1e-10)
        gram, lift = prepare(counts, 1 << 28)
        assert isinstance(gram, ColumnGram) == (k == 3)
        if k == 3:
            dense_bytes = 24 * sum(counts) ** 2
            blocks_bytes = 8 * k * (sum(counts) // k) ** 2
            limited = prepare(counts, dense_bytes + blocks_bytes - 1)
            assert limited is None or isinstance(limited[0], torch.Tensor)
        v = torch.linspace(-1, 2, sum(counts), dtype=torch.float64, device=device)
        torch.testing.assert_close(lift(v), design.T @ v, atol=1e-10, rtol=1e-10)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: parallel.rank == 0)
            assert prepare(counts, 1 << 28)[1] is None
        if isinstance(family, ExternalFamily):
            with monkeypatch.context() as patch:
                patch.setattr(family, "enabled", parallel.rank != 0)
                assert prepare(counts, 1 << 28) is None
        ref = torch.linalg.solve(
            design.T @ design + 0.02 * torch.eye(width, dtype=torch.float64, device=device),
            ev.force,
        )
        monkeypatch.setattr(t, "design_matrix", lambda: pytest.fail("full Jacobian materialized"))
        monkeypatch.setattr(t, "adjoint_euclidean", lambda _: pytest.fail("redundant VJP"))
        for solver in ("cholesky", "auto"):
            sol = solve_natural_gradient(
                MinSR(diag_shift=0.02, solver=solver, verify_blocked_residual=True),
                force=ev.force,
                target=ev.target,
                tangent=t,
                parallel=parallel,
            )
            torch.testing.assert_close(sol.direction, ref, atol=1e-9, rtol=1e-9)

        if device.type == "cuda":
            from nqs_torch.objective import _nes_subspace

            class ExternalModule(torch.nn.Module):
                real_amplitudes = amplitude_supports_matrix_scale = True
                n_states = k

                def __init__(self, family):
                    super().__init__()
                    self.family = family

                def forward(self, x):
                    return self.family(x)

                def amplitude(self, x, *, log_scale):
                    return self.family.amplitude(x, log_scale=log_scale)

            @state_columns.register(ExternalModule)
            def independent(model):
                return state_columns(model.family)

            single = MultiState(
                space,
                model=ExternalModule(family) if k == 3 else family,
                sampling=NESMetropolis(mode="born"),
                n_samples=80,
                parallel=parallel,
                chunk_size=512,
            )
            single.set_fixed_batch(ev.measure)
            limited = MinSR(diag_shift=0.02, memory_budget_bytes=2 << 20)
            tight = required(
                single.plan_memory(op, objective=obj, preconditioner=limited, need_tangent=True)
            )
            assert isinstance(limited.memory_budget_bytes, int)
            assert tight["factor_workspace_bytes"] <= limited.memory_budget_bytes
            solver = MinSR(diag_shift=0.02)
            plan = single.plan_memory(op, objective=obj, preconditioner=solver, need_tangent=True)
            assert plan is not None
            assert 0 < plan["factor_workspace_bytes"] <= plan["local_solver_budget_bytes"]
            with monkeypatch.context() as patch:
                patch.setattr(
                    _nes_subspace,
                    "parameter_vjp_from_output",
                    lambda *args: pytest.fail("redundant VJP"),
                )
                shared = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(shared.force, ev.force, atol=1e-10, rtol=1e-10)
                factors = _marginal.amplitude_derivative_factors

                def no_recompute(model):
                    return required(factors(model))._replace(
                        evaluate=lambda *a, **kw: pytest.fail("repacked")
                    )

                patch.setattr(_marginal, "amplitude_derivative_factors", no_recompute)
                fast = solve_natural_gradient(
                    solver,
                    force=shared.force,
                    target=shared.target,
                    tangent=shared.tangent,
                    parallel=parallel,
                )
                torch.testing.assert_close(fast.direction, ref, atol=1e-9, rtol=1e-9)
            plan["factor_workspace_bytes"] = 1
            with monkeypatch.context() as patch:
                patch.setattr(_marginal, "amplitude_derivative_factors", no_recompute)
                slow = obj.evaluate(op, single, need_tangent=True)
                torch.testing.assert_close(slow.force, ev.force, atol=1e-10, rtol=1e-10)


@pytest.mark.distributed
@torch.no_grad()
def test_fused_orbital_sets(distributed_device):
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    gen = torch.Generator(device=device).manual_seed(643)
    b, n = 2077, 9
    a = torch.randn(b, 5, n, n, device=device, dtype=torch.float64, generator=gen)
    a.diagonal(dim1=-2, dim2=-1).add_(n)
    a[::2, 1, [0, 1]] = a[::2, 1, [1, 0]]
    a[0, :, 0] = 0
    spins = torch.randint(2, (b, n), device=device, generator=gen)
    factors = torch.rand(5, 2, n, dtype=a.dtype, device=device, generator=gen) + 0.5
    weights = a.new_tensor([0.25, -0.23, 0.50, 0.2, 0.125])
    # Three sets fit at once, leaving a noncontiguous tail. The last term is alone.
    got = spin_slater(a, spins, factors, weights, 19.0, 4, "auto", False, None, b * 4 * 3)
    spin = factors[torch.arange(len(factors), device=device)[None, :, None], spins[:, None]]
    det = torch.linalg.det(a[:, :, None] * spin[:, None])
    expected = (det @ weights).sum(1) * a.new_tensor(-19.0).exp()
    torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.gpu
def test_indexed_spin_pivot_quotients(native_namespace):
    from fractions import Fraction

    if native_namespace is None or not hasattr(native_namespace, "indexed_spin_slogdet"):
        pytest.skip("requires indexed spin inference")
    # The next pivot subtracts the rounded quotient from an independently rounded
    # rational. An error of one ulp changes a zero pivot to a nonzero one.
    values = (2.0**-400, 1.0, 1.0 + 2.0**-52, 1.5, 2.0 - 2.0**-52, 2.0**400)
    blocks = []
    for i, d in enumerate(values):
        for x in values[: i + 1]:
            for sign in (-1, 1):
                q = float(Fraction(sign * x) / Fraction(d))
                blocks.append([[d, sign * x], [1.0, q]])
                blocks.append([[sign * x, -d], [q, -1.0]])
    a = torch.eye(8, device="cuda", dtype=torch.float64).repeat(len(blocks), 1, 1, 1)
    a[:, 0, :2, :2] = a.new_tensor(blocks)
    factors = a.new_ones(1, 2, 8)
    for count in (len(a) + 1, 3071, 3072, 3073, 12287, 12288, 12289):
        src = torch.arange(count, device=a.device) % len(a)
        modes = (2 * torch.arange(8, device=a.device)).repeat(count, 1)
        signs, logs = native_namespace.indexed_spin_slogdet(a, modes, factors, src)
        assert (signs == 0).all() and logs.isneginf().all()


@pytest.mark.gpu
@torch.no_grad()
def test_indexed_spin_tiles(native_namespace):
    from nqs_torch.models._ops._spin_slater import indexed_spin_slater

    if native_namespace is None or not hasattr(native_namespace, "indexed_spin_slogdet"):
        pytest.skip("requires indexed spin inference")
    op = native_namespace.indexed_spin_slogdet
    gen = torch.Generator(device="cuda").manual_seed(284)
    for n in (8, 9, 10, 11, 12, 16):
        a = torch.randn(13, 3, n + 3, n, generator=gen, dtype=torch.float64, device="cuda")
        a[:, :, :n].diagonal(dim1=-2, dim2=-1).add_(n)
        a[0].zero_()
        src = torch.arange(39, device=a.device) % 13
        order = torch.rand(len(src), n, device=a.device, generator=gen).argsort(1)
        spin = torch.randint(2, order.shape, device=a.device, generator=gen)
        modes = 2 * order + spin
        factors = torch.rand(5, 2, n, device=a.device, generator=gen, dtype=a.dtype) + 0.5
        w = a.new_tensor([0.1, -0.2, 0.4, 0.2, 0.8])
        gathered = a[src].gather(2, order[:, None, :, None].expand(-1, 3, -1, n))
        selected = factors[torch.arange(len(w), device=a.device)[None, :, None], spin[:, None]]
        matrix = gathered[:, :, None] * selected[:, None]
        sign, logabs = op(a, modes, factors, src)
        expected = torch.linalg.slogdet(matrix)
        torch.testing.assert_close(sign, expected.sign.flatten(1), rtol=0, atol=0)
        torch.testing.assert_close(logabs, expected.logabsdet.flatten(1), rtol=1e-12, atol=1e-11)
        phase = 1 - 2 * (src & 1)
        minimum = 128 * sign.numel() + factors.nbytes
        assert indexed_spin_slater(a, modes, src, factors, w, 0.0, phase, minimum - 1) is None
        values = indexed_spin_slater(a, modes, src, factors, w, 24.0, phase, 1 << 17)
        if torch.cuda.get_device_capability() in {(7, 0), (8, 9)}:
            direct = (torch.linalg.det(matrix) @ w).sum(1) * phase * a.new_tensor(-24.0).exp()
            torch.testing.assert_close(values, direct, rtol=1e-10, atol=1e-11)
        if n <= 11:
            # Cover both block sizes of the indexed row kernel on Ada.
            for trial in (factors, torch.ones_like(factors)):
                if trial is not factors:
                    a[1, :, 0, 1] = a[1, :, 0, 0]
                    a[2].mul_(1e-150)
                    a[3].mul_(1e150)
                    a[4, :, 0, 0] = 16.0
                    a[4, :, 0, 1] = -(16.0 + 2.0**-48)
                    a[5, :, 1, 1] = -0.0
                    a[6].mul_(2.0**-400)
                    a[7].mul_(2.0**397)
                    a[8, :, 0, 1] = 2.0**-1040
                    a[9, :, 0, :2] = a.new_tensor([2.0**400, -(2.0**-400)])
                small = op(a, modes, trial, src)
                for repeat in (6, 23):
                    large = op(a, modes.repeat(repeat, 1), trial, src.repeat(repeat))
                    for x, y in zip(small, large, strict=True):
                        torch.testing.assert_close(x.repeat(repeat, 1), y, rtol=0, atol=0)
            modes = modes.repeat(23, 1)
            src = src.repeat(23)
            a[10].fill_(float("nan"))
            a[11].fill_(float("inf"))
            _, nonfinite = op(a, modes, factors, src)
            assert nonfinite[(src == 10) | (src == 11)].isnan().all()
        src[0] = -1
        modes[-2, -1] = 1 << 32
        modes[-1, 0] = 2 * a.size(2)
        _, bad = op(a, modes, factors, src)
        assert bad[[0, -2, -1]].isnan().all()
        with pytest.raises(RuntimeError):
            op(a, modes, factors, src[:-1])


@pytest.mark.distributed
def test_grouped_spin_vjp_keeps_nodes_and_matrix_cap(distributed_device, monkeypatch):
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    torch.manual_seed(72)
    b, d, t, n = 9, 3, 4, 8
    a = torch.randn(b, d, n, n, device=device, dtype=torch.float64)
    a[0, :, 0] = 0
    a[1, :, :2] = 0
    f = torch.randn(t, 2, n, device=device, dtype=torch.float64)
    w = torch.randn(t, device=device, dtype=torch.float64)
    spins = torch.randint(2, (b, n), device=device)
    bits = f[torch.arange(t, device=device)[None, :, None], spins[:, None]]
    matrices = a[:, :, None] * bits[:, None]
    ids = torch.arange(n, device=device)
    indices = ids.expand(n, n)[~torch.eye(n, device=device, dtype=torch.bool)].reshape(n, n - 1)
    minors = matrices[..., indices[:, None, :, None], indices[None, :, None, :]]
    signed = (1 - 2 * ((ids[:, None] + ids) % 2)) * torch.linalg.det(minors)
    calls = []
    original = cofactors.cofactors

    def track(m, *args):
        calls.append(m.shape[:-2])
        return original(m, *args)

    monkeypatch.setattr(cofactors, "cofactors", track)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    a.requires_grad_()
    for scale in (a.new_tensor(1.0), torch.linspace(-2, 3, b, device=device, dtype=torch.float64)):
        factor = torch.exp(-scale).reshape(-1, 1, 1) * w
        value = (torch.linalg.det(matrices) * factor).sum((1, 2))
        grad = (signed * bits[:, None] * factor[..., None, None]).sum(2)
        assert grad[0].abs().max() > 0 and grad[1].count_nonzero() == 0
        for cap in (b * d * t, b * d * t - 1):
            calls.clear()
            out = spin_slater(a, spins, f, w, scale, t, "auto", False, None, cap)
            actual = torch.autograd.grad(out.sum(), a)[0]
            assert calls == ([(b, d, t)] if cap == b * d * t else [(b, t)] * d)
            torch.testing.assert_close(out, value, atol=1e-10, rtol=1e-11)
            torch.testing.assert_close(actual, grad, atol=1e-10, rtol=1e-11)


@pytest.mark.distributed
def test_factor_scratch_groups_orbitals_without_overriding_the_model_cap(
    distributed_device, monkeypatch
):
    from nqs_torch.memory import _inference_budget, _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    torch.manual_seed(813)
    space = _sz(10, 8, 8)
    x = _sector(space)[:16].to(device)
    plan = SpinExpansion(
        prepare_spin_expansion(8, two_s=8, two_sz=8).tree,
        8,
        torch.ones((1, 8, 2), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
    )
    calls = []
    original = cofactors.cofactors

    def record(m, *args, **kwargs):
        calls.append(m.shape[:-2])
        return original(m, *args, **kwargs)

    monkeypatch.setattr(cofactors, "cofactors", record)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    energy = torch.linspace(-1, 1, len(x), device=device, dtype=torch.float64)
    weights = torch.full_like(energy, 1 / len(x))
    estimate = MonteCarloEstimate(SampleBatch(x), energy, weights, weights @ energy)
    for cap in (None, 1 << 18):
        model = SpinAdaptedNNBF(
            space,
            two_s=8,
            decomposition="projected_cp",
            spin_expansion=plan,
            n_orbital_sets=4,
            hidden_sizes=(12,),
            memory_budget_bytes=cap,
        ).to(device)
        # Exercise the default with a small fixture instead of allocating 256 MiB.
        monkeypatch.setattr(model, "_operator_budget", 1 << 18)
        layout = model.log_derivative_factors()
        calls.clear()
        assert layout is not None
        narrow, _ = layout.evaluate(x)
        assert calls == [(16, 1)] * 4
        calls.clear()
        with _inference_workspace(4 << 20):
            wide, _ = layout.evaluate(x)
        assert calls == ([(16, 4, 1)] if cap is None else [(16, 1)] * 4)
        torch.testing.assert_close(wide, narrow, rtol=0, atol=0)
        calls.clear()
        result = MinSR(0.1, memory_budget_bytes=4 << 20)._direction_with_force(
            model, estimate, chunk_size=len(x), parallel=SampleParallel()
        )
        assert calls == ([(16, 4, 1)] if cap is None else [(16, 1)] * 4)
        assert result is not None and result[0].direction.isfinite().all()
        assert model._operator_budget == 1 << 18 and _inference_budget.get() is None


@pytest.mark.distributed
def test_ada_cofactor_grouping_preserves_weighted_nodes(distributed_device, monkeypatch):
    from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jvp_functional
    from nqs_torch.models._ops._spin_slater import spin_slater

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import cofactors

    generator = torch.Generator(device=device).manual_seed(1827)
    original = cofactors.cofactors
    calls = []

    def track(m, w, scale, *, num_warps=4):
        calls.append(num_warps)
        return original(m, w, scale, num_warps=num_warps)

    monkeypatch.setattr(cofactors, "cofactors", track)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    b, d, t = 513, 4, 2
    for n in (9, 10, 15, 16):
        spatial = torch.randn(b, d, n, n, dtype=torch.float64, device=device, generator=generator)
        spatial[::3, :, 0].zero_()
        spatial[1::5, :, :2].zero_()
        spatial[::7, :, :, 0] *= 1e-120
        spatial[::7, :, :, 2] *= 1e120
        spatial.requires_grad_()
        spins = torch.randint(2, (b, n), device=device, generator=generator)
        factors = torch.randn(t, 2, n, dtype=torch.float64, device=device, generator=generator)
        weights = torch.randn(t, dtype=torch.float64, device=device, generator=generator)
        scales = torch.randn(b, dtype=torch.float64, device=device, generator=generator)
        results = []
        for cap in (b * d * t - 1, b * d * t):
            calls.clear()
            out = spin_slater(spatial, spins, factors, weights, scales, t, "auto", False, None, cap)
            results.append((out, torch.autograd.grad(out.sum(), spatial)[0]))
            assert calls == ([1] if cap == b * d * t else [4] * d)
        torch.testing.assert_close(*results, rtol=0, atol=0)
        assert results[1][1][0].abs().max() > 0 and results[1][1][1].count_nonzero() == 0

        model = torch.nn.Module()
        model.register_parameter("spatial", torch.nn.Parameter(spatial))
        layout = RealParameterLayout(model)
        direction = torch.randn(
            spatial.shape, dtype=spatial.dtype, device=device, generator=generator
        )
        calls.clear()
        actual = parameter_jvp_functional(
            lambda m: spin_slater(
                m.spatial,
                spins,
                factors,
                weights,
                scales,
                t,
                "auto",
                False,
                None,
                b * d * t,
            ),
            layout,
            direction.flatten(),
        )
        assert calls == [1]
        expected = (results[0][1] * direction).sum((-1, -2)).sum(1)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=1e-10)
        assert model.spatial is layout.parameters[0]
        constant = parameter_jvp_functional(lambda _: weights, layout, direction.flatten())
        assert not constant.count_nonzero()


@pytest.mark.distributed
@torch.no_grad()
def test_indexed_spin_dispatch(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._kernels.native.cuda.local_energy import unique

    device = distributed_device
    original = _native.native_operator
    if (
        device.type != "cuda"
        or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}
        or original(device, "indexed_spin_slogdet") is None
    ):
        pytest.skip("requires Volta or Ada indexed spin inference")
    torch.manual_seed(179)
    calls = []
    enabled = True

    def lookup(dev, name):
        if name != "indexed_spin_slogdet":
            return original(dev, name)
        if not enabled:
            return None

        def capture(*args):
            calls.append(len(args[1]))
            return required(original(dev, name))(*args)

        return capture

    hashed = []
    native_unique = unique.try_unique_codes

    def pack(codes):
        if not enabled:
            return None
        result = native_unique(codes)
        assert result is not None
        hashed.append(len(codes))
        return result

    monkeypatch.setattr(unique, "try_unique_codes", pack)
    monkeypatch.setattr(_native, "native_operator", lookup)
    for rep, sets in (("electron", 3), ("hole", 3), ("electron", 1), ("hole", 1)):
        space = _sz(12, 10 if rep == "electron" else 14, 0)
        model = SpinAdaptedNNBF(
            space,
            two_s=0,
            representation=rep,
            n_orbital_sets=sets,
            hidden_sizes=(16,),
            decomposition="singlet_quadrature",
            memory_budget_bytes=512 << 20,
        ).to(device)
        ids = torch.randint(space.index.dimension, (2301 if sets == 1 else 1621,), device=device)
        x = space.index.unrank(ids)
        x = torch.cat((x, ((x & 1) << 1) | (x >> 1)))
        shift = torch.linspace(-3, 1, len(x), device=device, dtype=torch.float64)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
        hashed.clear()
        enabled = False
        reference = model.amplitude(x, log_scale=shift)
        calls.clear()
        enabled = True
        actual = model.amplitude(x, log_scale=shift)
        assert sum(hashed) == sum(calls) == len(x)
        torch.testing.assert_close(actual, reference, atol=1e-13, rtol=1e-10)
        calls.clear()
        enabled = False
        expected = model.amplitude(x[:311], log_scale=shift[:311])
        enabled = True
        result = model.amplitude(x[:311], log_scale=shift[:311])
        assert calls == ([] if sets == 1 else [311])
        ada = torch.cuda.get_device_capability(device) == (8, 9)
        torch.testing.assert_close(result, expected, atol=2e-15 if ada and calls else 0, rtol=0)
        if sets == 1:
            # Graph capture cannot collapse repeated keys. Compare to the ordinary
            # indexed LU on the same rows and the independent gathered reference.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = model.amplitude(x, log_scale=shift)
            graph.replay()
            assert calls == [len(x)]
            torch.testing.assert_close(result, actual, atol=0, rtol=0)
            torch.testing.assert_close(result, reference, atol=1e-13, rtol=1e-10)
            continue
        # The gathered path splits these three orbital sets as two plus one.
        budget = len(x) * model.n_spin_terms * 192 * model.n_effective_electrons**2
        monkeypatch.setattr(model, "_operator_budget", budget)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        enabled = False
        grouped = model.amplitude(x, log_scale=shift)
        enabled = True
        calls.clear()
        hashed.clear()
        repeated = model.amplitude(x, log_scale=shift)
        assert not hashed
        assert sum(calls) == (0 if ada else len(x))
        torch.testing.assert_close(repeated, grouped, atol=0, rtol=0)


@pytest.mark.distributed
@torch.no_grad()
def test_fused_spin_reduction_retains_fp64_nodes(distributed_device):
    from nqs_torch.models._ops._spin_slater import _weighted_sum

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada")
    pytest.importorskip("triton")
    gen = torch.Generator(device=device).manual_seed(4122)
    n = 2051
    for sets, terms in ((1, 6), (4, 3), (3, 5), (4, 8)):
        width = sets * terms
        w = torch.randn((terms, 2), dtype=torch.float64, device=device, generator=gen)[:, 0]
        if terms > 4:
            w[-1] = 0
        v = torch.randn((n, width), dtype=torch.float64, device=device, generator=gen)
        signs, logs = v.sign(), v.abs().log()
        signs[0], logs[0] = 0, -torch.inf
        logs[1, 0] = torch.nan
        logs[2, 0] = torch.inf
        logs[3:6] += 800
        logs[6:10] -= 800
        if sets % 2 == 0:
            signs[10::3, width // 2 :] = -signs[10::3, : width // 2]
            logs[10::3, width // 2 :] = logs[10::3, : width // 2]
        phase = 1 - 2 * (torch.arange(n, device=device) & 1)
        weights = w.repeat(sets)
        magnitudes = logs + weights.abs().log()
        peak = magnitudes.amax(1)
        peak = peak.masked_fill(peak.isneginf(), 0)
        values = (signs * weights.sgn() * (magnitudes - peak[:, None]).exp()).sum(1) * phase
        expected_log = values.abs().log() + peak
        reference = torch.complex(expected_log, (values < 0).double() * torch.pi)
        y = _weighted_sum(signs, logs, w, phase, None)
        torch.testing.assert_close(y, reference, atol=0, rtol=0, equal_nan=True)
        assert y is not None
        torch.testing.assert_close(y.real.isneginf(), values == 0)
        for shift in (peak.nan_to_num(), peak.new_zeros(())):
            expected = values.sign() * (expected_log - shift).exp()
            scaled = _weighted_sum(signs, logs, w, phase, shift)
            torch.testing.assert_close(scaled, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_linear_silu_preserves_values_and_hooks(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada FP64 inference")
    from nqs_torch._kernels.triton.models import activation

    monkeypatch.setattr(_native, "native_operator", lambda device, name: None)
    calls = []
    fused = activation.bias_silu_

    def observed(values, bias):
        calls.append(len(values))
        return fused(values, bias)

    monkeypatch.setattr(activation, "bias_silu_", observed)
    gen = torch.Generator(device=device).manual_seed(951)
    x = torch.randn((4415, 48), dtype=torch.float64, device=device, generator=gen)
    for width in (112, 256, 512):
        net = nn.Sequential(nn.Linear(48, width), nn.SiLU()).to(x)
        layer = net[0]
        assert isinstance(layer, nn.Linear)
        layer.weight.normal_(generator=gen)
        layer.bias.copy_(torch.linspace(-900, 900, width, device=device, dtype=x.dtype))
        old = layer.bias.clone()
        ref = net(x)
        actual = spatial_forward(net, x, "auto")
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, old, atol=0, rtol=0)
        assert calls == [len(x)]
        with layer.register_forward_hook(output_hook(lambda result: result + 1)):
            torch.testing.assert_close(spatial_forward(net, x, "auto"), net(x), rtol=0, atol=0)
        with torch.enable_grad():
            assert spatial_forward(net, x, "auto").requires_grad
        torch.testing.assert_close(spatial_forward(net, x, "torch"), ref, rtol=0, atol=0)
        assert calls == [len(x)]
        calls.clear()


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_embedding_table_preserves_layer_contracts(distributed_device, monkeypatch):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada spatial embedding")
    from nqs_torch._kernels.triton.models import activation

    calls = []
    op = activation.site_silu

    def observed(*args):
        calls.append((len(args[0]), args[-1]))
        return op(*args)

    monkeypatch.setattr(activation, "site_silu", observed)
    gen = torch.Generator(device=device).manual_seed(2477)
    for sites, width, features in ((12, 128, 1), (21, 352, 3), (16, 256, 8), (32, 512, 16)):
        cfg = torch.randint(3, (1031, sites), device=device, generator=gen)
        net = nn.Sequential(
            nn.Embedding(3, features), nn.Flatten(), nn.Linear(sites * features, width), nn.SiLU()
        ).to(device=device, dtype=torch.float64)
        for param in net.parameters():
            param.normal_(generator=gen)
        layer = net[2]
        assert isinstance(layer, nn.Linear)
        layer.bias.copy_(torch.linspace(-850.0, 850.0, width, device=device))
        budget = cfg.untyped_storage().nbytes() + 8 * (len(cfg) + 3 * sites) * width

        def check(limit=budget):
            actual = spatial_forward(net, cfg, "auto", budget=limit)
            torch.testing.assert_close(actual, net(cfg), atol=2e-13, rtol=2e-13)

        check()
        embedding = net[0]
        assert isinstance(embedding, nn.Embedding)
        embedding.weight.add_(0.5)
        check()
        check(budget - 1)
        with net[1].register_forward_hook(output_hook(lambda out: out + 2)):
            check()
        assert calls == [(len(cfg), 0)] * 2
        calls.clear()
        large = torch.randint(3, (8193, sites), device=device, generator=gen)
        extra = 8 * 3**7 * width
        limit = large.untyped_storage().nbytes() + 8 * (len(large) + 3 * sites) * width + extra
        base = spatial_forward(net, large, "auto", budget=limit - 1)
        cached = spatial_forward(net, large, "auto", budget=limit)
        torch.testing.assert_close(cached, base, atol=0, rtol=0)
        torch.testing.assert_close(cached, net(large), atol=2e-13, rtol=2e-13)
        embedding.max_norm = 0.5
        check()
        assert calls == [(len(large), 0), (len(large), 7)]
        calls.clear()


@pytest.mark.distributed
@torch.no_grad()
def test_embedding_adjoint_resolves_repeated_charges_in_site_order(distributed_device, monkeypatch):
    from nqs_torch.models._ops._spatial_factors import _embedding_adjoint

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial embedding")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import activation

    gen = torch.Generator(device=device).manual_seed(220)
    for sites, width in ((1, 1), (19, 3), (32, 16)):
        x = torch.randint(3, (197, sites), device=device, generator=gen)
        x[0].fill_(2)
        d = torch.randn(197, sites, width, device=device, generator=gen, dtype=torch.float64)
        ref = d.new_zeros(len(x), 3, width)
        rows = torch.arange(len(x), device=device)
        for site in range(sites):
            ref[rows, x[:, site]] += d[:, site]
        for _ in range(2):
            assert torch.equal(_embedding_adjoint(x, d, 3, "auto"), ref)
    monkeypatch.setattr(activation, "site_adjoint", lambda *_: pytest.fail("unexpected dispatch"))
    torch.testing.assert_close(_embedding_adjoint(x, d, 3, "torch"), ref, rtol=0, atol=1e-14)
    larger = _embedding_adjoint(x, d, 4, "auto")
    torch.testing.assert_close(larger[:, :3], ref, rtol=0, atol=1e-14)
    assert not larger[:, 3].any()


@pytest.mark.distributed
@torch.no_grad()
def test_native_spatial_layers_match_dense_inference(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada spatial inference")
    op = _native.native_operator(device, "spatial_linear")
    if op is None:
        pytest.skip("requires native spatial projection")

    calls = []

    def observe(x, weight, bias, silu):
        calls.append(silu)
        return op(x, weight, bias, silu)

    monkeypatch.setattr(_native, "native_operator", lambda dev, name: observe)
    gen = torch.Generator(device=device).manual_seed(333)
    x = torch.randn((4123, 63), generator=gen, device=device, dtype=torch.float64)
    net = nn.Sequential(
        nn.Linear(63, 128), nn.SiLU(), nn.Linear(128, 180), nn.Unflatten(-1, (18, 10))
    ).to(x)
    layer = net[0]
    assert isinstance(layer, nn.Linear)
    layer.bias.copy_(torch.linspace(-900, 900, 128, device=device, dtype=x.dtype))
    for n, expected in [(0, []), (997, []), (2141, [True]), (4123, [True, False])]:
        calls.clear()
        ref = net(x[:n])
        actual = spatial_forward(net, x[:n], "auto")
        torch.testing.assert_close(actual, ref, atol=2e-14, rtol=2e-13)
        assert calls == expected
    with graph_kernels():
        for n in (63, 64, 319, 512):
            calls.clear()
            actual = spatial_forward(net, x[:n], "auto")
            torch.testing.assert_close(actual, net(x[:n]), atol=0, rtol=0)
            assert calls == ([] if n < 64 else [True])
    calls.clear()
    with net[2].register_forward_hook(output_hook(lambda y: y + 1)):
        torch.testing.assert_close(spatial_forward(net, x, "auto"), net(x), atol=0, rtol=0)
    assert not calls
    with pytest.raises(RuntimeError, match="matching spatial bias"):
        op(x, layer.weight.detach(), layer.bias.detach()[:1], True)
    with pytest.raises(RuntimeError, match="FP64 inference"):
        op(x, net[0].weight, net[0].bias, True)


@pytest.mark.gpu
@torch.no_grad()
def test_occupied_projection_matches_fp64_dense_for_partial_tiles(native_namespace):
    if native_namespace is None:
        pytest.skip("requires the native occupied projection operator")
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(218)
    op = native_namespace.occupied_projection
    narrow = [(n, n) for n in range(8, 16)]
    wide = [(18, 9), (24, 6), (32, 8), (40, 10), (48, 16), (56, 14), (64, 8)]
    for width, order in narrow + [(16, 8)] + wide:
        batch, sites, features = 197, 13, 80
        a, w, b = (
            torch.randn(shape, dtype=torch.float64, device=device, generator=gen)
            for shape in ((batch, features), (sites * width, features), (sites * width,))
        )
        occupation = torch.randint(3, (batch, sites), device=device, generator=gen)
        occupation[:, 0] = 0
        occupation[:, 1] = 2
        occupation[1:, 2] = 0
        occupation[0, 2] = 1
        active = (
            (occupation[:, None, :, None] != 0)
            .expand(-1, width // order, -1, order)
            .reshape(batch, -1)
        )
        ref = torch.where(active, torch.nn.functional.linear(a, w, b), 0)
        actual = op(a, w, b, occupation, order)
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-13)
        assert not actual[~active].count_nonzero()
        if (width, order) == wide[-1]:
            assert op(a[:0], w, b, occupation[:0], order).shape == (0, len(b))
            with pytest.raises(RuntimeError, match="feature width"):
                op(a[:, 1:].contiguous(), w[:, 1:].contiguous(), b, occupation, order)
            with pytest.raises(RuntimeError, match="orbital columns"):
                op(a, w, b, occupation, 3)
            with pytest.raises(RuntimeError, match="contiguous"):
                op(a, w, b, occupation.to(torch.int32), order)


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_product_digits_and_guarded_retries(distributed_device, monkeypatch):
    from fractions import Fraction
    from math import ulp

    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels, initial_moment_scope
    from nqs_torch.models._ops._spatial_factors import _occupied_projection

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial products")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import spatial

    gen = torch.Generator(device=device).manual_seed(938)
    batch, sites, sets, order, width = 12545, 12, 3, 5, 128
    layer = nn.Linear(width, sets * sites * order, device=device, dtype=torch.float64)
    layer.weight.uniform_(-0.125, 0.125, generator=gen)
    layer.bias.uniform_(-1, 1, generator=gen)
    reshape = nn.Unflatten(1, (sets, sites, order))
    x = torch.randn(batch, width, generator=gen, device=device, dtype=torch.float64)
    occ = torch.randint(3, (batch, sites), generator=gen, device=device)
    occ[:16].fill_(1)
    occ[-1].zero_()
    x[0].uniform_(0.5, 1.0, generator=gen)
    x[0, 0] = 1 - 2.0**-53
    layer.weight[0].uniform_(0.05, 0.1, generator=gen)
    x[1].zero_()
    x[2, 1] = 2.0**-60
    x[3, 0] = 2.0**-1050
    x[4].mul_(2.0**920)
    x[5, 0] = float("nan")
    x[6, 0] = float("inf")
    layer.weight[1].zero_()
    layer.weight[1, 0] = 1
    layer.bias[1] = -1
    x[7, 0] = 1 + 2.0**-50
    layer.weight[2, 2] = 2.0**-80
    monkeypatch.setattr(_native, "native_operator", lambda *_: None)

    def evaluate(limit):
        return _occupied_projection(layer, reshape, x, occ, order, limit)

    live = (
        x.untyped_storage().nbytes() + occ.untyped_storage().nbytes() + 8 * batch * len(layer.bias)
    )
    assert evaluate(live + 4 * sites * (batch + 1)) is None
    split = spatial._digits
    panels = []

    def record(tensor):
        panels.append(len(tensor))
        return split(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(spatial, "_digits", record)
        actual = evaluate(1 << 28)
        assert panels == [len(layer.bias), batch]
        panels.clear()
        narrow = evaluate(live + (12 << 20))
        assert panels == [len(layer.bias), 8192, batch - 8192]
        torch.testing.assert_close(narrow, actual, rtol=0, atol=0, equal_nan=True)
    ref = torch.where(occ[:, None, :, None] != 0, reshape(layer(x)), 0)
    torch.testing.assert_close(actual, ref, rtol=2e-12, atol=2e-13, equal_nan=True)
    torch.testing.assert_close(actual, evaluate(1 << 28), rtol=0, atol=0, equal_nan=True)
    assert actual[7, 0, 0, 1] == 2.0**-50
    exact = Fraction(float(layer.bias[0])) + sum(
        Fraction(a) * Fraction(b)
        for a, b in zip(x[0].tolist(), layer.weight[0].tolist(), strict=True)
    )
    assert abs(float(actual[0, 0, 0, 0]) - float(exact)) <= 4 * ulp(float(exact))

    def small(n):
        return _occupied_projection(layer, reshape, x[:n], occ[:n], order, 1 << 28)

    assert small(512) is None
    with initial_moment_scope(True):
        assert small(1024) is None
        with graph_kernels():
            assert small(255) is None
            torch.testing.assert_close(small(256), actual[:256], atol=0, rtol=0, equal_nan=True)


@pytest.mark.distributed
@torch.no_grad()
def test_spatial_projection_cancellation_across_retry_quadrants(distributed_device):
    from fractions import Fraction

    from nqs_torch._backend import nvidia_arch

    if nvidia_arch(distributed_device) != (8, 9):
        pytest.skip("requires Ada")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models.spatial import occupied_projection

    gen = torch.Generator(device=distributed_device).manual_seed(101)
    rows, sites, order, sets = 67, 13, 5, 5
    occupied = torch.ones((rows, sites), device=distributed_device, dtype=torch.int64)
    occupied[1::2, 1:] = 0
    for width in (128, 320, 512):
        x = torch.empty(rows, width, dtype=torch.float64, device=distributed_device).uniform_(
            0.125, 0.375, generator=gen
        )
        w = torch.empty(
            sets * sites * order, width, dtype=torch.float64, device=distributed_device
        ).uniform_(0.125, 0.375, generator=gen)
        bias = torch.zeros(len(w), dtype=torch.float64, device=distributed_device)
        x[:, 0] = w[:, 0] = 0.3125  # Both row scales are exactly one.
        threshold = 12288 * width * 2.0**-40
        exact = {}
        for i, j in ((0, 0), (17, 9), (33, 17), (63, 24)):
            col = (j // order * sites) * order + j % order
            dot = sum(
                Fraction(a) * Fraction(b)
                for a, b in zip(x[i].tolist(), w[col].tolist(), strict=True)
            )
            bias[col] = -float(dot) + 1.01 * threshold
            exact[i, col] = dot + Fraction(float(bias[col]))
            # Force the other half of this tile to retry without changing accepted dots.
            x[i ^ 16, 3] = 2.0**-80
        actual = occupied_projection(x, w, bias, occupied, order, 1 << 26)
        assert actual is not None
        for pos, expected in exact.items():
            assert expected > threshold
            assert abs(Fraction(float(actual[pos])) - expected) <= 4 * 2**-53 * float(expected)
        dense = torch.nn.functional.linear(x, w, bias).view(rows, sets, sites, order)
        ref = dense.masked_fill(occupied[:, None, :, None] == 0, 0)
        torch.testing.assert_close(actual.view_as(dense), ref, rtol=2e-13, atol=2e-13)


@pytest.mark.distributed
@torch.no_grad()
def test_occupied_projection_dispatch_and_fallback(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch.models._ops import _spatial_factors
    from nqs_torch.models._ops._spatial_factors import spatial_forward

    # Exercise the direct FP64 fallback independently of the wider integer expansion.
    monkeypatch.setattr(_spatial_factors, "use_spatial_products", lambda *_: False)
    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in {(7, 0), (8, 9)}:
        pytest.skip("requires Volta or Ada spatial projection")
    native = _native.native_operator
    op = native(device, "occupied_projection")
    if op is None:
        pytest.skip("requires native occupied projection")
    calls = []

    def lookup(device, name):
        if name != "occupied_projection":
            return native(device, name)

        def project(*args):
            calls.append(len(args[0]))
            return op(*args)

        return project

    torch.manual_seed(711)
    sites, order, sets = 24, 8, 4
    model = SpinAdaptedNNBF(
        _sz(sites, order, 0),
        two_s=0,
        n_orbital_sets=sets,
        hidden_sizes=(512,),
        decomposition="singlet_quadrature",
    ).to(device)
    x = torch.randint(3, (4177, sites), device=device)
    net = model.backbone
    assert isinstance(net, nn.Sequential)
    ref = net(x)
    monkeypatch.setattr(_native, "native_operator", lookup)
    out = spatial_forward(net, x, "auto", order=order, budget=1 << 30)
    assert calls == [len(x)]
    torch.testing.assert_close(
        out, torch.where(x[:, None, :, None] != 0, ref, 0), atol=2e-13, rtol=1e-13
    )
    for execution, limit in (("torch", 1 << 30), ("auto", 1)):
        torch.testing.assert_close(
            spatial_forward(net, x, execution, order=order, budget=limit), ref, atol=0, rtol=0
        )
    with net[-2].register_forward_hook(output_hook(lambda v: v * 2)):
        torch.testing.assert_close(
            spatial_forward(net, x, "auto", order=order, budget=1 << 30), 2 * ref
        )
    assert calls == [len(x)]
    ada = torch.cuda.get_device_capability(device) == (8, 9)
    for count in (255, 256, 1023, 2047, 2048, 2713):
        values = spatial_forward(net, x[:count], "auto", order=order, budget=1 << 30)
        dense = net(x[:count])
        if count >= (256 if ada else 2048):
            dense = torch.where(x[:count, None, :, None] != 0, dense, 0)
        torch.testing.assert_close(values, dense, atol=2e-13, rtol=2e-13)
    assert calls == ([len(x), 256, 1023, 2047, 2048, 2713] if ada else [len(x), 2048, 2713])
    # Compare the complete spin sum with dense execution on these same physical states.
    gen = torch.Generator(device=device).manual_seed(501)
    ids = torch.randint(model.space.index.dimension, (7103,), generator=gen, device=device)
    rows = model.space.index.unrank(ids)
    calls.clear()
    y = model.amplitude(rows)
    assert calls
    monkeypatch.setattr(
        _native,
        "native_operator",
        lambda dev, name: None if name == "occupied_projection" else native(dev, name),
    )
    z = model.amplitude(rows)
    torch.testing.assert_close(y, z, atol=1e-15, rtol=2e-11)
    assert torch.equal(y == 0, z == 0)


@pytest.mark.distributed
@torch.no_grad()
def test_short_spatial_panels_preserve_spin_sums_and_workspace(distributed_device, monkeypatch):
    from nqs_torch import _native
    from nqs_torch._dispatch import graph_kernels
    from nqs_torch.memory import _inference_workspace

    device = distributed_device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Ada spatial panels")
    pytest.importorskip("triton")
    from nqs_torch._kernels.triton.models import spatial

    native = _native.native_operator
    op = native(device, "occupied_projection")
    if op is None:
        pytest.skip("requires native projection")
    calls = []

    def track(name, kernel):
        def call(*args):
            calls.append((name, len(args[0])))
            return kernel(*args)

        return call

    monkeypatch.setattr(
        _native,
        "native_operator",
        lambda d, n: track("native", op) if n == "occupied_projection" else native(d, n),
    )
    monkeypatch.setattr(
        spatial, "occupied_projection", track("triton", spatial.occupied_projection)
    )

    gen = torch.Generator(device=device).manual_seed(158)
    torch.manual_seed(81)
    for electrons, width in ((10, 128), (30, 128), (30, 256)):
        model = SpinAdaptedNNBF(
            _sz(20, electrons, 0),
            two_s=0,
            hidden_sizes=(width,),
            decomposition="singlet_quadrature",
        ).to(device)
        ids = torch.randint(model.space.index.dimension, (321,), generator=gen, device=device)
        rows = model.space.index.unrank(ids)
        calls.clear()
        with _inference_workspace(1):
            dense = model.amplitude(rows)
        eager = model.amplitude(rows)
        assert calls == ([("native", len(rows))] if width == 256 else [])
        torch.testing.assert_close(eager, dense, atol=1e-15, rtol=2e-11)
        assert torch.equal(eager == 0, dense == 0)
        with graph_kernels():
            for size, kernel in ((255, "native"), (256, "triton"), (321, "triton")):
                calls.clear()
                actual = model.amplitude(rows[:size])
                assert calls == [(kernel, size)]
                with _inference_workspace(1):
                    dense = model.amplitude(rows[:size])
                assert calls == [(kernel, size)]
                torch.testing.assert_close(actual, dense, atol=1e-15, rtol=2e-11)
                assert torch.equal(actual == 0, dense == 0)


@pytest.mark.distributed
def test_spatial_tile_preserves_event_budget(distributed_device, monkeypatch):
    from types import SimpleNamespace

    from nqs_torch._backend import nvidia_arch
    from nqs_torch.memory import MemoryPolicy
    from nqs_torch.sampler import NESMetropolis
    from nqs_torch.vqs import MultiState, _multistate

    arch = nvidia_arch(distributed_device)
    if arch not in {(7, 0), (8, 9)}:
        pytest.skip("Volta or Ada spatial tiling")
    space = _sz(16, 8, 0)
    model = StateCollection(
        [
            SpinAdaptedNNBF(
                space,
                two_s=0,
                n_orbital_sets=2,
                hidden_sizes=(384,),
                decomposition="singlet_quadrature",
            )
            for _ in range(2)
        ]
    ).to(distributed_device)
    h = SimpleNamespace(row_capacity=256, space=space)

    def plan(budget, chunk: int | Literal["auto"] = "auto"):
        state = MultiState(
            space,
            model=model,
            sampling=NESMetropolis(mode="born", n_chains=64),
            n_samples=128,
            action_method="systematic",
            action_threshold=0.01,
            chunk_size=chunk,
            memory=MemoryPolicy(budget_bytes=budget),
        )
        return required(state.prepare_memory_plan(h))

    large = (4 if arch == (7, 0) else 6) << 30
    for budget in (512 << 20, large):
        with monkeypatch.context() as patch:
            patch.setattr(_multistate, "packed_spatial_order", lambda _: None)
            base = plan(budget)
        tuned = plan(budget)
        assert base["neighbor_workspace_bytes"] == tuned["neighbor_workspace_bytes"]
        assert tuned["stage_peaks_bytes"]["objective"] <= budget
        if budget == large:
            expected = 24576 if arch == (7, 0) else 32768
            assert base["neighbor_chunk_size"] < tuned["neighbor_chunk_size"] == expected
        else:
            assert base["neighbor_chunk_size"] == tuned["neighbor_chunk_size"]
    assert plan(4 << 30, 37)["neighbor_chunk_size"] == 37
    assert plan(4 << 30, 37)["neighbor_extra_bytes"] == 0
    if arch == (8, 9):
        h.row_capacity = 4096
        for gib, old_tile in ((6, 65536), (10, 98304)):
            tuned = plan(gib << 30)
            with monkeypatch.context() as patch:
                patch.setattr(
                    required(model.state_columns())[0], "_memory_ordered_workspace", lambda _: 0
                )
                fallback = plan(gib << 30)
                patch.setattr(_multistate, "packed_spatial_order", lambda _: None)
                baseline = plan(gib << 30)
            assert tuned["neighbor_workspace_bytes"] == baseline["neighbor_workspace_bytes"]
            assert tuned["neighbor_extra_bytes"] > baseline["neighbor_extra_bytes"] == 0
            assert fallback["neighbor_chunk_size"] == old_tile
            assert old_tile < tuned["neighbor_chunk_size"] <= 196608
            assert tuned["neighbor_chunk_size"] % 32768 == 0
            assert tuned["neighbor_extra_bytes"] + tuned["neighbor_workspace_bytes"] >= (
                2
                * (tuned["workspace_bytes"] - tuned["chunk_size"] * tuned["hamiltonian_row_bytes"])
                // 3
            )
            assert tuned["stage_peaks_bytes"]["objective"] <= gib << 30


@pytest.mark.distributed
@torch.no_grad()
def test_charge_window_spans_bounded_determinant_tiles(distributed_device, monkeypatch):
    from nqs_torch._backend import nvidia_arch
    from nqs_torch.memory import _inference_workspace
    from nqs_torch.models import spin_adapted_nnbf as sa
    from nqs_torch.wavefunction import SpatialOrder

    device = distributed_device
    if nvidia_arch(device) != (8, 9):
        pytest.skip("Ada spatial inference")
    pytest.importorskip("triton")
    torch.manual_seed(765)
    space = _sz(12, 8, 0)
    budget = 12 << 20
    model = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(64,),
        n_orbital_sets=3,
        decomposition="singlet_quadrature",
        memory_budget_bytes=budget,
    ).to(device)
    ids = torch.randint(space.index.dimension, (4097,), device=device)
    shift = 2 * torch.arange(12, device=device)
    codes = (space.index.unrank(ids) << shift).sum(1)
    order = model.packed_spatial_order()
    assert order is not None
    ordered, _, _ = order(codes)
    rows = (ordered[:, None] >> shift) & 3
    scale = torch.linspace(-2, 2, len(rows), dtype=torch.float64, device=device)
    with monkeypatch.context() as patch:
        patch.setattr(model, "execution", "torch")
        expected = model.amplitude(rows, log_scale=scale)

    forwards, tiles = [], []
    original = sa.spatial_forward
    indexed = sa.indexed_spin_slater

    def record(module, x, *args, **kwargs):
        forwards.append(len(x))
        return original(module, x, *args, **kwargs)

    def fallback(spatial, occupied, *args):
        tiles.append(len(occupied))
        assert args[-1] == budget
        return None

    def probe(spatial, occupied, *args):
        tiles.append(len(occupied))
        assert args[-1] == budget
        return indexed(spatial, occupied, *args)

    groups = next(order.groups(ordered, len(rows)))
    monkeypatch.setattr(sa, "spatial_forward", record)
    monkeypatch.setattr(sa, "indexed_spin_slater", probe)
    with _inference_workspace(1 << 30):
        full = model._evaluate(rows, scale, row_cache={SpatialOrder: groups})
    torch.testing.assert_close(full, expected, rtol=2e-11, atol=1e-13)
    assert forwards == [len(groups[0])] and tiles[0] == len(rows)
    forwards.clear()
    tiles.clear()
    monkeypatch.setattr(sa, "indexed_spin_slater", fallback)
    with _inference_workspace(1 << 30):
        actual = model._evaluate(rows, scale, row_cache={SpatialOrder: groups})
    assert forwards == [len(groups[0])]
    assert tiles[0] == len(rows)
    assert len(tiles) > 2 and sum(tiles[1:]) == len(rows)
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=1e-13)


@pytest.mark.gpu
@torch.no_grad()
def test_ordered_spin_graph_updates_rows_and_parameters():
    from nqs_torch._dispatch import initial_moment_scope
    from nqs_torch._kernels.native.cuda.local_energy.wavefunction_graph import (
        neighbor_graph_workspace,
    )
    from nqs_torch.local_energy._values import _ordered_reader
    from nqs_torch.memory import _inference_workspace

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(925)
    space = _sz(16, 8, 0)
    model = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(128,),
        spin_tree=Couple(Spin(4), Spin(4), 0),
        decomposition="real_interpolation",
        memory_budget_bytes=512 << 20,
    ).to(device)
    graph = neighbor_graph_workspace(None, model, device, 128 << 20)
    if graph is None:
        pytest.skip("ordered CUDA graph backend unavailable")

    chunk = 4096
    shift = 2 * torch.arange(16, device=device)
    ids = torch.randint(space.index.dimension, (2 * chunk + 17,), device=device)
    words = (space.index.unrank(ids) << shift).sum(1)
    plan = required(model.packed_spatial_order())
    ordered, _, _ = plan(words)
    # A dense tile, several tiles with repeats, and a short unaligned tail.
    codes = torch.cat((ordered[:chunk], ordered[chunk:].repeat_interleave(5))).int()
    x = (codes.long()[:, None] >> shift) & 3

    def evaluate():
        with _inference_workspace(256 << 20):
            reader = required(_ordered_reader(model, codes, chunk, graph=graph))
            outputs = [reader(tile) for tile in x.split(chunk)]
            return torch.cat(outputs).exp()

    with initial_moment_scope(True):
        assert _ordered_reader(model, codes, chunk, graph=graph) is None
    with _inference_workspace(1024):
        read = required(_ordered_reader(model, codes, chunk, graph=graph))
        for tile in x.split(chunk)[:2]:
            read(tile)
        assert graph.capture is None
    for _ in range(2):
        result = evaluate()
        capture = graph.capture
        assert capture is not None and 0 < graph.charged_bytes <= graph.budget
        model.execution = "torch"
        expected = torch.cat([model.amplitude(rows) for rows in x.split(256)])
        model.execution = "auto"
        torch.testing.assert_close(result, expected.to(result.dtype), rtol=2e-10, atol=2e-13)
        linear = model.get_submodule("backbone.2")
        assert isinstance(linear, nn.Linear)
        linear.weight.add_(0.01)
        changed = evaluate()
        assert graph.capture is capture and not torch.equal(changed, result)
        linear.weight = nn.Parameter(linear.weight.clone())
        torch.testing.assert_close(evaluate(), changed, rtol=1e-12, atol=1e-14)
        assert graph.capture is not capture
    assert neighbor_graph_workspace(graph, model, device, (32 << 20) + 1) is graph
    assert graph.capture is None
