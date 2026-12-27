"""Focused U1-U9 regression suite for general excited-state and multi-state VMC."""

from __future__ import annotations

import itertools
import math
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, overload

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.multiprocessing.spawn import spawn

from nqs_torch import HamiltonianDriver
from nqs_torch._precision.failure import NumericalFailure, NumericalValueError
from nqs_torch.checkpoint import (
    load_checkpoint,
    load_checkpoint_metadata,
    load_model_state,
    save_checkpoint,
)
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import (
    OneBodyOperator,
    estimate_nes_matrix,
    estimate_subspace,
    solve_generalized_ritz,
    subspace_principal_angles,
)
from nqs_torch.gradient import (
    det_action,
    node_safe_det,
    row_replacement_det_action,
)
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.local_energy import apply_operator, apply_operator_pair
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import (
    NNBF,
    FrozenState,
    MLPPhase,
    ProductWavefunction,
    SharedBackboneStates,
    SpinAdaptedNNBF,
    StateCollection,
    TensorNetworkWavefunction,
    Transformer,
    multistate_capabilities,
    phase_spread_diagnostics,
)
from nqs_torch.models.spin import Couple, Spin, SpinExpansion, prepare_spin_expansion
from nqs_torch.objective import (
    NES,
    AdaptiveBetaSchedule,
    OverlapPenalty,
    SubspaceProjectorPenalty,
)
from nqs_torch.optimizer import QGT, SR, BoundedSGD, MatrixFreeSR, MinSR, solve_natural_gradient
from nqs_torch.sampler import (
    ExactSum,
    GuidedMixture,
    MeasureBatch,
    MeasureSamplerState,
    NESMetropolis,
    TupleBatch,
    TupleSamplerState,
)
from nqs_torch.vqs import MultiState


def _make_hubbard_3orb():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    h1 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2 = np.zeros((3,) * 4)
    i = np.arange(3)
    g2[i, i, i, i] = 2.0
    return driver.get_qc_hamiltonian(h1e=h1, g2e=g2)


def _external_tangent_step(parallel, device):
    from nqs_torch.optimizer.solver import SolveResult

    h = _make_hubbard_3orb()
    rng = np.random.default_rng(829)
    model = StateCollection([_TableState(h.space, rng.normal(size=9)) for _ in range(2)]).to(device)
    state = MultiState(
        h.space, model=model, sampling=ExactSum(), parallel=parallel, memory=MemoryPolicy(64 << 20)
    )
    objective = NES()
    ev = objective.evaluate(h, state, need_tangent=True)
    design = ev.tangent.design_matrix()
    matrix = parallel.sum_(design.T @ design)
    matrix.diagonal().add_(0.125)
    reference = torch.linalg.solve(matrix, ev.force)

    class External:
        workspace = 1 << 20
        invalid = False

        def tangent_workspace(self, sizes, rows, samples, ranks):
            assert sum(sizes) == 18 and ranks == parallel.size
            return "matrix_free", self.workspace

        def solve_tangent(self, *, force, tangent, target, parallel, memory_budget_bytes):
            assert self.workspace <= memory_budget_bytes <= 64 << 20
            assert target is not None
            eye = torch.eye(len(force), dtype=force.dtype, device=force.device)
            system = torch.stack([tangent.matvec(col) for col in eye], dim=1) + 0.125 * eye
            x = torch.linalg.solve(system, force)
            err = float((system @ x - force).norm() / force.norm())
            return SolveResult(x, float("nan") if self.invalid and not parallel.rank else err, 1)

    solver = External()
    engine = ExcitedVMC(
        h,
        state=state,
        objective=objective,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.04),
        preconditioner=solver,
    )
    before = nn.utils.parameters_to_vector(model.parameters()).detach()
    for bad, error in ((-1, ValueError), (100 << 20, MemoryError)):
        solver.workspace = bad
        with pytest.raises(error):
            engine.step()
    solver.workspace = 1 << 20
    solver.invalid = True
    with pytest.raises((NumericalFailure, RuntimeError), match="residual|another rank"):
        engine.step()
    assert engine.iteration == 0
    torch.testing.assert_close(nn.utils.parameters_to_vector(model.parameters()), before)
    solver.invalid = False
    report = engine.step()
    assert report.solver_residual < 1e-12 and report.solver_iterations == 1
    assert state._memory_plan["estimated_design_bytes"] == 0
    assert state._memory_plan["solver_extra_bytes"] == solver.workspace
    torch.testing.assert_close(
        nn.utils.parameters_to_vector(model.parameters()),
        before - 0.04 * reference,
        atol=1e-12,
        rtol=1e-12,
    )
    return engine, before - 0.04 * reference


@pytest.mark.distributed
def test_external_tangent_solver_rollback(distributed_device):
    _external_tangent_step(SampleParallel(dist.group.WORLD), distributed_device)


def test_external_tangent_solver_checkpoint(tmp_path):
    engine, expected = _external_tangent_step(SampleParallel(), torch.device("cpu"))
    path = tmp_path / "external.h5"
    save_checkpoint(engine, path, fingerprint="external")
    engine.step()
    load_checkpoint(engine, path, fingerprint="external")
    assert engine.iteration == 1
    torch.testing.assert_close(
        nn.utils.parameters_to_vector(engine.state.model.parameters()),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )


def test_born_tuple_initialization_preserves_grouping_and_cold_discard(tmp_path):
    space = Space([[Q(groups=())] * 4])
    family = StateCollection(
        [_TableState(space, [1.0, 1.0, 1.0, 1.0]), _TableState(space, [1.0, 2.0, 1.0, 2.0])]
    )
    sampler = NESMetropolis(mode="born", n_chains=16, n_discard=3, n_rethermalize=1)
    state = MultiState(space, model=family, sampling=sampler, seed=124)
    bank = torch.tensor([[[0], [1]], [[2], [3]]])
    state.initialize_chains(bank, weights=[0, 1])
    initial = state.sampler_state
    assert isinstance(initial, TupleSamplerState)
    assert (initial.configurations == bank[1]).all() and initial.needs_burn_in
    with pytest.raises(ValueError, match="tuples"):
        state.initialize_chains(bank.flatten(0, 1))
    assert state.sampler_state is initial
    engine = ExcitedVMC(
        _DenseOp(space, np.eye(4)),
        state=state,
        objective=NES(),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.01),
    )
    path = tmp_path / "cold.chk"
    save_checkpoint(engine, path, fingerprint="cold")
    state.reset(chains=True)
    load_checkpoint(engine, path, fingerprint="cold")
    restored = state.sampler_state
    assert isinstance(restored, TupleSamplerState) and restored.needs_burn_in
    assert torch.equal(initial.configurations, restored.configurations)
    initial = restored
    for discarded in (3, 1):
        _, initial = sampler.sample_tuples(
            space, family, n_tuples=16, generator=state.sampler_rng, state=initial
        )
        assert sampler.diagnostics["sweeps_discarded"] == discarded
    h = _make_hubbard_3orb()
    x = torch.tensor([[3, 0, 0]] * 128)
    y, _ = sampler.rule(h.space, x, generator=state.sampler_rng)
    assert h.space.contains(y).all() and (y != x).any()


def test_born_random_replica_updates_walkers_independently():
    space = Space([[Q(groups=())] * 4])
    family = StateCollection(
        [_TableState(space, [1.0, 1.0, 1.0, 1.0]), _TableState(space, [1.0, 2.0, 1.0, 2.0])]
    )
    walkers = torch.tensor([0, 1]).reshape(1, 2, 1).expand(32, -1, -1).clone()
    sampler = NESMetropolis(
        mode="born",
        rule=lambda space, x, generator: (x ^ 2, None),
        guide_jump_prob=0,
        n_chains=len(walkers),
        n_discard=0,
        replica_order="random",
    )

    def draw():
        return sampler.sample_tuples(
            space,
            family,
            n_tuples=len(walkers),
            generator=torch.Generator().manual_seed(517),
            state=TupleSamplerState(configurations=walkers.clone()),
        )[0]

    batch = draw()
    assert sampler.diagnostics["row_proposals_local"] == 2 * len(walkers)
    assert sampler.diagnostics["row_changes_local"] == 2 * len(walkers)
    assert sampler.diagnostics["chains_moved_local"] == len(walkers)
    assert sampler.diagnostics["acceptance_rate"] == 1.0
    assert torch.equal(batch.configurations, draw().configurations)
    # Positive but below every jump draw in this stream. The tracked guide
    # and disabled guide must consume identical random numbers.
    sampler.guide_jump_prob = 1e-25
    tracked = draw()
    sampler.guide_jump_prob = 0
    assert torch.equal(tracked.configurations, batch.configurations)
    assert torch.equal(tracked.log_measure, batch.log_measure)
    changed = (batch.configurations != walkers).sum(dim=(1, 2))
    assert (changed == 0).any() and (changed == 2).any()
    assert sampler.diagnostics["chains_changed_local"] == int(changed.count_nonzero())
    assert sampler.diagnostics["replica_slots_changed_local"] == int(changed.sum())
    phi = family.amplitude(batch.configurations.flatten(0, 1)).reshape(-1, 2, 2)
    torch.testing.assert_close(batch.log_measure, 2 * torch.linalg.slogdet(phi).logabsdet)

    state = MultiState(space, model=family, sampling=sampler, seed=818)
    state.sampler_state = TupleSamplerState(configurations=walkers.clone())
    sample_rng = state.sampler_rng.get_state()
    action_rng = state.estimator_rng.get_state()
    info = state.warmup_chains(1, seed=517)
    assert info["sweeps_discarded"] == 1
    assert state.sampler_state is not None
    assert torch.equal(state.sampler_state.configurations, batch.configurations)
    assert torch.equal(state.sampler_rng.get_state(), sample_rng)
    assert torch.equal(state.estimator_rng.get_state(), action_rng)
    state.warmup_chains(1)
    assert not torch.equal(state.sampler_rng.get_state(), sample_rng)

    def identity(space, x, *, generator):
        return x, None

    sampler.rule = identity
    sampler.n_rethermalize = 2
    assert torch.equal(draw().configurations, walkers)
    assert sampler.diagnostics["row_proposals_local"] == 6 * len(walkers)
    assert sampler.diagnostics["acceptance_rate"] == 1.0
    assert (
        sampler.diagnostics["row_changes_local"] == sampler.diagnostics["chains_moved_local"] == 0
    )
    assert sampler.diagnostics["chains_changed_local"] == 0
    assert sampler.diagnostics["replica_slots_changed_local"] == 0
    draw_empty, _ = sampler.sample_tuples(
        space, family, n_tuples=0, generator=torch.Generator().manual_seed(517)
    )
    assert draw_empty.n_tuples == 0
    assert sampler.diagnostics["chains_changed_local"] == 0
    assert sampler.diagnostics["replica_slots_changed_local"] == 0


def test_born_coalesces_action_without_changing_exact_update(tmp_path):
    H = _make_hubbard_3orb()
    points = H.space.index.unrank(torch.arange(4))
    family = StateCollection(
        [
            _TableState(H.space, torch.arange(1.0, 10.0), torch.arange(9.0) / 20),
            _TableState(H.space, torch.arange(1.0, 10.0).flip(0)),
        ]
    )
    rows = points[torch.tensor([[0, 1], [2, 3], [0, 1], [0, 2], [2, 3]])]
    batch = TupleBatch(rows, torch.zeros(5, dtype=torch.float64))
    permuted = rows.clone()
    permuted[2] = rows[2].flip(0)
    masked = TupleBatch(
        permuted,
        batch.log_measure,
        weights=torch.tensor([1, 0, 1, 1, 1]),
        counts=torch.tensor([3, 1, 2, 1, 0]),
    )
    assert masked.local_support_counts() == {
        "n_distinct_physical_rows_local": 3,
        "n_distinct_unordered_tuples_local": 2,
    }
    assert not any(TupleBatch(rows[:0], batch.log_measure[:0]).local_support_counts().values())
    state = MultiState(H.space, model=family, sampling=NESMetropolis(mode="born"), n_samples=5)
    state.set_fixed_batch(batch)

    def evaluate(coalesce):
        ev = NES(coalesce_tuples=coalesce).evaluate(H, state, need_tangent=True)
        direction = solve_natural_gradient(
            MinSR(diag_shift=0.01), force=ev.force, tangent=ev.tangent, target=ev.target
        ).direction
        return ev, direction

    raw, direction = evaluate(False)
    compact, compact_direction = evaluate(True)
    assert compact.measure is batch
    assert compact.diagnostics["n_evaluated_tuples_local"] == 3
    quiet = NES(coalesce_tuples=True).evaluate(H, state, need_tangent=True, diagnostics=False)
    assert "nes_direct_eigenvalues_real" in compact.diagnostics
    assert "nes_direct_eigenvalues_real" not in quiet.diagnostics
    torch.testing.assert_close(quiet.force, compact.force, atol=0, rtol=0)
    torch.testing.assert_close(quiet.loss, compact.loss, atol=0, rtol=0)
    torch.testing.assert_close(compact.loss, raw.loss, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(compact.force, raw.force, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(compact_direction, direction, atol=1e-11, rtol=1e-10)

    state.sampling = NESMetropolis(mode="born", replica_order="random")
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(coalesce_tuples=True),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.005),
    )

    # An optimizer pre-hook can rescale the input after the solver returns.
    def rescale(optimizer, args, kwargs):
        for param in family.parameters():
            if param.grad is not None:
                param.grad.mul_(0.5)

    hook = engine.optimizer.register_step_pre_hook(rescale)
    record = engine.step(monitor_update=True)
    hook.remove()
    info = record.diagnostics
    assert info["direction_norm"] == pytest.approx(record.gradient_norm)
    assert info["displacement_norm"] == pytest.approx(0.0025 * record.gradient_norm)
    assert info["n_distinct_physical_rows_local"] == 4
    assert info["n_distinct_unordered_tuples_local"] == 3
    quiet = engine.step(diagnostics=False).diagnostics
    assert "n_distinct_physical_rows_local" not in quiet
    assert "direction_norm" not in quiet and "displacement_norm" not in quiet
    checkpoint = tmp_path / "born.chk"
    save_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    engine.objective.coalesce_tuples = False
    with pytest.raises(ValueError, match="fingerprint or world size does not match"):
        load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")
    engine.objective.coalesce_tuples = True
    state.sampling = NESMetropolis(mode="born")
    with pytest.raises(ValueError, match="fingerprint or world size does not match"):
        load_checkpoint(engine, checkpoint, fingerprint="random-compressed-born")


def test_fixed_physical_mixture_ritz_counts():
    H = _make_hubbard_3orb()
    space = H.space
    x = space.index.unrank(torch.arange(space.index.dimension))
    family = StateCollection(
        [
            _TableState(space, torch.arange(1.0, 10.0)),
            _TableState(space, torch.arange(1.0, 10.0).roll(2)),
        ]
    )
    scales, coefficients, epsilon = (1.4, 2.1), (0.2, 0.8), 0.07

    def log_measure(rows):
        return (
            (family(rows).real * 2 - 2 * torch.tensor(scales, dtype=torch.float64)).exp()
            @ torch.tensor(coefficients, dtype=torch.float64)
            + epsilon * space.constrained_proposal.log_probability(rows).exp()
        ).log()

    sampler = GuidedMixture(
        mode="metropolis",
        fixed_component_log_scales=scales,
        component_weights=coefficients,
        guide_strength=epsilon,
        n_discard=3,
        n_chains=4,
    )
    generator = torch.Generator().manual_seed(721)
    state, _ = sampler.warmup_measure(space, family, n_sweeps=3, generator=generator)
    draws, _ = sampler.sample_measure(space, family, n_samples=24, generator=generator, state=state)
    torch.testing.assert_close(draws.log_measure, log_measure(draws.configurations))

    counts = torch.arange(1, len(x) + 1)
    coalesced = MeasureBatch(
        x, log_measure(x), weights=log_measure(x).exp() / counts, counts=counts
    )
    assert coalesced.weights is not None
    ordered = torch.repeat_interleave(x, counts, dim=0)
    expanded = MeasureBatch(
        ordered,
        log_measure(ordered),
        weights=torch.repeat_interleave(coalesced.weights, counts),
    )
    raw = estimate_subspace(H, states=family, sampling=expanded)
    packed = estimate_subspace(H, states=family, sampling=coalesced)
    exact = estimate_subspace(H, states=family, sampling=ExactSum())
    torch.testing.assert_close(packed.energies, exact.energies)
    torch.testing.assert_close(packed.overlap, raw.overlap)
    torch.testing.assert_close(packed.hamiltonian, raw.hamiltonian)
    for key in ("ritz_importance_ess", "ritz_max_importance_weight", "state_importance_ess"):
        np.testing.assert_allclose(packed.sampling_diagnostics[key], raw.sampling_diagnostics[key])
    assert packed.sampling_diagnostics["n_distinct_physical_rows_local"] == len(x)
    assert raw.sampling_diagnostics["n_distinct_physical_rows_local"] == len(x)
    # A chain observed once cannot establish a lack of movement. Ignore zero mass.
    rows = x[[0, 0, 1, 2, 3, 4]]
    sparse = MeasureBatch(
        rows,
        log_measure(rows),
        weights=torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        chain_ids=torch.tensor([5, 5, 6, 6, 7, 5]),
    )
    info = estimate_subspace(H, states=family, sampling=sparse).sampling_diagnostics
    assert info["n_distinct_physical_rows_local"] == 4
    assert info["n_chains_with_multiple_draws_local"] == 2
    assert info["n_static_chains_local"] == 1

    timed = replace(expanded, time_ids=torch.zeros(len(ordered), dtype=torch.int64))
    assert expanded.weights is not None and timed.time_ids is not None
    ordered_twice = MeasureBatch(
        torch.cat((ordered, ordered)),
        torch.cat((timed.log_measure, timed.log_measure)),
        weights=torch.cat((expanded.weights, expanded.weights)),
        time_ids=torch.cat((timed.time_ids, timed.time_ids + 1)),
    )
    drift = estimate_subspace(H, states=family, sampling=ordered_twice).sampling_diagnostics
    np.testing.assert_allclose(drift["ritz_time_halves"]["root_drift"], 0.0, atol=1e-12)

    with torch.no_grad():
        next(family.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="fixed mixture is stale"):
        sampler.sample_measure(space, family, n_samples=4, generator=generator, state=state)


class _TableState(nn.Module):
    """Complete finite-space complex amplitude table for independent math oracles."""

    def __init__(self, space, real_init, imag_init=None):
        super().__init__()
        self.space = space
        self.re = nn.Parameter(torch.as_tensor(real_init, dtype=torch.float64).clone())
        self.im = (
            nn.Parameter(torch.as_tensor(imag_init, dtype=torch.float64).clone())
            if imag_init is not None
            else None
        )

    def _raw(self, x):
        idx = self.space.index.rank(x)
        return self.re[idx] if self.im is None else torch.complex(self.re[idx], self.im[idx])

    def amplitude(self, x, *, log_scale=0.0):
        val = self._raw(x)
        scale = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
        return val * (-scale).exp()

    def forward(self, x):
        val = self._raw(x)
        mag = val.abs()
        phase = val.angle() if val.is_complex() else (val < 0).to(torch.float64) * torch.pi
        return torch.complex(mag.log(), torch.where(mag == 0, 0.0, phase))


class _DenseOp:
    """Small exact dense Hermitian or non-Hermitian matrix operator on a finite Space."""

    def __init__(self, space, matrix):
        self.space = space
        arr = np.asarray(matrix)
        self.dtype = torch.complex128 if np.iscomplexobj(arr) else torch.float64
        self._mat = torch.as_tensor(arr, dtype=self.dtype)

    def connections(self, x, *, execution="auto"):
        idx = self.space.index.rank(x)
        d = self._mat.shape[0]
        all_s = self.space.index.unrank(torch.arange(d, device=x.device))
        diags = self._mat[idx, idx]
        r_states, r_vals, counts = [], [], []
        for r in idx.tolist():
            row = self._mat[r]
            cols = ((torch.arange(d) != r) & (row != 0)).nonzero(as_tuple=False).squeeze(-1)
            counts.append(len(cols))
            if len(cols):
                r_states.append(all_s[cols])
                r_vals.append(row[cols])
        offsets = torch.zeros(len(idx) + 1, dtype=torch.int64, device=x.device)
        if len(idx):
            offsets[1:] = torch.tensor(counts, dtype=torch.int64).cumsum(0)
        states = (
            torch.cat(r_states, dim=0)
            if r_states
            else torch.empty((0, x.shape[1]), dtype=torch.int64, device=x.device)
        )
        vals = (
            torch.cat(r_vals, dim=0)
            if r_vals
            else torch.empty(0, dtype=self.dtype, device=x.device)
        )
        return Connections(diagonal=diags, row_offsets=offsets, states=states, values=vals)


class _SharedMultiHead(nn.Module):
    """Ordinary PyTorch module with a shared trunk and K complex heads."""

    def __init__(self, space, n_states, hidden=12, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.space = space
        self.n_states = n_states
        n_sites = len(space.dims)
        d_loc = max(space.dims)
        self.d_loc = d_loc
        self.trunk = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, 2 * n_states, dtype=torch.float64)

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        out = self.head(self.trunk(feat)).reshape(len(x), self.n_states, 2)
        return torch.complex(out[..., 0], out[..., 1])


class _PlainCorrelator(nn.Module):
    """Ordinary nn.Module correlator returning complex log amplitudes [B]."""

    def __init__(self, n_sites=3, d_loc=4, hidden=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.d_loc = d_loc
        self.net = nn.Sequential(
            nn.Linear(n_sites * d_loc, hidden, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hidden, 2, dtype=torch.float64),
        )

    def forward(self, x):
        feat = torch.nn.functional.one_hot(x, self.d_loc).to(torch.float64).flatten(1)
        la, ph = self.net(feat).unbind(-1)
        return torch.complex(la, ph)


def _fd_grad(obj, H, state, eps=1e-6):
    ev = obj.evaluate(H, state, need_tangent=False)
    layout = ev.layout
    base = layout.pack_parameters()
    fd = torch.zeros_like(base)
    for idx in range(len(base)):
        for sign, coef in ((+1.0, 1.0), (-1.0, -1.0)):
            vec = base.clone()
            vec[idx] += sign * eps
            with torch.no_grad():
                for p, v in zip(layout.parameters, layout.unflatten(vec), strict=True):
                    p.copy_(v)
            fd[idx] += coef * obj.evaluate(H, state, need_tangent=False).loss.item() / (2 * eps)
    with torch.no_grad():
        for p, v in zip(layout.parameters, layout.unflatten(base), strict=True):
            p.copy_(v)
    return ev, fd


def _independent_spin_square(x, n_sites):
    def step(bits, mode, create):
        if bool(bits & (1 << mode)) == create:
            return None
        return bits ^ (1 << mode), (-1) ** ((bits & ((1 << mode) - 1)).bit_count())

    def ladder(bits, up):
        out = {}
        for orb in range(n_sites):
            a, b = 2 * orb, 2 * orb + 1
            ann, cre = (b, a) if up else (a, b)
            first = step(bits, ann, False)
            if first is not None:
                second = step(first[0], cre, True)
                if second is not None:
                    out[second[0]] = first[1] * second[1]
        return out

    bitstrings = [sum(n << (2 * j) for j, n in enumerate(row)) for row in x.tolist()]
    pos = {b: i for i, b in enumerate(bitstrings)}
    mat = np.zeros((len(x), len(x)))
    for i, (row, b) in enumerate(zip(x.tolist(), bitstrings, strict=True)):
        mz = sum((n & 1) - (n >> 1) for n in row) / 2
        mat[i, i] = mz**2
        for up in (True, False):
            for mid, c1 in ladder(b, up).items():
                for dst, c2 in ladder(mid, not up).items():
                    mat[pos[dst], i] += 0.5 * c1 * c2
    return mat


# ---------------------------------------------------------------------------
# U1: Objective math, gauge invariance, K=1, and explicit SR/MinSR/MatrixFree
# ---------------------------------------------------------------------------
def test_excited_objective_math():
    from nqs_torch.gradient._amplitude import scaled_det_and_action

    rng = np.random.default_rng(101)
    space = Space([[Q(groups=())] * 4])
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H_np = 0.5 * (A + A.conj().T)
    H = _DenseOp(space, H_np)

    # Subcase U1.1: Route A complex source FD, gauge invariance, and explicit penalty in SR/MinSR/MF
    r0 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    r1 = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    psi = _TableState(space, rng.normal(size=4), rng.normal(size=4))
    f0 = StateCollection([r0]).clone_frozen(0)
    f1 = StateCollection([r1]).clone_frozen(0)
    st_a = MultiState(space, model=StateCollection([psi]), sampling=ExactSum())

    for label, obj in (
        ("state_sum", OverlapPenalty(references=[f0, f1], beta=[1.5, 2.2])),
        ("subspace_projector", SubspaceProjectorPenalty(references=[f0, f1], beta=1.9)),
    ):
        ev, fd = _fd_grad(obj, H, st_a)
        assert float((ev.force - fd).abs().max().item()) < 1e-7, f"[U1.1:{label}] FD mismatch"
        ev_t = obj.evaluate(H, st_a, need_tangent=True)
        assert ev_t.tangent is not None and ev_t.target is not None
        X = ev_t.tangent.design_matrix()
        assert float((X.T @ ev_t.target - ev_t.force).abs().max().item()) < 1e-11, (
            f"[U1.1:{label}] X^T y != g"
        )
        lam = 1e-2
        d_sr = solve_natural_gradient(
            SR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_min = solve_natural_gradient(
            MinSR(diag_shift=lam), force=ev_t.force, tangent=ev_t.tangent, target=ev_t.target
        )
        d_mf = solve_natural_gradient(
            MatrixFreeSR(diag_shift=lam, tolerance=1e-12, max_steps=200),
            force=ev_t.force,
            tangent=ev_t.tangent,
            target=ev_t.target,
        )
        assert float((d_sr.direction - d_min.direction).norm().item()) < 1e-10, (
            f"[U1.1:{label}] SR!=MinSR"
        )
        assert float((d_sr.direction - d_mf.direction).norm().item()) < 1e-9, (
            f"[U1.1:{label}] SR!=MF"
        )
        ev_zero = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
        d_zero = solve_natural_gradient(
            MinSR(diag_shift=lam),
            force=ev_zero.force,
            tangent=ev_zero.tangent,
            target=ev_zero.target,
        )
        assert float((d_min.direction - d_zero.direction).norm().item()) > 1e-3, (
            f"[U1.1:{label}] penalty was dropped by MinSR"
        )

    # Complex phase & amplitude scaling invariance of reference
    c_scale = 2.9 * np.exp(1j * 0.87)
    assert r0.im is not None
    vec0 = r0.re.detach().numpy() + 1j * r0.im.detach().numpy()
    f0_scaled = StateCollection(
        [_TableState(space, (c_scale * vec0).real, (c_scale * vec0).imag)]
    ).clone_frozen(0)
    ev1 = OverlapPenalty(references=[f0], beta=2.0).evaluate(H, st_a)
    ev2 = OverlapPenalty(references=[f0_scaled], beta=2.0).evaluate(H, st_a)
    assert abs(ev1.loss.item() - ev2.loss.item()) < 1e-13, (
        "[U1.1] reference phase/scale not invariant"
    )
    assert float((ev1.force - ev2.force).abs().max().item()) < 1e-13

    # Subcase U1.2: NES K=1 degeneration equals Route A (beta=0)
    ev_a0 = OverlapPenalty(references=[], beta=0.0).evaluate(H, st_a, need_tangent=True)
    ev_b1 = NES(energy_reduction="sum").evaluate(H, st_a, need_tangent=True)
    assert abs(ev_a0.loss.item() - ev_b1.loss.item()) < 1e-13, "[U1.2] K=1 loss mismatch"
    assert float((ev_a0.force - ev_b1.force).abs().max().item()) < 1e-12, (
        "[U1.2] K=1 force mismatch"
    )
    assert ev_a0.tangent is not None
    X_a0 = ev_a0.tangent.design_matrix()
    G_a0 = X_a0.T @ X_a0
    assert ev_b1.tangent is not None
    X_b1 = ev_b1.tangent.design_matrix()
    G_b1 = X_b1.T @ X_b1
    assert float((G_a0 - G_b1).abs().max().item()) < 1e-12, "[U1.2] K=1 metric mismatch"

    one_state = MultiState(
        space,
        model=st_a.model,
        sampling=NESMetropolis(mode="guided", n_chains=4, n_discard=2),
        n_samples=12,
        seed=184,
    )
    guided = ExcitedVMC(
        H,
        state=one_state,
        objective=NES(),
        optimizer=torch.optim.SGD(one_state.model.parameters(), lr=1e-3),
        preconditioner=MinSR(diag_shift=1e-2),
    )
    guided.step()
    assert guided.iteration == 1

    # Subcase U1.3: NES K=2,3 sum vs mean scaling, FD, and tuple expectation identity E[Phi^{-1} B] = S^{-1} H
    fam2 = StateCollection(
        [_TableState(space, rng.normal(size=4), rng.normal(size=4)) for _ in range(2)]
    )
    st2 = MultiState(space, model=fam2, sampling=ExactSum())
    ev_sum, fd_sum = _fd_grad(NES(energy_reduction="sum"), H, st2)
    ev_mean = NES(energy_reduction="mean").evaluate(H, st2, need_tangent=True)
    ev_sum_t = NES(energy_reduction="sum").evaluate(H, st2, need_tangent=True)
    assert float((ev_sum.force - fd_sum).abs().max().item()) < 1e-7, "[U1.3] NES FD mismatch"
    assert abs(ev_sum.loss.item() - 2.0 * ev_mean.loss.item()) < 1e-12, "[U1.3] mean reduction loss"
    assert float((ev_sum.force - 2.0 * ev_mean.force).abs().max().item()) < 1e-12, (
        "[U1.3] mean force"
    )
    assert ev_sum_t.tangent is not None
    X_sum = ev_sum_t.tangent.design_matrix()
    G_sum = X_sum.T @ X_sum
    assert ev_mean.tangent is not None
    X_mean = ev_mean.tangent.design_matrix()
    G_mean = X_mean.T @ X_mean
    assert float((G_sum - 2.0 * G_mean).abs().max().item()) < 1e-12, "[U1.3] mean metric scaling"

    # R4/§2.4: sum vs mean with scaled ridge (lambda_mean = lambda_sum / K) yields identical direction,
    # whereas fixed absolute ridge yields a distinct direction
    sol_sum = solve_natural_gradient(
        SR(diag_shift=0.04), force=ev_sum_t.force, tangent=ev_sum_t.tangent, target=ev_sum_t.target
    )
    sol_mean_scaled = solve_natural_gradient(
        SR(diag_shift=0.02), force=ev_mean.force, tangent=ev_mean.tangent, target=ev_mean.target
    )
    sol_mean_abs = solve_natural_gradient(
        SR(diag_shift=0.04), force=ev_mean.force, tangent=ev_mean.tangent, target=ev_mean.target
    )
    torch.testing.assert_close(sol_sum.direction, sol_mean_scaled.direction, atol=1e-11, rtol=1e-11)
    assert float((sol_sum.direction - sol_mean_abs.direction).abs().max().item()) > 1e-4, (
        "[U1.3] fixed absolute ridge must differ between sum and mean reductions"
    )

    # Tuple expectation identity E_det[Phi^{-1} B] == S^{-1} H
    x_all = space.index.unrank(torch.arange(4))
    with torch.no_grad():
        Psi = fam2.amplitude(x_all)
        HPsi = apply_operator(H, fam2, x_all)
        S_ex = Psi.mH @ Psi
        H_ex = Psi.mH @ HPsi
        all_t = torch.tensor([[i, j] for i in range(4) for j in range(4)], dtype=torch.int64)
        Phi_t, B_t = Psi[all_t], HPsi[all_t]
        w_t = node_safe_det(Phi_t).abs().square()
        nz = w_t > 1e-24
        mean_L = (
            (w_t[nz] / w_t[nz].sum())[:, None, None] * torch.linalg.solve(Phi_t[nz], B_t[nz])
        ).sum(dim=0)
        assert float((mean_L - torch.linalg.solve(S_ex, H_ex)).abs().max().item()) < 1e-12, (
            "[U1.3] tuple expectation identity failed"
        )
        # Independent NumPy matrix mean and Born weights, with no training derivatives.
        phi_np = Psi.numpy()[all_t.numpy()]
        weights_np = np.abs(np.linalg.det(phi_np)) ** 2
        keep = all_t[:, 0] != all_t[:, 1]
        born = TupleBatch(
            x_all[all_t[keep]],
            torch.tensor(np.log(weights_np[keep])),
            weights=torch.tensor(weights_np[keep]),
        )
        full_weights = torch.tensor(weights_np).masked_fill(~keep, 0.0)
        padded_born = TupleBatch(x_all[all_t], full_weights.log(), weights=full_weights)
        expected = np.linalg.eigvals(
            np.linalg.solve(
                Psi.numpy().conj().T @ Psi.numpy(), Psi.numpy().conj().T @ H_np @ Psi.numpy()
            )
        )
        for chunk in (1, 2, 3, 32):
            matrix = estimate_nes_matrix(H, states=fam2, sampling=born, chunk_size=chunk)
            np.testing.assert_allclose(
                matrix.eigenvalues.numpy(),
                expected[np.argsort(expected.real)],
                atol=1e-11,
                rtol=1e-11,
            )
            assert matrix.n_tuples == 12 and matrix.relative_eigen_residual < 1e-12
        padded = estimate_nes_matrix(H, states=fam2, sampling=padded_born, chunk_size=3)
        torch.testing.assert_close(padded.matrix, matrix.matrix, atol=1e-11, rtol=1e-11)
        bad_weights = full_weights.clone()
        bad_weights[0] = 1.0
        with pytest.raises(NumericalValueError, match="singular Phi"):
            estimate_nes_matrix(H, states=fam2, sampling=replace(padded_born, weights=bad_weights))

    for chunk in (1, 2, 3, 32):
        born_state = MultiState(
            space, model=fam2, sampling=NESMetropolis(mode="born"), n_samples=12, chunk_size=chunk
        )
        born_state.set_fixed_batch(born)
        actual = NES().evaluate(H, born_state, need_tangent=True)
        assert actual.tangent is not None and actual.target is not None
        design = actual.tangent.design_matrix()
        torch.testing.assert_close(actual.loss, ev_sum_t.loss, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(actual.force, ev_sum_t.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(design.T @ actual.target, actual.force, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(design.T @ design, G_sum, atol=1e-9, rtol=1e-9)

    born_state.set_fixed_batch(padded_born)
    padded_objective = NES().evaluate(H, born_state, need_tangent=True)
    assert padded_objective.tangent is not None
    torch.testing.assert_close(padded_objective.force, actual.force, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(padded_objective.tangent.design_matrix(), design)

    class _LogPair(nn.Module):
        def __init__(self, column):
            super().__init__()
            self.column = column
            self.theta = nn.Parameter(torch.tensor([0.0, -200.0], dtype=torch.float64))

        def forward(self, x):
            i = x[:, 0]
            vals = self.theta[i // 4]
            return vals.masked_fill(i % 4 != self.column, -torch.inf)

        def amplitude(self, x, *, log_scale=0.0):
            return (self(x) - log_scale).exp()

    scaled_space = Space([[Q(groups=())] * 8])
    scaled_h = _DenseOp(scaled_space, np.diag([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0]))
    heads = [_LogPair(i) for i in range(4)]
    family = StateCollection(heads)
    scaled = MultiState(
        scaled_space, model=family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    scaled.set_fixed_batch(
        TupleBatch(
            torch.arange(8).reshape(2, 4, 1),
            torch.tensor([0.0, -1600.0], dtype=torch.float64),
        )
    )
    result = NES().evaluate(scaled_h, scaled, need_tangent=True)
    assert result.tangent is not None and result.target is not None
    # Both measure-normalized determinants equal one; the action is 10 and 14.
    expected = torch.tensor([-2.0, 2.0] * 4, dtype=torch.float64)
    torch.testing.assert_close(result.loss, expected.new_tensor(12.0), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(result.force, expected, atol=1e-12, rtol=1e-12)
    x_design = result.tangent.design_matrix()
    assert x_design.square().sum() > 0
    torch.testing.assert_close(x_design.T @ result.target, expected, atol=1e-12, rtol=1e-12)

    # A finite weak row can underflow before the determinant and still carry an exact action.
    with torch.no_grad():
        for head in heads:
            head.theta[1] = -800.0
    weak = TupleBatch(
        torch.arange(8).reshape(2, 4, 1),
        torch.tensor([0.0, -6400.0], dtype=torch.float64),
    )
    for mode in ("born", "guided"):
        run = MultiState(
            scaled_space, model=family, sampling=NESMetropolis(mode=mode), n_samples=2, chunk_size=4
        )
        run.set_fixed_batch(weak)
        result = NES().evaluate(scaled_h, run, need_tangent=True)
        assert result.tangent is not None and result.target is not None
        design = result.tangent.design_matrix()
        torch.testing.assert_close(result.loss, expected.new_tensor(12.0), atol=1e-12, rtol=0)
        torch.testing.assert_close(result.force, expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(design.T @ result.target, expected, atol=1e-12, rtol=0)
    matrix = estimate_nes_matrix(scaled_h, states=family, sampling=weak, chunk_size=4)
    torch.testing.assert_close(
        matrix.eigenvalues.real, expected.new_tensor([1.5, 2.5, 3.5, 4.5]), atol=1e-12, rtol=0
    )

    class _WidePair(nn.Module):
        def __init__(self, column):
            super().__init__()
            self.column = column
            self.theta = nn.Parameter(torch.tensor([0.0, -800.0], dtype=torch.float64))

        def forward(self, x):
            index = x[:, 0]
            diagonal = index % 2 == self.column
            log_values = self.theta[index // 2]
            return torch.where(
                diagonal, log_values, (log_values - 1400).masked_fill(index < 2, -torch.inf)
            )

        def amplitude(self, x, *, log_scale=0.0):
            return (self(x) - log_scale).exp()

    # Keeping both finite entries in each weak row gives a raw product above FP64.
    # The guide-normalized determinant and its first derivative are both finite.
    wide_space = Space([[Q(groups=())] * 4])
    wide_h = _DenseOp(wide_space, np.diag([1.0, 2.0, 4.0, 5.0]))
    wide = MultiState(
        wide_space,
        model=StateCollection([_WidePair(0), _WidePair(1)]),
        sampling=NESMetropolis(mode="guided"),
        n_samples=2,
    )
    wide.set_fixed_batch(
        TupleBatch(torch.arange(4).reshape(2, 2, 1), expected.new_tensor([0.0, -3200.0]))
    )
    result = NES().evaluate(wide_h, wide, need_tangent=True)
    assert result.tangent is not None and result.target is not None
    assert result.diagnostics["n_scaled_det_fallback"] == 1
    wide_force = expected.new_tensor([-3.0, 3.0] * 2)
    torch.testing.assert_close(result.loss, expected.new_tensor(6.0), atol=2e-12, rtol=0)
    torch.testing.assert_close(result.force, wide_force, atol=2e-12, rtol=0)
    design = result.tangent.design_matrix()
    torch.testing.assert_close(design.T @ result.target, wide_force, atol=2e-12, rtol=0)
    direction = expected.new_tensor([1.0, 2.0, -1.0, 3.0])
    torch.testing.assert_close(
        result.tangent.jvp(direction), design @ direction, atol=2e-12, rtol=0
    )
    torch.testing.assert_close(
        result.tangent.adjoint(result.target), wide_force, atol=2e-12, rtol=0
    )

    # A moving node retains a finite action after out-of-range terms cancel.
    pole = math.exp(400.0)
    nodal_phi = expected.new_full((2, 2), pole)
    nodal_action = expected.new_tensor([[math.exp(500), math.exp(500)], [1 / pole, 0.0]])
    det, action = scaled_det_and_action(nodal_phi, nodal_action, expected.new_tensor(0.0))
    torch.testing.assert_close(det, expected.new_tensor(0.0))
    torch.testing.assert_close(action, expected.new_tensor(-1.0))

    # Shrink before rotating a cotangent or tangent with finite FP64 components.
    size = math.exp(550.0)
    phase = complex(1, 1) / math.sqrt(2)
    complex_phi = torch.diag(torch.tensor([size, size * phase], dtype=torch.complex128))
    complex_direction = torch.zeros_like(complex_phi)
    huge_cotangent = complex_phi.new_tensor(complex(1.5e308, 1.5e308))
    complex_direction[0, 0] = huge_cotangent
    log_multiplier = expected.new_tensor(-1100.0)

    def normalized_det(matrix):
        return node_safe_det(matrix, log_multiplier=log_multiplier)

    jvp = torch.func.jvp(normalized_det, (complex_phi,), (complex_direction,))[1]
    vjp = torch.autograd.grad(
        normalized_det(complex_phi.requires_grad_()), complex_phi, huge_cotangent
    )[0]
    shrunk = 1.5e308 * math.exp(-550.0)
    torch.testing.assert_close(
        jvp, complex_phi.new_tensor(complex(shrunk, shrunk) * phase), rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        vjp[0, 0],
        complex_phi.new_tensor(complex(shrunk, shrunk) * phase.conjugate()),
        rtol=1e-12,
        atol=0,
    )

    two_state_space = Space([[Q(groups=())] * 5])
    high = math.exp(600.0)
    high_action = np.diag([1.0, 2.0, 0.0, 0.0, 0.0])
    high_action[2, 4] = high_action[4, 2] = 1.0
    strong_action = _DenseOp(two_state_space, high_action)
    strong_family = StateCollection(
        [
            _TableState(two_state_space, [1.0, 0.0, 1.0, 0.0, high]),
            _TableState(two_state_space, [0.0, 1.0, 0.0, math.exp(-400.0), 0.0]),
        ]
    )
    strong_family.requires_grad_(False)
    strong = MultiState(
        two_state_space, model=strong_family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    strong.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1),
            torch.tensor([0.0, -800.0], dtype=torch.float64),
        )
    )
    result = NES().evaluate(strong_action, strong)
    # The large raw action is multiplied by one small cofactor. Scaling each
    # matrix entry by exp(200) would overflow before forming that product.
    torch.testing.assert_close(
        result.loss, expected.new_tensor((3.0 + high) / 2), rtol=1e-12, atol=0
    )

    diagonal = _DenseOp(two_state_space, np.diag([1.0, 2.0, 3.0, 4.0, 0.0]))
    nodal_family = StateCollection(
        [
            _TableState(two_state_space, [1.0, 0.0, 0.0, 0.0, 0.0]),
            _TableState(two_state_space, [0.0, 1.0, 1.0, 1.0, 0.0]),
        ]
    )
    nodal = MultiState(
        two_state_space, model=nodal_family, sampling=NESMetropolis(mode="guided"), n_samples=2
    )
    nodal.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1), torch.tensor([0.0, -3200.0], dtype=torch.float64)
        )
    )
    result = NES().evaluate(diagonal, nodal, need_tangent=True)
    torch.testing.assert_close(result.loss, expected.new_tensor(3.0))
    torch.testing.assert_close(result.force, torch.zeros_like(result.force))

    class _WideTangent(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((), dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            label = x[:, 0]
            primal = ((label == 0) | (label == 2)).to(torch.float64)
            slope = (label == 2).to(torch.float64) * math.exp(350.0)
            return (primal + self.weight * slope) * (-torch.as_tensor(log_scale)).exp()

        def forward(self, x):
            return self.amplitude(x).abs().log()

    frozen_tail = _TableState(two_state_space, [0.0, 1.0, 0.0, math.exp(-720.0), 0.0])
    frozen_tail.requires_grad_(False)
    wide = MultiState(
        two_state_space,
        model=StateCollection([_WideTangent(), frozen_tail]),
        sampling=NESMetropolis(mode="guided"),
        n_samples=2,
    )
    wide.set_fixed_batch(
        TupleBatch(
            torch.arange(4).reshape(2, 2, 1), torch.tensor([0.0, -1440.0], dtype=torch.float64)
        )
    )
    result = NES().evaluate(diagonal, wide, need_tangent=True)
    assert result.tangent is not None
    design = result.tangent.design_matrix()
    jvp = result.tangent.jvp(torch.ones((1,), dtype=torch.float64))
    realified = torch.cat((jvp.real, jvp.imag)) if jvp.is_complex() else jvp
    torch.testing.assert_close(realified, design[:, 0], rtol=1e-10, atol=0)
    assert bool(jvp.square().isfinite().all())


# ---------------------------------------------------------------------------
# U2: Cross-state raw H action, semistochastic unbiasedness, and discrete nodes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_direct_multicolumn_action_uses_node_safe_complex_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(1, 1))
    h1 = np.array([[0.3, 0.05, 0], [0.05, -0.2, 0], [0, 0, 0.1]])
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=np.zeros((3,) * 4), ecore=0.7)
    configs = H.space.index.unrank(torch.arange(3)).to(device)
    raw = np.array([[0, 1j], [1, -2j], [-0.5j, 1]])
    family = StateCollection([_TableState(H.space, col.real, col.imag) for col in raw.T]).to(device)
    scales = torch.tensor([[0.0, 0.5], [0.1, -0.3], [-0.2, 0.2]], device=device)
    # Each connected row has only one weak event. Importance sampling is exact even for one draw.
    with torch.no_grad():
        expected = apply_operator(H, family, configs, log_scale=scales, execution="torch")
        got = apply_operator(
            H,
            family,
            configs,
            log_scale=scales,
            method="direct",
            threshold=0.1,
            n_draws=3,
            generator=torch.Generator(device=device).manual_seed(17),
        )
    torch.testing.assert_close(got, expected, atol=1e-14, rtol=1e-13)


def test_born_minsr_fits_either_blocks_or_tangent_products(monkeypatch):
    rng = np.random.default_rng(92)
    dimension, n_tuples, n_states = 128, 32, 4
    space = Space([[Q(groups=())] * dimension])
    x = space.index.unrank(torch.arange(dimension)).reshape(n_tuples, n_states, 1)
    H = _DenseOp(space, np.diag(rng.normal(size=dimension)))
    models = [
        _TableState(space, rng.normal(size=dimension), rng.normal(size=dimension))
        for _ in range(n_states)
    ]
    state = MultiState(
        space,
        model=StateCollection(models),
        sampling=NESMetropolis(mode="born"),
        chunk_size=n_states * 2,
        n_samples=n_tuples,
    )
    state.set_fixed_batch(TupleBatch(x, torch.zeros(n_tuples, dtype=torch.float64)))
    evaluation = NES(energy_reduction="mean").evaluate(H, state, need_tangent=True)
    tangent = evaluation.tangent
    assert tangent is not None and tangent.design_blocks_fn is not None
    assert evaluation.target is not None
    design = tangent.design_matrix()
    torch.testing.assert_close(torch.cat(tuple(tangent.design_blocks_fn()), dim=1), design)

    def solve(solver):
        return solve_natural_gradient(
            solver, tangent=tangent, force=evaluation.force, target=evaluation.target
        )

    expected = solve(MinSR(diag_shift=0.1))
    tangent.release_cache()

    def unexpected_design():
        pytest.fail("bounded MinSR materialized the complete design")

    monkeypatch.setattr(tangent, "design_fn", unexpected_design)
    for solver in (
        MinSR(diag_shift=0.1, memory_budget_bytes=500_000),
        MinSR(diag_shift=0.1, memory_budget_bytes=160_000),
        MinSR(diag_shift=0.1, memory_budget_bytes=100_000, solver="cg", tolerance=1e-10),
    ):
        actual = solve(solver)
        torch.testing.assert_close(actual.direction, expected.direction, atol=1e-9, rtol=1e-9)
        assert actual.residual < 1e-9


def test_cross_state_action_and_nodes():
    rng = np.random.default_rng(202)
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    d = len(x_all)

    space_axis = Space([[Q(groups=())] * 2])
    x_axis = torch.tensor([[0], [1]], dtype=torch.int64)
    phase = 3e-13
    raw = np.array([[2.0, np.exp(1j * phase)], [1.0j, -4.0 + 0j]])
    family_axis = StateCollection([_TableState(space_axis, col.real, col.imag) for col in raw.T])
    scales = torch.tensor(np.log([2.0, 4.0]))
    with pytest.raises(ValueError, match="ambiguous"):
        family_axis.amplitude(x_axis, log_scale=scales)
    with pytest.raises(ValueError, match="ambiguous"):
        apply_operator(_DenseOp(space_axis, np.eye(2)), family_axis, x_axis, log_scale=scales)
    h_axis = np.array([[1.0, 0.5], [0.5, 2.0]])
    for chunk in (1, 2, 3, 32):
        with torch.no_grad():
            got = apply_operator(
                _DenseOp(space_axis, h_axis),
                family_axis,
                x_axis,
                log_scale=scales[None],
                chunk_size=chunk,
            )
        np.testing.assert_allclose(got.numpy(), (h_axis @ raw) / [2.0, 4.0], rtol=1e-14, atol=1e-15)
        duplicate = family_axis.amplitude(x_axis[:1].expand(2, 1), log_scale=scales[None])
        torch.testing.assert_close(duplicate[0], duplicate[1], atol=0, rtol=0)
    torch.testing.assert_close(
        family_axis.amplitude(x_axis, log_scale=scales[:, None]),
        torch.tensor(raw / np.array([[2.0], [4.0]])),
    )

    class _ScalarScale(nn.Module):
        base: torch.Tensor

        def __init__(self):
            super().__init__()
            self.offset = nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.register_buffer("base", torch.tensor([-800.0, 800.0], dtype=torch.float64))

        def forward(self, x):
            return (self.base + self.offset)[x[:, 0]]

        def amplitude(self, x, *, log_scale=0.0):
            assert torch.as_tensor(log_scale).ndim == 0
            return (self(x) - log_scale).exp()

    scalar_model = _ScalarScale()
    extreme_action = apply_operator(
        _DenseOp(space_axis, np.diag([-1.0, 2.0])),
        StateCollection([scalar_model]),
        x_axis,
        log_scale=scalar_model.base[:, None],
        chunk_size=2,
    )
    expected = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    torch.testing.assert_close(extreme_action[:, 0].real, expected)
    (grad_scalar,) = torch.autograd.grad(extreme_action.real.sum(), scalar_model.offset)
    torch.testing.assert_close(grad_scalar, expected)

    coefficient = torch.tensor([-1e-300], dtype=torch.float64)
    combination = StateCollection([scalar_model]).linear_combination(coefficient)
    expected_amp = -(800.0 + coefficient.abs().log()).exp()
    mixed_amp = combination.amplitude(x_axis[1:])
    torch.testing.assert_close(mixed_amp, expected_amp)
    (mixed_grad,) = torch.autograd.grad(mixed_amp.sum(), scalar_model.offset)
    torch.testing.assert_close(
        mixed_grad, torch.cat((torch.zeros_like(expected_amp), expected_amp))
    )

    class _TinyPhase(nn.Module):
        def forward(self, x):
            imag = x.to(torch.float64)[:, 0] * 3e-13
            return torch.complex(torch.zeros_like(imag), imag)

    with torch.no_grad():
        actual = apply_operator(_DenseOp(space_axis, np.eye(2)), _TinyPhase(), x_axis)
    torch.testing.assert_close(
        actual.imag, torch.tensor([0.0, 3e-13], dtype=torch.float64), atol=1e-25, rtol=1e-14
    )

    # Subcase U2.1: Raw multi-column action with single-entry zero (Phi_{0,0}=0) vs independent H.to_dense()
    c_re = rng.normal(size=(d, 3))
    c_im = rng.normal(size=(d, 3))
    c_re[0, 0] = 0.0
    c_im[0, 0] = 0.0
    fam = StateCollection([_TableState(space, c_re[:, a], c_im[:, a]) for a in range(3)])
    H_mat = H.to_scipy_csr().toarray()
    with torch.no_grad():
        B_exact = apply_operator(H, fam, x_all).numpy()
        assert float(np.max(np.abs(B_exact - H_mat @ (c_re + 1j * c_im)))) < 1e-13, (
            "[U2.1] raw action"
        )

        # Semistochastic action conditional expectation unbiasedness + zero double-counting
        gen = torch.Generator().manual_seed(77)
        acc = np.zeros_like(B_exact)
        n_rep = 400
        for _ in range(n_rep):
            b1, b2 = apply_operator_pair(H, fam, x_all, threshold=1.5, n_draws=16, generator=gen)
            acc += 0.5 * (b1.numpy() + b2.numpy())
        semi_err = float(np.max(np.abs(acc / n_rep - B_exact)))
        assert semi_err < 0.15, f"[U2.1] semistochastic action biased: {semi_err}"

        # P0-1 regression: NaN in forward/amplitude must raise NumericalValueError, never silently return 0
        class _NanAmpModel(nn.Module):
            def forward(self, x):
                return torch.full((len(x),), float("nan"), dtype=torch.float64, device=x.device)

            def amplitude(self, x, *, log_scale=0.0):
                return torch.full((len(x),), float("nan"), dtype=torch.float64, device=x.device)

        with pytest.raises(NumericalValueError, match="NaN|nonfinite"):
            apply_operator(H, _NanAmpModel(), x_all[:2])

        # P0-2 regression: repeated center rows with extreme per-row log_scale [-800, +800] must not overflow
        space_ext = Space([[Q(groups=())] * 2])
        H_ext = _DenseOp(space_ext, np.diag([1.0, 1.0]))

        class _ExtremeScaleModel(nn.Module):
            def forward(self, x):
                return torch.where(x[:, 0] == 0, 800.0, -800.0).to(torch.float64)

        x_dup = torch.tensor([[0], [1], [1]], dtype=torch.int64)
        sc_dup = torch.tensor([800.0, -800.0, -800.0], dtype=torch.float64)
        act_dup = apply_operator(H_ext, _ExtremeScaleModel(), x_dup, log_scale=sc_dup)
        torch.testing.assert_close(
            act_dup.real, torch.ones(3, dtype=torch.float64), atol=1e-12, rtol=1e-12
        )

    # Subcase U2.2: Cofactor JVP/VJP adjoint identity & det_action vs row_replacement at singular & near-zero
    for k in (1, 2, 3, 4):
        for kind in ("regular", "rank_k_minus_1", "near_zero"):
            M_np = rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k))
            if kind == "rank_k_minus_1":
                if k == 1:
                    M_np[:] = 0.0
                else:
                    M_np[0, -1] = 0.4 * M_np[0, 0] - 0.3j * M_np[0, 0]
            elif kind == "near_zero":
                if k == 1:
                    M_np[:] = 1e-12
                else:
                    M_np[0, -1] = M_np[0, 0] + 1e-11
            B_np = rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k))
            M = torch.tensor(M_np, dtype=torch.complex128, requires_grad=True)
            B = torch.tensor(B_np, dtype=torch.complex128)
            # Independent NumPy row replacements give the directional action.
            np_ref = np.zeros(2, dtype=np.complex128)
            for bi in range(2):
                for ri in range(k):
                    repl = M_np[bi].copy()
                    repl[ri, :] = B_np[bi, ri, :]
                    np_ref[bi] += np.linalg.det(repl)
            action = det_action(M.detach(), B)
            assert isinstance(action, torch.Tensor)
            assert float(np.max(np.abs(action.numpy() - np_ref))) < 1e-10, (
                f"[U2.2] det_action vs independent np.linalg.det mismatch K={k} {kind}"
            )
            assert (
                float((action - row_replacement_det_action(M.detach(), B)).abs().max().item())
                < 1e-10
            ), f"[U2.2] det_action mismatch K={k} {kind}"
            u = torch.tensor(
                rng.normal(size=(2, k, k)) + 1j * rng.normal(size=(2, k, k)), dtype=torch.complex128
            )
            v = torch.tensor(
                rng.normal(size=(2,)) + 1j * rng.normal(size=(2,)), dtype=torch.complex128
            )
            jv = torch.func.jvp(node_safe_det, (M.detach(),), (u,))[1]
            (vj,) = torch.autograd.grad(node_safe_det(M), M, grad_outputs=v)
            assert (
                abs(
                    float((v.conj() * jv).real.sum().item())
                    - float((vj.conj() * u).real.sum().item())
                )
                < 1e-11
            ), f"[U2.2] complex cofactor adjoint mismatch K={k} {kind}"

    dup = torch.tensor(
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 2, 3, 4], [5, 2, 1, 7]],
        dtype=torch.float64,
        requires_grad=True,
    )
    value = node_safe_det(dup)
    assert value == 0
    (gradient,) = torch.autograd.grad(value, dup)
    assert gradient[0].norm() > 0
    torch.testing.assert_close(gradient[0], -gradient[1], atol=1e-13, rtol=1e-13)

    # Subcase U2.3: Appendix A global determinant node counterexample
    space3 = Space([[Q(groups=())] * 3])
    H3 = _DenseOp(space3, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))

    class _NodePair(nn.Module):
        n_states = 2

        def __init__(self):
            super().__init__()
            self.space = space3
            self.theta = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def amplitude(self, x, *, log_scale=0.0):
            idx = x[:, 0]
            out = torch.zeros((len(x), 2), dtype=torch.float64, device=x.device)
            out[:, 0] = (idx == 0).to(torch.float64)
            out[:, 1] = (idx == 1).to(torch.float64) + self.theta * (idx == 2).to(torch.float64)
            sc = torch.as_tensor(log_scale, dtype=torch.float64, device=x.device)
            return out * (-(sc[None, :] if sc.ndim == 1 and len(sc) == 2 else sc)).exp()

        def forward(self, x):
            amp = self.amplitude(x)
            return torch.complex(amp.abs().log(), (amp < 0).to(torch.float64) * torch.pi)

    node_mod = _NodePair()
    x_tup = torch.tensor(
        [[[a], [b]] for a, b in itertools.product(range(3), repeat=2)], dtype=torch.int64
    )
    with torch.no_grad():
        om = node_safe_det(node_mod.amplitude(x_tup.reshape(-1, 1)).reshape(9, 2, 2))
        u_meas = om.square() + 0.1 / 9.0
        q_w = u_meas / u_meas.sum()
    st_g = MultiState(
        space3,
        model=node_mod,
        sampling=NESMetropolis(guide_strength=0.1, mode="guided", n_chains=4, n_discard=0),
        n_samples=9,
    )
    st_g.set_fixed_batch(TupleBatch(x_tup, u_meas.log(), weights=q_w))
    ev_g = NES().evaluate(H3, st_g, need_tangent=True)
    assert abs(ev_g.force.item() - 2.0) < 1e-12, f"[U2.3] guided node grad={ev_g.force.item()}"

    nz = om.abs() > 0
    st_b = MultiState(
        space3,
        model=node_mod,
        sampling=NESMetropolis(mode="born", n_chains=4, n_discard=0),
        n_samples=int(nz.sum().item()),
    )
    st_b.set_fixed_batch(TupleBatch(x_tup[nz], om[nz].square().log()))
    ev_b = NES().evaluate(H3, st_b)
    assert abs(ev_b.force.item()) < 1e-12, (
        "[U2.3] naive Born restricted to support should miss node grad"
    )

    # Subcase U2.4: Differentiating a node without .amplitude raises ValueError (no silent zero grad)
    class _NoAmpNode(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, x):
            idx = x[:, 0]
            val = torch.where(idx == 0, torch.ones_like(self.p), self.p)
            return val.abs().log()

    st_noamp = MultiState(space3, model=StateCollection([_NoAmpNode()]), sampling=ExactSum())
    with pytest.raises(ValueError, match="amplitude"):
        OverlapPenalty().evaluate(H3, st_noamp)

    # Subcase U2.5 (197a218 protection): scale_amplitude negative-exponent backward, JVP, and vmap
    from nqs_torch._wavefunction import scale_amplitude

    limits = torch.tensor([torch.finfo(torch.float64).max, 5e-324, 0.0], dtype=torch.float64)
    shrink = torch.tensor(-0.6, dtype=torch.float64)
    expected_limits = limits * math.exp(-0.6)
    at_limits = scale_amplitude(limits.clone().requires_grad_(), shrink)
    torch.testing.assert_close(at_limits, expected_limits, atol=0, rtol=2e-15)
    zero = torch.zeros_like(limits, requires_grad=True)
    (cotangent,) = torch.autograd.grad(scale_amplitude(zero, shrink), zero, grad_outputs=limits)
    torch.testing.assert_close(cotangent, expected_limits, atol=0, rtol=2e-15)
    tangent = torch.func.jvp(lambda z: scale_amplitude(z, shrink), (zero.detach(),), (limits,))[1]
    torch.testing.assert_close(tangent, expected_limits, atol=0, rtol=2e-15)

    for exp_val in (-5.0, -50.0, 12.0):
        x_in = torch.tensor([1.5 + 0.5j, -0.7 + 0.2j], dtype=torch.complex128, requires_grad=True)
        sc_t = torch.tensor([exp_val, exp_val - 1.3], dtype=torch.float64, requires_grad=True)
        y_sc = scale_amplitude(x_in, sc_t)
        expected = x_in.detach() * sc_t.exp()
        torch.testing.assert_close(y_sc.detach(), expected, atol=1e-14, rtol=1e-13)
        cot = torch.tensor([0.3 - 0.4j, 0.8 + 0.1j], dtype=torch.complex128)
        g_x, g_scale = torch.autograd.grad(y_sc, (x_in, sc_t), grad_outputs=cot)
        torch.testing.assert_close(g_x, cot * sc_t.exp(), atol=1e-14, rtol=1e-13)
        torch.testing.assert_close(g_scale, (expected.conj() * cot).real, atol=1e-14, rtol=1e-13)
        u_dir = torch.tensor([0.2 + 0.7j, -0.5 + 0.3j], dtype=torch.complex128)
        jv_sc = torch.func.jvp(lambda z: scale_amplitude(z, sc_t), (x_in.detach(),), (u_dir,))[1]
        torch.testing.assert_close(jv_sc, u_dir * sc_t.exp(), atol=1e-14, rtol=1e-13)


# ---------------------------------------------------------------------------
# U3: Sampling measures, non-uniform guide, AR support counterexample, MH balance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nes_preserves_carried_tuples_after_whole_row_underflow(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device is unavailable")

    class LogRows(nn.Module):
        values: torch.Tensor

        def __init__(self, values):
            super().__init__()
            self.register_buffer("values", torch.tensor(values, device=device, dtype=torch.float64))

        def forward(self, x):
            return self.values[x[:, 0]]

    from nqs_torch.local_energy._action import _eval_family_polar_no_grad

    class RecoveredLogRows(LogRows):
        def amplitude(self, x, *, log_scale=0.0):
            assert len(x) == 1 and x[0, 0].item() == 1
            return torch.full_like(self(x), -5.0)

    class RecoveredPhase(LogRows):
        def forward(self, x):
            real = super().forward(x)
            phase = real.new_full(real.shape, math.inf)
            return torch.complex(real, phase)

        def amplitude(self, x, *, log_scale=0.0):
            part = self.values.new_full((len(x),), 1.5e308)
            return torch.complex(part, part)

    class FailsAfterNaN(LogRows):
        def forward(self, x):
            if x[0, 0].item() != 0:
                raise RuntimeError("later forward failure")
            return super().forward(x)

    repair = RecoveredLogRows([math.log(2.0), math.inf, -math.inf])
    rows = torch.arange(3, device=device).reshape(-1, 1)
    with torch.no_grad():
        units, shifts = _eval_family_polar_no_grad(repair, rows, 1)
        torch.testing.assert_close((units * shifts.exp())[:, 0], shifts.new_tensor([2, -5, 0]))
        repair.values[2] = math.nan
        with pytest.raises(NumericalValueError, match="NaN log amplitudes"):
            _eval_family_polar_no_grad(repair, rows, 1)
        units, shifts = _eval_family_polar_no_grad(RecoveredPhase([0.0]), rows[:1], 1)
        torch.testing.assert_close(
            units * (shifts - math.log(1.5e308)).exp(),
            units.new_full((1, 1), 1 + 1j),
            atol=1e-14,
            rtol=2e-13,
        )
        with pytest.raises(NumericalValueError, match="NaN log amplitudes"):
            _eval_family_polar_no_grad(FailsAfterNaN([math.nan]), rows[:2], 1)

    def identity(_, rows, *, generator):
        return rows, None

    delta = math.ldexp(1.0, -30)
    space = Space([[Q()] * 7])
    family = StateCollection(
        [
            LogRows([0.0, -math.inf, -800.0, -math.inf, -math.inf, 0.0, 0.0]),
            LogRows([-math.inf, 0.0, -1600.0, -800.0, -math.inf, math.log1p(-delta), 0.0]),
        ]
    )
    configs = torch.tensor([[[0], [1]], [[2], [3]], [[5], [6]]], device=device)
    born_log_measure = torch.tensor(
        [0.0, -3200.0, 2 * math.log(delta)], device=device, dtype=torch.float64
    )
    for mode in ("born", "guided"):
        starting, physical = configs, born_log_measure
        if mode == "guided":
            # A true zero row stays in the guided support with only the guide term.
            starting = torch.cat([starting, configs.new_tensor([[[4], [1]]])])
            physical = torch.cat([physical, born_log_measure.new_full((1,), -torch.inf)])
        sampler = NESMetropolis(
            mode=mode, rule=identity, guide_jump_prob=0.0, n_chains=len(starting), n_discard=0
        )
        batch, carried = sampler.sample_tuples(
            space,
            family,
            n_tuples=len(starting),
            generator=torch.Generator(device=device).manual_seed(901),
            state=TupleSamplerState(configurations=starting),
        )
        torch.testing.assert_close(batch.configurations, starting, atol=0, rtol=0)
        expected = physical
        if mode == "guided":
            guide_log_measure = expected.new_full(
                expected.shape, math.log(sampler.guide_strength / 49)
            )
            expected = torch.logaddexp(expected, guide_log_measure)
        regular = [0, 1, 3] if mode == "guided" else [0, 1]
        torch.testing.assert_close(
            batch.log_measure[regular], expected[regular], atol=1e-12, rtol=0
        )
        # Near cancellation amplifies entry rounding by the reciprocal determinant.
        near_node_tol = 8 * torch.finfo(torch.float64).eps / delta
        torch.testing.assert_close(batch.log_measure[2], expected[2], atol=near_node_tol, rtol=0)
        assert carried is not None and carried.accepted == carried.attempts == 2 * len(starting)

    def swap_to_node(_, rows, *, generator):
        return rows.new_tensor([4, 1, 2, 3, 0, 5, 6])[rows], None

    born = NESMetropolis(
        mode="born", rule=swap_to_node, guide_jump_prob=0.0, n_chains=3, n_discard=0
    )
    batch, carried = born.sample_tuples(
        space,
        family,
        n_tuples=3,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    torch.testing.assert_close(batch.configurations, configs, atol=0, rtol=0)
    assert carried is not None and (carried.accepted, carried.attempts) == (5, 6)

    from nqs_torch.sampler import _multistate

    equilibrate = _multistate.equilibrate_nes_tuples
    recovered_proposals = []

    def observe_gauge(phi, recovered):
        recovered_proposals.append(recovered.tolist())
        return equilibrate(phi, recovered)

    def propose_weak(_, rows, *, generator):
        return torch.where(rows == 0, 2, rows), None

    with monkeypatch.context() as patch:
        patch.setattr(_multistate, "equilibrate_nes_tuples", observe_gauge)
        starting = configs[:1]
        batch, _ = NESMetropolis(
            mode="born", rule=propose_weak, guide_jump_prob=0.0, n_chains=1, n_discard=0
        ).sample_tuples(
            space,
            family,
            n_tuples=1,
            generator=torch.Generator(device=device).manual_seed(901),
            state=TupleSamplerState(configurations=starting),
        )
    torch.testing.assert_close(batch.configurations, starting, atol=0, rtol=0)
    assert recovered_proposals == [[True]]

    # The three-column determinant has one nonzero term. Column scaling alone
    # lets LU round its weak row's pivot to zero.
    space = Space([[Q()] * 6])
    family = StateCollection(
        [
            LogRows([0.0, -math.inf, -math.inf, -800.0, -800.0, -math.inf]),
            LogRows([-math.inf, 0.0, -math.inf, -1550.0, -math.inf, 0.0]),
            LogRows([-math.inf, -math.inf, 0.0, -math.inf, -math.inf, 0.0]),
        ]
    )
    configs = torch.arange(6, device=device).reshape(2, 3, 1)
    born = NESMetropolis(mode="born", rule=identity, guide_jump_prob=0.0, n_chains=2, n_discard=0)
    batch, _ = born.sample_tuples(
        space,
        family,
        n_tuples=2,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    torch.testing.assert_close(batch.configurations, configs, atol=0, rtol=0)
    torch.testing.assert_close(
        batch.log_measure, batch.log_measure.new_tensor([0.0, -4700.0]), atol=2e-12, rtol=0
    )

    # Partial cancellation uses an initially underflowed entry in a normal row.
    space = Space([[Q()] * 5])
    family = StateCollection(
        [
            LogRows([0.0, -math.inf, 0.0, -800.0, -math.inf]),
            LogRows([-math.inf, 0.0, -800.0, math.log(2) - 1600.0, -800.0]),
        ]
    )
    configs = torch.arange(4, device=device).reshape(2, 2, 1)
    batch, _ = born.sample_tuples(
        space,
        family,
        n_tuples=2,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    torch.testing.assert_close(batch.configurations, configs, atol=0, rtol=0)
    torch.testing.assert_close(
        batch.log_measure, batch.log_measure.new_tensor([0.0, -3200.0]), atol=2e-12, rtol=0
    )

    class CrossAction:
        dtype = torch.float64

        def __init__(self, space):
            self.space = space

        def connections(self, rows, *, execution="auto"):
            indices = rows[:, 0]
            connected = (indices == 2) | (indices == 4)
            neighbors = (6 - indices[connected])[:, None]
            offsets = torch.cat((rows.new_zeros(1), connected.cumsum(0)))
            diag = torch.zeros(len(rows), dtype=self.dtype, device=rows.device)
            return Connections(diag, offsets, neighbors, diag.new_ones(len(neighbors)))

    # The bright tuple has zero action. The recovered tuple's trace is -1.
    operator = CrossAction(space)
    matrix = estimate_nes_matrix(operator, states=family, sampling=batch)
    torch.testing.assert_close(matrix.matrix.trace().real, batch.log_measure.new_tensor(-0.5))
    for mode in ("born", "guided"):
        state = MultiState(
            space, model=family, sampling=NESMetropolis(mode=mode), n_samples=2, device=device
        )
        state.set_fixed_batch(batch)
        result = NES().evaluate(operator, state)
        torch.testing.assert_close(result.loss, batch.log_measure.new_tensor(-0.5))

    # Both rows survive the common scale. Their weak column carries a finite determinant.
    family = StateCollection(
        [
            LogRows([0.0, -math.inf, 0.0, 0.0, 0.0]),
            LogRows([-math.inf, 0.0, -800.0, math.log(2) - 800.0, -800.0]),
        ]
    )
    batch, _ = born.sample_tuples(
        space,
        family,
        n_tuples=2,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    torch.testing.assert_close(batch.configurations, configs, atol=0, rtol=0)
    torch.testing.assert_close(
        batch.log_measure, batch.log_measure.new_tensor([0.0, -1600.0]), atol=2e-12, rtol=0
    )
    # In the original column gauge this off-diagonal action is larger than FP64.
    with pytest.raises(
        NumericalValueError, match="cannot be represented in the common column gauge"
    ):
        estimate_nes_matrix(operator, states=family, sampling=batch)

    class IdentityAction(CrossAction):
        def connections(self, rows, *, execution="auto"):
            diag = torch.ones(len(rows), dtype=self.dtype, device=rows.device)
            return Connections(diag, rows.new_zeros(len(rows) + 1), rows[:0], diag[:0])

    operator = IdentityAction(space)
    triangular = StateCollection(
        [
            LogRows([0.0, -math.inf, 0.0, 0.0, 0.0]),
            LogRows([-math.inf, 0.0, -math.inf, -800.0, -800.0]),
        ]
    )
    matrix = estimate_nes_matrix(operator, states=triangular, sampling=batch)
    torch.testing.assert_close(matrix.matrix.trace().real, batch.log_measure.new_tensor(2.0))

    from nqs_torch.estimator._nes_matrix import _matrix_statistics

    # Finite complex components can still overflow the eigensolver's modulus.
    large = torch.tensor([[[1, 1.4e308 + 1.4e308j], [0, 2]]], dtype=torch.complex128, device=device)
    _, spectrum, errors, _, residual = _matrix_statistics(large, large.real.new_ones(1))
    torch.testing.assert_close(spectrum, large[0].diagonal(), atol=0, rtol=5e-14)
    assert errors is None and residual < 1e-13
    two_blocks = large.new_tensor([1e200, 3e200]).reshape(2, 1, 1)
    _, spectrum, errors, _, _ = _matrix_statistics(two_blocks, large.real.new_full((2,), 0.5))
    torch.testing.assert_close(spectrum, large.new_tensor([2e200]), atol=0, rtol=5e-14)
    torch.testing.assert_close(errors, large.real.new_tensor([1e200]), atol=0, rtol=5e-14)
    mixed = large.repeat(2, 1, 1)
    mixed[1].diagonal().add_(2)
    _, spectrum, errors, _, _ = _matrix_statistics(mixed, large.real.new_full((2,), 0.5))
    torch.testing.assert_close(spectrum, large.new_tensor([2, 3]), atol=0, rtol=5e-14)
    torch.testing.assert_close(errors, large.real.new_ones(2), atol=0, rtol=5e-14)
    large[0, 0, 0] = 1e-15
    _, spectrum, errors, _, _ = _matrix_statistics(
        large.repeat(2, 1, 1), large.real.new_full((2,), 0.5)
    )
    torch.testing.assert_close(spectrum, large[0].diagonal(), atol=0, rtol=5e-14)
    torch.testing.assert_close(errors, large.real.new_zeros(2), atol=0, rtol=0)
    large[0, 0, 0] = 1e-300
    with pytest.raises(NumericalValueError, match="cannot retain the block matrix range"):
        _matrix_statistics(large, large.real.new_ones(1))

    for mode in ("born", "guided"):
        state = MultiState(
            space, model=triangular, sampling=NESMetropolis(mode=mode), n_samples=2, device=device
        )
        state.set_fixed_batch(batch)
        torch.testing.assert_close(
            NES().evaluate(operator, state).loss, batch.log_measure.new_tensor(2.0)
        )

    evaluate_tuple = _multistate._eval_tuple_phi
    visited = []

    def capture(family, x, scales, chunk_size, logs=None):
        phi, offsets = evaluate_tuple(family, x, scales, chunk_size, logs)
        if offsets is not None:
            visited.extend(x.tolist())
        return phi, offsets

    def replace_bright(_, rows, *, generator):
        return torch.where(rows == 1, 3, rows), None

    starting = configs.new_tensor([[[0], [1]], [[2], [1]]])
    with monkeypatch.context() as patch:
        patch.setattr(_multistate, "_eval_tuple_phi", capture)
        batch, _ = NESMetropolis(
            mode="born", rule=replace_bright, guide_jump_prob=0.0, n_chains=2, n_discard=0
        ).sample_tuples(
            space,
            family,
            n_tuples=2,
            generator=torch.Generator(device=device).manual_seed(901),
            state=TupleSamplerState(configurations=starting),
        )
    torch.testing.assert_close(batch.configurations, starting, atol=0, rtol=0)
    assert [[2], [3]] in visited

    # A retained weak row and its proposed partner need to be restored together.
    family = StateCollection(
        [
            LogRows([0.0, -math.inf, -800.0, 0.0, 0.0]),
            LogRows([-math.inf, 0.0, -1000.0, -800.0, -1000.0]),
        ]
    )

    def swap_weak_partner(_, rows, *, generator):
        return rows.new_tensor([0, 1, 2, 4, 3])[rows], None

    sampler = NESMetropolis(
        mode="born",
        rule=swap_weak_partner,
        guide_jump_prob=0.0,
        n_chains=2,
        n_discard=0,
        sweep_size=1,
    )
    batch, carried = sampler.sample_tuples(
        space,
        family,
        n_tuples=4,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    assert carried is not None and carried.accepted == carried.attempts == 8
    first = configs.clone()
    first[1, 1, 0] = 4
    torch.testing.assert_close(batch.configurations, torch.cat((first, configs)), atol=0, rtol=0)
    torch.testing.assert_close(
        batch.log_measure, batch.log_measure.new_tensor([0.0, -2000.0] * 2), atol=2e-12, rtol=0
    )

    # Every row and column has a bright entry. A hidden finite pivot controls rank.
    space = Space([[Q()] * 8])
    alpha = [0.0, -math.inf, -math.inf, 0.0, 0.0, -math.inf, 0.0, -math.inf]
    beta = [-math.inf, 0.0, -math.inf, -800.0, -math.inf, 0.0, -800.0, -700.0]
    gamma = [-math.inf, -math.inf, 0.0, -math.inf, -math.inf, 0.0, -math.inf, -math.inf]
    family = StateCollection([LogRows(alpha), LogRows(beta), LogRows(gamma)])
    configs = torch.arange(6, device=device).reshape(2, 3, 1)

    def swap_hidden_pivot(_, rows, *, generator):
        return rows.new_tensor([0, 1, 2, 6, 4, 5, 3, 7])[rows], None

    sampler = NESMetropolis(
        mode="born", rule=swap_hidden_pivot, guide_jump_prob=0.0, n_chains=2, n_discard=0
    )
    batch, carried = sampler.sample_tuples(
        space,
        family,
        n_tuples=4,
        generator=torch.Generator(device=device).manual_seed(901),
        state=TupleSamplerState(configurations=configs),
    )
    assert carried is not None and carried.accepted == carried.attempts == 12
    first = configs.clone()
    first[1, 0, 0] = 6
    torch.testing.assert_close(batch.configurations, torch.cat((first, configs)), atol=0, rtol=0)
    torch.testing.assert_close(
        batch.log_measure, batch.log_measure.new_tensor([0.0, -1600.0] * 2), atol=2e-12, rtol=0
    )
    operator = IdentityAction(space)
    matrix = estimate_nes_matrix(operator, states=family, sampling=batch)
    torch.testing.assert_close(matrix.matrix.trace().real, batch.log_measure.new_tensor(3.0))
    for mode in ("born", "guided"):
        state = MultiState(
            space, model=family, sampling=NESMetropolis(mode=mode), n_samples=4, device=device
        )
        state.set_fixed_batch(batch)
        torch.testing.assert_close(
            NES().evaluate(operator, state).loss, batch.log_measure.new_tensor(3.0)
        )

    class OffDiagonalAction(CrossAction):
        def connections(self, rows, *, execution="auto"):
            src = rows[:, 0]
            active = (src == 4) | (src == 7)
            neighbors = (11 - src[active])[:, None]
            offsets = torch.cat((rows.new_zeros(1), active.cumsum(0)))
            diagonal = torch.zeros(len(rows), dtype=self.dtype, device=rows.device)
            return Connections(diagonal, offsets, neighbors, diagonal.new_ones(len(neighbors)))

    matrix = estimate_nes_matrix(OffDiagonalAction(space), states=family, sampling=batch)
    torch.testing.assert_close(
        matrix.matrix[0, 1].real,
        batch.log_measure.new_tensor(math.exp(-700) / 2),
        atol=0,
        rtol=1e-10,
    )

    class TunablePivot(LogRows):
        amplitude_supports_row_scale = True

        def __init__(self):
            super().__init__(beta)
            self.offset = nn.Parameter(self.values.new_zeros(()))

        def forward(self, x):
            return super().forward(x) + self.offset * (x[:, 0] == 3)

        def amplitude(self, x, *, log_scale=0.0):
            return (self(x) - log_scale).exp()

    class WeakDiagonal(CrossAction):
        def connections(self, rows, *, execution="auto"):
            diagonal = (rows[:, 0] >= 3).to(self.dtype)
            return Connections(diagonal, rows.new_zeros(len(rows) + 1), rows[:0], diagonal[:0])

    # With equal frozen weights the tuple energies are 0 and 3. Only the weak
    # tuple has a nonzero log determinant derivative, equal to one.
    trainable = StateCollection([LogRows(alpha), TunablePivot(), LogRows(gamma)])
    fixed = TupleBatch(configs, batch.log_measure.new_tensor([0.0, -1600.0]))
    for mode in ("born", "guided"):
        state = MultiState(
            space, model=trainable, sampling=NESMetropolis(mode=mode), n_samples=2, device=device
        )
        state.set_fixed_batch(fixed)
        result = NES().evaluate(WeakDiagonal(space), state, need_tangent=True)
        assert result.tangent is not None and result.target is not None
        design = result.tangent.design_matrix()
        expected = result.force.new_tensor([1.5])
        torch.testing.assert_close(result.loss, expected[0], atol=1e-12, rtol=0)
        torch.testing.assert_close(result.force, expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(design.T @ result.target, expected, atol=1e-12, rtol=0)
        torch.testing.assert_close(design.square().sum(), expected.new_tensor(0.25))
        direction = torch.ones_like(expected)
        torch.testing.assert_close(result.tangent.jvp(direction), design @ direction)
        torch.testing.assert_close(result.tangent.adjoint(result.target), expected)

    class PhaseRows(LogRows):
        def forward(self, x):
            return torch.complex(super().forward(x), x[:, 0].to(torch.float64) * 0.17)

    # A second, much smaller entry requires a lower bound on the new log scale.
    family = StateCollection(
        [
            PhaseRows(alpha),
            PhaseRows(beta),
            PhaseRows([-math.inf, -math.inf, 0.0, -1600.0, -math.inf, 0.0, -1600.0, -math.inf]),
        ]
    )
    scales = batch.log_measure.new_zeros(3)
    with torch.no_grad():
        phi, _ = _multistate._eval_tuple_phi(family, configs, scales, 16)
        from nqs_torch._wavefunction import recover_nes_pivots

        recovered = recover_nes_pivots(family, configs, phi, scales, 16)
        assert recovered is not None
        indices, balanced, rows, columns = recovered
        sign, logarithm = torch.linalg.slogdet(balanced)
    torch.testing.assert_close(indices, indices.new_tensor([1]))
    torch.testing.assert_close(
        logarithm + rows.sum(1) + columns.sum(1), scales.new_tensor([-800.0])
    )
    phase = scales.new_tensor([0.17 * (3 + 4 + 5)])
    torch.testing.assert_close(
        sign, -torch.polar(torch.ones_like(phase), phase), atol=1e-12, rtol=0
    )


def test_sampling_measures():
    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))

    # Subcase U3.1: Constrained proposal is full-support and generally non-uniform (sum exp(log_q) == 1)
    guide = space.constrained_proposal
    log_q = guide.log_probability(x_all)
    assert torch.isfinite(log_q).all(), "[U3.1] guide must have full support"
    assert abs(float(log_q.exp().sum().item()) - 1.0) < 1e-12, "[U3.1] guide probs must sum to 1"
    assert float((log_q.max() - log_q.min()).item()) > 1e-3, (
        "[U3.1] expected non-uniform constrained proposal"
    )

    # Subcase U3.2: AR product support counterexample Phi = [[0, 1], [1, 0]] + AR-MH & AR-mixture
    p1 = np.array([0.0, 1.0])
    p2 = np.array([1.0, 0.0])
    assert abs(np.linalg.det(np.array([[0.0, 1.0], [1.0, 0.0]]))) == 1.0
    assert p1[0] * p2[1] == 0.0, "[U3.2] product of per-head Born misses off-diagonal support"
    r_mix = 0.45 * p1 + 0.45 * p2 + 0.1 * np.array([0.5, 0.5])
    assert r_mix[0] * r_mix[1] > 0.0

    torch.manual_seed(31)
    t0 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    t1 = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    ar_fam = StateCollection([t0, t1])
    gm = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    gen = torch.Generator().manual_seed(17)
    mb, _ = gm.sample_measure(space, ar_fam, n_samples=256, generator=gen)
    assert gm.diagnostics["mode"] == "ar_mixture" and torch.isfinite(mb.log_measure).all()

    nes_ar = NESMetropolis(guide=guide, guide_strength=0.05, mode="ar_mh", n_chains=16, n_discard=4)
    tb_ar, _ = nes_ar.sample_tuples(space, ar_fam, n_tuples=64, generator=gen)
    assert tb_ar.configurations.shape == (64, 2, 3) and nes_ar.diagnostics["mode"] == "ar_mh"

    # Importance mode exposes explicit ESS and weight tails
    nes_imp = NESMetropolis(guide=guide, guide_strength=0.05, mode="importance")
    tb_imp, _ = nes_imp.sample_tuples(space, ar_fam, n_tuples=128, generator=gen)
    assert nes_imp.diagnostics["mode"] == "importance" and nes_imp.diagnostics["importance_ess"] > 0

    # Subcase U3.2b (P0-5): FrozenState(log_scale_offset!=0) preserves exact AR density sum==1,
    # and NESMetropolis(mode='ar_mh', guide_strength=0.0) is rejected
    fr_t0 = FrozenState(t0, log_scale_offset=2.5)
    gm_off = GuidedMixture(guide=guide, guide_strength=0.05, mode="ar_mixture")
    # Evaluate exact AR mixture density over ALL basis states and check sum_x q(x) == 1
    raw_comps_off = [fr_t0.model, t1]
    from nqs_torch.sampler._multistate import _eval_log_abs_components
    from nqs_torch.wavefunction import log_born_normalizer

    mb_off, _ = gm_off.sample_measure(space, [fr_t0, t1], n_samples=16, generator=gen)
    la_all = _eval_log_abs_components(raw_comps_off, mb_off.configurations, 64)
    lns = [
        0.0
        if (ln := log_born_normalizer(rc, space=space, device=la_all.device)) is None
        else float(ln.item())
        for rc in raw_comps_off
    ]
    probs_off = torch.tensor([1.0, 1.0, 0.05], dtype=torch.float64)
    probs_off = probs_off / probs_off.sum()
    expected_lm = torch.logsumexp(
        torch.stack(
            [
                probs_off[0].log() + 2.0 * la_all[:, 0] - lns[0],
                probs_off[1].log() + 2.0 * la_all[:, 1] - lns[1],
                probs_off[2].log() + guide.log_probability(mb_off.configurations).to(torch.float64),
            ],
            dim=1,
        ),
        dim=1,
    )
    torch.testing.assert_close(mb_off.log_measure, expected_lm, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="guide_strength > 0"):
        NESMetropolis(guide=guide, guide_strength=0.0, mode="ar_mh")

    # Subcase U3.3: Detailed balance / stationary check for GuidedMixture(metropolis) & TupleBatch.coalesce
    m0 = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    est_ex = estimate_subspace(H, states=[m0], sampling=ExactSum())
    est_mc = estimate_subspace(
        H,
        states=[m0],
        sampling=GuidedMixture(
            guide=guide, guide_strength=1e-2, mode="metropolis", n_chains=32, n_discard=16
        ),
        n_samples=2048,
        seed=55,
    )
    assert abs(est_mc.energies[0].item() - est_ex.energies[0].item()) < 0.08, (
        f"[U3.3] GuidedMixture stationary energy mismatch: {est_mc.energies[0].item()} vs {est_ex.energies[0].item()}"
    )

    # TupleBatch coalesce preserves weighted global sums identically
    dup_x = torch.cat([tb_imp.configurations[:4], tb_imp.configurations[:4]], dim=0)
    dup_lm = torch.cat([tb_imp.log_measure[:4], tb_imp.log_measure[:4]], dim=0)
    tb_dup = TupleBatch(dup_x, dup_lm)
    tb_coal = tb_dup.coalesce()
    assert tb_coal.counts is not None and int(tb_coal.counts.sum().item()) == 8
    assert abs(float(tb_coal.normalized_weights().sum().item()) - 1.0) < 1e-14

    # Subcase U3.4 (C4/C6): Dimension-free normalized guide mass bound on carried/peaked chains
    # Ensures b*Z_r / (Z_Omega + b*Z_r) <= eps / (K! + eps) regardless of Hilbert dimension D^K.
    fam_g = StateCollection(
        [
            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
        ]
    )
    eps_g = 0.05
    smp_g = NESMetropolis(
        guide=guide, guide_strength=eps_g, mode="guided", n_chains=16, n_discard=8
    )
    gen_g = torch.Generator().manual_seed(304)
    _, st_g1 = smp_g.sample_tuples(space, fam_g, n_tuples=64, generator=gen_g)
    tb_g2, _ = smp_g.sample_tuples(space, fam_g, n_tuples=64, generator=gen_g, state=st_g1)
    assert smp_g.diagnostics["guide_anchor_mode"] == "normalized_guide"
    assert torch.isfinite(tb_g2.log_measure).all()
    x_all_g = space.index.unrank(torch.arange(space.index.dimension))
    with torch.no_grad():
        col_sc = torch.tensor(smp_g.diagnostics["col_scales"], dtype=torch.float64)
        psi_sc = fam_g.amplitude(x_all_g, log_scale=col_sc)
        S_sc = psi_sc.mH @ psi_sc
        _, logdet_s = torch.linalg.slogdet(0.5 * (S_sc + S_sc.mH))
        log_z_omega = float(np.log(2.0) + 2.0 * col_sc.sum().item() + logdet_s.real.item())
        det_anc = float(smp_g.diagnostics["det_anchor"])
        log_sum_r = float(torch.logsumexp(guide.log_probability(x_all_g).to(torch.float64), 0))
        log_bz_r = float(np.log(eps_g) + 2.0 * (det_anc + col_sc.sum().item()) + 2.0 * log_sum_r)
        pi_g = float(np.exp(log_bz_r - np.logaddexp(log_z_omega, log_bz_r)))
    assert pi_g <= eps_g / (2.0 + eps_g) + 1e-12, (
        f"[U3.4] NESMetropolis normalized guide mass violated bound: pi_g={pi_g}"
    )
    assert est_mc.sampling_diagnostics.get("guide_anchor_mode") == "normalized_guide"

    # Subcase U3.5 (F1): Bounded anchor witness recovery on all-nodal/all-singular initial probes
    # Mandatory counterexample: Psi = [[1, 1], [0, 0.01]], D=K=2, initial tuple X0=(0,0), eps=1e-3.
    space2 = Space([[Q(groups=())] * 2])
    fam_ce = StateCollection(
        [
            _TableState(space2, np.array([1.0, 0.0])),
            _TableState(space2, np.array([1.0, 0.01])),
        ]
    )
    eps_ce = 1e-3
    smp_ce = NESMetropolis(
        guide=space2.constrained_proposal,
        guide_strength=eps_ce,
        mode="guided",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=4,
        anchor_probe_size=32,
    )
    nodal_st = TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
    tb_ce, _ = smp_ce.sample_tuples(
        space2, fam_ce, n_tuples=16, generator=torch.Generator().manual_seed(351), state=nodal_st
    )
    assert smp_ce.diagnostics["anchor_status"] == "found"
    assert smp_ce.diagnostics["anchor_witness_from_probe"] is True
    assert smp_ce.diagnostics["anchor_probe_attempts"] >= 1
    assert torch.isfinite(tb_ce.log_measure).all()
    col_sc_ce = torch.tensor(smp_ce.diagnostics["col_scales"], dtype=torch.float64)
    det_anc_ce = float(smp_ce.diagnostics["det_anchor"])
    A_ce = math.exp(2.0 * (det_anc_ce + float(col_sc_ce.sum().item())))
    Z_omega_ce = 2.0 * (0.01**2)
    pi_g_ce = (eps_ce * A_ce) / (Z_omega_ce + eps_ce * A_ce)
    assert abs(A_ce - 1e-4) < 1e-15, f"[U3.5] expected witness A=1e-4, got {A_ce}"
    assert pi_g_ce <= eps_ce / (2.0 + eps_ce) + 1e-12, f"[U3.5] pi_g={pi_g_ce} violated bound"

    # Single-state GuidedMixture counterexample: psi = (0, 0.01), all initial chains on node x=0
    psi_1ce = _TableState(space2, np.array([0.0, 0.01]))
    gm_ce = GuidedMixture(
        guide=space2.constrained_proposal,
        guide_strength=eps_ce,
        mode="metropolis",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=4,
        anchor_probe_size=32,
    )
    gm_nodal = MeasureSamplerState(configurations=torch.zeros((4, 1), dtype=torch.int64))
    mb_ce, _ = gm_ce.sample_measure(
        space2, psi_1ce, n_samples=16, generator=torch.Generator().manual_seed(352), state=gm_nodal
    )
    assert gm_ce.diagnostics["anchor_status"] == "found"
    assert gm_ce.diagnostics["anchor_witness_from_probe"] is True
    assert abs(gm_ce.diagnostics["component_log_scales"][0] - math.log(0.01)) < 1e-12
    assert torch.isfinite(mb_ce.log_measure).all()

    # Extreme complex log amplitudes (+500 / -500) starting from all-nodal initial chains
    class _ExtremeLogState(nn.Module):
        def __init__(self, logs_re, logs_im):
            super().__init__()
            self.re = nn.Parameter(torch.tensor(logs_re, dtype=torch.float64))
            self.im = nn.Parameter(torch.tensor(logs_im, dtype=torch.float64))

        def forward(self, x):
            idx = x[:, 0]
            return torch.complex(self.re[idx], self.im[idx])

    for mag_shift in (500.0, -500.0):
        fam_ext = StateCollection(
            [
                _ExtremeLogState([-float("inf"), mag_shift], [0.0, 0.7]),
                _ExtremeLogState([mag_shift, mag_shift - 2.0], [0.3, -1.1]),
            ]
        )
        smp_ext = NESMetropolis(
            guide=space2.constrained_proposal,
            guide_strength=1e-2,
            mode="guided",
            n_chains=4,
            n_discard=1,
            anchor_probe_batches=4,
            anchor_probe_size=32,
        )
        tb_ext, _ = smp_ext.sample_tuples(
            space2,
            fam_ext,
            n_tuples=16,
            generator=torch.Generator().manual_seed(353),
            state=TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64)),
        )
        assert smp_ext.diagnostics["anchor_status"] == "found"
        assert torch.isfinite(tb_ext.log_measure).all()
        assert all(math.isfinite(v) for v in smp_ext.diagnostics["col_scales"])
        assert math.isfinite(smp_ext.diagnostics["det_anchor"])

    # Born retries must refresh scales for both wholly nodal and finite-but-singular probes.
    born_space = Space([[Q(), Q(), Q()]])
    born = NESMetropolis(mode="born", n_chains=4, n_discard=0)
    for initial in (-math.inf, 0.0):
        family = StateCollection(
            [
                _ExtremeLogState([initial, 800.0, -math.inf], [0.0] * 3),
                _ExtremeLogState([initial, -math.inf, 800.0], [0.0] * 3),
            ]
        )
        batch, _ = born.sample_tuples(
            born_space,
            family,
            n_tuples=16,
            generator=torch.Generator().manual_seed(356),
            state=nodal_st,
        )
        rows = batch.configurations[..., 0]
        assert bool((rows[:, 0] != rows[:, 1]).all())
        uses_weak_row = rows.eq(0).any(dim=1)
        if not math.isfinite(initial):
            assert not bool(uses_weak_row.any())
        expected = torch.full_like(batch.log_measure, 3200.0)
        expected[uses_weak_row] = 1600.0
        torch.testing.assert_close(batch.log_measure, expected)
        assert born.diagnostics["col_scales"] == [800.0, 800.0]
        assert born.diagnostics["guide_anchor_mode"] == "born_unweighted"
        assert born.diagnostics["det_anchor"] is None

    def swap_high_row(_space, rows, generator):
        del generator
        return rows.new_tensor([2, 1, 0])[rows], None

    class _ScalarOnlyHeadFamily(nn.Module):
        def __init__(self, family):
            super().__init__()
            self.family = family

        def forward(self, x):
            return self.family(x)

        def amplitude(self, x, *, log_scale=0.0):
            assert torch.as_tensor(log_scale).ndim == 0
            return self.family.amplitude(x, log_scale=log_scale)

    carry = TupleSamplerState(configurations=torch.tensor([[[0], [1]]], dtype=torch.int64))
    extreme_family = StateCollection(
        [
            _ExtremeLogState([0.0, -math.inf, 800.0], [0.0, 0.0, 0.7]),
            _ExtremeLogState([-math.inf, 0.0, -math.inf], [0.0, 0.0, 0.0]),
        ]
    )
    shared_extreme = SharedBackboneStates(
        _ScalarOnlyHeadFamily(extreme_family), n_states=2, space=born_space
    )
    for family in (extreme_family, shared_extreme):
        for mode in ("born", "guided"):
            sampler = NESMetropolis(
                mode=mode, rule=swap_high_row, guide_jump_prob=0.0, n_chains=1, n_discard=0
            )
            batch, _ = sampler.sample_tuples(
                born_space,
                family,
                n_tuples=2,
                generator=torch.Generator().manual_seed(358),
                state=carry,
            )
            # The first symmetric swap has log acceptance ratio 1600. The
            # reverse swap on the second sweep has log acceptance ratio -1600.
            torch.testing.assert_close(batch.configurations[:, 0, 0], torch.full((2,), 2))
            torch.testing.assert_close(batch.log_measure, torch.full_like(batch.log_measure, 1600))
            assert sampler.diagnostics["rebalanced_proposals"] == 1

    # Bounded probe failure raises explicit anchor_not_found NumericalValueError
    fam_zero = StateCollection(
        [
            _TableState(space2, np.array([0.0, 0.0])),
            _TableState(space2, np.array([1.0, 1.0])),
        ]
    )
    smp_nf = NESMetropolis(
        guide=space2.constrained_proposal,
        guide_strength=1e-2,
        mode="guided",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=2,
        anchor_probe_size=8,
    )
    with pytest.raises(NumericalValueError, match="anchor_not_found"):
        smp_nf.sample_tuples(
            space2, fam_zero, n_tuples=8, generator=torch.Generator().manual_seed(354)
        )
    assert smp_nf.diagnostics["anchor_status"] == "anchor_not_found"
    assert smp_nf.diagnostics["anchor_probe_attempts"] == 2
    assert smp_nf.diagnostics["failed_columns"] == [0]

    gm_nf = GuidedMixture(
        guide=space2.constrained_proposal,
        guide_strength=1e-2,
        mode="metropolis",
        n_chains=4,
        n_discard=0,
        anchor_probe_batches=2,
        anchor_probe_size=8,
    )
    with pytest.raises(NumericalValueError, match="anchor_not_found"):
        gm_nf.sample_measure(
            space2, fam_zero, n_samples=8, generator=torch.Generator().manual_seed(355)
        )
    assert gm_nf.diagnostics["anchor_status"] == "anchor_not_found"
    assert gm_nf.diagnostics["failed_components"] == [0]

    # Normal finite-witness path consumes ZERO extra RNG draws vs anchor_probe_batches=0
    g_a = torch.Generator().manual_seed(356)
    g_b = torch.Generator().manual_seed(356)
    smp_norm_a = NESMetropolis(
        guide=guide,
        guide_strength=1e-2,
        mode="guided",
        n_chains=8,
        n_discard=2,
        anchor_probe_batches=8,
    )
    smp_norm_b = NESMetropolis(
        guide=guide,
        guide_strength=1e-2,
        mode="guided",
        n_chains=8,
        n_discard=2,
        anchor_probe_batches=0,
    )
    tb_na, _ = smp_norm_a.sample_tuples(space, fam_g, n_tuples=16, generator=g_a)
    tb_nb, _ = smp_norm_b.sample_tuples(space, fam_g, n_tuples=16, generator=g_b)
    assert smp_norm_a.diagnostics["anchor_probe_attempts"] == 0
    assert torch.equal(tb_na.configurations, tb_nb.configurations)
    assert torch.equal(g_a.get_state(), g_b.get_state())


# ---------------------------------------------------------------------------
# U4: All three ansatz families + ordinary nn.Module + shared-head on same electronic H
# ---------------------------------------------------------------------------
def test_three_ansatz_excited_workflows():
    H = _make_hubbard_3orb()
    ed = H.diagonalize(k=3, representation="dense").eigenvalues.numpy()
    beta_toy = float(ed[-1] - ed[0]) + 0.5

    def make_model(kind, seed):
        torch.manual_seed(seed)
        if kind == "physical":
            return NNBF(
                H.space,
                hidden_sizes=(8,),
                n_determinants=2,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "transformer":
            return Transformer(
                H.space,
                d_model=16,
                n_heads=2,
                n_layers=1,
                dim_feedforward=32,
                complex_phase=True,
                dtype=torch.float64,
            )
        if kind == "plain_module":
            return _PlainCorrelator(n_sites=3, d_loc=4, hidden=12, seed=seed)
        if kind == "tn_hybrid":
            qtn = pytest.importorskip("quimb.tensor")
            rng = np.random.default_rng(seed)
            tn = qtn.TensorNetwork(
                [
                    qtn.Tensor(rng.normal(size=(4, 2)), inds=("s0", "b0")),
                    qtn.Tensor(rng.normal(size=(2, 4, 2)), inds=("b0", "s1", "b1")),
                    qtn.Tensor(rng.normal(size=(2, 4)), inds=("b1", "s2")),
                ]
            )
            base = TensorNetworkWavefunction(
                H.space,
                tn,
                site_inds=("s0", "s1", "s2"),
                trainable=True,
                memory_budget_bytes=128 << 20,
            )
            return ProductWavefunction(
                base, _PlainCorrelator(n_sites=3, d_loc=4, hidden=8, seed=seed + 10)
            )
        raise ValueError(kind)

    for kind in ("physical", "transformer", "plain_module", "tn_hybrid"):
        # Route A FullSum (2 roots) + frozen independent evaluation
        refs = []
        for root in range(2):
            fam = StateCollection([make_model(kind, 10 + root)])
            st = MultiState(H.space, model=fam, sampling=ExactSum())
            ExcitedVMC(
                H,
                state=st,
                objective=OverlapPenalty(references=refs, beta=beta_toy),
                optimizer=torch.optim.Adam(fam.parameters(), lr=0.03),
            ).run(n_steps=120)
            refs.append(st.freeze(0))
        est_a = estimate_subspace(H, states=refs, sampling=ExactSum())
        assert float(np.max(np.abs(est_a.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:A] {est_a.energies}"
        )

        # Route B FullSum (2 roots jointly) + frozen evaluation
        fam_b = StateCollection([make_model(kind, 200 + r) for r in range(2)])
        st_b = MultiState(H.space, model=fam_b, sampling=ExactSum())
        ExcitedVMC(
            H, state=st_b, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=0.02)
        ).run(n_steps=200)
        est_b = estimate_subspace(H, states=fam_b, sampling=ExactSum())
        assert float(np.max(np.abs(est_b.energies.numpy() - ed[:2]))) < 0.08, (
            f"[U4:{kind}:B] {est_b.energies}"
        )

        # Route B MC smoke step on the exact same driver
        st_mc = MultiState(
            H.space,
            model=fam_b,
            sampling=NESMetropolis(
                guide=H.space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=9,
        )
        step_mc = ExcitedVMC(
            H, state=st_mc, objective=NES(), optimizer=torch.optim.Adam(fam_b.parameters(), lr=1e-3)
        ).step()
        assert np.isfinite(step_mc.loss), f"[U4:{kind}:MC] nonfinite loss"

    # Shared-head multi-state model (parameters registered once!)
    shared = SharedBackboneStates(_SharedMultiHead(H.space, n_states=2, seed=42), n_states=2)
    assert multistate_capabilities(shared).has_shared_parameters
    st_sh = MultiState(H.space, model=shared, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(shared.parameters(), lr=0.03)
    ).run(n_steps=120)
    est_sh = estimate_subspace(H, states=shared, sampling=ExactSum())
    assert float(np.max(np.abs(est_sh.energies.numpy() - ed[:2]))) < 0.08, (
        f"[U4:shared_head] {est_sh.energies}"
    )


# ---------------------------------------------------------------------------
# U5: SpinAdaptedNNBF n_orbital_sets=D, S^2 diagnostics, Fourier vs CP, spin purity
# ---------------------------------------------------------------------------
def test_spin_and_orbital_sets(monkeypatch):
    from nqs_torch.models._ops._spin_slater import grouped_spin_capacity, grouped_spin_row_tile

    # All three sets fit at 48 rows. Two sets fit at 49 under the same cap.
    matrix_bytes = 64 * 4**2 + 128
    gathered_row = 8 * 3 * 4**2
    budget = 48 * (3 * 5 * matrix_bytes + gathered_row)
    assert grouped_spin_row_tile(137, 49, 5, 3, 4, budget) == 48
    assert grouped_spin_row_tile(47, 49, 5, 3, 4, budget) == 49
    assert grouped_spin_row_tile(3, 1, 5, 3, 4, 10 * matrix_bytes + gathered_row) == 1
    assert grouped_spin_capacity(4, budget, 48 * gathered_row) >= 48 * 3 * 5
    assert grouped_spin_capacity(4, budget, 49 * gathered_row) < 49 * 3 * 5
    many_sets_budget = 256 << 20
    rows = grouped_spin_row_tile(21672, 5461, 1, 18, 16, many_sets_budget)
    gathered_many = 8 * rows * 18 * 16**2
    matrix_batch = grouped_spin_capacity(16, many_sets_budget, gathered_many)
    assert gathered_many + matrix_batch * (64 * 16**2 + 128) <= many_sets_budget
    assert matrix_batch >= rows

    H = _make_hubbard_3orb()
    space = H.space
    x_all = space.index.unrank(torch.arange(space.index.dimension))
    s2_ref = _independent_spin_square(x_all, 3)

    tight = SpinAdaptedNNBF(
        space,
        two_s=0,
        n_orbital_sets=18,
        decomposition="real_interpolation",
        determinant_chunk_size=1,
        memory_budget_bytes=800,
    )
    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr("nqs_torch.models._ops._spin_slater.nvidia_arch", lambda device: (7, 0))
        actual = tight.amplitude(x_all)
        tight.execution = "torch"
        torch.testing.assert_close(actual, tight.amplitude(x_all), atol=1e-13, rtol=1e-13)

    class InvalidBackbone(nn.Module):
        def forward(self, x):
            return (x,)

    invalid = SpinAdaptedNNBF(space, two_s=0, two_sz=0, backbone=InvalidBackbone())
    with pytest.raises(ValueError, match="backbone must return"):
        invalid(x_all[:1])

    for left, right, two_s, ms2 in (
        (8, 8, 2, 2),
        (5, 5, 0, 0),
        (4, 4, 2, 2),
        (2, 2, 4, 0),
        (5, 3, 2, 0),
        (3, 5, 2, 0),
    ):
        tree = Couple(Spin(left), Spin(right), two_s)
        real = prepare_spin_expansion(
            left + right,
            two_s=two_s,
            two_sz=ms2,
            spin_tree=tree,
            decomposition="real_interpolation",
        )
        fourier = prepare_spin_expansion(
            left + right, two_s=two_s, two_sz=ms2, spin_tree=tree, decomposition="fourier"
        )
        assert not real.coefficients.is_complex() and real.factors.shape[0] <= min(left, right) + 1
        beta = (left + right - ms2) // 2
        coeff = np.zeros(right + 2)
        mult = np.zeros_like(coeff)
        for k in range(right + 1):
            j = beta - k
            if not 0 <= j <= left:
                continue
            spins = np.array([1] * j + [0] * (left - j) + [1] * k + [0] * (right - k))
            values = [
                (
                    exp.factors.numpy()[:, np.arange(left + right), spins].prod(1)
                    @ exp.coefficients.numpy()
                )
                for exp in (real, fourier)
            ]
            np.testing.assert_allclose(values[0], values[1], atol=1e-12, rtol=1e-12)
            mult[k] = math.comb(left, j) * math.comb(right, k)
            coeff[k] = values[0]
        residual = np.zeros_like(coeff)
        for k in range(right + 1):
            if mult[k] == 0:
                continue
            j = beta - k
            # S² at fixed projection flips unlike spins in the same or opposite leaves.
            diagonal = (ms2 / 2) ** 2 + (left + right) / 2 + j * (left - j) + k * (right - k)
            residual[k] = (diagonal - two_s * (two_s + 2) / 4) * coeff[k]
            residual[k] += j * (right - k) * coeff[k + 1] + (left - j) * k * coeff[k - 1]
        assert abs(float(mult @ coeff**2) - 1) < 1e-11
        assert np.linalg.norm(mult**0.5 * residual) < 1e-11

    # Subcase U5.1: D=1 compatibility & D=2,3 exact sum + complex phase + FD + exact S^2 residual
    torch.manual_seed(51)
    sa_d1 = SpinAdaptedNNBF(
        space, two_s=0, hidden_sizes=(8,), n_orbital_sets=1, dtype=torch.float64
    )
    assert sa_d1.n_orbital_sets == 1 and "n_orbital_sets" not in sa_d1._identity

    # Custom complex backbone returning [B, D, sites, columns] verifying exact sum over D single-set models
    class _ComplexMultiSetBackbone(nn.Module):
        def __init__(self, sites, cols, d_sets):
            super().__init__()
            self.re = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))
            self.im = nn.Parameter(torch.randn(d_sets, sites, cols, dtype=torch.float64))

        def forward(self, occ):
            base = torch.complex(self.re, self.im)
            return base[None] * (1.0 + 0.15 * occ[:, None, :, None])

    bb = _ComplexMultiSetBackbone(3, 2, 3)
    sa_d3 = SpinAdaptedNNBF(space, two_s=0, n_orbital_sets=3, backbone=bb, dtype=torch.float64)
    assert sa_d3.n_orbital_sets == 3 and sa_d3._identity["n_orbital_sets"] == 3

    sa_real_spin = SpinAdaptedNNBF(
        space,
        two_s=0,
        n_orbital_sets=3,
        backbone=bb,
        dtype=torch.float64,
        decomposition="real_interpolation",
        determinant_chunk_size=1,
    )
    scales = torch.linspace(-3, 3, len(x_all), dtype=torch.float64)
    val_fourier = sa_d3.amplitude(x_all, log_scale=scales)
    val_real = sa_real_spin.amplitude(x_all, log_scale=scales)
    torch.testing.assert_close(val_real, val_fourier, atol=1e-11, rtol=1e-11)
    assert (
        SpinExpansion.from_state_dict(sa_real_spin.state_dict()).decomposition
        == "real_interpolation"
    )
    cotangent = val_fourier.detach() * (0.15 - 0.2j)
    g_fourier = torch.autograd.grad(val_fourier, (bb.re, bb.im), grad_outputs=cotangent)
    g_real = torch.autograd.grad(val_real, (bb.re, bb.im), grad_outputs=cotangent)
    torch.testing.assert_close(g_fourier, g_real, atol=1e-9, rtol=1e-9)

    # Verify sum of 3 individual D=1 models equals sa_d3 to machine precision
    amps_d3 = sa_d3.amplitude(x_all, log_scale=0.0)
    sum_single = torch.zeros_like(amps_d3)
    for d_idx in range(3):

        class _SliceBB(nn.Module):
            def __init__(self, re_d, im_d):
                super().__init__()
                self.re = nn.Parameter(re_d.detach().clone())
                self.im = nn.Parameter(im_d.detach().clone())

            def forward(self, occ):
                return torch.complex(self.re, self.im)[None] * (1.0 + 0.15 * occ[:, :, None])

        sa_1 = SpinAdaptedNNBF(
            space, two_s=0, n_orbital_sets=1, backbone=_SliceBB(bb.re[d_idx], bb.im[d_idx])
        )
        sum_single = sum_single + sa_1.amplitude(x_all, log_scale=0.0)
    assert float((amps_d3 - sum_single).abs().max().item()) < 1e-13, "[U5.1] D-set sum mismatch"

    # Spin purity S=0 exact residual r_S = ||(S^2 - 0) psi|| / ||psi|| < 1e-13
    psi_np = amps_d3.detach().numpy()
    r_s = np.linalg.norm(s2_ref @ psi_np) / np.linalg.norm(psi_np)
    assert r_s < 1e-13, f"[U5.1] SpinAdaptedNNBF D=3 spin residual={r_s}"

    # Verify JVP and VJP against finite difference on D=3 SpinAdaptedNNBF
    u_re = torch.randn_like(bb.re)
    u_im = torch.randn_like(bb.im)
    v_cot = torch.complex(
        torch.randn(len(x_all), dtype=torch.float64), torch.randn(len(x_all), dtype=torch.float64)
    )
    val = sa_d3.amplitude(x_all, log_scale=0.0)
    g_re, g_im = torch.autograd.grad(val, (bb.re, bb.im), grad_outputs=v_cot)
    eps = 1e-6
    with torch.no_grad():
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
        vp = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.sub_(2 * eps * u_re)
        bb.im.sub_(2 * eps * u_im)
        vm = sa_d3.amplitude(x_all, log_scale=0.0)
        bb.re.add_(eps * u_re)
        bb.im.add_(eps * u_im)
    fd_dir = (vp - vm) / (2 * eps)
    lhs = float((v_cot.conj() * fd_dir).real.sum().item())
    rhs = float(((g_re * u_re).sum() + (g_im * u_im).sum()).item())
    assert abs(lhs - rhs) < 1e-6, f"[U5.1] D=3 VJP/FD mismatch: {lhs} vs {rhs}"

    # Subcase U5.2: Built-in D=2 SpinAdaptedNNBF in NES (K=2 states, D_orb=2 independent of K!)
    sa_fam = StateCollection(
        [
            SpinAdaptedNNBF(
                space, two_s=0, hidden_sizes=(12,), n_orbital_sets=2, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    st_sa = MultiState(space, model=sa_fam, sampling=ExactSum())
    ExcitedVMC(
        H, state=st_sa, objective=NES(), optimizer=torch.optim.Adam(sa_fam.parameters(), lr=0.03)
    ).run(n_steps=40)
    est_sa = estimate_subspace(H, states=sa_fam, sampling=ExactSum(), measure_spin=True)
    assert est_sa.spin_squared is not None
    assert float(est_sa.spin_squared.abs().max().item()) < 1e-12, (
        f"[U5.2] SA singlet S^2={est_sa.spin_squared}"
    )
    assert est_sa.spin_variances is not None
    assert float(est_sa.spin_variances.abs().max().item()) < 1e-12

    # Subcase U5.3: Fixed Ms != pure S on Transformer & spin-dependent correlator; total-occ correlator preserves S
    torch.manual_seed(53)
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    est_tr = estimate_subspace(H, states=[tr], sampling=ExactSum(), measure_spin=True)
    assert est_tr.spin_squared is not None
    assert est_tr.spin_squared[0].item() > 1e-3, (
        "[U5.3] random Transformer in Ms=0 is not spin-pure"
    )

    class _TotalOccCorrelator(nn.Module):
        def forward(self, x):
            n_tot = ((x & 1) + (x >> 1)).to(torch.float64)
            return 0.2 * (n_tot * torch.tensor([1.0, -0.5, 0.3], dtype=torch.float64)).sum(dim=1)

    sa_corr = ProductWavefunction(sa_d1, _TotalOccCorrelator())
    est_corr = estimate_subspace(H, states=[sa_corr], sampling=ExactSum(), measure_spin=True)
    assert est_corr.spin_squared is not None
    assert abs(est_corr.spin_squared[0].item()) < 1e-12, (
        "[U5.3] total-occ correlator must preserve S^2"
    )

    # Subcase U5.4: Projected-CP reports spin_loss separately from measured S^2 residual
    sa_cp = SpinAdaptedNNBF(
        space,
        two_s=0,
        hidden_sizes=(8,),
        n_orbital_sets=2,
        decomposition="projected_cp",
        spin_rank=2,
        spin_tol=1e-4,
    )
    est_cp = estimate_subspace(H, states=[sa_cp], sampling=ExactSum(), measure_spin=True)
    assert est_cp.spin_squared is not None
    assert sa_cp.spin_loss >= 0.0 and torch.isfinite(est_cp.spin_squared).all()


# ---------------------------------------------------------------------------
# U6: Distributed multi-state (fixed global samples, uneven/empty rank, solver, failure)
# ---------------------------------------------------------------------------
class _FaultOptimizer(torch.optim.Optimizer):
    """Partially mutate a parameter and optimizer state to test atomic rollback."""

    def __init__(self, params, *, mode="raise", fail=True):
        super().__init__(params, defaults={})
        self.mode = mode
        self.fail = fail
        self.calls = 0

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        self.calls += 1
        with torch.no_grad():
            p = self.param_groups[0]["params"][0]
            self.state[p]["probe"] = torch.ones_like(p)
            p.add_(1.0)
            if self.fail and self.mode == "raise":
                raise RuntimeError("injected failure after partial update")
            if self.fail and self.mode == "nonfinite":
                p.fill_(float("inf"))
        return loss


def _dist_worker(rank, world_size, store_path, out_queue):
    from datetime import timedelta

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=Path(store_path).resolve().as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        parallel = SampleParallel(dist.group.WORLD)
        H = _make_hubbard_3orb()
        space = H.space
        torch.manual_seed(601)
        m0 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        torch.manual_seed(602)
        m1 = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        fam = StateCollection([m0, m1])

        # Fixed global tuples with UNEVEN / EMPTY rank (rank 2 gets 0 tuples!)
        x_all = space.index.unrank(torch.arange(space.index.dimension))
        global_tuples = torch.stack(
            [torch.stack([x_all[i], x_all[(i + 1) % len(x_all)]], dim=0) for i in range(6)],
            dim=0,
        )
        global_lm = torch.linspace(-1.0, 0.5, 6, dtype=torch.float64)
        slices = [(0, 4), (4, 6), (6, 6)]  # rank 2 is EMPTY!
        lo, hi = slices[rank]
        local_tb = TupleBatch(global_tuples[lo:hi], global_lm[lo:hi])
        complex_weights = global_lm[lo:hi].to(torch.complex128) if rank == 2 else None
        for malformed in (
            replace(local_tb, weights=complex_weights),
            MeasureBatch(
                local_tb.configurations[:, 0], local_tb.log_measure, counts=complex_weights
            ),
        ):
            with pytest.raises(ValueError, match="finite nonnegative weights"):
                malformed.normalized_weights(parallel)

        born_batch = TupleBatch(
            local_tb.configurations.repeat_interleave(2, dim=0),
            local_tb.log_measure.repeat_interleave(2),
            weights=torch.ones(2 * local_tb.n_tuples, dtype=torch.float64) if rank == 1 else None,
        )
        born_state = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(mode="born"),
            parallel=parallel,
            n_samples=12,
        )
        born_state.set_fixed_batch(born_batch)
        raw_born = NES().evaluate(H, born_state)
        compact_born = NES(coalesce_tuples=True).evaluate(H, born_state)
        assert compact_born.diagnostics["n_evaluated_tuples_local"] == (
            born_batch.n_tuples if rank == 1 else local_tb.n_tuples
        )
        torch.testing.assert_close(compact_born.loss, raw_born.loss, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(compact_born.force, raw_born.force, atol=1e-11, rtol=1e-11)

        st_dist = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
            n_samples=6,
            parallel=parallel,
        )
        st_dist.set_fixed_batch(local_tb)
        ev_d = NES().evaluate(H, st_dist, need_tangent=True)
        assert ev_d.target is not None
        for local_tangent, local_target, error in (
            (ev_d.tangent, None if rank == 2 else ev_d.target, "MinSR requires"),
            (None if rank == 2 else ev_d.tangent, ev_d.target, "requires tangent"),
            (ev_d.tangent, ev_d.force.new_ones(1) if rank == 2 else ev_d.target, "size mismatch"),
            (ev_d.tangent, ev_d.target[:, None] if rank == 2 else ev_d.target, "vector"),
        ):
            with pytest.raises((RuntimeError, ValueError), match=f"{error}|failed on another rank"):
                solve_natural_gradient(
                    MinSR(diag_shift=1e-2),
                    force=ev_d.force,
                    tangent=local_tangent,
                    target=local_target,
                    parallel=parallel,
                )
        with pytest.raises(MemoryError, match="MinSR design matrix|exceeded memory"):
            solve_natural_gradient(
                MinSR(diag_shift=1e-2, memory_budget_bytes="auto"),
                force=ev_d.force,
                tangent=ev_d.tangent,
                target=ev_d.target,
                parallel=parallel,
                memory_budget_bytes=1 if rank == 1 else 1 << 26,
            )
        tiny_design = torch.ones((int(rank < 2), 1), dtype=torch.float64)
        with pytest.raises(MemoryError, match="limit 64"):
            MinSR(memory_budget_bytes=64 if rank == 1 else 1 << 20).solve_target(
                QGT.from_design(tiny_design, parallel=parallel, complex_rows=False),
                tiny_design[:, 0],
                euclidean=True,
            )
        sol_d = solve_natural_gradient(
            MinSR(
                diag_shift=1e-2, gram_storage="sharded", solver="cg", tolerance=1e-11, max_steps=200
            ),
            force=ev_d.force,
            tangent=ev_d.tangent,
            target=ev_d.target,
            parallel=parallel,
        )
        if rank == 2:
            with torch.no_grad():
                next(fam.parameters()).add_(0)
        for solver in (MinSR(diag_shift=1e-2), MatrixFreeSR(diag_shift=1e-2)):
            with pytest.raises(RuntimeError, match="stale tangent|failed on another rank"):
                solve_natural_gradient(
                    solver,
                    force=ev_d.force,
                    tangent=ev_d.tangent,
                    target=ev_d.target,
                    parallel=parallel,
                )

        # Distributed FullSum subspace estimation across ranks (including uneven partition)
        est_d = estimate_subspace(H, states=fam, sampling=ExactSum(), parallel=parallel)

        # P0-3a/b regression: live sampler + ExcitedVMC.step with EMPTY rank (3 ranks, n_samples=2 -> rank 2 gets 0)
        torch.manual_seed(603)
        fam_empty = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st_live_empty = MultiState(
            space,
            model=fam_empty,
            sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=2, n_discard=1),
            n_samples=2,
            seed=615,
            parallel=parallel,
        )
        step_empty = ExcitedVMC(
            H,
            state=st_live_empty,
            objective=NES(),
            optimizer=torch.optim.SGD(fam_empty.parameters(), lr=1e-4),
        ).step(diagnostics=True)

        # P0-3d regression: real-valued distributed estimate_subspace with custom real observable + empty rank
        m_real = NNBF(
            space, hidden_sizes=(4,), n_determinants=1, complex_phase=False, dtype=torch.float64
        )
        obs_real = OneBodyOperator(space, np.diag([1.0, -0.5, 0.25]))
        est_real_empty = estimate_subspace(
            H,
            states=[m_real],
            sampling=GuidedMixture(guide_strength=1e-2, mode="metropolis", n_chains=2, n_discard=1),
            n_samples=2,
            seed=616,
            observables={"diag": obs_real},
            parallel=parallel,
        )

        # P0-3c regression: single-rank singular Phi in pure Born raises coordinated NumericalValueError across ALL ranks
        sing_tup = torch.stack([x_all[0], x_all[0]], dim=0)[
            None, :, :
        ]  # identical rows -> det == 0
        reg_tup = torch.stack([x_all[0], x_all[1]], dim=0)[None, :, :]
        tb_sing = TupleBatch(
            sing_tup if rank == 0 else reg_tup, torch.zeros(1, dtype=torch.float64)
        )
        st_born_err = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(mode="born", n_chains=2, n_discard=0),
            n_samples=3,
            parallel=parallel,
        )
        st_born_err.set_fixed_batch(tb_sing)
        born_caught = False
        try:
            ExcitedVMC(
                H,
                state=st_born_err,
                objective=NES(),
                optimizer=torch.optim.SGD(fam.parameters(), lr=1e-4),
            ).step(diagnostics=False)
        except NumericalFailure:
            born_caught = True

        # R1 regression 1: single-rank plan_memory budget failure via real ExcitedVMC.step (no hang!)
        torch.manual_seed(620)
        m_bud = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        bud_rank = 64 if rank == 0 else (64 << 20)
        st_bud = MultiState(
            space,
            model=m_bud,
            sampling=ExactSum(),
            parallel=parallel,
            memory=MemoryPolicy(budget_bytes=bud_rank),
        )
        drv_bud = ExcitedVMC(
            H,
            state=st_bud,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_bud.parameters(), lr=1e-2),
        )
        bud_exc = None
        try:
            drv_bud.step(diagnostics=False)
        except MemoryError as exc:
            bud_exc = type(exc).__name__

        # R1 regression 2: single-rank snapshot creation failure coordinates cleanly across all ranks
        torch.manual_seed(621)
        m_snap = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        st_snap = MultiState(space, model=m_snap, sampling=ExactSum(), parallel=parallel)
        drv_snap = ExcitedVMC(
            H,
            state=st_snap,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_snap.parameters(), lr=1e-2),
        )
        if rank == 0:

            def _fail_snap():
                raise MemoryError("injected snapshot OOM on rank 0")

            drv_snap._snapshot_transaction = _fail_snap  # type: ignore[method-assign]
        snap_exc = None
        try:
            drv_snap.step(diagnostics=False)
        except MemoryError as exc:
            snap_exc = type(exc).__name__

        # R1 regression 3: single-rank ordinary exception during local design construction coordinates cleanly
        torch.manual_seed(622)
        m_des = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        orig_amp = m_des.amplitude
        call_cnt = {"n": 0}
        if rank == 0:

            def _fail_in_design(x_in, *, log_scale=0.0):
                call_cnt["n"] += 1
                if call_cnt["n"] >= 3:
                    raise RuntimeError("injected local design failure on rank 0")
                return orig_amp(x_in, log_scale=log_scale)

            m_des.amplitude = _fail_in_design  # type: ignore[method-assign]
        st_des = MultiState(space, model=m_des, sampling=ExactSum(), parallel=parallel)
        drv_des = ExcitedVMC(
            H,
            state=st_des,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_des.parameters(), lr=1e-2),
            preconditioner=MinSR(diag_shift=1e-2, gram_storage="sharded", solver="cg"),
        )
        des_exc = None
        try:
            drv_des.step(diagnostics=False)
        except RuntimeError as exc:
            des_exc = type(exc).__name__

        # R2 regression: single-rank partial update raise & nonfinite roll back ALL ranks atomically
        r2_rollbacks = {}
        for mode_name, exp_exc in (("raise", RuntimeError), ("nonfinite", NumericalFailure)):
            torch.manual_seed(623)
            m_f = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
            p_orig = next(m_f.parameters()).detach().clone()
            opt_f = _FaultOptimizer(m_f.parameters(), fail=(rank == 0), mode=mode_name)
            st_f = MultiState(space, model=m_f, sampling=ExactSum(), parallel=parallel)
            drv_f = ExcitedVMC(
                H, state=st_f, objective=OverlapPenalty(), optimizer=opt_f, max_retries=0
            )
            caught_ok = False
            try:
                drv_f.step(diagnostics=False)
            except exp_exc:
                caught_ok = True
            drift = float((next(m_f.parameters()).detach() - p_orig).abs().max().item())
            r2_rollbacks[mode_name] = {
                "caught": caught_ok,
                "drift": drift,
                "iter": drv_f.iteration,
                "opt_state_empty": len(opt_f.state) == 0,
            }

        # P1-2 regression: single-rank NaN inside apply_operator coordinates cleanly across all ranks
        torch.manual_seed(624)
        m_nan_r = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        if rank == 0:
            orig_fwd_nan = m_nan_r.forward
            nan_cnt = {"n": 0}

            def _nan_on_action(x_in):
                nan_cnt["n"] += 1
                if nan_cnt["n"] >= 2:
                    return torch.full((len(x_in),), float("nan"), dtype=torch.float64)
                return orig_fwd_nan(x_in)

            m_nan_r.forward = _nan_on_action  # type: ignore[method-assign]
        st_nan_r = MultiState(space, model=m_nan_r, sampling=ExactSum(), parallel=parallel)
        drv_nan_r = ExcitedVMC(
            H,
            state=st_nan_r,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(m_nan_r.parameters(), lr=1e-2),
        )
        nan_action_caught = False
        try:
            drv_nan_r.step(diagnostics=False)
        except NumericalFailure:
            nan_action_caught = True

        # C1.1 regression: single-rank one-shot exception during peak forward (Route A _global_peak_log_abs
        # and Route B _global_col_peaks), full rollback, subsequent step succeeds, and NaN/+inf peak raises
        # NumericalFailure instead of silently mapping to zero.
        c1_peak_results: dict[str, Any] = {}
        for route_tag in ("overlap_peak", "nes_peak"):
            torch.manual_seed(625 if route_tag == "overlap_peak" else 626)
            if route_tag == "overlap_peak":
                mod_pk = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
                obj_pk: Any = OverlapPenalty()
            else:
                mod_pk = StateCollection(
                    [
                        NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                        NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                    ]
                )
                obj_pk = NES()
            params_before = [p.detach().clone() for p in mod_pk.parameters()]
            grads_before = [torch.full_like(p, 0.25) for p in mod_pk.parameters()]
            for p, g0 in zip(mod_pk.parameters(), grads_before, strict=True):
                p.grad = g0.clone()
            opt_pk = torch.optim.Adam(mod_pk.parameters(), lr=1e-2)
            st_pk = MultiState(space, model=mod_pk, sampling=ExactSum(), parallel=parallel)
            smp_rng_before = st_pk.sampler_rng.get_state().clone()
            est_rng_before = st_pk.estimator_rng.get_state().clone()
            drv_pk = ExcitedVMC(H, state=st_pk, objective=obj_pk, optimizer=opt_pk, max_retries=0)
            fault_arm = {"armed": rank == 0}
            orig_fwd_pk = mod_pk.forward

            def _one_shot_peak_fault(x_in, _orig=orig_fwd_pk, _arm=fault_arm):
                if _arm["armed"]:
                    _arm["armed"] = False
                    raise RuntimeError("injected rank-0 peak forward failure")
                return _orig(x_in)

            mod_pk.forward = _one_shot_peak_fault  # type: ignore[method-assign]
            exc_name = None
            try:
                drv_pk.step(diagnostics=False)
            except Exception as err:
                exc_name = type(err).__name__

            param_drift = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(mod_pk.parameters(), params_before, strict=True)
            )
            grad_drift = max(
                float((p.grad.detach() - g0).abs().max().item()) if p.grad is not None else 999.0
                for p, g0 in zip(mod_pk.parameters(), grads_before, strict=True)
            )
            rng_restored = bool(
                torch.equal(st_pk.sampler_rng.get_state(), smp_rng_before)
                and torch.equal(st_pk.estimator_rng.get_state(), est_rng_before)
            )
            iter_after_fail = drv_pk.iteration
            opt_empty_after_fail = len(opt_pk.state) == 0

            # One-shot fault is now disarmed: driver must continue cleanly and match fault-free reference
            mod_pk.forward = orig_fwd_pk  # type: ignore[method-assign]
            rec_ok = drv_pk.step(diagnostics=False)
            c1_peak_results[route_tag] = {
                "exc": exc_name,
                "param_drift": param_drift,
                "grad_drift": grad_drift,
                "rng_restored": rng_restored,
                "iter_after_fail": iter_after_fail,
                "opt_empty_after_fail": opt_empty_after_fail,
                "continued_ok": bool(np.isfinite(rec_ok.loss) and drv_pk.iteration == 1),
                "continued_loss": float(rec_ok.loss),
            }

        # Single-rank +inf in peak forward must raise NumericalFailure (not silently map to 0 scale)
        torch.manual_seed(627)
        mod_inf = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        if rank == 0:
            orig_inf_fwd = mod_inf.forward

            def _posinf_peak(x_in, _orig=orig_inf_fwd):
                out = _orig(x_in).clone()
                if len(out) > 0:
                    out[0] = float("inf")
                return out

            mod_inf.forward = _posinf_peak  # type: ignore[method-assign]
        st_inf = MultiState(space, model=mod_inf, sampling=ExactSum(), parallel=parallel)
        drv_inf = ExcitedVMC(
            H,
            state=st_inf,
            objective=OverlapPenalty(),
            optimizer=torch.optim.SGD(mod_inf.parameters(), lr=1e-2),
        )
        posinf_peak_caught = False
        try:
            drv_inf.step(diagnostics=False)
        except NumericalFailure:
            posinf_peak_caught = True

        # Fault-free single-rank reference for continued_loss consistency check (rank 0)
        c1_ref_losses: dict[str, float] = {}
        if rank == 0:
            for route_tag in ("overlap_peak", "nes_peak"):
                torch.manual_seed(625 if route_tag == "overlap_peak" else 626)
                if route_tag == "overlap_peak":
                    m_ref = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
                    o_ref: Any = OverlapPenalty()
                else:
                    m_ref = StateCollection(
                        [
                            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                            NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64),
                        ]
                    )
                    o_ref = NES()
                s_ref = MultiState(space, model=m_ref, sampling=ExactSum())
                d_ref = ExcitedVMC(
                    H,
                    state=s_ref,
                    objective=o_ref,
                    optimizer=torch.optim.Adam(m_ref.parameters(), lr=1e-2),
                )
                c1_ref_losses[route_tag] = float(d_ref.step(diagnostics=False).loss)

        # R3 regression: distributed block jackknife matches 1-rank identically across uneven/empty ranks
        # Use 12 global samples across 4 chains (3 each) split (7, 5, 0) -> rank 2 empty, chain 2 sharded across rank 0 & 1!
        g_x = x_all[torch.arange(12) % len(x_all)]
        g_lm = torch.linspace(-0.4, 0.4, 12, dtype=torch.float64)
        g_cid = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int64)
        g_tid = torch.tensor([0, 1, 2] * 4, dtype=torch.int64)
        jk_slices = [(0, 7), (7, 12), (12, 12)]
        jlo, jhi = jk_slices[rank]
        mb_dist_jk = MeasureBatch(
            g_x[jlo:jhi], g_lm[jlo:jhi], chain_ids=g_cid[jlo:jhi], time_ids=g_tid[jlo:jhi]
        )
        est_jk_dist = estimate_subspace(H, states=fam, sampling=mb_dist_jk, parallel=parallel)

        # Subcase U6.7 (F1): Distributed anchor witness recovery across empty/nodal ranks,
        # coordinated anchor_not_found, and single-rank witness probe fault.
        from nqs_torch._precision.failure import coordination_scope as _coord_scope

        space2_d = Space([[Q(groups=())] * 2])
        weak_x = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
        weak_measure = torch.tensor([0, 0, 0, -2 * math.log(1e-9)], dtype=torch.float64)
        weak_chains = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        weak_times = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        weak_slice = (slice(0, 1), slice(1, 4), slice(4, 4))[rank]
        weak_estimate = estimate_subspace(
            _DenseOp(space2_d, np.diag([1.0, 3.0])),
            states=StateCollection(
                [_TableState(space2_d, col) for col in np.eye(2, dtype=np.float64)]
            ),
            sampling=MeasureBatch(
                weak_x[weak_slice],
                weak_measure[weak_slice],
                chain_ids=weak_chains[weak_slice],
                time_ids=weak_times[weak_slice],
            ),
            n_jackknife_blocks=2,
            require_full_rank=True,
            parallel=parallel,
        )
        assert weak_estimate.sampling_diagnostics["min_replica_rank"] == 2
        assert weak_estimate.sampling_diagnostics["statistical_status"] == "valid"
        torch.testing.assert_close(weak_estimate.energies, weak_measure.new_tensor([1.0, 3.0]))
        torch.testing.assert_close(
            weak_estimate.energy_errors, weak_measure.new_zeros(2), atol=1e-13, rtol=0
        )
        fam_ce_d = StateCollection(
            [
                _TableState(space2_d, np.array([1.0, 0.0])),
                _TableState(space2_d, np.array([1.0, 0.01])),
            ]
        )
        smp_w_d = NESMetropolis(
            guide=space2_d.constrained_proposal,
            guide_strength=1e-3,
            mode="guided",
            n_chains=4,
            n_discard=0,
            anchor_probe_batches=4,
            anchor_probe_size=32,
        )
        loc_n_w = 0 if rank == 2 else 8
        st_nodal_d = (
            None
            if rank == 2
            else TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
        )
        with _coord_scope(parallel, torch.device("cpu")):
            tb_w_d, _ = smp_w_d.sample_tuples(
                space2_d,
                fam_ce_d,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(670 + rank),
                state=st_nodal_d,
                parallel=parallel,
            )
        f1_witness_ok = bool(torch.isfinite(tb_w_d.log_measure).all()) and (
            rank == 2 or smp_w_d.diagnostics.get("anchor_witness_from_probe") is True
        )

        st_mixed_d = None
        if rank == 0:
            st_mixed_d = TupleSamplerState(configurations=torch.zeros((4, 2, 1), dtype=torch.int64))
        elif rank == 1:
            cfg_ok = torch.tensor([[[0], [1]]] * 4, dtype=torch.int64)
            st_mixed_d = TupleSamplerState(configurations=cfg_ok)
        with _coord_scope(parallel, torch.device("cpu")):
            tb_m_d, _ = smp_w_d.sample_tuples(
                space2_d,
                fam_ce_d,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(680 + rank),
                state=st_mixed_d,
                parallel=parallel,
            )
        f1_mixed_ok = bool(torch.isfinite(tb_m_d.log_measure).all()) and (
            rank == 2 or smp_w_d.diagnostics.get("anchor_probe_attempts") == 0
        )

        fam_zero_d = StateCollection(
            [
                _TableState(space2_d, np.array([0.0, 0.0])),
                _TableState(space2_d, np.array([1.0, 1.0])),
            ]
        )
        f1_not_found_caught = False
        try:
            with _coord_scope(parallel, torch.device("cpu")):
                smp_w_d.sample_tuples(
                    space2_d,
                    fam_zero_d,
                    n_tuples=loc_n_w,
                    generator=torch.Generator().manual_seed(690 + rank),
                    parallel=parallel,
                )
        except NumericalValueError as exc:
            f1_not_found_caught = "anchor_not_found" in str(exc)

        class _ProbeFaultState(nn.Module):
            def __init__(self, fail_on_second_call: bool):
                super().__init__()
                self.fail = fail_on_second_call
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                if self.fail and self.calls >= 2:
                    raise RuntimeError("injected witness probe fault on rank 1")
                return torch.full((len(x),), -float("inf"), dtype=torch.float64)

        fam_pf_d = StateCollection(
            [_ProbeFaultState(rank == 1), _TableState(space2_d, np.array([1.0, 1.0]))]
        )
        f1_probe_fault_caught = False
        try:
            with _coord_scope(parallel, torch.device("cpu")):
                smp_w_d.sample_tuples(
                    space2_d,
                    fam_pf_d,
                    n_tuples=loc_n_w,
                    generator=torch.Generator().manual_seed(695 + rank),
                    parallel=parallel,
                )
        except RuntimeError:
            f1_probe_fault_caught = True

        # U6.8: Direct sampler calls coordinate faults, even when rank 2 owns no samples.
        def caught(call, error_type):
            try:
                call()
            except error_type:
                return (
                    float(parallel.sum_(torch.ones((), dtype=torch.float64)).item()) == world_size
                )
            parallel.sum_(torch.zeros((), dtype=torch.float64))
            return False

        def nes_call(sampler, *, model=fam_ce_d):
            sampler.sample_tuples(
                space2_d,
                model,
                n_tuples=loc_n_w,
                generator=torch.Generator().manual_seed(700 + rank),
                parallel=parallel,
            )

        def fail_sweep(space, x, *, generator):
            if rank == 1:
                raise RuntimeError("injected rank-local sweep fault")
            return x, None

        class RetryGuide:
            log_probability = space2_d.constrained_proposal.log_probability

            def sample(self, n, *, generator):
                raise RuntimeError("injected rank-local init retry fault")

        class ImportanceFaultState(_TableState):
            def amplitude(self, x, *, log_scale=0.0):
                if rank == 1:
                    raise RuntimeError("injected rank-local importance amplitude fault")
                return super().amplitude(x, log_scale=log_scale)

        fam_importance = StateCollection(
            [ImportanceFaultState(space2_d, [1.0, 0.0]), _TableState(space2_d, [0.0, 1.0])]
        )

        def gm_call(sampler, *, state=None, model: nn.Module = fam_ce_d):
            sampler.sample_measure(
                space2_d,
                model,
                n_samples=loc_n_w,
                generator=torch.Generator().manual_seed(710 + rank),
                parallel=parallel,
                state=state,
            )

        gm_nodal_model = _TableState(space2_d, np.array([0.0, 0.1]))
        gm_state = MeasureSamplerState(torch.full((4, 1), int(rank != 1), dtype=torch.int64))

        class LocalActionFault:
            def __init__(self, operator):
                self.space = operator.space
                self.operator = operator

            def connections(self, x, *, execution="auto"):
                if rank == 1:
                    raise RuntimeError("injected frozen evaluator row fault")
                return self.operator.connections(x, execution=execution)

        # Rank 1 has only padding nodes and rank 2 has no tuples.
        weights_d = torch.tensor([float(rank == 0)], dtype=torch.float64)[: int(rank != 2)]
        cfg_d = torch.tensor([[[0], [int(rank == 0)]]], dtype=torch.int64)[: len(weights_d)]
        born_d = TupleBatch(cfg_d, weights_d.log(), weights=weights_d)
        measured_d = estimate_nes_matrix(
            _DenseOp(space2_d, np.diag([-2.0, 3.0])),
            states=fam_ce_d,
            sampling=born_d,
            parallel=parallel,
        )
        review_u68 = {
            "direct_nes_action": caught(
                lambda: NES().evaluate(LocalActionFault(H), st_dist, need_tangent=True),
                RuntimeError,
            ),
            "zero_born_mass": torch.allclose(
                measured_d.eigenvalues, torch.tensor([-2.0, 3.0], dtype=torch.complex128)
            ),
            "frozen_action": caught(
                lambda: estimate_subspace(
                    LocalActionFault(H), states=fam, sampling=ExactSum(), parallel=parallel
                ),
                RuntimeError,
            ),
            "arm": caught(lambda: nes_call(NESMetropolis(mode="ar_mh", n_chains=4)), TypeError),
            "nes_importance": caught(
                lambda: nes_call(NESMetropolis(mode="importance"), model=fam_importance),
                RuntimeError,
            ),
            "nes_sweep": caught(
                lambda: nes_call(
                    NESMetropolis(
                        mode="guided",
                        rule=fail_sweep,
                        guide_jump_prob=0.0,
                        n_chains=4,
                        n_discard=0,
                    )
                ),
                RuntimeError,
            ),
            "gm_sweep": caught(
                lambda: gm_call(
                    GuidedMixture(
                        guide_strength=0.0,
                        mode="metropolis",
                        rule=fail_sweep,
                        guide_jump_prob=0.0,
                        n_chains=4,
                        n_discard=0,
                    )
                ),
                RuntimeError,
            ),
            "gm_init_retry": caught(
                lambda: gm_call(
                    GuidedMixture(
                        guide=RetryGuide(),
                        guide_strength=0.0,
                        mode="metropolis",
                        n_chains=4,
                        n_discard=0,
                    ),
                    state=gm_state,
                    model=gm_nodal_model,
                ),
                RuntimeError,
            ),
        }

        if rank == 0:
            # Single-rank reference on the exact same global batch
            st_ref = MultiState(
                space,
                model=fam,
                sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
                n_samples=6,
            )
            st_ref.set_fixed_batch(TupleBatch(global_tuples, global_lm))
            ev_r = NES().evaluate(H, st_ref, need_tangent=True)
            sol_r = solve_natural_gradient(
                MinSR(diag_shift=1e-2, solver="cholesky"),
                force=ev_r.force,
                tangent=ev_r.tangent,
                target=ev_r.target,
            )
            est_r = estimate_subspace(H, states=fam, sampling=ExactSum())
            mb_ref_jk = MeasureBatch(g_x, g_lm, chain_ids=g_cid, time_ids=g_tid)
            est_jk_ref = estimate_subspace(H, states=fam, sampling=mb_ref_jk)
            out_queue.put(
                {
                    "rank": rank,
                    "f1_witness_ok": f1_witness_ok,
                    "f1_mixed_ok": f1_mixed_ok,
                    "f1_not_found_caught": f1_not_found_caught,
                    "f1_probe_fault_caught": f1_probe_fault_caught,
                    "review_u68": review_u68,
                    "loss_diff": abs(ev_d.loss.item() - ev_r.loss.item()),
                    "force_diff": float((ev_d.force - ev_r.force).abs().max().item()),
                    "dir_diff": float((sol_d.direction - sol_r.direction).abs().max().item()),
                    "ritz_diff": float((est_d.energies - est_r.energies).abs().max().item()),
                    "empty_step_finite": bool(np.isfinite(step_empty.loss)),
                    "real_obs_finite": bool(
                        torch.isfinite(est_real_empty.observables["diag"]).all()
                    ),
                    "born_caught": born_caught,
                    "bud_exc": bud_exc,
                    "snap_exc": snap_exc,
                    "des_exc": des_exc,
                    "nan_action_caught": nan_action_caught,
                    "r2_rollbacks": r2_rollbacks,
                    "c1_peak_results": c1_peak_results,
                    "c1_ref_losses": c1_ref_losses,
                    "posinf_peak_caught": posinf_peak_caught,
                    "jk_status_dist": est_jk_dist.sampling_diagnostics["statistical_status"],
                    "jk_status_ref": est_jk_ref.sampling_diagnostics["statistical_status"],
                    "jk_chain_ess_dist": est_jk_dist.sampling_diagnostics[
                        "state_chain_importance_ess"
                    ],
                    "jk_chain_ess_ref": est_jk_ref.sampling_diagnostics[
                        "state_chain_importance_ess"
                    ],
                    "jk_e_diff": float(
                        (est_jk_dist.energies - est_jk_ref.energies).abs().max().item()
                    ),
                    "jk_se_diff": (
                        float(
                            (est_jk_dist.energy_errors - est_jk_ref.energy_errors)
                            .abs()
                            .max()
                            .item()
                        )
                        if (
                            est_jk_dist.energy_errors is not None
                            and est_jk_ref.energy_errors is not None
                        )
                        else 999.0
                    ),
                    "jk_gap_diff": (
                        float((est_jk_dist.gap_errors - est_jk_ref.gap_errors).abs().max().item())
                        if (
                            est_jk_dist.gap_errors is not None and est_jk_ref.gap_errors is not None
                        )
                        else 999.0
                    ),
                }
            )
        else:
            out_queue.put(
                {
                    "rank": rank,
                    "f1_witness_ok": f1_witness_ok,
                    "f1_mixed_ok": f1_mixed_ok,
                    "f1_not_found_caught": f1_not_found_caught,
                    "f1_probe_fault_caught": f1_probe_fault_caught,
                    "review_u68": review_u68,
                    "bud_exc": bud_exc,
                    "snap_exc": snap_exc,
                    "des_exc": des_exc,
                    "nan_action_caught": nan_action_caught,
                    "r2_rollbacks": r2_rollbacks,
                    "c1_peak_results": c1_peak_results,
                    "posinf_peak_caught": posinf_peak_caught,
                    "born_caught": born_caught,
                }
            )
    finally:
        dist.destroy_process_group()


def test_distributed_multistate(tmp_path: Path):
    store_path = str(tmp_path / "gloo_store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc_ctx = spawn(_dist_worker, args=(3, store_path, q), nprocs=3, join=False)
    assert proc_ctx is not None
    try:
        deadline = perf_counter() + 60.0
        while not proc_ctx.join(timeout=max(0.1, deadline - perf_counter())):
            if perf_counter() >= deadline:
                raise AssertionError(
                    "[U6] distributed worker processes timed out (potential collective deadlock)"
                )
    except Exception:
        for proc in proc_ctx.processes:
            if proc is not None and proc.is_alive():
                proc.kill()
        raise
    records = {rec["rank"]: rec for rec in (q.get(timeout=15) for _ in range(3))}
    res = records[0]
    assert res["loss_diff"] < 1e-12, f"[U6] distributed loss diff={res['loss_diff']}"
    assert res["force_diff"] < 1e-11, f"[U6] distributed force diff={res['force_diff']}"
    assert res["dir_diff"] < 1e-8, f"[U6] distributed sharded MinSR diff={res['dir_diff']}"
    assert res["ritz_diff"] < 1e-12, f"[U6] distributed Ritz diff={res['ritz_diff']}"
    assert res["empty_step_finite"], "[U6] empty-rank live ExcitedVMC.step failed"
    assert res["real_obs_finite"], "[U6] real observable with empty rank failed"
    for r in range(3):
        assert all(records[r]["review_u68"].values()), records[r]["review_u68"]
        assert records[r]["born_caught"], f"[U6] rank {r} missed singular Born coordination"
        assert records[r]["bud_exc"] == "MemoryError", (
            f"[U6/R1] rank {r} budget exc={records[r]['bud_exc']}"
        )
        assert records[r]["snap_exc"] == "MemoryError", (
            f"[U6/R1] rank {r} snap exc={records[r]['snap_exc']}"
        )
        assert records[r]["des_exc"] == "RuntimeError", (
            f"[U6/R1] rank {r} design exc={records[r]['des_exc']}"
        )
        assert records[r]["nan_action_caught"], (
            f"[U6/P1-2] rank {r} missed single-rank apply_operator NaN coordination"
        )
        for mode_name in ("raise", "nonfinite"):
            rb = records[r]["r2_rollbacks"][mode_name]
            assert (
                rb["caught"] and rb["drift"] == 0.0 and rb["iter"] == 0 and rb["opt_state_empty"]
            ), f"[U6/R2] rank {r} {mode_name} rollback incomplete: {rb}"
        assert records[r]["posinf_peak_caught"], (
            f"[U6/C1] rank {r} missed single-rank +inf peak NumericalFailure coordination"
        )
        assert records[r]["f1_witness_ok"], f"[U6/F1] rank {r} distributed witness probe failed"
        assert records[r]["f1_mixed_ok"], f"[U6/F1] rank {r} mixed nodal/witness path failed"
        assert records[r]["f1_not_found_caught"], f"[U6/F1] rank {r} missed anchor_not_found"
        assert records[r]["f1_probe_fault_caught"], (
            f"[U6/F1] rank {r} missed probe fault coordination"
        )
        for route_tag in ("overlap_peak", "nes_peak"):
            pk = records[r]["c1_peak_results"][route_tag]
            assert (
                pk["exc"] == "RuntimeError"
                and pk["param_drift"] == 0.0
                and pk["grad_drift"] == 0.0
                and pk["rng_restored"]
                and pk["iter_after_fail"] == 0
                and pk["opt_empty_after_fail"]
                and pk["continued_ok"]
            ), f"[U6/C1] rank {r} {route_tag} peak fault/rollback failed: {pk}"
            assert abs(pk["continued_loss"] - res["c1_ref_losses"][route_tag]) < 1e-12, (
                f"[U6/C1] rank {r} {route_tag} post-recovery loss mismatch"
            )
    assert res["jk_status_dist"] == "valid" and res["jk_status_ref"] == "valid"
    np.testing.assert_allclose(res["jk_chain_ess_dist"], res["jk_chain_ess_ref"], atol=1e-12)
    assert res["jk_e_diff"] < 1e-12 and res["jk_se_diff"] < 1e-12 and res["jk_gap_diff"] < 1e-12, (
        f"[U6/R3] distributed jackknife mismatch: {res['jk_se_diff']}, {res['jk_gap_diff']}"
    )


# ---------------------------------------------------------------------------
# U7: Frozen shared-trunk immutability, rollback retry, and checkpoint resume
# ---------------------------------------------------------------------------
def test_frozen_states_and_restart(tmp_path: Path):
    H = _make_hubbard_3orb()
    space = H.space
    x_probe = space.index.unrank(torch.arange(space.index.dimension))

    def capped_driver():
        torch.manual_seed(8071)
        family = StateCollection([NNBF(space, hidden_sizes=(6,), dtype=torch.float64)])
        opt = BoundedSGD(family.parameters(), lr=0.1, max_displacement=1e-3)
        return (
            ExcitedVMC(
                H,
                state=MultiState(space, model=family, sampling=ExactSum()),
                objective=NES(),
                preconditioner=MinSR(diag_shift=0.01),
                optimizer=opt,
            ),
            opt,
        )

    capped, bounded = capped_driver()
    capa = [p.detach().clone() for p in capped.state.model.parameters()]
    capped.step(diagnostics=False)
    delta = torch.cat(
        [
            (p.detach() - before).flatten()
            for p, before in zip(capped.state.model.parameters(), capa, strict=True)
        ]
    )
    torch.testing.assert_close(delta.norm(), delta.new_tensor(1e-3), atol=1e-14, rtol=0)
    assert bounded.last_displacement is not None
    assert bounded.last_displacement["clipped_steps"] == 1
    path = tmp_path / "capped_sgd.chk"
    save_checkpoint(capped, path, fingerprint="bounded_sgd")
    resumed, resumed_optimizer = capped_driver()
    load_checkpoint(resumed, path, fingerprint="bounded_sgd")
    assert resumed_optimizer.last_displacement == bounded.last_displacement
    capped.step(diagnostics=False)
    resumed.step(diagnostics=False)
    for actual, expected in zip(
        resumed.state.model.parameters(), capped.state.model.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)
    assert resumed_optimizer.last_displacement == bounded.last_displacement

    failed_displacements = []

    def fail_after_bounded_step(*_args):
        failed_displacements.append(resumed_optimizer.last_displacement)
        raise RuntimeError("injected failure after the bounded SGD update")

    handle = resumed_optimizer.register_step_post_hook(fail_after_bounded_step)
    with pytest.raises(RuntimeError, match="after the bounded SGD update"):
        resumed.step(diagnostics=False)
    handle.remove()
    assert resumed.iteration == capped.iteration
    assert len(failed_displacements) == 1
    assert failed_displacements[0] != bounded.last_displacement
    assert resumed_optimizer.last_displacement == bounded.last_displacement
    for actual, expected in zip(
        resumed.state.model.parameters(), capped.state.model.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)

    # Subcase U7.1: Shared-trunk freezing produces disjoint storage & invariant probe values
    shared_net = _SharedMultiHead(space, n_states=2, seed=71)
    sh_family = SharedBackboneStates(shared_net, n_states=2)
    st_sh = MultiState(space, model=sh_family, sampling=ExactSum())
    frozen_0 = st_sh.freeze(0)
    assert not frozen_0.shares_storage_with(sh_family), (
        "[U7.1] frozen snapshot must not share storage"
    )
    vals_before = frozen_0(x_probe).clone()
    # Mutate live shared trunk via training
    ExcitedVMC(
        H, state=st_sh, objective=NES(), optimizer=torch.optim.Adam(sh_family.parameters(), lr=0.05)
    ).run(n_steps=10)
    vals_after = frozen_0(x_probe)
    assert torch.equal(vals_before, vals_after), (
        "[U7.1] training live trunk changed frozen lower state!"
    )
    # Tampering with a frozen parameter triggers immutability error
    with torch.no_grad():
        next(frozen_0.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="mutated"):
        frozen_0(x_probe)

    # P0-4 regression: plain mutable nn.Module reference (not FrozenState) must be rejected
    with pytest.raises(ValueError, match="frozen|shares mutable storage"):
        OverlapPenalty(references=[sh_family.state_view(0)], beta=1.0).evaluate(
            H,
            MultiState(
                space, model=StateCollection([sh_family.state_view(1)]), sampling=ExactSum()
            ),
        )

    # Subcase U7.2: Transactional rollback restores parameters, RNG, and beta schedule on NumericalFailure
    # and advances RNG distinctly across >=2 retries (P1-2)
    torch.manual_seed(72)
    m_rb = NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    fam_rb = StateCollection([m_rb])
    st_rb = MultiState(space, model=fam_rb, sampling=ExactSum(), seed=13)
    sched = AdaptiveBetaSchedule(initial_beta=1.0, window=1, overlap_threshold=0.01)
    base_obj = OverlapPenalty(references=[], beta=1.0, beta_schedule=sched)

    class _FailTwice:
        def __init__(self, inner):
            self.inner = inner
            self.beta_schedule = inner.beta_schedule
            self.references = inner.references
            self.calls = 0
            self.seen_rng_draws: list[float] = []

        def evaluate(self, H_, st_, *, need_tangent=False):
            self.calls += 1
            self.seen_rng_draws.append(float(torch.rand(1, generator=st_.sampler_rng).item()))
            if self.calls <= 2:
                # Corrupt parameters & schedule before raising NumericalValueError
                with torch.no_grad():
                    next(st_.model.parameters()).add_(99.0)
                self.beta_schedule.observe(0.9)
                raise NumericalValueError("simulated transient failure")
            return self.inner.evaluate(H_, st_, need_tangent=need_tangent)

    p0_orig = next(fam_rb.parameters()).detach().clone()
    fail_obj = _FailTwice(base_obj)
    drv_rb = ExcitedVMC(
        H,
        state=st_rb,
        objective=fail_obj,
        optimizer=torch.optim.SGD(fam_rb.parameters(), lr=0.01),
        max_retries=2,
    )
    step_rb = drv_rb.step()
    assert np.isfinite(step_rb.loss) and abs(sched.current_beta - 1.0) < 1e-12
    assert len(set(fail_obj.seen_rng_draws)) == 3, (
        "[U7.2] retries must use strictly distinct RNG states"
    )
    assert float((next(fam_rb.parameters()).detach() - p0_orig).abs().max().item()) < 1.0, (
        "[U7.2] rollback failed"
    )

    # Subcase U7.3: Checkpoint save/load exact continuation for Route B (NES + TupleSamplerState)
    def build_nes_run(seed=73, n_rethermalize=2):
        torch.manual_seed(seed)
        fam = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(
                guide=space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=4,
                n_rethermalize=n_rethermalize,
            ),
            n_samples=32,
            seed=99,
        )
        opt = torch.optim.Adam(fam.parameters(), lr=0.01)
        return ExcitedVMC(H, state=st, objective=NES(), optimizer=opt)

    drv_full = build_nes_run()
    torch.manual_seed(555)
    drv_full.run(n_steps=6)

    drv_split = build_nes_run()
    torch.manual_seed(555)
    cold, carried, _ = (drv_split.step() for _ in range(3))
    assert cold.sampling is not None and carried.sampling is not None
    assert cold.sampling["sweeps_discarded"] == 4
    assert carried.sampling["sweeps_discarded"] == 2
    assert carried.sampling["sweeps_retained"] == 4
    assert carried.sampling["row_proposals_local"] == 96
    chk_path = tmp_path / "excited_nes.chk"
    save_checkpoint(drv_split, chk_path, fingerprint="hubbard3-nes-v1")
    assert isinstance(load_model_state(chk_path), dict)
    metadata = load_checkpoint_metadata(chk_path)
    assert metadata["version"] == 2
    assert metadata["excited"]["sampling"]["n_rethermalize"] == 2
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(build_nes_run(n_rethermalize=0), chk_path, fingerprint="hubbard3-nes-v1")
    legacy = tmp_path / "excited_legacy.chk"
    shutil.copyfile(chk_path, legacy)
    with h5py.File(legacy, "r+") as file:
        file.attrs["version"] = 1
    migrated = build_nes_run(seed=999)
    with pytest.raises(ValueError, match="warm up new chains"):
        load_checkpoint(migrated, legacy, fingerprint="hubbard3-nes-v1")
    assert migrated.iteration == 0 and migrated.state.sampler_state is None
    migrated.state.model.load_state_dict(load_model_state(legacy))
    torch.testing.assert_close(migrated.state.model(x_probe), drv_split.state.model(x_probe))

    drv_resumed = build_nes_run(seed=999)  # intentionally different initial weights!
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(drv_resumed, chk_path, fingerprint="wrong-fp")
    load_checkpoint(drv_resumed, chk_path, fingerprint="hubbard3-nes-v1")
    state_before_failure = drv_resumed.state.sampler_state.clone()
    rng_before_failure = drv_resumed.state.sampler_rng.get_state()

    def fail_after_rethermalization(*_args):
        assert drv_resumed.state.sampling.diagnostics["sweeps_discarded"] == 2
        raise RuntimeError("injected failure after NES rethermalization")

    handle = drv_resumed.optimizer.register_step_post_hook(fail_after_rethermalization)
    with pytest.raises(RuntimeError, match="after NES rethermalization"):
        drv_resumed.step()
    handle.remove()
    assert drv_resumed.iteration == 3
    assert torch.equal(drv_resumed.state.sampler_rng.get_state(), rng_before_failure)
    assert drv_resumed.state.sampler_state.sweeps == state_before_failure.sweeps
    assert torch.equal(
        drv_resumed.state.sampler_state.configurations, state_before_failure.configurations
    )
    drv_resumed.run(n_steps=3)

    for p_full, p_res in zip(
        drv_full.state.model.parameters(), drv_resumed.state.model.parameters(), strict=True
    ):
        torch.testing.assert_close(p_res, p_full, atol=1e-12, rtol=1e-12)

    # P1-4 regression: Route A checkpoint round-trip + mismatch rejection on beta / guide_strength
    ref_a = FrozenState(
        NNBF(space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64)
    )

    def build_route_a(beta=2.0, gs=1e-2, seed=74):
        torch.manual_seed(seed)
        m = NNBF(
            space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
        )
        st = MultiState(
            space,
            model=m,
            sampling=GuidedMixture(
                guide=space.constrained_proposal,
                guide_strength=gs,
                mode="metropolis",
                n_chains=8,
                n_discard=4,
            ),
            n_samples=32,
            seed=101,
        )
        return ExcitedVMC(
            H,
            state=st,
            objective=OverlapPenalty(references=[ref_a], beta=beta),
            optimizer=torch.optim.Adam(m.parameters(), lr=0.01),
        )

    drv_a1 = build_route_a()
    drv_a1.run(n_steps=2)
    chk_a = tmp_path / "excited_route_a.chk"
    save_checkpoint(drv_a1, chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(beta=5.0), chk_a, fingerprint="hubbard3-route-a")
    with pytest.raises(ValueError):
        load_checkpoint(build_route_a(gs=5e-2), chk_a, fingerprint="hubbard3-route-a")
    drv_a_ok = build_route_a(seed=888)
    load_checkpoint(drv_a_ok, chk_a, fingerprint="hubbard3-route-a")
    for split_groups in (False, True):
        mismatch = build_route_a(seed=889)
        params = list(mismatch.state.model.parameters())
        groups = [{"params": params[:1]}, {"params": params[1:]}] if split_groups else params[:-1]
        mismatch.optimizer = torch.optim.Adam(groups, lr=0.004)
        mismatch.state.n_samples = 19
        before = [p.detach().clone() for p in params]
        with pytest.raises(ValueError, match="optimizer parameter groups"):
            load_checkpoint(mismatch, chk_a, fingerprint="hubbard3-route-a")
        assert mismatch.state.n_samples == 19 and mismatch.iteration == 0
        assert all(torch.equal(p, old) for p, old in zip(params, before, strict=True))
    # R2 checkpoint atomic_step compatibility check + P1-3: failed load must NOT mutate live model/optimizer!
    p_before_fail_load = [p.detach().clone() for p in drv_a_ok.state.model.parameters()]
    with torch.no_grad():
        next(drv_a_ok.state.model.parameters()).add_(1.0)
    p_mutated_ref = [p.detach().clone() for p in drv_a_ok.state.model.parameters()]
    drv_a_nonatom = ExcitedVMC(
        H,
        state=drv_a_ok.state,
        objective=drv_a_ok.objective,
        optimizer=drv_a_ok.optimizer,
        atomic_step=False,
    )
    with pytest.raises(ValueError, match="atomic_step"):
        load_checkpoint(drv_a_nonatom, chk_a, fingerprint="hubbard3-route-a")
    for p_now, p_ref in zip(drv_a_ok.state.model.parameters(), p_mutated_ref, strict=True):
        assert torch.equal(p_now.detach(), p_ref), (
            "[U7.3/P1-3] failed load_checkpoint mutated model!"
        )
    with torch.no_grad():
        for p_now, p_orig in zip(
            drv_a_ok.state.model.parameters(), p_before_fail_load, strict=True
        ):
            p_now.copy_(p_orig)

    # Subcase U7.4 (R2): Default atomic_step=True with max_retries=0 rolls back partial update & post-update inf,
    # non-numerical errors do NOT retry, exhausted retries restore RNGs, post-commit callback does not rollback,
    # and rollback failure marks driver uncontinuable
    for mode_name, exp_exc, max_r, exp_calls in (
        ("raise", RuntimeError, 0, 1),
        (
            "raise",
            RuntimeError,
            2,
            1,
        ),  # ordinary RuntimeError must NOT retry even with max_retries=2!
        ("nonfinite", NumericalFailure, 0, 1),
    ):
        torch.manual_seed(75)
        m_ft = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
        p_ids_before = [id(p) for p in m_ft.parameters()]
        p_snap = [p.detach().clone() for p in m_ft.parameters()]
        opt_ft = _FaultOptimizer(m_ft.parameters(), mode=mode_name)
        st_ft = MultiState(space, model=m_ft, sampling=ExactSum(), seed=19)
        srng_before = st_ft.sampler_rng.get_state().clone()
        erng_before = st_ft.estimator_rng.get_state().clone()
        drv_ft = ExcitedVMC(
            H, state=st_ft, objective=OverlapPenalty(), optimizer=opt_ft, max_retries=max_r
        )
        with pytest.raises(exp_exc):
            drv_ft.step(diagnostics=False)
        assert opt_ft.calls == exp_calls, (
            f"[U7.4] mode={mode_name} max_r={max_r} calls={opt_ft.calls}"
        )
        assert drv_ft.iteration == 0 and len(opt_ft.state) == 0
        assert [id(p) for p in m_ft.parameters()] == p_ids_before
        for p_now, p_old in zip(m_ft.parameters(), p_snap, strict=True):
            assert torch.equal(p_now.detach(), p_old) and p_now.grad is None
        assert torch.equal(st_ft.sampler_rng.get_state(), srng_before)
        assert torch.equal(st_ft.estimator_rng.get_state(), erng_before)

    # OOM does NOT retry even when max_retries=2
    torch.manual_seed(76)
    m_oom = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    oom_calls = {"n": 0}

    class _OomObj:
        references = ()
        beta_schedule = None

        def evaluate(self, H_, st_, *, need_tangent=False):
            oom_calls["n"] += 1
            raise MemoryError("simulated OOM")

    drv_oom = ExcitedVMC(
        H,
        state=MultiState(space, model=m_oom, sampling=ExactSum()),
        objective=_OomObj(),
        optimizer=torch.optim.SGD(m_oom.parameters(), lr=1e-2),
        max_retries=2,
    )
    with pytest.raises(MemoryError):
        drv_oom.step(diagnostics=False)
    assert oom_calls["n"] == 1, "[U7.4] MemoryError must not enter numerical retry loop"

    # Exhausted NumericalFailure retries restore BOTH sampler_rng and estimator_rng to exact entry state
    torch.manual_seed(77)
    m_exh = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    st_exh = MultiState(space, model=m_exh, sampling=ExactSum(), seed=33)
    s_rng0 = st_exh.sampler_rng.get_state().clone()
    e_rng0 = st_exh.estimator_rng.get_state().clone()
    seen_e_draws: list[float] = []

    class _AlwaysNumFail:
        references = ()
        beta_schedule = None

        def evaluate(self, H_, st_, *, need_tangent=False):
            seen_e_draws.append(float(torch.rand(1, generator=st_.estimator_rng).item()))
            raise NumericalValueError("always fails")

    drv_exh = ExcitedVMC(
        H,
        state=st_exh,
        objective=_AlwaysNumFail(),
        optimizer=torch.optim.SGD(m_exh.parameters(), lr=1e-2),
        max_retries=2,
    )
    with pytest.raises(NumericalValueError):
        drv_exh.step(diagnostics=False)
    assert len(set(seen_e_draws)) == 3, "[U7.4] estimator_rng must advance distinctly per retry"
    assert torch.equal(st_exh.sampler_rng.get_state(), s_rng0)
    assert torch.equal(st_exh.estimator_rng.get_state(), e_rng0)
    assert drv_exh.iteration == 0

    # Post-commit callback raising RuntimeError does NOT roll back committed step
    torch.manual_seed(78)
    m_cb = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    p_cb0 = next(m_cb.parameters()).detach().clone()
    drv_cb = ExcitedVMC(
        H,
        state=MultiState(space, model=m_cb, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(m_cb.parameters(), lr=0.1),
    )

    def _boom_cb(_step):
        raise RuntimeError("callback failure after commit")

    with pytest.raises(RuntimeError, match="callback failure"):
        drv_cb.run(n_steps=1, callback=_boom_cb)
    assert drv_cb.iteration == 1 and not torch.equal(next(m_cb.parameters()).detach(), p_cb0)

    # Non-transactional optimizer (no state_dict/load_state_dict) rejected BEFORE update
    class _NonTxOpt:
        def zero_grad(self, set_to_none=True):
            pass

        def step(self):
            pass

    drv_ntx = ExcitedVMC(
        H,
        state=MultiState(space, model=m_cb, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=_NonTxOpt(),  # type: ignore[arg-type]
        atomic_step=True,
    )
    with pytest.raises(TypeError, match="state_dict"):
        drv_ntx.step(diagnostics=False)

    # Rollback failure marks driver uncontinuable and blocks subsequent step & save_checkpoint
    torch.manual_seed(79)
    m_unc = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)

    class _BadRestoreOpt(_FaultOptimizer):
        def load_state_dict(self, state_dict):
            raise RuntimeError("corrupted restore")

    drv_unc = ExcitedVMC(
        H,
        state=MultiState(space, model=m_unc, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=_BadRestoreOpt(m_unc.parameters(), mode="raise"),
    )
    with pytest.raises(RuntimeError, match="uncontinuable"):
        drv_unc.step(diagnostics=False)
    assert drv_unc.uncontinuable
    with pytest.raises(RuntimeError, match="uncontinuable"):
        drv_unc.step(diagnostics=False)
    with pytest.raises(RuntimeError, match="uncontinuable"):
        save_checkpoint(drv_unc, tmp_path / "blocked.chk", fingerprint="blocked")

    # Subcase U7.5 (F2): Staged N/lr/diag_shift training with AdamW + MinSR + explicit warmup_chains,
    # exact mid-stage & stage-boundary save/resume, atomic n_samples restore & OOM rollback,
    # and boundary failure rollback without stage drift.
    stages_f2 = (
        {"until": 3, "n_tuples": 16, "lr": 1e-2, "diag_shift": 1e-2, "warmup": 0},
        {"until": 6, "n_tuples": 32, "lr": 3e-3, "diag_shift": 2e-3, "warmup": 2},
    )

    def _stage_for(it: int) -> dict[str, Any]:
        for stg in stages_f2:
            if it < stg["until"]:
                return stg
        raise StopIteration

    def _build_staged_driver(
        *,
        init_seed: int = 750,
        n_samples: int = 16,
        diag_shift: float = 1e-2,
        budget_bytes: int = 2 << 30,
    ):
        torch.manual_seed(init_seed)
        fam = StateCollection(
            [
                NNBF(
                    space,
                    hidden_sizes=(6,),
                    n_determinants=1,
                    complex_phase=True,
                    dtype=torch.float64,
                )
                for _ in range(2)
            ]
        )
        st = MultiState(
            space,
            model=fam,
            sampling=NESMetropolis(
                guide=space.constrained_proposal,
                guide_strength=1e-2,
                mode="guided",
                n_chains=8,
                n_discard=2,
            ),
            n_samples=n_samples,
            seed=751,
            memory=MemoryPolicy(budget_bytes=budget_bytes),
        )
        opt = torch.optim.AdamW(
            fam.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
        )
        return ExcitedVMC(
            H,
            state=st,
            objective=NES(energy_reduction="sum"),
            optimizer=opt,
            preconditioner=MinSR(diag_shift=diag_shift, solver="cholesky"),
        )

    def _apply_stage(drv: ExcitedVMC, stg: dict[str, Any], *, prev_until: int | None) -> None:
        drv.state.n_samples = int(stg["n_tuples"])
        assert isinstance(drv.preconditioner, MinSR)
        drv.preconditioner = replace(drv.preconditioner, diag_shift=float(stg["diag_shift"]))
        for g in drv.optimizer.param_groups:
            g["lr"] = float(stg["lr"])
        if prev_until is not None and drv.iteration == prev_until and stg["warmup"] > 0:
            w_info = drv.state.warmup_chains(int(stg["warmup"]))
            assert w_info["sweeps_discarded"] == int(stg["warmup"]) and w_info["rng_advanced"]

    def _run_staged(drv: ExcitedVMC, target_iter: int) -> None:
        while drv.iteration < target_iter:
            stg = _stage_for(drv.iteration)
            prev_until = None if drv.iteration < stages_f2[0]["until"] else stages_f2[0]["until"]
            if drv.iteration == 0 or drv.iteration == stages_f2[0]["until"]:
                _apply_stage(drv, stg, prev_until=prev_until)
            drv.step(diagnostics=False)

    sched_fp = f"f2-staged-schedule-{stages_f2}"
    drv_cont = _build_staged_driver()
    torch.manual_seed(755)
    _run_staged(drv_cont, 6)
    next_batch_cont = drv_cont.state.draw_tuple_batch()

    for split_iter in (2, 3):
        drv_part = _build_staged_driver()
        torch.manual_seed(755)
        _run_staged(drv_part, split_iter)
        chk_p = tmp_path / f"staged_split_{split_iter}.chk"
        save_checkpoint(drv_part, chk_p, fingerprint=sched_fp)

        meta = load_checkpoint_metadata(chk_p)
        assert meta["iteration"] == split_iter
        assert meta["excited"]["next_iteration"] == split_iter
        saved_ds = float(meta["excited"]["preconditioner"]["diag_shift"])
        saved_n = int(meta["excited"]["sampling"]["n_samples"])

        drv_res = _build_staged_driver(init_seed=999, n_samples=8, diag_shift=saved_ds)
        load_checkpoint(drv_res, chk_p, fingerprint=sched_fp)
        assert drv_res.iteration == split_iter and drv_res.state.n_samples == saved_n

        _run_staged(drv_res, 6)
        next_batch_res = drv_res.state.draw_tuple_batch()

        assert drv_res.iteration == drv_cont.iteration == 6
        assert drv_res.state.n_samples == drv_cont.state.n_samples == 32
        assert isinstance(drv_res.preconditioner, MinSR)
        assert isinstance(drv_cont.preconditioner, MinSR)
        assert drv_res.preconditioner.diag_shift == drv_cont.preconditioner.diag_shift == 2e-3
        assert drv_res.optimizer.param_groups[0]["lr"] == 3e-3
        for p_c, p_r in zip(
            drv_cont.state.model.parameters(), drv_res.state.model.parameters(), strict=True
        ):
            assert torch.equal(p_c.detach(), p_r.detach()), (
                f"[U7.5:split={split_iter}] param mismatch"
            )
        assert torch.equal(
            drv_cont.state.sampler_rng.get_state(), drv_res.state.sampler_rng.get_state()
        )
        assert torch.equal(
            drv_cont.state.estimator_rng.get_state(), drv_res.state.estimator_rng.get_state()
        )
        assert drv_cont.state.sampler_state is not None and drv_res.state.sampler_state is not None
        assert torch.equal(
            drv_cont.state.sampler_state.configurations, drv_res.state.sampler_state.configurations
        )
        assert torch.equal(next_batch_cont.configurations, next_batch_res.configurations)
        sd_c = drv_cont.optimizer.state_dict()["state"]
        sd_r = drv_res.optimizer.state_dict()["state"]
        assert set(sd_c.keys()) == set(sd_r.keys())
        for k_s in sd_c:
            for field_k, val_c in sd_c[k_s].items():
                val_r = sd_r[k_s][field_k]
                if isinstance(val_c, torch.Tensor):
                    assert torch.equal(val_c, val_r), f"[U7.5] AdamW {field_k} mismatch"

    chk_s1 = tmp_path / "staged_s1_n32.chk"
    save_checkpoint(drv_cont, chk_s1, fingerprint=sched_fp)
    drv_tight = _build_staged_driver(init_seed=888, n_samples=8, diag_shift=2e-3, budget_bytes=64)
    p_tight_before = [p.detach().clone() for p in drv_tight.state.model.parameters()]
    rng_tight_before = drv_tight.state.sampler_rng.get_state().clone()
    with pytest.raises(MemoryError):
        load_checkpoint(drv_tight, chk_s1, fingerprint=sched_fp)
    assert drv_tight.state.n_samples == 8 and drv_tight.iteration == 0
    assert torch.equal(drv_tight.state.sampler_rng.get_state(), rng_tight_before)
    for p_now, p_old in zip(drv_tight.state.model.parameters(), p_tight_before, strict=True):
        assert torch.equal(p_now.detach(), p_old), "[U7.5] OOM load_checkpoint mutated parameters"

    drv_bf = _build_staged_driver()
    torch.manual_seed(755)
    _run_staged(drv_bf, 3)
    _apply_stage(drv_bf, stages_f2[1], prev_until=3)
    p_bf0 = [p.detach().clone() for p in drv_bf.state.model.parameters()]
    orig_obj = drv_bf.objective

    class _FailOnceAtBoundary:
        def __init__(self, inner):
            self.inner = inner
            self.references = ()
            self.beta_schedule = None
            self.calls = 0

        def evaluate(self, H_, st_, *, need_tangent=False):
            self.calls += 1
            if self.calls == 1:
                raise NumericalValueError("boundary failure")
            return self.inner.evaluate(H_, st_, need_tangent=need_tangent)

    drv_bf.objective = _FailOnceAtBoundary(orig_obj)
    with pytest.raises(NumericalValueError):
        drv_bf.step(diagnostics=False)
    assert drv_bf.iteration == 3 and drv_bf.state.n_samples == 32
    for p_now, p_old in zip(drv_bf.state.model.parameters(), p_bf0, strict=True):
        assert torch.equal(p_now.detach(), p_old)
    drv_bf.max_retries = 1
    drv_bf.objective = _FailOnceAtBoundary(orig_obj)
    rec_bf = drv_bf.step(diagnostics=False)
    assert rec_bf.iteration == 4 and rec_bf.attempts_used == 2


# ---------------------------------------------------------------------------
# U8: Ritz whitening, rank deficiency, non-Hermitian NES matrix, transitions, degeneracy
# ---------------------------------------------------------------------------
def test_shuffled_chain_ritz_matches_independent_complex_pencils():
    from nqs_torch.estimator._cross_state import _estimate_mcmc_tau_int, _jackknife_ritz

    rng = np.random.default_rng(22735)
    chains = np.repeat([-17, 5, 2**41, 2**44], 6)
    times = np.tile(np.arange(6), 4)
    perm = rng.permutation(len(times))
    weights = rng.dirichlet(np.ones(len(times)))
    f = rng.normal(size=(len(times), 3)) + 1j * rng.normal(size=(len(times), 3))
    hf = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    expected = []
    for omitted in np.unique(chains):
        w = weights * (chains != omitted)
        left = f.conj().T * w
        gram, projected = left @ f, left @ hf
        inv = np.linalg.inv(np.linalg.cholesky(gram))
        white = inv @ ((projected + projected.conj().T) / 2) @ inv.conj().T
        expected.append(np.linalg.eigvalsh(white))

    def shuffled(x):
        return torch.from_numpy(x[perm])

    jk = _jackknife_ritz(
        shuffled(weights),
        shuffled(f),
        shuffled(hf),
        shuffled(chains),
        1e-10,
        2,
        time_ids=shuffled(times),
    )
    assert jk.status == "valid" and jk.energies is not None
    np.testing.assert_allclose(jk.energies.numpy(), expected, atol=1e-12, rtol=1e-12)

    # A short chain is excluded. The two others are truncated to their common length.
    labels = np.repeat([100, -2, 44], [3, 5, 6])
    ticks = np.concatenate([np.arange(n) for n in (3, 5, 6)])
    perm = rng.permutation(len(ticks))
    values = ticks.astype(float)
    values[-1] = 1000
    tau = _estimate_mcmc_tau_int(shuffled(values), shuffled(labels), shuffled(ticks))
    assert tau == pytest.approx(2.0)


def test_ritz_transitions_and_degeneracy():
    H = _make_hubbard_3orb()
    space = H.space
    rng = np.random.default_rng(808)

    # Subcase U8.1: Rank deficiency detection and negative Gram eigenvalue rejection
    S_def = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    H_def = torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_generalized_ritz(S_def, H_def, require_full_rank=True)
    res_def = solve_generalized_ritz(S_def, H_def, require_full_rank=False)
    assert res_def.rank_deficient and res_def.effective_rank == 1

    S_neg = torch.tensor([[1.0, 0.0], [0.0, -0.5]], dtype=torch.float64)
    with pytest.raises(ValueError, match="negative eigenvalue"):
        solve_generalized_ritz(S_neg, torch.eye(2, dtype=torch.float64))

    # A diagonal reweighting leaves the physical span and complex pencil unchanged.
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for device in devices:
        bare = torch.tensor([[2, 1j], [-1j, 3]], dtype=torch.complex128, device=device)
        scales = torch.tensor([1.0, 1e-80], dtype=torch.float64, device=device)
        overlap = torch.diag(scales.square()).to(torch.complex128)
        pencil = bare * scales[:, None] * scales[None, :]
        scaled = solve_generalized_ritz(overlap, pencil.conj(), require_full_rank=True)
        golden = bare.real.new_tensor([(5 - np.sqrt(5)) / 2, (5 + np.sqrt(5)) / 2])
        torch.testing.assert_close(scaled.energies, golden, atol=1e-12, rtol=0)
        C = scaled.eigenvectors
        torch.testing.assert_close(C.mH @ overlap @ C, torch.eye(2, dtype=C.dtype, device=device))
        torch.testing.assert_close(scaled.gram_eigenvalues, scales.square().flip((0,)))

        unit = float.fromhex("0x0.0000000000001p-1022")
        subnormal = torch.tensor(
            [[unit, unit], [unit, 2 * unit]], dtype=torch.float64, device=device
        )
        resolved = solve_generalized_ritz(subnormal, 2 * subnormal, require_full_rank=True)
        torch.testing.assert_close(resolved.energies, subnormal.new_tensor([2, 2]))
        with pytest.raises(ValueError, match="negative eigenvalue"):
            indefinite = subnormal.new_tensor([[0, 1], [1, 1]])
            solve_generalized_ritz(indefinite, indefinite)
        subnormal_skew = subnormal.new_full((3, 3), unit).triu(1)
        with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
            identity = torch.eye(3, dtype=subnormal.dtype, device=device)
            solve_generalized_ritz(identity, subnormal_skew, hermitian_tol=unit)
        large = subnormal.new_tensor([[1e308]])
        root = solve_generalized_ritz(torch.ones_like(large), large, compute_nes_direct=False)
        torch.testing.assert_close(root.energies, large.flatten())

        for dtype, off_diagonal in ((torch.float64, 2), (torch.complex128, 2j)):
            eye = 1e200 * torch.eye(2, dtype=dtype, device=device)
            asymmetric = 1e200 * torch.tensor(
                [[1, off_diagonal], [0, 3]], dtype=dtype, device=device
            )
            with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
                solve_generalized_ritz(eye, asymmetric, hermitian_tol=1e-5)
            with pytest.raises(ValueError, match="overlap matrix anti-Hermitian"):
                solve_generalized_ritz(asymmetric, eye, hermitian_tol=1e-5)
            ritz = solve_generalized_ritz(eye, asymmetric, hermitian_tol=0.4)
            assert ritz.anti_hermitian_H_norm == pytest.approx(np.sqrt(2) * 1e200)

            tiny_defect = torch.tensor(
                [[1e150, 0.5e-20 * off_diagonal], [0, 1e150]], dtype=dtype, device=device
            )
            for tolerance in (0, 1e-200):
                with pytest.raises(ValueError, match="Hamiltonian matrix anti-Hermitian"):
                    solve_generalized_ritz(eye, tiny_defect, hermitian_tol=tolerance)
            ritz = solve_generalized_ritz(eye, tiny_defect, hermitian_tol=1e-100)
            assert ritz.anti_hermitian_H_norm == pytest.approx(1e-20 / np.sqrt(2), abs=0)

    # Subcase U8.2: Non-Hermitian NES direct matrix preserves complex eigenvalues (no silent .real)
    S_nh = torch.eye(2, dtype=torch.complex128)
    H_nh = torch.tensor([[1.0, 1.0], [-1.0, 1.0]], dtype=torch.complex128)
    res_nh = solve_generalized_ritz(S_nh, H_nh, compute_nes_direct=True)
    assert res_nh.anti_hermitian_H_norm > 1.0
    assert res_nh.nes_direct_eigenvalues is not None
    assert float(res_nh.nes_direct_eigenvalues.imag.abs().max().item()) > 0.5, (
        "[U8.2] complex NES direct eigenvalues were silently truncated"
    )

    # Subcase U8.3: Complex transition observable invariance under common scale Z_u & non-unitary basis transform
    d = space.index.dimension
    psi_cols = rng.normal(size=(d, 3)) + 1j * rng.normal(size=(d, 3))
    fam1 = StateCollection(
        [_TableState(space, psi_cols[:, a].real, psi_cols[:, a].imag) for a in range(3)]
    )
    M_nonu = np.array([[1.2, 0.3j, -0.4], [-0.2, 0.9, 0.5], [0.1j, -0.3, 1.4]])
    psi_tr = psi_cols @ M_nonu
    fam2 = StateCollection(
        [_TableState(space, psi_tr[:, a].real, psi_tr[:, a].imag) for a in range(3)]
    )

    h1_obs = np.array([[0.2, 0.4 + 0.3j, 0.0], [0.4 - 0.3j, -0.1, 0.5], [0.0, 0.5, 0.3]])
    ob = OneBodyOperator(space, h1_obs)
    est1 = estimate_subspace(H, states=fam1, sampling=ExactSum(), observables={"dipole": ob})
    est2 = estimate_subspace(H, states=fam2, sampling=ExactSum(), observables={"dipole": ob})
    assert float((est1.energies - est2.energies).abs().max().item()) < 1e-11
    # Transition magnitudes |O^{Ritz}_{ab}| are gauge-invariant under arbitrary root phases!
    assert (
        float(
            (est1.observables["dipole"].abs() - est2.observables["dipole"].abs()).abs().max().item()
        )
        < 1e-11
    )
    assert est1.orthonormality_error < 1e-12

    # Subcase U8.4: Degenerate subspace principal angles
    U_true = torch.eye(4, dtype=torch.complex128)[:, :2]
    rot = torch.tensor([[0.6, 0.8j], [-0.8, 0.6j]], dtype=torch.complex128)
    U_rot = U_true @ rot
    angles, dist_p = subspace_principal_angles(U_true, U_rot)
    assert float(angles.max().item()) < 1e-12 and dist_p < 1e-12

    # A collapsed pair can share one exact root without spanning the full doublet.
    collapsed = U_true[:, :1] * torch.tensor([1.0, 2.0j], dtype=U_true.dtype)
    angles, dist_p = subspace_principal_angles(U_true, collapsed)
    assert angles.shape == (1,) and angles.item() < 1e-7
    assert dist_p == pytest.approx(1.0)
    scaled = U_true * torch.tensor([1e-140, 1e140], dtype=torch.float64)
    angles, dist_p = subspace_principal_angles(scaled, U_true[:, :1])
    assert angles.shape == (1,) and dist_p == pytest.approx(1.0)
    angles, dist_p = subspace_principal_angles(U_true, torch.zeros_like(U_true))
    assert angles.numel() == 0 and dist_p == pytest.approx(2**0.5)

    # Subcase U8.5 (R3): Short-sample return contract (B=1,2,3), disabled jackknife,
    # mandatory 2-state rank-dropping counterexample, unequal chains, coalesced batch, and valid SE dims
    x_all_h = space.index.unrank(torch.arange(space.index.dimension))
    m_short = NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)
    for b_short in (1, 2, 3):
        mb_s = MeasureBatch(x_all_h[:b_short], torch.zeros(b_short, dtype=torch.float64))
        est_s = estimate_subspace(H, states=[m_short], sampling=mb_s)
        assert torch.isfinite(est_s.energies).all()
        assert est_s.energy_errors is None and est_s.gap_errors is None
        assert est_s.sampling_diagnostics["statistical_status"] == "insufficient_samples"

    est_dis = estimate_subspace(
        H,
        states=[m_short],
        sampling=MeasureBatch(x_all_h[:8], torch.zeros(8, dtype=torch.float64)),
        n_jackknife_blocks=1,
    )
    assert est_dis.energy_errors is None
    assert est_dis.sampling_diagnostics["statistical_status"] == "disabled"

    # Mandatory 2-state rank-dropping counterexample: independent NumPy oracle + real _jackknife_ritz & estimate_subspace!
    from nqs_torch.estimator._cross_state import _jackknife_ritz

    H2_np = np.array([[0.0, 1.0], [1.0, 0.0]])
    f_np = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    h_np = f_np @ H2_np
    w_np = np.full(4, 0.25)
    S_np = (w_np[:, None] * f_np).T @ f_np
    H_sub_np = (w_np[:, None] * f_np).T @ h_np
    assert np.allclose(np.linalg.eigvalsh(2.0 * H_sub_np), [-1.0, 1.0])
    for blk_idx in (np.array([0, 1]), np.array([2, 3])):
        S_loo_np = S_np - (w_np[blk_idx, None] * f_np[blk_idx]).T @ f_np[blk_idx]
        assert np.linalg.matrix_rank(S_loo_np) == 1

    jk_drop = _jackknife_ritz(
        torch.tensor(w_np, dtype=torch.float64),
        torch.tensor(f_np, dtype=torch.float64),
        torch.tensor(h_np, dtype=torch.float64),
        torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        rank_tol=1e-10,
        n_blocks=2,
        requested_rank=2,
        target_rank=2,
    )
    assert jk_drop.energy_errors is None and jk_drop.gap_errors is None
    assert jk_drop.status == "rank_unstable"
    assert jk_drop.requested_rank == 2 and jk_drop.full_rank == 2 and jk_drop.min_replica_rank == 1
    assert jk_drop.invalid_blocks == 2 and "replica_rank_drop" in jk_drop.invalid_reasons

    # Remove a dominant chain without rounding away a genuinely present weak direction.
    weak_f = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1e-9]], dtype=torch.float64)
    weak_h = weak_f * weak_f.new_tensor([1, 3])
    jk_weak = _jackknife_ritz(
        weak_f.new_full((4,), 0.25),
        weak_f,
        weak_h,
        torch.tensor([0, 0, 1, 1]),
        rank_tol=1e-10,
        n_blocks=2,
        requested_rank=2,
        target_rank=2,
    )
    assert jk_weak.status == "valid" and jk_weak.min_replica_rank == 2
    torch.testing.assert_close(jk_weak.energy_errors, weak_f.new_zeros(2), atol=1e-13, rtol=0)

    # Same 2-state counterexample through real estimate_subspace()!
    space2 = Space([[Q(groups=())] * 2])
    H2_op = _DenseOp(space2, H2_np)
    fam_2drop = StateCollection(
        [_TableState(space2, np.array([1.0, 0.0])), _TableState(space2, np.array([0.0, 1.0]))]
    )
    mb_2drop = MeasureBatch(
        torch.tensor([[0], [0], [1], [1]], dtype=torch.int64),
        torch.zeros(4, dtype=torch.float64),
        chain_ids=torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        time_ids=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    )
    est_2drop = estimate_subspace(H2_op, states=fam_2drop, sampling=mb_2drop, n_jackknife_blocks=2)
    torch.testing.assert_close(
        est_2drop.energies, torch.tensor([-1.0, 1.0], dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    assert est_2drop.energy_errors is None and est_2drop.gap_errors is None
    assert est_2drop.jackknife_energies is None and est_2drop.energy_sum_error is None
    assert est_2drop.sampling_diagnostics["ritz_max_jackknife_variance_share"] is None
    assert est_2drop.sampling_diagnostics["statistical_status"] == "rank_unstable"
    assert est_2drop.sampling_diagnostics["min_replica_rank"] == 1
    assert est_2drop.sampling_diagnostics["state_importance_ess"] == [2.0, 2.0]
    assert est_2drop.sampling_diagnostics["state_chain_importance_ess"] == [1.0, 1.0]

    # Unequal chain lengths, coalesced batch, and single-chain missing time_ids -> unavailable/invalid SE
    mb_uneq = MeasureBatch(
        x_all_h[:6],
        torch.zeros(6, dtype=torch.float64),
        chain_ids=torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int64),
    )
    est_uneq = estimate_subspace(H, states=[m_short], sampling=mb_uneq)
    assert est_uneq.energy_errors is None
    assert est_uneq.sampling_diagnostics["statistical_status"] == "invalid_blocks"
    assert est_uneq.sampling_diagnostics["state_chain_importance_ess"] is None

    mb_coal = MeasureBatch(
        x_all_h[:4],
        torch.zeros(4, dtype=torch.float64),
        counts=torch.tensor([2, 2, 2, 2], dtype=torch.int64),
    )
    est_coal = estimate_subspace(H, states=[m_short], sampling=mb_coal)
    assert est_coal.energy_errors is None
    assert est_coal.sampling_diagnostics["statistical_status"] == "unavailable_metadata"

    mb_1c_notime = MeasureBatch(
        x_all_h[:8],
        torch.zeros(8, dtype=torch.float64),
        chain_ids=torch.zeros(8, dtype=torch.int64),
        time_ids=None,
    )
    est_1c_notime = estimate_subspace(H, states=[m_short], sampling=mb_1c_notime)
    assert est_1c_notime.energy_errors is None
    assert est_1c_notime.sampling_diagnostics["statistical_status"] == "unavailable_metadata"

    # Valid multi-state jackknife returns SE matching reported root & gap dimensions
    mb_valid = MeasureBatch(
        x_all_h[torch.arange(16) % len(x_all_h)],
        torch.zeros(16, dtype=torch.float64),
        chain_ids=torch.repeat_interleave(torch.arange(4, dtype=torch.int64), 4),
        time_ids=torch.arange(4, dtype=torch.int64).repeat(4),
    )
    est_val = estimate_subspace(H, states=fam1, sampling=mb_valid)
    assert est_val.sampling_diagnostics["statistical_status"] == "valid"
    assert (
        est_val.energy_errors is not None and est_val.energy_errors.shape == est_val.energies.shape
    )
    assert est_val.gap_errors is not None and len(est_val.gap_errors) == len(est_val.energies) - 1

    # Duplicate configurations can share exact actions but never their sample weights.
    repeated = mb_valid.configurations.repeat_interleave(2, dim=0)
    for offsets in (torch.zeros(2), torch.tensor([-0.25, 0.5])):
        shared = MeasureBatch(
            repeated,
            offsets.double().repeat(16),
            weights=torch.arange(32, dtype=torch.float64),
            chain_ids=torch.arange(4).repeat_interleave(8),
            time_ids=torch.arange(8).repeat(4),
        )
        compact = estimate_subspace(H, states=fam1, sampling=shared, observables={"H": H})
        direct = estimate_subspace(
            H, states=fam1, sampling=shared, observables={"H": H}, execution="torch"
        )
        torch.testing.assert_close(compact.overlap, direct.overlap)
        torch.testing.assert_close(compact.hamiltonian, direct.hamiltonian)
        torch.testing.assert_close(compact.jackknife_energies, direct.jackknife_energies)
        for key in ("n_distinct_physical_rows_local", "n_static_chains", "ritz_importance_ess"):
            np.testing.assert_allclose(
                compact.sampling_diagnostics[key], direct.sampling_diagnostics[key]
            )

    # Independent leave-one-chain-out solves retain the covariance between roots.
    assert mb_valid.chain_ids is not None and est_val.jackknife_energies is not None
    omitted = []
    for chain in range(4):
        keep = mb_valid.chain_ids != chain
        subset = MeasureBatch(mb_valid.configurations[keep], mb_valid.log_measure[keep])
        omitted.append(
            estimate_subspace(H, states=fam1, sampling=subset, n_jackknife_blocks=1).energies
        )
    replicas = torch.stack(omitted)
    torch.testing.assert_close(est_val.jackknife_energies, replicas)
    # Omitting one high-influence chain can dominate uncertainty even at high weight ESS.
    from nqs_torch.estimator._cross_state import _jackknife_variance_share

    delta = replicas.numpy() - replicas.numpy().mean(axis=0)
    sq = delta**2
    share = est_val.sampling_diagnostics["ritz_max_jackknife_variance_share"]
    for root, denom in enumerate(sq.sum(axis=0)):
        if denom > 1e-20:
            np.testing.assert_allclose(share[root], sq[:, root].max() / denom, atol=1e-9)
    extreme = torch.tensor([[1e-200, 8.0]] * 3 + [[2e-200, 8.0]], dtype=torch.float64)
    measured = _jackknife_variance_share(extreme)
    assert measured is not None and measured[0] == pytest.approx(0.75) and measured[1] is None
    trace_se = replicas.sum(dim=1).std(unbiased=False) * math.sqrt(3)
    assert est_val.energy_sum_error is not None
    torch.testing.assert_close(est_val.energy_sum_error, trace_se)
    torch.testing.assert_close(
        est_val.energy_errors, replicas.std(dim=0, unbiased=False) * math.sqrt(3)
    )
    gaps = replicas[:, 1:] - replicas[:, :1]
    torch.testing.assert_close(est_val.gap_errors, gaps.std(dim=0, unbiased=False) * math.sqrt(3))

    # Subcase U8.6 (C1.2): Shift-invariant degeneracy clustering under energy-zero shifts (e.g. ecore)
    from nqs_torch.estimator._cross_state import _find_degenerate_clusters

    e_pair = torch.tensor([-1.0, -0.9995], dtype=torch.float64)
    for shift in (0.0, 1000.0, -1000.0):
        assert _find_degenerate_clusters(e_pair + shift, gap_tol=1e-5) == ((0,), (1,))
        assert _find_degenerate_clusters(e_pair + shift, gap_tol=1e-3) == ((0, 1),)
    # Exact degeneracy and both sides of threshold
    e_mixed = torch.tensor([-149.67, -149.453, -149.453, -149.4475], dtype=torch.float64)
    for shift in (0.0, 128.9971992380356, -500.0):
        assert _find_degenerate_clusters(e_mixed + shift, gap_tol=1e-5) == ((0,), (1, 2), (3,))
    e_sides = torch.tensor([0.0, 5e-5, 2.5e-4], dtype=torch.float64)
    assert _find_degenerate_clusters(e_sides, gap_tol=1e-4) == ((0, 1), (2,))
    assert _find_degenerate_clusters(e_sides + 1000.0, gap_tol=1e-4) == ((0, 1), (2,))

    # Adding/removing ecore in estimate_subspace leaves clusters & Ritz subspace invariant and shifts energies by ecore
    drv_ec = HamiltonianDriver()
    drv_ec.set_symmetry_groups("U1Fermi", "U1")
    drv_ec.initialize_system(3, target=drv_ec.Q(2, 0))
    h1_ec = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    g2_ec = np.zeros((3,) * 4)
    for idx_i in range(3):
        g2_ec[idx_i, idx_i, idx_i, idx_i] = 2.0
    ecore_shift = -128.997
    H_shifted = drv_ec.get_qc_hamiltonian(h1e=h1_ec, g2e=g2_ec, ecore=ecore_shift)
    est_base = estimate_subspace(H, states=fam1, sampling=ExactSum(), degeneracy_gap_tol=1e-5)
    assert est_base.jackknife_energies is None and est_base.energy_sum_error is None
    assert est_base.sampling_diagnostics["ritz_max_jackknife_variance_share"] is None
    est_sh = estimate_subspace(H_shifted, states=fam1, sampling=ExactSum(), degeneracy_gap_tol=1e-5)
    torch.testing.assert_close(
        est_sh.energies - ecore_shift, est_base.energies, atol=1e-11, rtol=1e-11
    )
    assert (
        est_sh.sampling_diagnostics["degenerate_clusters"]
        == est_base.sampling_diagnostics["degenerate_clusters"]
    )
    assert est_sh.sampling_diagnostics["degeneracy_gap_tol"] == 1e-5
    assert (
        est_sh.sampling_diagnostics["degeneracy_clustering_basis"] == "point_estimate_absolute_gap"
    )
    assert "mc_unresolved_adjacent_pairs" in est_val.sampling_diagnostics


# ---------------------------------------------------------------------------
# U9: MemoryPolicy pre-planning, early OOM guard, fallback capabilities, cache invalidation
# ---------------------------------------------------------------------------
def test_external_sampler_and_fixed_batch_workspace():
    from nqs_torch.objective import JointPenalty

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, [1.0] * 4), _TableState(space, [1.0, 2, 3, 4])])
    op = _DenseOp(space, np.diag([0.0, -1.0, 2.0, 3.0]))
    pairs = torch.combinations(torch.arange(4))
    bank = pairs[:, :, None].repeat(64, 1, 1)
    weights = (pairs[:, 1] - pairs[:, 0]).double().square()
    batch = TupleBatch(bank[:6], weights.log(), weights=weights)

    class External:
        mode = "born"

        def sample_tuples(self, space, family, *, n_tuples, **kwargs):
            assert n_tuples == 6
            return batch, None

        def sample_measure(self, space, family, **kwargs):
            return MeasureBatch(bank[:6, 0], weights.log()), None

    state = MultiState(
        space, model=model, sampling=External(), n_samples=6, memory=MemoryPolicy(1 << 24)
    )
    objective = NES(born_estimator="marginal")
    for real, rows in [(False, 48), (True, 24)]:
        for column in model.states:
            column.real_amplitudes = real
        plan = state.plan_memory(op, objective=objective, preconditioner=MinSR(), need_tangent=True)
        assert plan["physical_eval_rows_local"] == 12 and plan["design_rows_local"] == rows
        assert plan["solver_extra_bytes"] == 24 * rows**2
        ev = objective.evaluate(op, state, need_tangent=True)
        assert ev.tangent.design_matrix().shape[0] == rows
    physical = state.plan_memory(op, objective=JointPenalty())
    assert physical["physical_eval_rows_local"] == 6
    state.set_fixed_batch(batch)
    frozen = state.prepare_memory_plan(op, n_samples=1, objective=objective)
    assert frozen["physical_eval_rows_local"] == 12
    assert frozen["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + 2 * weights.nbytes
    state.set_fixed_batch(MeasureBatch(bank[:5, 0], weights[:5], weights=weights[:5]))
    fixed = state.plan_memory(op, objective=JointPenalty())
    assert fixed["physical_eval_rows_local"] == 5
    assert fixed["resident_bytes"] - plan["resident_bytes"] == bank.nbytes + weights.nbytes


def test_inherited_solver_workspace_and_dense_limit():
    class Direct(SR):
        pass

    class Dual(MinSR):
        pass

    class Iterative(MatrixFreeSR):
        pass

    space = Space([[Q(groups=())] * 4])
    model = StateCollection([_TableState(space, range(4)), _TableState(space, range(1, 5))])
    for column in model.states:
        column.real_amplitudes = True
    op = _DenseOp(space, np.eye(4))
    state = MultiState(
        space, model=model, sampling=ExactSum(), chunk_size=4, memory=MemoryPolicy(1 << 20)
    )

    def plan(solver):
        return state.plan_memory(op, objective=NES(), preconditioner=solver, need_tangent=True)

    dense = plan(Direct())
    assert dense["solver_extra_bytes"] == 24 * 8**2
    assert plan(Direct(solver="lsmr"))["solver_extra_bytes"] == 8 * (18 * 8 + 6 * 8)
    grouped = plan(Direct(layer_groups=((0,), (1,))))
    assert grouped["solver_extra_bytes"] == 64 * 16 + 8 * 8 * 4 + 24 * 4**2
    assert plan(Dual())["solver_extra_bytes"] == 24 * 8**2
    assert plan(Iterative())["estimated_design_bytes"] == 0
    state.memory = MemoryPolicy(budget_bytes=dense["planned_peak_bytes"] - 1)
    with pytest.raises(MemoryError, match="Direct design construction"):
        plan(Direct())
    assert plan(Dual())["minsr_bounded_planning"]


def test_adaptive_moment_initialization_survives_rollback_and_resume(monkeypatch):
    from nqs_torch import _dispatch

    arch = _dispatch.nvidia_arch
    ada, volta = object(), object()
    monkeypatch.setattr(
        _dispatch,
        "nvidia_arch",
        lambda d: (8, 9) if d is ada else (7, 0) if d is volta else arch(d),
    )
    seen = []

    class Observe(NES):
        def evaluate(self, H, state, *, need_tangent, diagnostics=True):
            seen.append(_dispatch.spatial_inference_arch(ada))
            assert _dispatch.spatial_inference_arch(volta) == (7, 0)
            with _dispatch.graph_kernels():
                assert _dispatch.spatial_inference_arch(ada) == (8, 9)
            if len(seen) == 1:
                raise ValueError("interrupted")
            return super().evaluate(H, state, need_tangent=need_tangent, diagnostics=diagnostics)

    space = Space([[Q(groups=())] * 4])
    op = _DenseOp(space, np.diag([0.0, 1.0, 2.0, 3.0]))
    model = StateCollection([_TableState(space, v) for v in ([1, 2, 3, 4], [3, 1, 4, 2])])
    state = MultiState(space, model=model, sampling=ExactSum())
    opt = torch.optim.AdamW(model.parameters())
    driver = ExcitedVMC(op, state=state, objective=Observe(), optimizer=opt)
    with pytest.raises(ValueError, match="interrupted"):
        driver.step()
    assert _dispatch.spatial_inference_arch(ada) == (8, 9)
    driver.step()
    restored = torch.optim.AdamW(model.parameters())
    restored.load_state_dict(opt.state_dict())
    ExcitedVMC(op, state=state, objective=Observe(), optimizer=restored).step()
    assert seen == [None, None, (8, 9)]


@pytest.mark.distributed
def test_snapshot_tracks_gradient_views_and_live_optimizer_buffers(distributed_device):
    from nqs_torch.vqs import MCState

    space = Space([[Q(groups=())] * 4])
    model = _TableState(space, range(4)).to(distributed_device)
    model.register_buffer("view", model.re.detach()[:2])
    state = MultiState(
        space,
        model=model,
        sampling=ExactSum(),
        device=distributed_device.type,
        memory=MemoryPolicy(1 << 20),
    )
    assert state.device == distributed_device
    single = MCState(model, sampler=None, device=distributed_device.type)
    assert single.sampler_rng.device == single.estimator_rng.device == distributed_device
    opt = torch.optim.AdamW(model.parameters(), amsgrad=True)
    op = _DenseOp(space, np.eye(4))
    size = model.re.nbytes
    copies = size + model.view.nbytes
    cold = state.plan_memory(op, optimizer=opt)
    assert cold["resident_bytes"] == size
    assert cold["optimizer_initial_state_bytes"] == cold["optimizer_bytes"] >= 3 * size
    assert cold["snapshot_bytes"] == copies
    backing = model.re.new_ones(512)
    model.re.grad = backing[7:11]
    opt.step()
    live = sum(t.nbytes for t in opt.state[model.re].values() if t.device == state.device)
    warm = state.plan_memory(op, optimizer=opt)
    assert warm["optimizer_initial_state_bytes"] == 0
    assert warm["optimizer_bytes"] == live
    assert warm["snapshot_bytes"] == copies + size + live
    assert (
        warm["stage_peaks_bytes"]["update"] == size + warm["snapshot_bytes"] + backing.nbytes + live
    )
    assert state.plan_memory(op, optimizer=opt, atomic_step=False)["snapshot_bytes"] == 0


def test_memory_and_execution_paths(monkeypatch):
    H = _make_hubbard_3orb()
    space = H.space

    # Subcase U9.1: Oversized ExactSum fails BEFORE allocation (e.g. O2 16e/18o scale)
    drv_big = HamiltonianDriver()
    drv_big.set_symmetry_groups("U1Fermi", "U1")
    drv_big.initialize_system(18, target=drv_big.Q(16, 2))
    big_space = Space(
        [(drv_big.Q(0, 0), drv_big.Q(1, 1), drv_big.Q(1, -1), drv_big.Q(2, 0))] * 18,
        target=drv_big.Q(16, 2),
    )
    with pytest.raises(MemoryError, match="exceeds the enumeration budget"):
        ExactSum(max_states=100_000, memory_budget_bytes=1 << 24).configurations(
            big_space, device=torch.device("cpu")
        )

    # Subcase U9.2: Tiny MemoryPolicy budget fails early in plan_memory; moderate budget succeeds & deduplicates storage
    shared_m = NNBF(
        space, hidden_sizes=(8,), n_determinants=2, complex_phase=True, dtype=torch.float64
    )
    fam_dup = StateCollection([shared_m, shared_m])
    st_tiny = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64),
    )
    with pytest.raises(MemoryError, match="budget"):
        st_tiny.plan_memory(H)

    st_ok = MultiState(
        space,
        model=fam_dup,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=16,
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_dup = st_ok.plan_memory(H)
    st_single = MultiState(
        space,
        model=StateCollection([shared_m]),
        sampling=ExactSum(),
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_single = st_single.plan_memory(H)
    assert plan_dup is not None and plan_single is not None
    assert plan_dup["resident_bytes"] == plan_single["resident_bytes"], (
        "[U9.2] resident backing storage must be deduplicated for shared parameters"
    )

    # Subcase U9.3: ProductWavefunction(Transformer, Correlator) does NOT inherit AR normalization
    tr = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        dtype=torch.float64,
    )
    prod = ProductWavefunction(tr, _PlainCorrelator(seed=91))
    assert multistate_capabilities(tr).all_ar_normalized is True
    assert multistate_capabilities(prod).all_ar_normalized is False, (
        "[U9.3] ProductWavefunction with correlator must NOT claim AR normalization"
    )
    with pytest.raises(TypeError, match="AR"):
        GuidedMixture(mode="ar_mixture").sample_measure(
            space, prod, n_samples=8, generator=torch.Generator().manual_seed(1)
        )

    # Subcase U9.4: Cache/version signature invalidates stale AmplitudeTangentOperator on external mutation (P1-1),
    # and tight MinSR design budget fails BEFORE allocating X (P1-3)
    fam_v = StateCollection([NNBF(space, hidden_sizes=(6,), n_determinants=1, dtype=torch.float64)])
    sig0 = fam_v.version_signature()
    st_v = MultiState(space, model=fam_v, sampling=ExactSum())
    ev_v = OverlapPenalty().evaluate(H, st_v, need_tangent=True)
    assert ev_v.tangent is not None
    # P1-3: tiny explicit MinSR budget fails before materializing design matrix
    with pytest.raises(MemoryError, match="design matrix"):
        solve_natural_gradient(
            MinSR(diag_shift=1e-2, memory_budget_bytes=16),
            force=ev_v.force,
            tangent=ev_v.tangent,
            target=ev_v.target,
        )
    # Build cache, then mutate parameter externally -> both design_matrix() and matvec() must raise RuntimeError
    _ = ev_v.tangent.design_matrix()
    with torch.no_grad():
        next(fam_v.parameters()).add_(1e-3)
    sig1 = fam_v.version_signature()
    assert sig0 != sig1, "[U9.4] version_signature must detect external parameter edits"
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.design_matrix()
    with pytest.raises(RuntimeError, match="stale"):
        ev_v.tangent.matvec(torch.ones_like(ev_v.force))

    # P1-5: AmplitudeTangentOperator adjoint(jvp(v)) == matvec(v) when metric_scale != 1.0 (NES energy_reduction='mean')
    fam_m = StateCollection(
        [
            NNBF(
                space, hidden_sizes=(6,), n_determinants=1, complex_phase=True, dtype=torch.float64
            )
            for _ in range(2)
        ]
    )
    ev_mean = NES(energy_reduction="mean").evaluate(
        H, MultiState(space, model=fam_m, sampling=ExactSum()), need_tangent=True
    )
    assert ev_mean.tangent is not None
    v_probe = torch.ones_like(ev_mean.force)
    torch.testing.assert_close(
        ev_mean.tangent.adjoint(ev_mean.tangent.jvp(v_probe)),
        ev_mean.tangent.matvec(v_probe),
        atol=1e-12,
        rtol=1e-12,
    )

    # Subcase U9.5 (R4): Lifecycle stage-peak planning (snapshot, exact MC residual row count B/2B vs BK),
    # MatrixFreeSR never calls design_matrix(), and JVP re-raises OOM & user RuntimeError without swallowing
    plan_atomic = st_ok.prepare_memory_plan(
        H,
        optimizer=torch.optim.Adam(fam_dup.parameters(), lr=1e-2),
        need_tangent=True,
        atomic_step=True,
    )
    plan_nonatom = st_ok.prepare_memory_plan(
        H,
        optimizer=torch.optim.Adam(fam_dup.parameters(), lr=1e-2),
        need_tangent=True,
        atomic_step=False,
    )
    assert plan_atomic is not None and plan_nonatom is not None
    assert plan_atomic["snapshot_bytes"] > 0 and plan_nonatom["snapshot_bytes"] == 0
    assert plan_atomic["physical_eval_rows_local"] == 32  # 16 tuples * K=2
    assert (
        plan_atomic["design_rows_local"] == 32
    )  # complex scalar det -> 2 * B (not 2 * B * K = 64!)
    assert plan_atomic["design_construction_peak_bytes"] > plan_atomic["estimated_design_bytes"]

    # P1-1 regression: real signed SpinAdaptedNNBF stays float64 in apply_operator AND matches plan design_rows_local == B
    torch.manual_seed(951)
    sa_real_0 = SpinAdaptedNNBF(
        space, two_s=0, two_sz=0, hidden_sizes=(6,), n_orbital_sets=2, dtype=torch.float64
    )
    torch.manual_seed(952)
    sa_real_1 = SpinAdaptedNNBF(
        space, two_s=0, two_sz=0, hidden_sizes=(6,), n_orbital_sets=2, dtype=torch.float64
    )
    fam_sa_real = StateCollection([sa_real_0, sa_real_1])
    st_sa_real = MultiState(
        space,
        model=fam_sa_real,
        sampling=NESMetropolis(guide_strength=1e-2, mode="guided", n_chains=4, n_discard=0),
        n_samples=8,
        memory=MemoryPolicy(budget_bytes=64 << 20),
    )
    plan_sa = st_sa_real.prepare_memory_plan(H, need_tangent=True)
    ev_sa = NES().evaluate(H, st_sa_real, need_tangent=True)
    assert plan_sa is not None and ev_sa.tangent is not None
    assert plan_sa["is_complex_design"] is False and plan_sa["design_rows_local"] == 8
    assert ev_sa.tangent.design_rows_local == 8 and ev_sa.tangent.design_matrix().shape[0] == 8

    # CPU keeps its bounded forward tile and explicit caps are preserved.
    born = NESMetropolis(mode="born", n_chains=4, n_discard=0)
    base: dict[str, Any] = dict(model=fam_sa_real, sampling=born, n_samples=8)
    roomy = MemoryPolicy(budget_bytes=256 << 20)
    wide_state = MultiState(space, **base, memory=roomy)
    wide = wide_state.plan_memory(H)
    explicit = MultiState(space, **base, memory=roomy, chunk_size=32).plan_memory(H)
    assert wide is not None and explicit is not None
    assert wide["neighbor_chunk_size"] == wide["chunk_size"] == 1024
    assert wide["neighbor_workspace_bytes"] is None
    assert explicit["neighbor_chunk_size"] == explicit["chunk_size"] == 32
    assert wide["physical_eval_rows_local"] == explicit["physical_eval_rows_local"] == 16
    assert wide["design_rows_local"] == explicit["design_rows_local"] == 8
    wide_state.chunk_size = 512
    assert wide_state._neighbor_chunk_size is None

    # Budget that fits final X (R*P*8) but NOT construction peak must reject BEFORE allocating X
    ev_v2 = OverlapPenalty().evaluate(H, st_v, need_tangent=True)
    assert ev_v2.tangent is not None and ev_v2.target is not None
    final_x_bytes = int(len(ev_v2.target)) * ev_v2.tangent.n_parameters * 8
    peak_x_bytes = int(ev_v2.tangent.design_construction_peak_bytes or final_x_bytes)
    assert peak_x_bytes > final_x_bytes
    with pytest.raises(MemoryError, match="design matrix construction"):
        solve_natural_gradient(
            MinSR(diag_shift=1e-2, memory_budget_bytes=final_x_bytes + 8),
            force=ev_v2.force,
            tangent=ev_v2.tangent,
            target=ev_v2.target,
        )

    # MatrixFreeSR instrumentation: design_matrix() MUST NEVER be called
    design_calls = {"n": 0}
    orig_dm = ev_v2.tangent.design_matrix

    def _counting_dm():
        design_calls["n"] += 1
        return orig_dm()

    ev_v2.tangent.design_matrix = _counting_dm  # type: ignore[method-assign]
    _ = solve_natural_gradient(
        MatrixFreeSR(diag_shift=1e-2, tolerance=1e-10, max_steps=100),
        force=ev_v2.force,
        tangent=ev_v2.tangent,
        target=ev_v2.target,
    )
    assert design_calls["n"] == 0, "[U9.5] MatrixFreeSR must never call design_matrix()"

    # JVP fallback error classification: OOM & ordinary user RuntimeError re-raise; missing forward-AD falls back
    from nqs_torch.gradient._amplitude import RealParameterLayout, parameter_jvp_functional

    lay_j = RealParameterLayout(fam_v)
    vec_j = torch.ones(lay_j.n_parameters, dtype=torch.float64)
    x_j = space.index.unrank(torch.arange(2))

    def _raise_oom(_m):
        raise torch.OutOfMemoryError("injected OOM")

    def _raise_user_err(_m):
        raise RuntimeError("ordinary user error in model forward")

    with pytest.raises(torch.OutOfMemoryError):
        parameter_jvp_functional(_raise_oom, lay_j, vec_j)
    with pytest.raises(RuntimeError, match="ordinary user error"):
        parameter_jvp_functional(_raise_user_err, lay_j, vec_j)

    ad_calls = {"n": 0}

    def _missing_fwd_ad(mod):
        ad_calls["n"] += 1
        if ad_calls["n"] == 1:
            raise RuntimeError("forward-mode AD is not implemented for custom op")
        return mod(x_j)

    jv_fallback = parameter_jvp_functional(_missing_fwd_ad, lay_j, vec_j)
    jv_direct = parameter_jvp_functional(lambda m: m(x_j), lay_j, vec_j)
    assert ad_calls["n"] == 2
    torch.testing.assert_close(jv_fallback, jv_direct, atol=1e-12, rtol=1e-12)

    # Subcase U9.6 (F3): Public MLPPhase contract (heterogeneous local_dims, empty batch, vmap/JVP/VJP FD,
    # Transformer integration + KV cache + prepare_neighbors + workspace + checkpoint identity + D_phi)
    het_dims = (2, 4, 3)
    torch.manual_seed(960)
    pm_het = MLPPhase(
        local_dims=het_dims,
        hidden_sizes=(12, 8),
        activation="tanh",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    x_het = torch.tensor([[0, 3, 2], [1, 0, 1], [1, 2, 0]], dtype=torch.int64)
    out_het = pm_het(x_het)
    assert (
        out_het.shape == (3,) and out_het.dtype == torch.float64 and torch.isfinite(out_het).all()
    )
    out_empty = pm_het(torch.empty((0, 3), dtype=torch.int64))
    assert out_empty.shape == (0,) and out_empty.dtype == torch.float64
    with pytest.raises(ValueError, match="outside local_dims"):
        pm_het(torch.tensor([[2, 0, 0]], dtype=torch.int64))
    lay_ph = RealParameterLayout(pm_het)
    v_ph = torch.randn(lay_ph.n_parameters, dtype=torch.float64)
    jvp_ph = parameter_jvp_functional(lambda m: m(x_het), lay_ph, v_ph)
    base_ph = lay_ph.pack_parameters()
    eps_ph = 1e-6
    with torch.no_grad():
        for p, val in zip(
            lay_ph.parameters, lay_ph.unflatten(base_ph + eps_ph * v_ph), strict=True
        ):
            p.copy_(val)
        fp_ph = pm_het(x_het)
        for p, val in zip(
            lay_ph.parameters, lay_ph.unflatten(base_ph - eps_ph * v_ph), strict=True
        ):
            p.copy_(val)
        fm_ph = pm_het(x_het)
        for p, val in zip(lay_ph.parameters, lay_ph.unflatten(base_ph), strict=True):
            p.copy_(val)
    torch.testing.assert_close(jvp_ph, (fp_ph - fm_ph) / (2 * eps_ph), atol=1e-7, rtol=1e-7)

    torch.manual_seed(961)
    pm_tr = MLPPhase(
        local_dims=space.dims,
        hidden_sizes=(16,),
        activation="tanh",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    tr_mlp = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        phase_model=pm_tr,
        neighbor_cache_bytes=1 << 20,
        dtype=torch.float64,
    )
    assert tr_mlp.sample_log_reuse is False
    assert tr_mlp._memory_forward_workspace(len(space.dims)) > tr._memory_forward_workspace(
        len(space.dims)
    )
    x_all_p = space.index.unrank(torch.arange(space.index.dimension))
    prep = tr_mlp.prepare_neighbors(x_all_p[:4], n_neighbors=len(x_all_p))
    assert prep is not None
    torch.testing.assert_close(prep.logpsi, tr_mlp(x_all_p[:4]), atol=1e-12, rtol=1e-12)
    parents = torch.zeros(len(x_all_p), dtype=torch.int64)
    torch.testing.assert_close(
        prep.evaluate(parents, x_all_p), tr_mlp(x_all_p), atol=1e-12, rtol=1e-12
    )
    pdiag = phase_spread_diagnostics(pm_tr, x_all_p)
    assert 0.0 <= pdiag["circular_dispersion_D_phi"] <= 1.0 and pdiag["phase_std"] > 0.1

    from nqs_torch.checkpoint import _excited_identity

    pm_gelu = MLPPhase(
        local_dims=space.dims,
        hidden_sizes=(16,),
        activation="gelu",
        init_output_weight_scale=math.pi,
        dtype=torch.float64,
    )
    tr_gelu = Transformer(
        space,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
        complex_phase=True,
        phase_model=pm_gelu,
        dtype=torch.float64,
    )
    drv_id_tanh = ExcitedVMC(
        H,
        state=MultiState(space, model=tr_mlp, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(tr_mlp.parameters(), lr=1e-2),
    )
    drv_id_gelu = ExcitedVMC(
        H,
        state=MultiState(space, model=tr_gelu, sampling=ExactSum()),
        objective=OverlapPenalty(),
        optimizer=torch.optim.SGD(tr_gelu.parameters(), lr=1e-2),
    )
    assert _excited_identity(drv_id_tanh, "same-fp") != _excited_identity(drv_id_gelu, "same-fp")
    est_tr_mlp = estimate_subspace(H, states=[tr_mlp], sampling=ExactSum(), measure_spin=True)
    assert est_tr_mlp.spin_squared is not None
    assert est_tr_mlp.spin_squared[0].item() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_ordered_born_sweep(device):
    from nqs_torch.sampler.rules import IndependentRule, LocalRule

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    space = Space([[Q()] * 4])
    rows = torch.arange(4, device=device)[:, None]
    family = StateCollection(
        [_TableState(space, [1, 2, 3, 4]), _TableState(space, [4, 1, 2, -1])]
    ).to(device)
    jump = IndependentRule.from_model(space, rows, family, retry_occupied=True)
    start = TupleSamplerState(configurations=rows.reshape(2, 2, 1).repeat(16, 1, 1))
    n = len(start.configurations)
    rng = torch.Generator(device=device).manual_seed(37)
    ref_rng = rng.clone_state()

    def draw(rule, generator, state):
        sampler = NESMetropolis(mode="born", rule=rule, guide_jump_prob=0, n_chains=n)
        return sampler.sample_tuples(space, family, n_tuples=n, generator=generator, state=state)

    local = LocalRule()
    _, mid = draw(local, ref_rng, start)
    ref, end = draw(jump, ref_rng, mid)
    batch, combined = draw((local, jump), rng, start)
    assert mid is not None and end is not None and combined is not None
    assert torch.equal(batch.configurations, ref.configurations)
    torch.testing.assert_close(batch.log_measure, ref.log_measure)
    assert torch.equal(rng.get_state(), ref_rng.get_state())
    assert combined.attempts == 4 * n and combined.sweeps == 1
    assert combined.accepted == mid.accepted + end.accepted
