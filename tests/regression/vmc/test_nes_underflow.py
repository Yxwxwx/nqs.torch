"""Preserving the sampled Born measure under extreme row scales."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from nqs_torch._precision.failure import NumericalValueError
from nqs_torch.estimator import estimate_nes_matrix
from nqs_torch.hamiltonian import Connections
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import NESMetropolis, TupleBatch, TupleSamplerState
from nqs_torch.vqs import MultiState


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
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

    from nqs_torch.local_energy._polar import _eval_family_polar_no_grad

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

    from nqs_torch.sampler import _tuple_chains

    equilibrate = _tuple_chains.equilibrate_nes_tuples
    recovered_proposals = []

    def observe_gauge(phi, recovered):
        recovered_proposals.append(recovered.tolist())
        return equilibrate(phi, recovered)

    def propose_weak(_, rows, *, generator):
        return torch.where(rows == 0, 2, rows), None

    with monkeypatch.context() as patch:
        patch.setattr(_tuple_chains, "equilibrate_nes_tuples", observe_gauge)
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

    evaluate_tuple = _tuple_chains._eval_tuple_phi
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
        patch.setattr(_tuple_chains, "_eval_tuple_phi", capture)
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
        phi, _ = _tuple_chains._eval_tuple_phi(family, configs, scales, 16)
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
