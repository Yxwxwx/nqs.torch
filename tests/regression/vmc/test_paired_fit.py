"""Global paired fit when every local shard is individually saturated."""

import pytest
import torch
import torch.distributed as dist

from nqs_torch.distributed import SampleParallel
from nqs_torch.objective._paired import FitPool, PairedRows, fit_directions, paired_marginal
from nqs_torch.sampler import TupleBatch


@pytest.mark.distributed
def test_only_combined_global_mass_identifies_the_shape(distributed_device):
    p = SampleParallel(dist.group.WORLD)
    d = distributed_device
    v = torch.tensor([[1, 0], [0, 1], [1, 1]], device=d, dtype=torch.complex128)
    x = torch.kron(v, torch.eye(2, device=d)).view(3, 2, 4)
    labels = torch.eye(6, dtype=torch.int64, device=d).view(3, 2, 6)
    frames = torch.tensor([[0, 1], [0, 2], [1, 2]], device=d)

    def shard(ids, mass):
        # Global masses (1,2,0)/3 and (1,0,2)/3 average to the exact volume law.
        part = slice(p.rank, None, p.size)
        select = frames[ids][part]
        values = x[select].flatten(1, 2)
        rows = labels[select].flatten(1, 2)
        w = torch.tensor(mass, device=d)[part]
        batch = TupleBatch(rows, torch.zeros_like(w, dtype=torch.float64), counts=w)
        weights = batch.normalized_weights(p)
        return rows, values, weights

    rows, values, weights = shard([0, 1], [1, 2])
    other, extra, masses = shard([2, 0], [14, 7])
    pool = FitPool(extra, masses, other)
    data = PairedRows(
        values, values, torch.zeros_like(values.real), values.real.new_zeros((len(values), 2))
    )
    fit = fit_directions(data, weights, p, solver="self_dual", multiplier=2, auxiliary=pool)
    phi, _, _, info = paired_marginal(
        data, weights, p, diagnostic_rows=rows.flatten(0, 1), fit=fit, pool=pool, multiplier=2
    )
    assert info["marginal_max_inclusion"] == pytest.approx(1.0)
    assert info["marginal_fit_max_inclusion"] == pytest.approx(2 / 3)
    overlap = p.sum_(phi.mH @ phi)
    # The three pair leverages are equal. Only the primary inclusions contribute to S.
    a, b, c = x.mH @ x
    expected = a + b / 3 + 2 * c / 3
    torch.testing.assert_close(
        overlap / overlap.trace(), expected / expected.trace(), atol=1e-11, rtol=1e-11
    )


@pytest.mark.distributed
def test_fixed_pilot_must_be_shared_even_when_local_densities_are_valid(distributed_device):
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import KramersAdaptedNNBF
    from nqs_torch.sampler import PairPilot, PositivePairMetropolis
    from nqs_torch.vqs import MultiState

    p = SampleParallel(dist.group.WORLD)
    bits = [Q(i, groups=("U1Fermi",)) for i in (0, 1)]
    space = Space([bits] * 6, sector={0: 3})
    torch.manual_seed(8492)
    model = KramersAdaptedNNBF(space, n_pairs=2, hidden_sizes=(3,)).to(distributed_device)
    sampler = PositivePairMetropolis(pilot=PairPilot(samples=17), n_chains=4, n_discard=2)
    state = MultiState(space, model=model, sampling=sampler, parallel=p, seed=52, n_samples=16)
    a = state.draw_tuple_batch()
    b = state.draw_tuple_batch()
    state.set_fixed_batch(a)
    assert torch.equal(state.draw_tuple_batch().configurations, a.configurations)
    state.set_fixed_batch(a if p.rank == 0 else b)
    with pytest.raises(ValueError, match="same frozen"):
        state.draw_tuple_batch()


def test_cached_proposals_refresh_after_a_node_moves():
    from nqs_torch.hilbert import Q, Space
    from nqs_torch.models import KramersPairedStates
    from nqs_torch.sampler import QuaternionicMetropolis

    class Table(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rows = torch.nn.Parameter(
                torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
            )

        def forward(self, x):
            return x[:, ::2].double() @ self.rows

    bits = [Q(i, groups=("U1Fermi",)) for i in (0, 1)]
    space = Space([bits] * 8, sector={0: 1})
    table = Table()
    model = KramersPairedStates(space, table, n_pairs=2, forward_returns="amplitude")
    samplers = [
        QuaternionicMetropolis(n_chains=8, n_discard=4, tuple_jump=0.25, cache_rows=on)
        for on in (False, True)
    ]
    streams = [torch.Generator().manual_seed(17) for _ in samplers]
    initial = torch.eye(8, dtype=torch.long)[[0, 1, 6, 7]][None]
    chains = [t.initial_state(initial, device="cpu") for t in samplers]
    for node in (3, 0):
        # Moving the node invalidates the old walkers' density and any saved row values.
        if node == 0:
            with torch.no_grad():
                table.rows[[0, 3]] = table.rows[[3, 0]]
        draws = []
        for i, t in enumerate(samplers):
            b, new = t.sample_tuples(
                space, model, n_tuples=64, generator=streams[i], state=chains[i]
            )
            assert new is not None and 0 < new.accepted < new.attempts
            chains[i] = new
            assert not b.configurations[..., 2 * node : 2 * node + 2].any()
            draws.append(b)
        assert torch.equal(draws[0].configurations, draws[1].configurations)
        torch.testing.assert_close(draws[0].log_measure, draws[1].log_measure)
        assert torch.equal(streams[0].get_state(), streams[1].get_state())
        stats = samplers[1].diagnostics
        assert (
            0 < stats["initial_redraws"]
            and stats["row_proposals_local"]
            < stats["proposal_evals_local"]
            < samplers[0].diagnostics["proposal_evals_local"]
        )
