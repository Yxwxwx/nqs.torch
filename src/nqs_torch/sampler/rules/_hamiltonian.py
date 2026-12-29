"""Metropolis proposals weighted by off-diagonal Hamiltonian connections."""

import torch

from nqs_torch._dispatch import use_nvidia_triton
from nqs_torch.hamiltonian import PackedConnections, PackedRows
from nqs_torch.hamiltonian._local_rows import semistochastic_rows
from nqs_torch.hamiltonian._packed import unpack
from nqs_torch.hamiltonian._proposal import log_magnitude
from nqs_torch.hilbert import Space


def _row_probabilities(evaluate, x):
    rows = evaluate(x)
    if isinstance(rows, PackedRows):
        if not isinstance(rows.connections, PackedConnections):
            raise TypeError("HamiltonianRule requires compact connection rows")
        rows = rows.connections.unpack(x.shape[1], rows.bits)
    _, offsets, states, values = rows
    if not bool(values.isfinite().all()):
        raise ValueError("Hamiltonian proposal requires finite matrix elements")
    owners = torch.repeat_interleave(
        torch.arange(len(x), device=x.device), offsets.diff(), output_size=len(values)
    )
    dtype = torch.complex128 if values.is_complex() else torch.float64
    logs = log_magnitude(values.to(dtype))
    peak = logs.new_full((len(x),), -torch.inf).scatter_reduce_(0, owners, logs, "amax")
    shifted = logs - peak.nan_to_num(neginf=0)[owners]
    sums = logs.new_zeros(len(x)).scatter_add_(0, owners, shifted.exp())
    return owners, states, shifted - sums.masked_fill(sums == 0, 1).log()[owners]


def _draw_index(owner, log_q, count, generator):
    # An exponential race samples a categorical distribution on each ragged row.
    score = log_q - torch.empty_like(log_q).exponential_(generator=generator).log()
    peak = score.new_full((count,), -torch.inf).scatter_reduce_(0, owner, score, "amax")
    indices = torch.arange(len(log_q), device=log_q.device)
    winners = torch.where(log_q.isfinite() & (score == peak[owner]), indices, len(log_q))
    return indices.new_full((count,), len(log_q)).scatter_reduce_(0, owner, winners, "amin")


def _connected_move(evaluate, x, generator):
    owner, states, log_q = _row_probabilities(evaluate, x)
    if not len(states):
        return x, log_q.new_zeros(len(x))
    selected = _draw_index(owner, log_q, len(x), generator)
    active = selected < len(states)
    selected = selected.clamp_max(len(states) - 1)
    proposed = torch.where(active[:, None], states[selected], x)
    back, neighbors, log_back = _row_probabilities(evaluate, proposed)
    reverse = log_back.masked_fill((neighbors != x[back]).any(-1), -torch.inf)
    reverse = log_q.new_full((len(x),), -torch.inf).scatter_reduce_(0, back, reverse, "amax")
    return proposed, torch.where(active, reverse - log_q[selected], 0.0)


def _molecular_move(source, x, generator):
    codes, _, orbitals, coefficients = source.sample_data(x)

    def mass(values):
        logs = log_magnitude(values)
        peak = logs.amax(1)
        empty = peak.isneginf()
        weights = (logs - peak.masked_fill(empty, 0)[:, None]).exp()
        return weights, peak + weights.sum(1).log(), empty

    weights, log_mass, empty = mass(coefficients)
    weights[:, 0] += empty
    selected = torch.multinomial(weights, 1, generator=generator).flatten()
    flat = selected + torch.arange(len(x), device=x.device) * source.slots
    targets = unpack(source.sample_states(codes, orbitals, flat), x.shape[1], source.bits)
    proposed = torch.where(empty[:, None], x, targets)
    _, reverse_mass, _ = mass(source.sample_data(proposed)[-1])
    # The integral constructor enforces Hermiticity, so the edge magnitudes cancel.
    return proposed, torch.where(empty, 0.0, log_mass - reverse_mass)


class HamiltonianRule:
    """Propose y with probability proportional to |H[x,y]| for y different from x.

    An isolated configuration stays in place. Combine with a full-support rule
    when the Hamiltonian graph has disconnected components in the sampling sector.
    """

    def __init__(self, hamiltonian: object) -> None:
        self.hamiltonian = hamiltonian

    @torch.no_grad()
    def __call__(
        self, space: Space, x: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not len(x):
            return x, torch.empty(0, device=x.device, dtype=torch.float64)
        evaluate, capacity, source = semistochastic_rows(
            self.hamiltonian, x, "auto", use_nvidia_triton(x.device)
        )
        width = source.slots if source is not None else capacity
        chunk = min(64, max(1, (1 << 20) // max(1, width)))
        moves = [
            _molecular_move(source, part, generator)
            if source is not None and width
            else _connected_move(evaluate, part, generator)
            for part in x.split(chunk)
        ]
        if len(moves) == 1:
            return moves[0]
        proposed, ratios = zip(*moves, strict=True)
        return torch.cat(proposed), torch.cat(ratios)
