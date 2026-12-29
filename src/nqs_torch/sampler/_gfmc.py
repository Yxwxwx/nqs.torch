"""One importance-sampled fixed-node Green function Monte Carlo step."""

from math import isfinite

import torch

from nqs_torch._wavefunction import wavefunction_logs
from nqs_torch.hamiltonian._providers import _ConnectionSource

from ._state import _Wavefunction
from .rules._hamiltonian import _draw_index


@torch.no_grad()
def fixed_node_step(
    hamiltonian: _ConnectionSource,
    guide: _Wavefunction,
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    shift: float,
    generator: torch.Generator,
    branch: bool = False,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return new walkers, unnormalized weights and pre-move local energies.

    Supply real Hamiltonian rows and a signed real guide in log convention.
    Branching uses multinomial resampling within the local population.
    """
    if (
        not len(x)
        or x.ndim != 2
        or x.dtype != torch.int64
        or weights.shape != (len(x),)
        or weights.dtype != torch.float64
        or weights.device != x.device
    ):
        raise ValueError("expected int64 walker rows and matching FP64 weights")
    if not isfinite(shift) or not (weights.isfinite() & (weights >= 0)).all():
        raise ValueError("invalid shift or walker weights")
    diagonal, offsets, states, values = hamiltonian.connections(x)
    if diagonal.is_complex() or values.is_complex():
        raise ValueError("fixed-node sampling requires real matrix elements")
    rows = torch.arange(len(x), device=x.device)
    owner = torch.repeat_interleave(rows, offsets.diff(), output_size=len(values))
    targets = torch.cat((x, states))
    logs = wavefunction_logs(guide, targets, chunk_size)
    if not logs[: len(x)].isfinite().all():
        raise ValueError("walkers must start off guide nodes")
    diff = logs[len(x) :] - logs[: len(x)][owner]
    if diff.is_complex() and not (diff.imag.sin().abs() < 1e-10).all():
        raise ValueError("fixed-node guide ratios must be real")
    edge = values * diff.exp().real
    energy = diagonal.double().scatter_add(0, owner, edge)
    # Forbidden hops return their signed contribution to the diagonal.
    stay = shift - diagonal.double().scatter_add(0, owner, edge.clamp_min(0))
    mass = torch.cat((stay, (-edge).clamp_min(0)))
    norm = stay.scatter_add(0, owner, (-edge).clamp_min(0))
    updated = weights * norm
    if (
        not (mass.isfinite() & (mass >= 0)).all()
        or not (norm > 0).all()
        or not (0 < updated.sum() < torch.inf)
    ):
        raise ValueError("invalid Green function mass, check guide and increase shift")
    ids = _draw_index(torch.cat((rows, owner)), mass.log(), len(x), generator)
    if branch:
        parents = torch.multinomial(updated, len(x), replacement=True, generator=generator)
        ids = ids[parents]
        updated = updated.mean().expand_as(weights).clone()
    return targets[ids], updated, energy
