"""Variational CI mixing with a trainable neural column."""

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._wavefunction import wavefunction_logs
from nqs_torch.distributed import SampleParallel
from nqs_torch.gradient import trainable_parameters, vjp
from nqs_torch.hamiltonian._providers import _ConnectionSource
from nqs_torch.sampler import SampleBatch

from ._ritz import GeneralizedRitzResult, solve_generalized_ritz
from ._sparse_basis import SparseBasis


def _actions(H, model, x, ci, chunk):
    if chunk < 1 or ci.n_cols < 1:
        raise ValueError("CI-VMC needs positive chunk_size and at least one CI column")
    b = torch.empty(len(x), ci.n_cols + 1, dtype=torch.complex128, device=x.device)
    h = torch.empty_like(b)
    for start in range(0, len(x), chunk):
        rows = x[start : start + chunk]
        log = wavefunction_logs(model, rows, chunk).to(b.dtype)
        if not log.isfinite().all():
            raise ValueError("CI-VMC needs full Born support")
        block = b[start : start + chunk]
        block[:, :-1] = ci.lookup(rows)[0] * (-log).exp()[:, None]
        block[:, -1] = 1
        diag, offsets, y, elements = H.connections(rows)
        action = h[start : start + chunk]
        action.copy_(diag[:, None] * block)
        parent = torch.repeat_interleave(
            torch.arange(len(rows), device=x.device), offsets.diff(), output_size=len(y)
        )
        for i in range(0, len(y), chunk):
            neighbors = y[i : i + chunk]
            idx = parent[i : i + chunk]
            z = wavefunction_logs(model, neighbors, chunk)
            ref = ci.lookup(neighbors)[0] * (-log[idx]).exp()[:, None]
            terms = torch.cat((ref, (z - log[idx]).exp()[:, None]), 1)
            action.index_add_(0, idx, elements[i : i + chunk, None] * terms)
    return b, h


@torch.no_grad()
def ci_vmc_gradient(
    H: _ConnectionSource,
    model: torch.nn.Module,
    samples: SampleBatch,
    ci: SparseBasis,
    *,
    chunk_size: int = 256,
    parallel: SampleParallel = SampleParallel(),
) -> tuple[GeneralizedRitzResult, tuple[torch.Tensor, ...]]:
    """Return Ritz data and ground-root gradient for [SparseBasis, model].

    Supply Born samples of a full-support neural state. Exact bra rows are
    required. The finite-sample residual estimates the population gradient.
    """
    x = samples.configurations
    with coordination_scope(parallel, x.device):
        weights = samples.normalized_weights(parallel)
        params = before_collective(trainable_parameters, model)
        b, h = before_collective(_actions, H, model, x, ci, chunk_size)
        left = (weights[:, None] * b).mH
        s = parallel.sum_(left @ b)
        projected = parallel.sum_(left @ h)
        result = solve_generalized_ritz(
            s, projected, require_full_rank=True, compute_nes_direct=False
        )
        values = result.energies
        if values[1] - values[0] <= 1e-10:
            raise ValueError("unresolved CI-VMC ground root")
        c = result.eigenvectors[:, 0]
        force = 2 * weights * c[-1].conj() * (h @ c - values[0] * (b @ c))
        grad = before_collective(vjp, model, params, x, force, chunk_size=chunk_size)
        for g in grad:
            parallel.sum_(g)
        return result, grad
