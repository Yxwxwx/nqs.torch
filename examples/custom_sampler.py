"""Sample a five-fermion Slater determinant with a custom number-conserving proposal.

    python examples/custom_sampler.py

Shows how a plain Python callable ``rule(space, x, *, generator) -> (proposed, log_corr)``
integrates with ``MetropolisSampler`` and ``MCState.sampling_statistics``.
"""

import torch

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import Slater
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState


def swap_sites(space, x, *, generator):
    # Each chain chooses an ordered pair uniformly, including no-op swaps.
    i, j = torch.randint(len(space.dims), (2, len(x)), device=x.device, generator=generator)
    rows = torch.arange(len(x), device=x.device)
    proposed = x.clone()
    proposed[rows, i] = x[rows, j]
    proposed[rows, j] = x[rows, i]
    # The swap is its own inverse, so the Hastings log correction is zero.
    return proposed, None


def main():
    torch.manual_seed(0)

    # A. Define a 16-site spinless-fermion Hilbert space fixed to N = 5 particles.
    basis = [Q(n, groups=("U1Fermi",)) for n in (0, 1)]
    space = Space([basis] * 16, sector={0: 5})

    # B. Sample a Slater determinant with the custom site-swap Metropolis proposal.
    model = Slater(space)
    sampler = MetropolisSampler(space, rule=swap_sites, n_chains=16, sweep_size=16)
    state = MCState(sampler, model, n_samples=2**12, n_discard_per_chain=16, seed=0)

    # C. Inspect chain-time sample geometry, MCMC convergence diagnostics, and exact density.
    assert state.samples.shape == (16, 256, 16)
    assert (state.samples.sum(dim=-1) == 5).all()
    stats = state.sampling_statistics(lambda x: x[:, 0])
    exact = model.orbitals[0].detach().square().sum().item()
    print(f"Samples shape     {tuple(state.samples.shape)}  (chains, steps, sites)")
    print(
        f"Chain diagnostics {stats.status}  R-hat={stats.split_r_hat}  "
        f"tau_int={stats.autocorrelation_time}  ESS={stats.effective_samples}"
    )
    occupation = state.samples[..., 0].double().mean().item()
    print(f"Site-0 occupation MC={occupation:.5f}  exact={exact:.5f}")


if __name__ == "__main__":
    main()
