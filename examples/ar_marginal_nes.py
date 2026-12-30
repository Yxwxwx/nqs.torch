"""Train three singlet SpinAdaptedTransformer roots with Marginal NES or DirectAR.

    python examples/ar_marginal_nes.py --sampler metropolis
    python examples/ar_marginal_nes.py --sampler rejection
    python examples/ar_marginal_nes.py --sampler direct
    python examples/ar_marginal_nes.py --sampler local

Compares four autoregressive multi-state sampling routes at a fixed 192 retained physical
rows per update and certifies the final Ritz spectrum and <S²> via ``loop.audit(...)``.
"""

import argparse

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import SpinAdaptedTransformer, StateCollection
from nqs_torch.objective import NES, DirectAR
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import AutoregressiveBorn, ExactSum, GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sampler", choices=("local", "rejection", "metropolis", "direct"), default="metropolis"
    )
    method = parser.parse_args().sampler

    # A. Build a half-filled 4-orbital Hubbard chain (N_e = 4, 2S_z = 0, dim = 36).
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    hopping = -np.diag(np.ones(3), 1)
    repulsion = np.zeros((4,) * 4)
    sites = np.arange(4)
    repulsion[sites, sites, sites, sites] = 4.0
    H = driver.get_qc_hamiltonian(h1e=hopping + hopping.T, g2e=repulsion, ecore=0.0)

    # B. Initialize three independent singlet SpinAdaptedTransformer heads.
    heads = []
    for seed in (6151, 6152, 6153):
        torch.manual_seed(seed)
        heads.append(
            SpinAdaptedTransformer(H.space, two_s=0, d_model=8, n_layers=1, tail_hidden=16)
        )
    family = StateCollection(heads)

    # C. Configure Marginal NES (local / rejection / independence-MH) or DirectAR.
    n_samples = 64  # Fixed 64 * 3 = 192 physical rows per update across all four routes.
    if method == "direct":
        n_samples *= family.n_states
        sampler = GuidedMixture(mode="ar_mixture", guide_strength=0.0)
        objective = DirectAR()
    else:
        objective = NES(born_estimator="marginal")
        if method == "local":
            sampler = NESMetropolis(
                mode="born", guide_jump_prob=0.0, n_chains=n_samples, n_rethermalize=3
            )
        else:
            sampler = AutoregressiveBorn(method=method, row_updates=3, draw_method="tree")

    state = MultiState(H.space, model=family, sampling=sampler, n_samples=n_samples, seed=10151)
    loop = ExcitedVMC(
        H,
        state=state,
        objective=objective,
        optimizer=torch.optim.AdamW(family.parameters(), lr=0.001, weight_decay=0.0),
        preconditioner=MinSR(diag_shift=0.03, memory_budget_bytes=1 << 30),
    )
    for _ in range(5):
        result = loop.step()
        print(f"Update {result.iteration:2d}   estimated trace {result.loss:+.8f} t")

    # D. Certify Ritz roots, excitation gaps, and <S²> via independent loop.audit(...).
    report = loop.audit(sampling=ExactSum(), measure_spin=True, require_full_rank=True)
    assert report.estimate.spin_squared is not None
    for i, (energy, spin) in enumerate(
        zip(report.estimate.energies, report.estimate.spin_squared, strict=True)
    ):
        print(f"Root {i}   Ritz {energy:+.8f} t   <S²> {spin:.2e}")


if __name__ == "__main__":
    main()
