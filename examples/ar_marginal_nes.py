"""Optimize three singlets with pure Born AR tuples and audit their physical Ritz energies."""

import numpy as np
import torch

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import SpinAdaptedTransformer, StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import AutoregressiveBorn, ExactSum
from nqs_torch.vqs import MultiState


def main():
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(4, 0))
    hopping = -np.diag(np.ones(3), 1)
    repulsion = np.zeros((4,) * 4)
    sites = np.arange(4)
    repulsion[sites, sites, sites, sites] = 4.0
    H = driver.get_qc_hamiltonian(h1e=hopping + hopping.T, g2e=repulsion, ecore=0.0)

    heads = []
    for seed in (6151, 6152, 6153):
        torch.manual_seed(seed)
        heads.append(
            SpinAdaptedTransformer(H.space, two_s=0, d_model=8, n_layers=1, tail_hidden=16)
        )
    family = StateCollection(heads)
    # Each sampled item is a complete three-row determinant.
    sampler = AutoregressiveBorn(method="metropolis", row_updates=3, draw_method="tree")
    state = MultiState(H.space, model=family, sampling=sampler, n_samples=64, seed=10151)
    loop = ExcitedVMC(
        H,
        state=state,
        objective=NES(born_estimator="marginal"),
        optimizer=torch.optim.AdamW(family.parameters(), lr=0.001, weight_decay=0.0),
        preconditioner=MinSR(diag_shift=0.03, memory_budget_bytes=1 << 30),
    )
    for _ in range(5):
        result = loop.step()
        print(f"Update {result.iteration}   estimated trace {result.loss:.8f} t")

    # This sector has only 36 determinants. Use independent physical samples for large spaces.
    audit = estimate_subspace(
        H, states=family, sampling=ExactSum(), measure_spin=True, require_full_rank=True
    )
    assert audit.spin_squared is not None
    for i, (energy, spin) in enumerate(zip(audit.energies, audit.spin_squared, strict=True)):
        print(f"Root {i}   energy {energy:.8f} t   <S²> {spin:.2e}")


if __name__ == "__main__":
    main()
