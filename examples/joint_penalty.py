"""Train two singlets of a three-site Hubbard chain with a joint overlap penalty.

    python examples/joint_penalty.py
    torchrun --standalone --nproc-per-node=2 examples/joint_penalty.py --sampling common

Demonstrates ``JointPenalty`` with ``AdaptiveAlpha`` (Route C excited-state training)
under exact enumeration or ``GuidedMixture`` Metropolis sampling.
"""

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import AdaptiveAlpha, JointPenalty
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum, GuidedMixture
from nqs_torch.vqs import MultiState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", choices=["exact", "common", "independent"], default="exact")
    parser.add_argument("--sides", choices=["one", "both"], default="both")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(31)

    # A. Build an open 3-site Hubbard chain (N_e = 2, 2S_z = 0).
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(3, target=driver.Q(2, 0))
    hops = -np.ones(2)
    g = np.zeros((3,) * 4)
    sites = np.arange(3)
    g[sites, sites, sites, sites] = 2.0
    H = driver.get_qc_hamiltonian(h1e=np.diag(hops, 1) + np.diag(hops, -1), g2e=g)

    # B. Initialize two singlet SpinAdaptedNNBF heads and configure JointPenalty.
    model = StateCollection(
        [SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(8,)) for _ in range(2)]
    ).to(device)
    policy = (
        ExactSum()
        if args.sampling == "exact"
        else GuidedMixture(mode="metropolis", guide_strength=0.0, n_chains=8, n_discard=4)
    )
    state = MultiState(
        H.space, model=model, sampling=policy, n_samples=128, parallel=parallel, seed=47
    )
    objective = JointPenalty(
        energy_weights=(1.0, 0.5),
        alpha=AdaptiveAlpha(),
        sides=args.sides,
        sampling="independent" if args.sampling == "independent" else "common",
    )
    engine = ExcitedVMC(
        H,
        state=state,
        objective=objective,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.03),
        preconditioner=MinSR(diag_shift=0.03),
    )

    # C. Run joint penalty optimization and monitor per-head energies and squared overlap.
    for _ in range(args.steps):
        record = engine.step()
        if not parallel.rank and (engine.iteration in (1, args.steps) or engine.iteration % 5 == 0):
            e0, e1 = record.diagnostics["energies"]
            ov2 = record.diagnostics["overlaps"][0][1]
            print(
                f"Step {engine.iteration:3d}   head E = [{e0:+.6f}, {e1:+.6f}] t   "
                f"|S_01|² = {ov2:.3e}"
            )

    # D. Certify Ritz roots and <S²> in the learned 2D singlet subspace.
    estimate = estimate_subspace(
        H, states=model, sampling=ExactSum(), measure_spin=True, parallel=parallel
    )
    if not parallel.rank:
        assert estimate.spin_squared is not None
        for i, (e_ritz, s2) in enumerate(
            zip(estimate.energies.tolist(), estimate.spin_squared.tolist())
        ):
            print(f"Singlet {i}   Ritz {e_ritz:+.8f} t   <S²> {s2:.3g}")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
