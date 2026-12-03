"""Compute the lowest energies of one Heisenberg ring with one or several GPUs."""

import argparse
import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver


def heisenberg_ring(sites):
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1")
    Q = driver.Q
    driver.initialize_system(n_sites=sites, target=Q(0))
    basis = [(Q(-1), 1), (Q(1), 1)]
    plus = np.array([[0.0, 0.0], [1.0, 0.0]])
    ops = {"": np.eye(2), "Z": np.diag([-0.5, 0.5]), "P": plus, "M": plus.T}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * sites, [ops] * sites)
    bonds = [i for a in range(sites) for i in (a, (a + 1) % sites)]
    terms = driver.expr_builder()
    terms.add_term("ZZ", bonds, 1.0)
    terms.add_term("PM", bonds, 0.5)
    terms.add_term("MP", bonds, 0.5)
    return driver.get_hamiltonian(terms.finalize(fermionic_ops=""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=20)
    parser.add_argument("--roots", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "musa", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.sites < 4 or args.sites % 2:
        parser.error("--sites must be an even number of at least four")
    # Use the device assigned by torchrun, or the first visible GPU in a single process.
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if args.device != "cpu":
        device = torch.device(args.device, local_rank)
        torch.get_device_module(device).set_device(device)
    else:
        device = torch.device("cpu")

    group = None
    if world_size > 1:
        dist.init_process_group(
            dist.get_default_backend_for_device(device), timeout=timedelta(minutes=2)
        )
        group = dist.group.WORLD
    try:
        H = heisenberg_ring(args.sites)
        result = H.diagonalize(
            k=args.roots,
            device=device,
            process_group=group,
            representation="matrix_free",
            memory_budget_bytes=10 << 30,
            tol=1e-9,
        )
        if group is None or dist.get_rank() == 0:
            print("Dimension", H.index.dimension, "ranks", world_size)
            print("Eigenvalues", result.eigenvalues.tolist())
            print("Relative residuals", result.residuals.tolist())
    finally:
        if group is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
