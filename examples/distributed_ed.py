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
    q = driver.Q
    driver.initialize_system(sites, target=q(0))
    basis = [(q(-1), 1), (q(1), 1)]
    plus = np.array([[0.0, 0.0], [1.0, 0.0]])
    ops = {"": np.eye(2), "Z": np.diag([-0.5, 0.5]), "P": plus, "M": plus.T}
    driver.ghamil = driver.get_custom_hamiltonian([basis] * sites, [ops] * sites)
    bonds = [i for a in range(sites) for i in (a, (a + 1) % sites)]
    b = driver.expr_builder()
    b.add_term("ZZ", bonds, 1.0).add_term("PM", bonds, 0.5).add_term("MP", bonds, 0.5)
    return driver.get_hamiltonian(b.finalize(fermionic_ops=""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=20)
    parser.add_argument("--roots", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.sites < 4 or args.sites % 2:
        parser.error("--sites must be an even number of at least four")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    group = None
    if world_size > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=2)
        )
        group = dist.group.WORLD
    try:
        h = heisenberg_ring(args.sites)
        result = h.diagonalize(
            k=args.roots,
            device=device,
            process_group=group,
            representation="matrix_free",
            memory_budget_bytes=10 << 30,
            tol=1e-9,
        )
        if group is None or dist.get_rank() == 0:
            print("Dimension", h.index.dimension, "ranks", world_size)
            print("Eigenvalues", result.eigenvalues.tolist())
            print("Relative residuals", result.residuals.tolist())
        print(f"Device {device} owns {result.basis_slice or slice(0, h.index.dimension)}")
    finally:
        if group is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
