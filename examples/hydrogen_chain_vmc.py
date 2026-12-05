"""Train a neural backflow wavefunction for H50 on CPU or torchrun workers."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import CompositeRule, DoubleExcitationRule, FermionHopRule
from nqs_torch.vqs import MCState


def integrals_and_orbitals(integral_file, orbital_file):
    if integral_file is not None:
        with np.load(integral_file) as data:
            h1, g2, ecore = (data[key] for key in ("h1", "g2", "ecore"))
        with np.load(orbital_file) as data:
            occupied = data["occupied"]
        return h1, g2, ecore, occupied

    from pyscf import ao2mo, gto, scf

    mol = gto.M(
        atom=[("H", (0, 0, 2 * i)) for i in range(50)],
        unit="Bohr",
        basis="sto-6g",
        verbose=0,
    )
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("H50 RHF did not converge")
    assert mf.mo_coeff is not None
    overlap = mf.get_ovlp()
    values, vectors = np.linalg.eigh(overlap)
    lowdin = (vectors * values**-0.5) @ vectors.T
    h1 = lowdin.T @ mf.get_hcore() @ lowdin
    g2 = ao2mo.restore(8, ao2mo.kernel(mol, lowdin), 50)
    occupied = lowdin.T @ overlap @ mf.mo_coeff[:, mf.mo_occ == 2]
    return h1, g2, mol.energy_nuc(), occupied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrals", type=Path)
    parser.add_argument("--orbitals", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--samples", type=int, default=512, help="global sample count")
    parser.add_argument("--chains", type=int, default=128, help="global chain count")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument(
        "--spin-restricted", action="store_true", help="share spatial NNBF orbitals"
    )
    parser.add_argument("--checkpoint", type=Path, help="save training state to an HDF5 .chk")
    parser.add_argument("--checkpoint-every", type=int, help="save every N completed updates")
    parser.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    args = parser.parse_args()
    if (args.integrals is None) != (args.orbitals is None):
        parser.error("--integrals and --orbitals must be supplied together")
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint_every is not None and (
        args.checkpoint is None or args.checkpoint_every <= 0
    ):
        parser.error("--checkpoint-every requires --checkpoint and a positive interval")
    if args.checkpoint is not None and args.integrals is not None:
        target = args.checkpoint.resolve()
        inputs = {args.integrals.resolve(), args.orbitals.resolve()}
        if inputs.intersection((target, (target / "checkpoint.chk").resolve())):
            parser.error("the checkpoint and the numerical inputs must be different files")

    # A. Use interleaved alpha/beta local IDs in the frozen Löwdin orbital order.
    h1, g2, ecore, occupied = integrals_and_orbitals(args.integrals, args.orbitals)
    n = len(h1)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(n, 0))
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)

    # B. Build the same FP64 NNBF on every rank and give each rank independent chains.
    device = torch.device(args.device)
    parallel = SampleParallel()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        parallel = SampleParallel(dist.group.WORLD)
    torch.manual_seed(args.seed)
    model = NNBF(H.space, hidden_sizes=(args.hidden_size,), spin_restricted=args.spin_restricted)
    hartree_fock = torch.from_numpy(occupied)
    if not args.spin_restricted:
        spin_orbitals = torch.zeros_like(model.orbitals[0])
        spin_orbitals[::2, ::2] = spin_orbitals[1::2, 1::2] = hartree_fock
        hartree_fock = spin_orbitals
    with torch.no_grad():
        model.orbitals.mul_(0.02).add_(hartree_fock)
    model.to(device)
    adjacent = tuple(zip(range(n - 1), range(1, n), strict=True))
    rule = CompositeRule(
        (FermionHopRule(adjacent), FermionHopRule(), DoubleExcitationRule()),
        (0.6, 0.25, 0.15),
    )
    _, local_chains = parallel.partition(args.chains)
    sampler = MetropolisSampler(H.space, rule=rule, n_chains=local_chains, n_discard=32)
    state = MCState(
        model,
        sampler,
        n_samples=args.samples,
        chunk_size=args.chunk_size,
        seed=args.seed,
        parallel=parallel,
    )

    # C. Evaluate unbiased stochastic local energies and update with low-memory SR.
    estimator = LocalEnergyEstimator(method="direct", threshold=0.01, n_draws=args.draws)
    vmc = VMC(
        H,
        state=state,
        estimator=estimator,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        preconditioner=MinSR(diag_shift=0.05, memory_budget_bytes=2 << 30),
    )

    def report(step):
        if args.checkpoint is not None and (
            step.iteration == final_iteration
            or (args.checkpoint_every and step.iteration % args.checkpoint_every == 0)
        ):
            save_checkpoint(vmc, args.checkpoint, fingerprint=fingerprint)
        if parallel.rank == 0:
            print(
                f"Step {step.iteration:4d}  E = {step.energy.real:.10f} Eh "
                f"SR residual {step.solver_residual:.2g}  "
                f"{step.seconds:.3f} s"
            )

    fingerprint = ""
    try:
        if args.checkpoint is not None:
            settings = (
                driver.Q().types,
                "spatial",
                "chemist",
                None,
                tuple(q.values for site in H.space.charges for q in site[1:3]),
                args.samples,
                args.chains,
                args.chunk_size,
                args.draws,
                args.seed,
                args.hidden_size,
                device.type,
            )
            digest = sha256(repr(settings).encode())
            if args.spin_restricted:
                digest.update(b"spin-restricted")
            for value in (h1, g2, ecore, occupied):
                array = np.ascontiguousarray(value)
                digest.update(repr((array.shape, array.dtype.str)).encode())
                digest.update(array)
            fingerprint = digest.hexdigest()
            if args.resume:
                load_checkpoint(vmc, args.checkpoint, fingerprint=fingerprint)
        final_iteration = vmc.iteration + args.steps
        result = vmc.run(n_steps=args.steps, callback=report)
        if args.checkpoint is not None and result is None:
            save_checkpoint(vmc, args.checkpoint, fingerprint=fingerprint)
    finally:
        if parallel.size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
