"""Train an NNBF for N2 with RHF, UHF, GHF, or DHF integrals."""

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
from nqs_torch.sampler import MetropolisSampler, SamplerState
from nqs_torch.sampler.rules import CompositeRule, DoubleExcitationRule, FermionHopRule
from nqs_torch.vqs import MCState

METHODS = ("rhf", "uhf", "ghf", "dhf")


def input_data(kind, path):
    if path is not None:
        with np.load(path) as data:
            values = [data[key] for key in ("n", "ne", "spin", "ecore", "h1", "g2", "labels")]
            occupation = data["mo_occ"]
    else:
        from pyscf import gto, scf

        from nqs_torch._pyscf.ao2mo import integrals

        mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", symmetry="D2h", verbose=0)
        if kind == "dhf":
            dhf = scf.DHF(mol)
            dhf.with_gaunt = dhf.with_breit = True
            mf = dhf
        else:
            mf = {"rhf": scf.RHF, "uhf": scf.UHF, "ghf": scf.GHF}[kind](mol)
        mf.run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError("mean-field calculation did not converge")
        extract = getattr(integrals, f"get_{kind}_integrals")
        values = extract(mf, pg_symm=kind != "dhf")
        occupation = np.asarray(mf.mo_occ)
    n, ne, spin, ecore, h1, g2, labels = values
    return int(n), int(ne), int(spin), float(ecore), h1, g2, labels, occupation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scf", choices=METHODS, default="rhf")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="precomputed molecular integrals")
    inputs.add_argument("--prepare-input", type=Path, help="write the molecular input and exit")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--chains", type=int, default=128)
    parser.add_argument("--method", choices=("exact", "direct", "semistochastic"), default="exact")
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--checkpoint", type=Path, help="save training state to an HDF5 .chk")
    parser.add_argument("--checkpoint-every", type=int, help="save every N completed updates")
    parser.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    args = parser.parse_args()
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint_every is not None and (
        args.checkpoint is None or args.checkpoint_every <= 0
    ):
        parser.error("--checkpoint-every requires --checkpoint and a positive interval")
    if args.checkpoint is not None:
        if args.input is None:
            parser.error("--checkpoint requires fixed integrals from --input")
        target = args.checkpoint.resolve()
        if args.input.resolve() in (target, (target / "checkpoint.chk").resolve()):
            parser.error("--input and --checkpoint must be different files")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if args.prepare_input is not None and distributed:
        parser.error("--prepare-input runs in a single process")

    # A. Select the same particle and orbital symmetries as molecular_ed.py.
    n, ne, spin, ecore, h1, g2, labels, occupation = input_data(args.scf, args.input)
    if args.prepare_input is not None:
        with args.prepare_input.open("xb") as output:
            np.savez(
                output,
                n=n,
                ne=ne,
                spin=spin,
                ecore=ecore,
                h1=h1,
                g2=g2,
                labels=labels,
                mo_occ=occupation,
            )
        return
    sz = args.scf in ("rhf", "uhf")
    groups = ("U1Fermi", "U1") if sz else ("U1Fermi",)
    if args.scf != "dhf":
        groups += ("AbelianPG",)
    driver = HamiltonianDriver()
    driver.set_symmetry_groups(*groups)
    sector = {0: ne, 1: spin} if sz else {0: ne}
    driver.initialize_system(n, sector=sector, orb_sym=labels)
    H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)

    # B. Initialize the trainable orbitals near the mean-field determinant.
    device = torch.device(args.device)
    parallel = SampleParallel()
    if distributed:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        parallel = SampleParallel(dist.group.WORLD)
    if args.scf == "rhf":
        occupation = np.repeat(occupation > 0, 2)
    elif args.scf == "uhf":
        occupation = (occupation.T > 0).ravel()
    else:
        occupation = occupation[-n:] > 0
    occupied = torch.from_numpy(np.flatnonzero(occupation))
    torch.manual_seed(args.seed)
    model = NNBF(H.space, hidden_sizes=(16,), complex_phase=args.scf == "dhf")
    with torch.no_grad():
        hartree_fock = torch.eye(len(occupation), dtype=torch.float64)[:, occupied]
        model.orbitals.mul_(0.20).add_(hartree_fock)
    model = model.to(device)

    # C. Run fixed-step VMC. Reference energies are evaluated independently.
    rule = CompositeRule((FermionHopRule(), DoubleExcitationRule()), (0.8, 0.2))
    _, local_chains = parallel.partition(args.chains)
    sampler = MetropolisSampler(
        H.space, rule=rule, n_chains=local_chains, n_discard=24, sweep_size=4
    )
    state = MCState(model, sampler, n_samples=args.samples, seed=args.seed, parallel=parallel)
    bits = torch.from_numpy(occupation.astype(np.int64))
    reference = bits[::2] + 2 * bits[1::2] if sz else bits
    chains = reference.to(device).expand(local_chains, -1).contiguous()
    state.sampler_state = SamplerState(chains)
    estimator = LocalEnergyEstimator(method=args.method, threshold=0.01, n_draws=100)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    vmc = VMC(H, state=state, estimator=estimator, optimizer=optimizer)

    def report(step):
        if args.checkpoint is not None and (
            step.iteration == final_iteration
            or (args.checkpoint_every and step.iteration % args.checkpoint_every == 0)
        ):
            save_checkpoint(vmc, args.checkpoint, fingerprint=fingerprint)
        if parallel.rank != 0:
            return
        stats = step.statistics
        print(
            f"{args.scf.upper()} step {step.iteration:4d} "
            f"E = {stats.real:.9f} ± {stats.standard_error:.3g} Eh "
            f"Im E = {stats.imag:.2g} Eh  acceptance = {step.acceptance_rate:.1%}"
        )

    fingerprint = ""
    try:
        if args.checkpoint is not None:
            config = (
                groups,
                "spatial" if sz else "spinor",
                "chemist",
                "normalized XOR" if "AbelianPG" in groups else None,
                tuple(q.values for site in H.space.charges for q in site[1 : 1 + (2 if sz else 1)]),
                args.scf,
                n,
                ne,
                spin,
                ecore,
                args.samples,
                args.chains,
                args.method,
                args.seed,
            )
            digest = sha256(repr(config).encode())
            for value in (h1, g2, labels, occupation):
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
