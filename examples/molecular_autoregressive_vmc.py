"""Train a molecular AR wavefunction with optional sample parallelism and HDF5 restart."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist

from nqs_torch import HamiltonianDriver
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC
from nqs_torch.models import MLPPhase, Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState


def integrals(args):
    path = Path(args.integrals or (args.checkpoint + ".integrals.npz"))
    fields = ("h1", "g2", "ecore", "noa", "nob")
    if path.exists() or args.integrals or args.resume:
        with np.load(path) as data:
            return tuple(data[k] for k in fields)
    from pyscf import gto, scf

    from nqs_torch._pyscf.ao2mo.integrals import get_rhf_integrals

    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    if not mf.converged:
        raise RuntimeError("RHF failed to converge")
    _, ne, ms, ecore, h1, g2, _ = get_rhf_integrals(mf, ncore=5, g2e_symm=8)
    data = h1, g2, ecore, (ne + ms) // 2, (ne - ms) // 2
    # Restart in exactly the original MO basis, including degenerate orbital rotations.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        fresh = Path(tmp) / "integrals.npz"
        np.savez(fresh, **dict(zip(fields, data, strict=True)))
        fresh.replace(path)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrals", help="NPZ with h1, g2, ecore, noa and nob")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64, help="global Born draws per update")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default="molecule.chk")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    parallel = SampleParallel(dist.group.WORLD if dist.is_initialized() else None)
    try:
        data = parallel.broadcast_object(integrals(args) if parallel.rank == 0 else None)
        assert data is not None
        h1, g2, c, a, b = data
        driver = HamiltonianDriver()
        driver.set_symmetry_groups("U1Fermi", "U1")
        driver.initialize_system(len(h1), target=driver.Q(int(a + b), int(a - b)))
        H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=float(c))

        torch.manual_seed(31)
        model = Transformer(
            H.space,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dim_feedforward=32,
            phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)),
        ).to(device)
        sampler = AutoregressiveSampler(H.space, method="tree")
        state = MCState(model, sampler, n_samples=args.samples, seed=73, parallel=parallel)
        vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.003))
        modes = tuple(q.values for site in H.space.charges for q in site[1:3])
        metadata = (driver.Q().types, "spatial", "chemist", modes, None)
        digest = sha256(repr(metadata).encode())
        for value in data:
            array = np.ascontiguousarray(value)
            digest.update(repr((array.shape, array.dtype.str)).encode())
            digest.update(array)
        signature = digest.hexdigest()
        if args.resume:
            load_checkpoint(vmc, args.checkpoint, fingerprint=signature)
        step = vmc.run(args.steps, log_every=max(1, args.steps))
        save_checkpoint(vmc, args.checkpoint, fingerprint=signature)
        if parallel.rank == 0 and step is not None:
            print(f"Step {step.iteration}, energy {step.energy.real:.9f} Eh")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
