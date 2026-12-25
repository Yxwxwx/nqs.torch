"""Train three ordered singlet roots of H4 or O2 and compare with singlet FCI.

Run with torchrun --standalone --nproc-per-node=2 examples/weighted_nes.py --system O2
Requires PySCF. The reference spectrum is evaluated only after training.
"""

import argparse
import os

import torch
import torch.distributed as dist
from pyscf import fci, gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch._pyscf.ao2mo.integrals import get_rhf_integrals
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.models import SpinAdaptedNNBF, StateCollection
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


def active_space(system):
    if system == "O2":
        mol = gto.M(atom="O 0 0 0; O 0 0 1.2", basis="cc-pvdz", spin=2, verbose=0)
        mf, core, ncas = scf.ROHF(mol), 4, 6
    else:
        mol = gto.M(atom=[("H", (0, 0, i * 1.1)) for i in range(4)], basis="sto-3g", verbose=0)
        mf, core, ncas = scf.RHF(mol), 0, 4
    mf.run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("SCF failed to converge")
    return get_rhf_integrals(mf, ncore=core, ncas=ncas, pg_symm=False, g2e_symm=8)[:6]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["H4", "O2"], default="H4")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if cuda else "gloo")
    parallel = SampleParallel(dist.group.WORLD)
    # Degenerate orbitals may rotate between SCF solves. Share one MO basis.
    data = [active_space(args.system) if parallel.rank == 0 else None]
    if parallel.size > 1:
        dist.broadcast_object_list(data, src=0)
    n, ne, _, core, h, g = data[0]
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(n, target=driver.Q(ne, 0))
    H = driver.get_qc_hamiltonian(h1e=h, g2e=g, ecore=core)
    torch.manual_seed(123)
    model = StateCollection(
        [SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(16,)) for _ in range(3)]
    ).to("cuda" if cuda else "cpu")
    state = MultiState(H.space, model=model, sampling=ExactSum(), parallel=parallel)
    engine = ExcitedVMC(
        H,
        state=state,
        objective=NES(root_weights=(1.5, 1.0, 0.5)),
        optimizer=torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0),
        preconditioner=MinSR(diag_shift=0.01),
    )
    for _ in range(args.steps):
        record = engine.step()
        if parallel.rank == 0:
            print(engine.iteration, record.loss, record.diagnostics["root_energies"])
    result = estimate_subspace(
        H, states=model, sampling=ExactSum(), parallel=parallel, measure_spin=True
    )
    if parallel.rank == 0:
        energies, _ = fci.direct_spin0.kernel(h, g, n, ne, nroots=3)
        print(
            args.system,
            "Ritz",
            result.energies.tolist(),
            "FCI",
            (energies + core).tolist(),
            "S²",
            result.spin_squared.tolist(),
        )
        assert result.spin_squared.abs().max() < 1e-8
        assert (result.energies >= result.energies.new_tensor(energies + core) - 1e-8).all()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
