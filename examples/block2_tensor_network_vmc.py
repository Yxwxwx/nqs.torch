"""Convert a real C1 block2 SZ MPS into a graded quimb wavefunction and train a correlator."""

from tempfile import TemporaryDirectory

import numpy as np
import quimb.tensor as qtn  # pyright: ignore[reportMissingImports]
import symmray as sr  # pyright: ignore[reportMissingImports]
import torch

# This example requires the separately installed block2 distribution.
from pyblock2.algebra.io import MPSTools  # pyright: ignore[reportMissingImports]
from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # pyright: ignore[reportMissingImports]

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import Jastrow, ProductWavefunction, TensorNetworkWavefunction
from nqs_torch.vqs import FullSumState


def occupancies(q):
    if q.pg != 0:
        raise ValueError("this SZ export uses C1 orbitals")
    return ((q.n + q.twos) // 2, (q.n - q.twos) // 2)


def export_mps(ket, driver):
    driver.align_mps_center(ket, ref=0)
    ket = driver.adjust_mps(ket, dot=1)[0]
    sites = MPSTools.from_block2(ket).tensors
    arrays = []
    for i, site in enumerate(sites):
        axes = []
        if i:
            axes.append((site.get_state_info(0), False))
        axes.append((driver.basis[i], False))
        if i + 1 < len(sites):
            axes.append((site.get_state_info(-1), True))
        indices = [
            sr.BlockIndex({occupancies(q): n for q, n in index.items()}, dual=dual)
            for index, dual in axes
        ]
        blocks = {}
        for block in site.blocks:
            labels = block.q_labels
            # In (left ket, physical ket, right bra) order the virtual evaluation
            # is <r|r>. symmray accounts for every subsequent graded permutation.
            blocks[tuple(map(occupancies, labels))] = block.reduced
        charge = (0, 0) if i + 1 < len(sites) else occupancies(ket.info.target)
        arrays.append(
            sr.FermionicArray(indices, blocks=blocks, charge=charge, symmetry="U1U1", label=i)
        )
    return qtn.MatrixProductState(arrays, shape="lpr")


def main():
    torch.manual_seed(17)
    length = 3
    h1 = np.diag([-1.0, -0.7], 1) + np.diag([-1.0, -0.7], -1) + np.diag([0.2, -0.1, 0.3])
    g2 = np.zeros((length,) * 4)
    orbitals = np.arange(length)
    g2[orbitals, orbitals, orbitals, orbitals] = 1.2
    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(length, target=driver.Q(2, 0))
    h = driver.get_qc_hamiltonian(h1e=h1, g2e=g2)

    with TemporaryDirectory() as scratch:
        dmrg = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SZ, n_threads=1)
        dmrg.initialize_system(length, n_elec=2, spin=0, orb_sym=[0] * length)
        mpo = dmrg.get_qc_mpo(h1e=h1, g2e=g2, iprint=0)
        ket = dmrg.get_random_mps(tag="TN", bond_dim=16, nroots=1)
        energy = dmrg.dmrg(
            mpo, ket, n_sweeps=8, bond_dims=[16], noises=[0.0], thrds=[1e-13], iprint=0
        )
        dets, coef = dmrg.get_csf_coefficients(ket, cutoff=1e-14, fci_conv=False, iprint=0)
        network = export_mps(ket, dmrg)
    # Linear order in each U1U1 index is (0,0), (0,1), (1,0), (1,1).
    # Local states are empty, alpha, beta and c†alpha c†beta |vacuum>.
    basis = [((0, 1), (2, 1), (1, 1), (3, 1))] * length
    model = TensorNetworkWavefunction(
        h.space, network, site_inds=network.site_inds, site_basis=basis, trainable=True
    )
    x = torch.from_numpy(np.array(dets, dtype=np.int64))
    psi = model.amplitude(x, log_scale=0).detach().numpy()
    phase = np.vdot(coef, psi)
    phase /= abs(phase)
    error = np.max(np.abs(psi - phase * coef))
    norm = np.linalg.norm(psi)
    exact = FullSumState(h.space, model).expect(h).real.item()
    print(
        f"block2 SZ  max |Δψ| = {error:.3g}  norm = {norm:.12f}  E = {exact:.12f}  DMRG = {energy:.12f}"
    )
    np.testing.assert_allclose(psi, phase * coef, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose([norm, exact], [1.0, energy], atol=1e-11, rtol=1e-10)
    hybrid = ProductWavefunction(model, Jastrow(h.space, encoding="occupation"))
    vmc = VMC(
        h,
        state=FullSumState(h.space, hybrid),
        optimizer=torch.optim.Adam(hybrid.parameters(), lr=0.001),
    )
    step = vmc.run(2)
    assert step is not None
    print(f"Hybrid VMC energy = {step.energy.real:.10f}")


if __name__ == "__main__":
    main()
