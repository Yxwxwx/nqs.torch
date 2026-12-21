"""Neural Wave Operator (NWO) with SpinAdaptedNNBF on H2 (6-31G) using ExactSum.

Demonstrates the composable NWO workflow:
  1. Build a spin-complete Löwdin reference space T and exact sparse tables HT, B = QHT.
  2. Create independent SpinAdaptedNNBF response heads for each low-lying singlet root.
  3. Train exterior responses z_i = a_i Q psi_{theta_i} via ExcitedVMC + NWO + MinSR.
  4. Perform independent physical Rayleigh-Ritz readout in V = [T, Z] via estimate_nwo.
"""

from __future__ import annotations

import torch
from pyscf import ao2mo, fci, gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import NWOReference, estimate_nwo
from nqs_torch.models import StateCollection
from nqs_torch.models._ipi import spin_heads
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


def main() -> None:
    torch.manual_seed(42)

    # 1. H2 6-31G RHF integrals (4 spatial orbitals, 1 alpha + 1 beta, two_s = 0).
    mol = gto.M(atom=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.740))], basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2e = ao2mo.restore(1, ao2mo.full(mol, mf.mo_coeff), mol.nao_nr())
    ecore = float(mol.energy_nuc())

    driver = HamiltonianDriver()
    driver.set_symmetry_groups("U1Fermi", "U1")
    driver.initialize_system(4, target=driver.Q(2, 0))
    H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

    # 2. Spin-complete reference T from doubly-occupied HF + singly-occupied HOMO-LUMO patterns.
    patterns = [(2, 0, 0, 0), (1, 1, 0, 0), (0, 2, 0, 0)]
    ref = NWOReference.from_patterns(H, patterns, two_s=0)
    n_roots = 2
    block = ref.initial(n_roots=n_roots, downshift=0.0)

    # 3. Independent SpinAdaptedNNBF heads (distinct seeds, no shared parameters).
    heads = [
        spin_heads(H.space, 1, 1000 + i, shared=False, width=16, sets=2).states[0]
        for i in range(n_roots)
    ]
    family = StateCollection(heads).eval()

    # 4. Fixed initial log scales matching ||a_i Q psi_i|| ~ ||r_i|| / 1.0 Eh.
    all_x = H.space.index.unrank(torch.arange(H.space.index.dimension, dtype=torch.int64))
    outside = ~ref.is_core_mask(all_x)
    with torch.no_grad():
        raw = family.amplitude(all_x, log_scale=0.0).masked_fill(~outside[:, None], 0.0)
        norms = torch.linalg.vector_norm(raw, dim=0)
        ell = -(block.source_norms / norms).log()

    # 5. Train with ExcitedVMC + NWO + MinSR on ExactSum.
    state = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
    objective = NWO(block=block, log_scales=ell, columns=(0, 1))
    vmc = ExcitedVMC(
        H,
        state=state,
        objective=objective,
        optimizer=torch.optim.SGD(family.parameters(), lr=0.2),
        preconditioner=MinSR(diag_shift=1e-3),
    )
    vmc.run(20)

    # 6. Physical Rayleigh-Ritz readout in V = [T, Z] vs exact PySCF singlet FCI.
    res = estimate_nwo(H, reference=ref, states=family, log_scales=ell, n_roots=n_roots)
    fci_solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=0.5, ss=0.0)
    e_fci, _ = fci_solver.kernel(h1e, g2e, 4, (1, 1), nroots=n_roots, ecore=ecore)
    for k in range(n_roots):
        err_mha = 1e3 * abs(float(res.energies[k].item()) - float(e_fci[k]))
        res_mha = 1e3 * float(res.residuals[k].item())
        print(
            f"Singlet {k}  NWO {res.energies[k].item():.10f} Eh  "
            f"FCI {float(e_fci[k]):.10f} Eh  |dE|={err_mha:.4f} mEh  res={res_mha:.4f} mEh"
        )


if __name__ == "__main__":
    main()
