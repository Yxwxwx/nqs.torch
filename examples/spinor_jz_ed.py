"""One p-shell electron with spin–orbit coupling, in a Jz and C2h* sector."""

import numpy as np

from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import AbelianDoubleGroup

# |m_l,ms> with m_l=-1,0,+1 and ms=+1/2,-1/2 in each pair.
ml = np.repeat([-1, 0, 1], 2)
two_sz = np.tile([1, -1], 3)
two_mj = 2 * ml + two_sz
group = AbelianDoubleGroup("C2h*", convention=0x4151434447000104)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "JZ", *group.groups)
# All p orbitals have odd inversion parity. AutoQC irreps 6 and 7 have C2z=−i and +i.
raw_irreps = [6 if (-m) % 4 == 3 else 7 for m in two_mj]
charges = [
    driver.Q(1, m, *group.encode(r, spinor=True)) for m, r in zip(two_mj, raw_irreps, strict=True)
]
driver.initialize_system(len(charges), target=driver.Q(1, 1, *group.encode(6)))

# L·S with coupling 1 Eh, plus a field along Jz.
h1 = np.diag(ml * two_sz / 2 + 0.1 * two_mj)
for i in (0, 2):
    h1[i, i + 3] = h1[i + 3, i] = np.sqrt(2) / 2
H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=np.zeros((6,) * 4),
    orbital_layout="spinor",
    orbital_charges=charges,
    integral_layout="general_s1",
)
solution = H.diagonalize(k=2, representation="dense")
print(f"2M_J=1, C2h* irrep 6, dimension {H.index.dimension}")
for e, residual in zip(solution.eigenvalues, solution.absolute_residuals, strict=True):
    print(f"E {e:.12f} Eh, residual {residual:.2e} Eh")
