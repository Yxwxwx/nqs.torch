# Axial angular momentum and Abelian double groups

[简体中文](zh/symmetry.md) · [Documentation](README.md)

Linear molecules and relativistic spinor Hamiltonians conserve axial angular momentum ($L_z$ or $J_z$) or Abelian double-group irreps rather than real point-group XOR labels. When input orbitals diagonalize the corresponding unitary symmetry operators, `nqs.torch` lets you declare these axes explicitly and attach full charge tuples to every electronic mode; both full `target` sectors and partial `sector` filters enforce all declared symmetries during row compilation, ED, sampling, and VMC.

## Explicit mode charges (`LZ`, `JZ`)

With `integral_layout="general_s1"`, declare conserved axes and assign one `Q` tuple per electronic mode:

- **`LZ`** records integer orbital angular momentum $m_l$ (in units of $\hbar$); doubly occupied spatial orbitals carry $2m_l$.
- **`JZ`** records `two_mj = 2 * m_j` (odd integers on single-electron spinors, so total `two_MJ` shares electron-count parity). Spin–orbit coupling can mix $m_l$ and $m_s$ while conserving `JZ`.
- **Mode ordering and active charges.** Declare exactly one `U1Fermi` axis with charge `1` per mode. Pass `orbital_charges` in interleaved `0α, 0β, 1α, 1β, ...` order for `orbital_layout="spatial"`, or one entry per site for `orbital_layout="spinor"`. Target charges refer strictly to the active space (subtract frozen-core contributions first).

```python
import numpy as np
from nqs_torch import HamiltonianDriver

m_l = [0, 1, -1]  # e.g. sigma, pi_+, pi_- spatial orbitals
h1 = np.diag([-1.0, -0.5, -0.5]).astype(np.complex128)
g2 = np.zeros((3, 3, 3, 3), dtype=np.complex128)

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "LZ")
Q = driver.Q
driver.initialize_system(len(m_l), target=Q(2, 0, 0))
H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=g2,
    orbital_layout="spatial",
    orbital_charges=[Q(1, s, m) for m in m_l for s in (1, -1)],
    integral_layout="general_s1",
)
```

Passing `sector={0: 2, 1: 0}` instead of `target` retains all reachable $L_z$ sectors at fixed $(N_e, 2S_z)$.

## Abelian double groups (`AbelianDoubleGroup`)

Because half-integer spinors acquire a factor of $-1$ under a $2\pi$ rotation, twofold rotations $C_2$ and reflections $\sigma_{xy}$ have order 4 on fermionic states (characters $i^k$, $k \in \mathbb{Z}_4$). `AbelianDoubleGroup` in `nqs_torch.hilbert` maps double-group irreps onto the driver's Abelian axes:

```python
import numpy as np
from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import AbelianDoubleGroup

group = AbelianDoubleGroup("C2h*")
raw_spinor_irreps = [4, 5, 6, 7]  # AutoQC fermion irrep indices

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", *group.groups)
Q = driver.Q
driver.initialize_system(4, target=Q(2, *group.encode(0)))
H = driver.get_qc_hamiltonian(
    h1e=np.diag([-1.0, -1.0, -0.4, -0.4]).astype(np.complex128),
    g2e=np.zeros((4, 4, 4, 4), dtype=np.complex128),
    orbital_layout="spinor",
    orbital_charges=[Q(1, *group.encode(r, spinor=True)) for r in raw_spinor_irreps],
    integral_layout="general_s1",
)
```

| Double group | Internal axes | Encoded charges (AutoQC raw irrep order) |
| --- | --- | --- |
| `C1*` | $Z_2$ center | `0, 1` |
| `Ci*` | $Z_2$ center $\times Z_2$ inversion | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$ ($C_2$ about $z$) | `0, 2, 3, 1` |
| `Cs*` | $Z_4$ ($\sigma_{xy}$ reflection) | `0, 2, 3, 1` |
| `C2h*` | $Z_4$ ($C_2$ about $z$) $\times Z_2$ inversion | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

Recover external AutoQC labels from encoded axis tuples via `group.decode(charges)`. Because the $2\pi$-rotation center is fixed by electron-number parity, inconsistent target combinations produce an empty sector.

## `general_s1` symmetry audit and integer-ID compilation

`integral_layout="general_s1"` accepts full `float64` or `complex128` chemist integrals and audits Hermiticity ($h = h^\dagger$), complex-conjugation symmetry ($g_{pqrs}^* = g_{qpsr}$), electron-pair exchange, and mode/pair charge conservation up to $10^{-12}\ E_\mathrm{h}$ roundoff (pass `iprint=1` to print the audit summary). Mode and mode-pair charges compile once into compact integer IDs so runtime row generation filters legal excitations by integer lookup without repeating group arithmetic per sample.

For discrete site/orbital permutations, non-diagonal localized-orbital point groups, and $S_z = 0$ spin-flip projection on wavefunctions, see [Finite-group symmetry projection (`SymmetryProjected`)](symmetry_projected.md).

---

Related: [Molecular Hamiltonians](molecular_local_energy.md) · [Finite-group symmetry projection](symmetry_projected.md) · [Documentation](README.md)
