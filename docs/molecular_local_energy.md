# Molecular Hamiltonians

[简体中文](zh/molecular_local_energy.md) · [Documentation](README.md)

The molecular Hamiltonian backend compiles Slater–Condon bra rows directly from numerical one- and two-electron integrals in Hartree. Core routines accept plain NumPy or PyTorch arrays from any electronic-structure package, keeping PySCF optional at the active-space extraction boundary.

```bash
# Point-group H₂ exact diagonalization directly from numerical arrays
python examples/molecular_ed.py

# Extract RHF, UHF, GHF, and no-pair DHF integrals from PySCF and verify reference energies
pip install 'nqs-torch[pyscf]'
python examples/qc_hamiltonian.py
```

## Constructing an active-space Hamiltonian

Given one- and two-electron integrals `h1e`, `g2e`, XOR point-group orbital irreps `orb_sym`, and the scalar core offset `ecore`:

```python
from nqs_torch import HamiltonianDriver, local_energy

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
Q = driver.Q
driver.initialize_system(ncas, target=Q(n_elec, ms2, 0), orb_sym=orb_sym)
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

result = H.diagonalize(k=1, representation="auto")
values = local_energy(H, model, x)
```

The three conserved axes track active electrons $N_e$, spin projection $2S_z = N_\alpha - N_\beta$ (`ms2`), and the Abelian point-group XOR irrep (`0` selects the totally symmetric sector; `sector={0: n_elec, 1: ms2}` retains all irreps at fixed $(N_e, 2S_z)$; omit `"AbelianPG"` and `orb_sym` when point-group symmetry is unused). Pass `iprint=1` to `get_qc_hamiltonian` to inspect integral screening thresholds and compiled excitation templates.

### Orbital ordering and Fock sign convention

Spatial-orbital calculations use the four-state site basis `[0, α, β, αβ]` with interleaved spin-orbitals `0α, 0β, 1α, 1β, ...`. When comparing amplitudes or matrix elements against spin-blocked codes (`0α, 1α, ..., 0β, 1β, ...`), apply the Jordan–Wigner transformation factor $(-1)^{\sum_{i < j} n_{i\beta} n_{j\alpha}}$ consistently to both Hamiltonian and wavefunction. Spinor calculations (GHF and DHF) represent each spin-orbital as a binary site `[0, 1]`. The scalar `ecore` enters every diagonal element, eigenvalue, and local energy once.

## Integral conventions and PySCF extraction

With `nqs-torch[pyscf]` installed, extract active-space integrals from any converged PySCF mean-field object `mf`:

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

Frozen-core Coulomb–exchange potentials fold into `h1e`, while frozen-core electronic and nuclear-repulsion energies accumulate into `ecore` (`ncas=None` keeps all remaining orbitals). All four extractors (`get_rhf_integrals`, `get_uhf_integrals`, `get_ghf_integrals`, `get_dhf_integrals`) return the same 7-tuple; for GHF and DHF, the input `ncas` counts spatial pairs while the first returned integer is the total spin-orbital site count to pass to `initialize_system`.

| Reference | Site basis | Integral format |
| --- | --- | --- |
| RHF | Spatial, 4 states | Shared real `h1e` and `g2e` (`s1`, `s4`, or `s8` packing). |
| UHF | Spatial, 4 states | Tuples `(hα, hβ)` and `(gαα, gαβ, gββ)` (with $\alpha$ on the first pair and $\beta$ on the second in `gαβ`; `g2e_symm=8` packs same-spin blocks as `s8` and `gαβ` as `s4`). |
| GHF | Spin-orbital, 2 states | Single real spin-orbital `h1e` and `g2e` conserving `U1Fermi`. |
| DHF | Spinor, 2 states | `complex128` `s1` integrals on the no-pair electronic branch (including Gaunt/Breit terms configured on `mf`); pass `pg_symm=False`. |

Two-electron integrals follow chemist's notation $(pq|rs)$ in $\frac{1}{2}\sum_{pqrs}(pq|rs)\,a_p^\dagger a_r^\dagger a_s a_q$. For $n$ real orbitals and $p = n(n+1)/2$, `s1`, `s4`, and `s8` have shapes `(n, n, n, n)`, `(p, p)`, and `(p * (p + 1) // 2,)` in row-major lower-triangular order. Custom complex spatial orbitals (such as axial $L_z$ eigenorbitals) use [`integral_layout="general_s1"` with explicit mode charges](symmetry.md).

## Bit-packed excitation and deduplication fast paths

Packed `s4` and `s8` arrays are indexed directly in compressed form without expanding to $O(n^4)$ storage. At construction time, the backend precompiles symmetry-screened Slater–Condon lookup tables and enumerates legal excitations directly over bit-packed occupation words. During batched `local_energy` and multi-column `apply_operator` calls, packed neighbor configurations deduplicate on-device before decoding so the wavefunction evaluates each unique target once while preserving exact fermionic signs and complex phases.

---

Related: [PySCF Hamiltonians](../examples/qc_hamiltonian.py) · [Batch local energy](local_energy.md) · [Optional CUDA operators](native_development.md)
