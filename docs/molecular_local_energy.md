# Molecular Hamiltonians

[简体中文](zh/molecular_local_energy.md) · [Documentation](README.md)

The molecular Hamiltonian backend builds Slater–Condon matrix rows directly from numerical one- and two-electron integrals in Hartree. The core accepts plain NumPy/PyTorch arrays from any electronic-structure code; an optional PySCF adapter is included for orbital transformations and active-space extraction.

```bash
# Run with plain numerical integrals and a custom NNBF (base installation)
python examples/molecular_local_energy.py

# Extract frozen-core integrals from PySCF and run ED
pip install 'nqs-torch[pyscf]'
python examples/molecular_ed.py --scf rhf --ncore 2 --ncas 6
```

## Constructing a molecular Hamiltonian

Given active-space integrals `h1e`, `g2e`, orbital point-group irreps `orb_sym`, and the scalar energy offset `ecore`:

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

Here the three conserved axes are active electron count $N_e$, spin projection $2S_z = N_\alpha - N_\beta$ (`ms2`), and the Abelian point-group XOR irrep. Setting the target irrep to `0` selects the totally symmetric sector; passing `sector={0: n_elec, 1: ms2}` instead keeps all irreps at fixed $(N_e, 2S_z)$. If point-group symmetry is not needed, omit `"AbelianPG"` and `orb_sym`. External irrep labels should be mapped to the XOR convention before building `H`. Pass `iprint=1` to `get_qc_hamiltonian` to print integral screening statistics and compiled excitation-template counts.

### Orbital ordering and Fock phase conventions

For spatial-orbital calculations, each site carries the four-state basis `[0, α, β, αβ]` with spin-orbitals interleaved as `0α, 0β, 1α, 1β, ...`. When comparing wavefunctions or matrix elements against spin-blocked codes (`0α, 1α, ..., 0β, 1β, ...`), apply the Jordan–Wigner sign factor

$$(-1)^{\sum_{i < j} n_{i\beta} n_{j\alpha}}$$

consistently to both Hamiltonian and wavefunction. In spinor calculations (GHF and DHF), each site represents a single binary spin-orbital `[0, 1]`. The offset `ecore` is added once to every diagonal entry, eigenvalue, and local energy.

## Extracting or supplying integrals

With the `pyscf` extra installed, integrals can be extracted from any converged PySCF mean-field object `mf`:

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

Setting `ncas=None` includes all remaining orbitals beyond `ncore` in their input order. Occupied frozen-core orbitals are folded into the effective one-electron operator `h1e`, while frozen-core and nuclear repulsion energies are collected in `ecore`. All four extractors (`RHF`, `UHF`, `GHF`, `DHF`) return the same 7-tuple. For GHF and DHF, the `ncas` input counts orbital pairs, whereas the first returned integer is the number of individual spin-orbitals—pass that returned count as `n_sites` to `initialize_system`.

| Reference | Local basis | Integral input convention |
| --- | --- | --- |
| RHF | Spatial, 4 states | Shared `h1e` and `g2e`; real two-electron integrals may be packed (`s1`, `s4`, or `s8`). |
| UHF | Spatial, 4 states | Tuples `(hα, hβ)` and `(gαα, gαβ, gββ)`. In `gαβ`, the first orbital pair is $\alpha$ and the second is $\beta$. With `g2e_symm=8`, same-spin blocks use `s8` and the mixed block uses `s4`. |
| GHF | Spin-orbital, 2 states | Single real `h1e` and `g2e` over spin-orbitals; conserve particle number (`U1Fermi`). |
| DHF | Spinor, 2 states | `complex128` `s1` integrals for the no-pair electronic branch, including Gaunt or Breit terms as configured on `mf`. Use `pg_symm=False`. |

### Two-electron integral packing

Two-electron integrals follow chemist's notation $(pq|rs)$, entering the Hamiltonian as

$$\frac{1}{2} \sum_{pqrs} (pq|rs)\, a_p^\dagger a_r^\dagger a_s a_q$$

with spin labels attached according to the reference. For a real block of $n$ orbitals and $p = n(n+1)/2$, the `s1`, `s4`, and `s8` layouts have shapes `(n, n, n, n)`, `(p, p)`, and `(p * (p + 1) // 2,)`, respectively, with each symmetric pair packed in row-major lower-triangular order. The default PySCF extractor returns `s1`. For custom complex spatial orbitals (such as axial $L_z$ eigenorbitals), extract with `g2e_symm=1, pg_symm=False` and pass them through [`general_s1` with explicit orbital charges](symmetry.md).

## Automatic optimizations

Packed `s4` and `s8` integrals are indexed directly without expanding to a full 4-index tensor. At construction time, the molecular backend precompiles Slater–Condon excitation and symmetry tables; for supported fixed-electron inputs, it enumerates legal excitations directly over bit-packed occupation words. During batched local-energy evaluation, packed neighbor configurations can be deduplicated on the device so only unique configurations are decoded and passed to the wavefunction model—all while preserving exact fermionic signs and complex phases.

---

Related: [Relativistic local-energy example](../examples/relativistic_local_energy.py) · [Batch local energy](local_energy.md) · [Optional CUDA operators](native_development.md)
