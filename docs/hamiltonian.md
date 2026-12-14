# Custom Hamiltonians

[简体中文](zh/hamiltonian.md) · [Documentation](README.md)

A custom Hamiltonian in `nqs.torch` is assembled in two steps: declare the local Hilbert basis and operator matrices on each site, then compile ordered operator strings into a `Hamiltonian` object. The resulting `H` exposes one unified bra-row interface across [sparse exact diagonalization](exact.md), [batch local energy](local_energy.md), [VMC](vmc.md), [excited-state VMC](excited_states.md), and [TDVP / tVMC](tdvp.md).

Run the half-filled $2 \times 3$ periodic Hubbard benchmark ($t=1$, $U=4$, three $\alpha$ and three $\beta$ electrons, sector dimension 400, ground-state energy $\approx -3.789823071668$):

```bash
python examples/hubbard_2d.py
```

## Defining the space, symmetries, and operator strings

1. **Declare Abelian symmetry axes.** Call `driver.set_symmetry_groups(*groups)` and bind `Q = driver.Q`. Axes compose as an ordered Abelian direct product (group types may repeat):
   - `U1`, `U1Fermi`, `LZ`, and `JZ` combine by integer addition;
   - `Zk` and `ZkFermi` combine by addition modulo `k`;
   - `AbelianPG` combines by bitwise XOR.
2. **Initialize the system and target sector.** Call `driver.initialize_system(n_sites, target=Q(...))` to constrain all axes, pass `sector={0: N}` to fix a subset of axes by zero-based index, or omit both for the full unconstrained tensor-product space. Hubbard models typically pair `("U1Fermi", "U1")` for particle count $N$ and spin projection $2S_z$ (inspect charge tuples via `q.values`).
3. **Register local bases and site operators.** Supply each site's basis as `[(Q(...), multiplicity), ...]` and a dictionary of local `[bra, ket]` matrices (`""` denotes the identity; entries may optionally carry an explicit charge transfer `(Q(...), matrix)`), then assign `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`.
4. **Build and compile the operator expression.** Assemble terms via `driver.expr_builder()` (`add_term`, `add_terms`, `add_sum_term`, and `add_const`), list odd-parity fermionic labels in `builder.finalize(fermionic_ops="cdCD")`, and compile with `driver.get_hamiltonian(...)`.

### Fermionic parity and expression helpers

In the canonical four-state electronic basis `[0, α, β, αβ]`, spin-orbitals interleave by site (`0α, 0β, 1α, 1β, ...`). Local fermion parity defaults to the XOR of the least-significant bits across all `*Fermi` axes; pass `site_parity` to `get_custom_hamiltonian` whenever a custom basis departs from that rule. `add_term` accepts flat site lists or two-dimensional index arrays, `add_terms` accepts coefficient vectors, and `add_sum_term` accepts higher-rank coefficient tensors with axis permutations (`cutoff=0` retains all finite coefficients; `add_const` enters the diagonal once).

## Lattice graphs and boundary conditions

```python
from nqs_torch.lattice import grid_bonds

bonds = grid_bonds((3, 4), periodic=(False, True))
terms.add_term("ZZ", bonds, -1.0)
```

`grid_bonds` numbers sites in row-major order and emits each undirected nearest-neighbor pair once (`periodic` accepts a single Boolean or per-axis flags, omitting self-loops on length-1 axes and duplicate bonds on periodic length-2 axes; add both directions for directed hopping). Any custom graph can supply an ordinary two-column site-pair array. See [transverse-field Ising](../examples/autoregressive_vmc.py) and [2D/3D Hubbard](../examples/hubbard_2d.py).

## Querying Hamiltonian rows

`H.connections(x)` generates connected configurations and bra-row matrix elements $H_{xy} = \langle x | H | y \rangle$ directly on the device of `x` without building a global sector index:

```python
rows = H.connections(x)  # x: int64[batch, sites] on CPU or GPU
i = 0
start, end = rows.row_offsets[i : i + 2].tolist()
diagonal = rows.diagonal[i]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

Off-diagonal entries are merged to unique nonzero neighbors (neighbor order may vary across execution backends). External Hamiltonians can expose the exact same contract or register device-specific generators—see [Custom row providers](local_energy.md#plugging-in-a-custom-row-provider).

## Compiled fast paths and reference checks

At compile time, `Hamiltonian` factors shared local operator products, pre-validates charge transfers, and lowers real spin-conserving Hubbard-type hopping models and eligible bit-flip/parity strings onto bit-packed occupation words while keeping the `Connections` interface unchanged. Pass `H.connections(x, execution="torch")` for the portable PyTorch path or `H.reference_connections(x)` for a CPU term-by-term reference audit.

---

Next: [Molecular Hamiltonians](molecular_local_energy.md) · [Axial angular momentum and Abelian double groups](symmetry.md)
