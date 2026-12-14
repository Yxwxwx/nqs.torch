# Custom Hamiltonians

[简体中文](zh/hamiltonian.md) · [Documentation](README.md)

A custom Hamiltonian in `nqs.torch` is built in two stages: first specify the local Hilbert space and operator matrices on each site, then compile ordered operator strings into a `Hamiltonian` object. The compiled `H` serves the exact same bra-row interface to both [exact diagonalization](exact.md) and [batch local energy](local_energy.md).

Try the 4-site open Heisenberg chain to see a complete, self-contained script:

```bash
python examples/heisenberg.py
```

In the $S_z = 0$ sector (dimension 6), the unit-coupling ground-state energy is approximately $-1.616025403784439$. For fuller templates, see [examples/heisenberg.py](../examples/heisenberg.py), [examples/hubbard_2d.py](../examples/hubbard_2d.py), and the coupled [Hubbard–Holstein example](../examples/electron_boson.py).

## Defining the space and operator terms

Building a Hamiltonian follows four steps:

1. **Declare symmetry groups.** Call `driver.set_symmetry_groups(*groups)` and bind `Q = driver.Q`. The declared axes form an ordered Abelian product, and group types may be repeated:
   - `U1`, `U1Fermi`, `LZ`, and `JZ` combine by integer addition.
   - `Zk` and `ZkFermi` combine by addition modulo `k`.
   - `AbelianPG` combines by bitwise XOR.
2. **Initialize the system and sector.** Call `driver.initialize_system(n_sites, target=Q(...))` to fix all conserved charges, pass `sector={0: N}` to constrain only selected axes (by zero-based index), or omit both to work in the full product space. For Hubbard models, `("U1Fermi", "U1")` typically encodes particle number $N$ and twice the spin projection $2S_z$. Inspect a charge tuple via `q.values`.
3. **Register local bases and operators.** For each site, supply a basis as a list of `(Q(...), multiplicity)` blocks and a dictionary of local operator matrices indexed in `[bra, ket]` order, with `""` reserved for the identity matrix. An operator entry may optionally be annotated with its charge transfer as `(Q(...), matrix)`. Register the local definition via `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`.
4. **Compile the expression.** Use `driver.expr_builder()` together with `add_term` and `add_const` to assemble the operator. Mark fermionic (odd-parity) operator labels in `builder.finalize(fermionic_ops="cdCD")`—matching your own operator names—and compile with `driver.get_hamiltonian(...)`.

### Fermionic ordering, parity, and input helpers

In the canonical electronic local basis `[0, α, β, αβ]`, spin-orbital modes are interleaved by site (`0α, 0β, 1α, 1β, ...`). Under explicit symmetry groups, local fermion parity is derived as the XOR of the least-significant bits of all `*Fermi` axes; pass `site_parity` to `get_custom_hamiltonian` when defining a custom basis whose parity does not follow that rule. The default driver also retains compatibility with legacy three-component `Q` labels and named sectors. For physically $\mathrm{SU}(2)$-invariant lattice models, specify the Abelian magnetic quantum number ($2S_z$) here.

For multi-term Hamiltonians, `add_term` accepts flat site indices or one row per operator product, `add_terms` accepts coefficient vectors, and `add_sum_term` accepts coefficient tensors with axis permutations. Passing `cutoff=0` retains all finite coefficients. Constant offsets added via `add_const` enter the diagonal once.

## Lattices and boundary conditions

```python
from nqs_torch.lattice import grid_bonds

bonds = grid_bonds((3, 4), periodic=(False, True))
terms.add_term("ZZ", bonds, -1.0)
```

`grid_bonds` numbers sites in row-major order and returns each undirected nearest-neighbor pair once. Use `periodic=False` for open boundaries, `True` for a torus, or one flag per axis. A length-one axis adds no self-loops. A periodic length-two axis adds a single bond per pair. Add both directions for hopping. Arbitrary graphs can supply the same two-column array.

See [transverse-field Ising](../examples/ising.py) and [Hubbard](../examples/hubbard_2d.py). For a cubic Hubbard cluster change `shape` to `(2, 2, 2)`.

## Querying Hamiltonian rows

Once compiled, `H.connections(x)` computes connected configurations and matrix elements for any batch of configurations without constructing a global sector index:

```python
rows = H.connections(x)  # x: int64[batch, sites] on CPU or GPU
i = 0
start, end = rows.row_offsets[i : i + 2].tolist()
diagonal = rows.diagonal[i]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

Each returned value is the bra-row matrix element $H_{xy} = \langle x | H | y \rangle$. Off-diagonal entries are merged and filtered to unique nonzero neighbors, though their ordering may vary across backends. All returned tensors remain on the device of `x`.

An external Hamiltonian can supply the same rows to the local-energy estimator and register a device-specific row generator. [Custom row providers](local_energy.md#plugging-in-a-custom-row-provider).

## Automatic optimizations and reference checks

Compilation factors out shared local operator products and tracks charge transfers directly. When a model is recognized from its local matrices and parity as a real, spin-conserving Hubbard-type hopping Hamiltonian, `H` automatically lowers to packed occupation words with fixed-width row generation while keeping the exact same `Connections` contract.

To verify custom models or compare against portable baselines, call `H.connections(x, execution="torch")` for the portable PyTorch tensor path, or `H.reference_connections(x)` for the CPU term-by-term reference evaluator.

---

Next: [Molecular Hamiltonians](molecular_local_energy.md) · [Axial angular momentum and Abelian double groups](symmetry.md)
