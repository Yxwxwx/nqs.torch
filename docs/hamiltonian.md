# Custom Hamiltonians

[简体中文](zh/hamiltonian.md) · [Documentation](README.md)

A custom Hamiltonian in `nqs.torch` is assembled in the same four-step workflow as `block2`: declare conserved Abelian symmetry axes, initialize the target sector, register site bases and local operator matrices, and compile ordered operator strings via `expr_builder()`. The resulting `H` exposes one unified bra-row interface across [sparse exact diagonalization](exact.md), [batch local energy](local_energy.md), [VMC](vmc.md), [excited-state VMC](excited_states.md), and [TDVP / tVMC](tdvp.md).

```bash
python examples/hubbard_2d.py
```

## Defining the space, symmetries, and operator strings

The self-contained snippet below compiles the half-filled $2 \times 3$ periodic Fermi–Hubbard model ($t = 1$, $U = 4$, $N = 6$, $2S_z = 0$, sector dimension 400):

```python
import numpy as np
from nqs_torch import HamiltonianDriver
from nqs_torch.lattice import grid_bonds

shape = (2, 3)
n_sites = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=n_sites, target=Q(6, 0))

# Local basis in canonical Fock order: [0, alpha, beta, alpha-beta]
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up, down = np.zeros((4, 4)), np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1.0
down[3, 1] = -1.0  # Jordan-Wigner sign past occupied alpha mode
ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T, "N": np.diag([0, 0, 0, 1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)

bonds = grid_bonds(shape, periodic=True)
directed = np.concatenate((bonds, bonds[:, ::-1]))
terms = driver.expr_builder()
terms.add_term("cd", directed, -1.0).add_term("CD", directed, -1.0).add_term(
    "N", range(n_sites), 4.0
)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))
```

1. **Declare Abelian symmetry axes.** Call `driver.set_symmetry_groups(*groups)` and bind `Q = driver.Q`. Axes compose as an ordered Abelian direct product (group types may repeat):
   - `U1`, `U1Fermi`, `LZ`, and `JZ` combine by integer addition;
   - `Zk` and `ZkFermi` combine by addition modulo `k`;
   - `AbelianPG` combines by bitwise XOR.
2. **Initialize the system and target sector.** Pass `target=Q(...)` to constrain all axes, `sector={0: N}` to fix a subset of axes by zero-based index, or omit both for the full tensor-product space.
3. **Register local bases and site operators.** Supply each site's basis as `[(Q(...), multiplicity), ...]` and a dictionary of local `[bra, ket]` matrices (`""` denotes the identity; entries may carry an explicit charge transfer `(Q(...), matrix)`), then assign `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`.
4. **Build and compile the operator expression.** Assemble terms via `driver.expr_builder()` (`add_term`, `add_terms`, `add_sum_term`, `add_const`), list odd-parity fermionic labels in `finalize(fermionic_ops="...")`, and compile with `driver.get_hamiltonian(...)`.

### Fermionic parity and lattice graphs

In the canonical four-state electronic basis `[0, α, β, αβ]`, spin-orbitals interleave by site (`0α, 0β, 1α, 1β, ...`). Local fermion parity defaults to the XOR of the least-significant bits across all `*Fermi` axes; pass `site_parity` to `get_custom_hamiltonian` when a custom basis departs from that rule.

`nqs_torch.lattice.grid_bonds(shape, periodic=...)` numbers sites in row-major order and emits each undirected nearest-neighbor bond once (`periodic` accepts a single Boolean or per-axis flags, omitting self-loops on length-1 axes and duplicate bonds on periodic length-2 axes). Any custom graph may supply an ordinary two-column `int64` site-pair array.

## Querying Hamiltonian rows

`H.connections(x)` generates connected configurations and bra-row matrix elements $H_{xy} = \langle x | H | y \rangle$ directly on the device of `x` without building a global sector index:

```python
import torch

x = H.index.unrank(torch.tensor([0, 1], dtype=torch.int64))  # int64[batch, sites]
rows = H.connections(x)
start, end = rows.row_offsets[0:2].tolist()
diagonal = rows.diagonal[0]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

Off-diagonal entries are merged to unique nonzero neighbors. External Hamiltonians can expose the exact same contract or register packed device-specific generators—see [Custom row providers](local_energy.md#plugging-in-a-custom-row-provider) and [examples/custom_rows.py](../examples/custom_rows.py).

## Compiled fast paths and reference checks

At compile time, `Hamiltonian` factors shared local operator products, pre-validates charge transfers, and lowers eligible real spin-conserving hopping models and 1–2 bit spin/fermion strings onto bit-packed occupation words while keeping `Connections` unchanged. Pass `H.connections(x, execution="torch")` for the portable PyTorch path or `H.reference_connections(x)` for a CPU term-by-term reference audit.

---

Next: [Molecular Hamiltonians](molecular_local_energy.md) · [Axial angular momentum and Abelian double groups](symmetry.md)
