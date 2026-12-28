# Sparse exact diagonalization

[简体中文](zh/exact.md) · [Documentation](README.md)

Once a [custom](hamiltonian.md) or [molecular](molecular_local_energy.md) Hamiltonian is compiled, `H.diagonalize(...)` solves for its lowest algebraic eigenpairs within the declared symmetry sector—providing exact reference energies, spin/point-group assignments, and variational baselines directly from the same `H` passed to VMC and TDVP:

```bash
python examples/hubbard_2d.py
```

```python
result = H.diagonalize(k=3, device="cpu", representation="auto", tol=1e-10)
print(result.eigenvalues, result.residuals, result.selection_reason)
```

## Basis ordering and independent residual verification

`H.index` exposes the sector dimension alongside lexicographic `rank`, `unrank`, and `iter_chunks` utilities, and `result.eigenvectors` stores eigenvectors as columns in that lexicographic basis. When comparing against external solvers, align orbital ordering and Fock phase conventions first, and compare invariant subspaces rather than individual columns across degenerate multiplets.

Before returning, `diagonalize` independently recomputes relative and absolute eigenpair residuals and eigenvector orthogonality; if convergence stalls above `tol`, it raises `ConvergenceError` with partial diagnostics attached at `error.result`.

## Matrix representations, external operators, and backends

| `representation` | Strategy and memory footprint |
| --- | --- |
| `auto` | Default. Prefers direct binary bit-string addressing on eligible GPUs; otherwise chooses `csr` when matrix + Krylov workspaces fit `memory_budget_bytes` (numeric or `"auto"`), falling back to `matrix_free`. |
| `csr` | Assembles sparse rows once and reuses them across Krylov iterations (ideal when row generation dominates). |
| `matrix_free` | Applies $H$ directly from compiled row plans on every matvec to minimize matrix storage. |
| `dense` | Forms the full matrix for `torch.linalg.eigh` on tiny sectors (default cap: `dense_max_dimension=256`). |

- **SciPy and external operator adapters.** On CPU, `H.to_scipy_csr()` assembles a SciPy CSR matrix in bounded chunks and `H.as_linear_operator()` returns a CPU `LinearOperator`. Conversely, `nqs_torch.exact.diagonalize(op, k=2)` accepts any external object exposing `op.space` (`Space`), `op.dtype` (`float64` / `complex128`), and `op.connections(x)` (declare an off-diagonal neighbor bound via `op.row_capacity` or `PreparedRows.capacity` to avoid dense memory estimates).
- **Hardware backends.** Single-process CPU solves call SciPy ARPACK (`eigsh`) with deflation checks against missed degenerate roots. Single- and multi-GPU runs execute a restarted block Rayleigh–Ritz solver into preallocated Krylov workspaces, enabling tuned CSR SpMV, packed two-state exchange kernels, and direct lookup-free bit-flip addressing on full binary product spaces (`execution="torch"` selects the portable reference path at identical precision).

## Multi-GPU exact diagonalization

To distribute a single large sector across multiple GPUs, launch one process per GPU and pass each rank's `device` and initialized `process_group` to `H.diagonalize(...)` (`representation` in `{"auto", "csr", "matrix_free"}`; size `memory_budget_bytes` per rank with communication headroom):

```python
import os
import torch
import torch.distributed as dist

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("nccl")
try:
    result = H.diagonalize(k=4, device=device, process_group=dist.group.WORLD)
finally:
    dist.destroy_process_group()
```

Each rank stores only its row shard (`result.basis_slice`) of the matrix and Krylov vectors, gathering the active vector block during matvecs and reducing inner products and residuals globally.

## Finite-support measurements

`nqs_torch.estimator.ConfigurationDistribution(space, x, psi)` normalizes a complete amplitude vector on distinct rows. Omitted rows have zero amplitude. Its `ipr` and `entropy` are the sum of squared Born probabilities and Shannon entropy. Use `occupations()` for spin-orbital means and `renyi2(sites)` for the second Rényi entropy of tensor factors in the supplied occupation basis, in nats. The latter checks a dense matrix budget. Gather distributed rows first. Do not pass unweighted chain samples as amplitudes.

`SpinCorrelationOperator(space, left, right)` supplies exact bra rows for the spin dot product between disjoint groups of spatial orbitals. Use `SpinSquaredOperator(space)` for total spin squared.
