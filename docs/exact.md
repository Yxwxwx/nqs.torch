# Sparse exact diagonalization

[简体中文](zh/exact.md) · [Documentation](README.md)

Once you have built a [custom](hamiltonian.md) or [molecular](molecular_local_energy.md) Hamiltonian, `H.diagonalize(...)` solves for its lowest algebraic eigenpairs within the declared symmetry sector.

```bash
python examples/hubbard_2d.py
```

```python
result = H.diagonalize(k=3, device="cpu", representation="auto", tol=1e-10)
print(result.eigenvalues, result.residuals, result.selection_reason)
```

## Basis convention and convergence checks

`H.index` exposes the sector dimension along with lexicographic `rank`, `unrank`, and `iter_chunks` helpers. Returned eigenvectors are stored as columns in that lexicographic basis. When comparing eigenpairs against external codes, align orbital ordering and Fock phase conventions first, and compare invariant subspaces rather than individual vectors for degenerate roots.

Before returning, the solver independently recomputes relative and absolute eigenpair residuals as well as eigenvector orthogonality. If convergence stalls or fails to meet `tol`, `diagonalize` raises `ConvergenceError` with partial diagnostics attached at `error.result`.

## Choosing a matrix representation

| `representation` | Behavior and typical use |
| --- | --- |
| `auto` | Default choice. Prefers direct binary addressing on eligible GPUs. Otherwise chooses CSR when its storage and Krylov workspace fit the budget, falling back to matrix-free execution. |
| `csr` | Assembles sparse rows once and reuses them across Krylov iterations. Useful when repeated row generation is expensive. |
| `matrix_free` | Applies $H$ directly from its row or operator plan on every matvec to minimize stored matrix memory. |
| `dense` | Forms a dense matrix and calls `torch.linalg.eigh`. Intended for tiny sectors or full spectra (default cap: `dense_max_dimension=256`). |

Pass `memory_budget_bytes="auto"` to plan from currently available CUDA memory. The default 1 GiB cap and any explicit numeric cap remain available for controlling host CSR assembly and device memory together.

For custom CPU workflows, `H.to_scipy_csr()` assembles a SciPy CSR matrix in bounded chunks and `H.as_linear_operator()` exposes a CPU `LinearOperator`. Both paths require exact, merged bra rows. Full targets and partial symmetry sectors use the exact same interface.

### External operators

Call `nqs_torch.exact.diagonalize(H, k=2)` with a `Space` at `H.space`, a `torch.float64` or `torch.complex128` dtype and `connections(x)`. No inheritance or custom index is required. ED and local energy share the optional [prepared row provider](../examples/custom_hamiltonian_rows.py). CSR assembly requests CPU rows. Matrix-free multiplication requests rows on the solver device. Give `PreparedRows.capacity` or the portable provider's `row_capacity` as a bound on **off-diagonal neighbors per row** to avoid a dense storage estimate. Use `execution="torch"` to bypass the adapter.

### Solvers and hardware backends

Single-process CPU solves run SciPy ARPACK (`eigsh`), with deflation checks to avoid missing roots in degenerate subspaces. GPU and distributed runs use a restarted block Rayleigh–Ritz solver whose dense projections stay confined to the small Krylov subspace. On supported NVIDIA GPUs, two-state exchange Hamiltonians use a packed matrix-free kernel, and large CSR solves enable tuned SpMV. Pass `execution="torch"` at the same representation and precision whenever you want a portable reference run.

For a full binary product space, the lexicographic row number is the bit string with site zero in the highest bit. Diagonal terms and fixed one- or two-site flips can therefore act directly on vector entries without a lookup table. The compiler checks the local matrices, independent of operator names or geometry. Fixed-population exchange sectors retain their own rank lookup. GPU workers append Krylov columns to preallocated local storage, including after restarts.

## Multi-GPU exact diagonalization

To solve a single large symmetry sector across multiple GPUs, launch one process per GPU inside your allocation. [examples/distributed_ed.py](../examples/distributed_ed.py) handles `LOCAL_RANK` assignment and NCCL setup:

```bash
torchrun --standalone --nproc-per-node=4 \
  examples/distributed_ed.py --device cuda --sites 24 --roots 4
```

In your own script, build the identical `H` on every rank and pass each rank's local `device` together with the initialized `process_group` to `H.diagonalize(...)`. Use `representation` set to `"auto"`, `"csr"`, or `"matrix_free"` (`"dense"` is single-process only), and size `memory_budget_bytes` per rank to leave headroom for communication buffers.

Each rank stores only its own row shard of the matrix and Krylov vectors. Matrix-vector products gather the current vector block across ranks, while inner products and residuals are reduced globally. Eigenvalues and residuals match identically across ranks; `result.eigenvectors` holds only the local rows given by `result.basis_slice`, which can be concatenated in slice order if full vectors are needed. Actual scaling depends on sector dimension and GPU interconnect. You can also run the same script with `--device cpu` (Gloo) for local correctness tests.
