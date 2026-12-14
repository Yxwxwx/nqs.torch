# Memory budgets

[简体中文](zh/memory.md) · [Documentation](README.md)

On NVIDIA GPUs, `MCState`, `MultiState` and standalone `local_energy` default to `memory="auto"`. Each rank accounts for free device memory, the allocator's process limit and reusable idle segments, leaving about 10% of available capacity in reserve. Extra workspace can fund larger neighbor batches, reuse or CUDA Graphs. Small jobs allocate only what they need. Pass `memory=None` to disable planning. CPU execution keeps planning off by default.

```python
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.vqs import MCState

state = MCState(
    model, sampler, n_samples=1024, chunk_size="auto", memory=MemoryPolicy(budget_bytes=8 << 30)
)
estimator = LocalEnergyEstimator(chunk_size="auto", amplitude_cache_bytes="auto")
preconditioner = MinSR(memory_budget_bytes="auto")
```

Pass `state`, `estimator`, `preconditioner`, and your PyTorch optimizer to `VMC`. Call `state.memory_report()` to inspect the most recent planned limits. For standalone `local_energy`, pass a dictionary as `cache_info` to record row, window, and forward-chunk limits along with amplitude-cache statistics.

## How planning works

A numeric `budget_bytes` caps the live workspaces covered by the planner—it does not pre-reserve GPU memory. Setting `budget_bytes="auto"` derives the ceiling from currently available CUDA memory while leaving headroom for other allocations; on non-CUDA devices, `"auto"` starts from a 2 GiB planning limit.

The planner deduplicates tensors by underlying storage so slices sharing one backing buffer are counted once, and estimates lazy optimizer states that will be allocated on the first optimizer step. Because custom `forward` passes, row providers, or third-party optimizers can allocate outside the planner's visibility, always monitor actual device and caching-allocator peak memory alongside `memory_report()`.

With PyTorch's native CUDA allocator, `MCState` and `MultiState` count fully idle segments in the ordinary pool toward the next step's workspace. They exclude private pools, partially occupied segments and pending frees. The explicit budget still applies.

On one device, dense MinSR with replicated Cholesky sizes derivative chunks separately from the solve. The full weighted design and the sample Gram must still fit the preflight budget. A signed real wavefunction can return complex logs with phase zero or π. For large batches, the solver checks the phase derivatives and omits the corresponding rows only when every entry is exactly zero. This halves the Gram dimension without dropping any samples.

For packed semistochastic local energy, the estimator can split an oversized batch after drawing its random levels. This keeps the same draws across smaller work windows. The level buffer and at least one row must fit.

If a step exhausts workspace after drawing configurations, the sampler and RNG streams may already have advanced. Resume from an HDF5 checkpoint to replay the exact sample stream.

## Chunking, caching, and tile calibration

- **Explicit caps and defaults.** Numeric `chunk_size` and `amplitude_cache_bytes` values remain hard upper bounds (`amplitude_cache_bytes=0` disables the optional neighbor amplitude table). Passing `memory=None` keeps the existing unmanaged execution path. Setting `tune=False` restricts exact local energy to single-block windows and disables the budget-managed neighbor CUDA Graph.
- **Row windows.** Exact evaluation groups bounded row blocks for deduplication. The packed molecular stochastic estimators draw per row before sharing deterministic neighbor evaluations across row blocks. Changing backend or proposal tile size can change the seeded draws. Replay uses the same backend, resource settings, and generator state.
- **GPU inference workspaces.** The automatic forward tile uses the available stage budget independently of the Hamiltonian row tile. The multi-state operator deduplicates compact CUDA rows in their packed representation, then decodes only the unique configurations needed by each forward tile. On Ada, grouped FP64 spin-adapted determinants can borrow up to 4 GiB from the live stage budget. An explicitly configured determinant budget remains an upper bound. Use `MultiState.memory_report()` to inspect `neighbor_chunk_size` and `neighbor_workspace_bytes`.
- **Forward-tile calibration.** On eligible packed evaluations, `MCState` can benchmark two bounded forward tile sizes on deduplicated configurations from the current estimate, verify numerical agreement, reuse the faster tile, and report the one-time calibration time—without mutating sampler or optimizer state.
- **Built-in `Transformer` accounting.** Forward-tile sizing accounts for sequence length and attention buffers. Autoregressive decode sessions release their KV cache as soon as sampling completes so later stages can reuse that memory. On supported NVIDIA GPUs, large native `float64` Transformer inference runs with fused LayerNorm.
- **Full-sum and TDVP.** Cached CSR operators are charged before assembling another operator. Sampled TDVP MinSR uses the smaller of its explicit solver cap and the remaining state workspace, or inherits the state workspace when the solver budget is `"auto"`.

## Row-sharded distributed MinSR

With two or more ranks, `MinSR` can distribute the sample-space Gram matrix by rows and solve it with matrix-free distributed conjugate gradients:

```python
preconditioner = MinSR(
    diag_shift=0.05,
    memory_budget_bytes="auto",
    gram_storage="sharded",
    solver="cg",
    preconditioner="auto",
    tolerance=1e-8,
    max_steps=200,
)
```

Both exact factorized and dense-derivative paths assemble each rank's Gram rows directly on the owning rank. On multi-GPU CUDA runs, Gram assembly exploits symmetry (evaluating the upper triangular tiles and mirroring the lower half), uses `reduce_scatter_tensor` to land reduced tiles directly on owning ranks, and on qualified Ada (SM89) NCCL runs overlaps tile GEMMs with asynchronous `reduce_scatter_tensor` reductions while routing host-known failure-coordination rendezvous checks onto a dedicated control CUDA stream. Factorized NTK assembly also packs multiple compatible factor terms together within the active memory budget and supports arbitrary non-divisible head widths.

During CG, the Gram matrix stays sharded and ranks exchange vectors of length $O(N_s)$. The Gram dimension is the total number of derivative rows after rank-local coalescing, doubled for a general complex log wavefunction with real parameters. This can differ from the global raw draw count in `MCState(n_samples=...)`. Step diagnostics provide the parameter-space `solver_residual` and the shifted sample-space `solver_dual_residual`, each recomputed from the corresponding linear system.

On CUDA, distributed CG reuses its matrix-vector, padded gather, and preconditioner buffers across iterations, batches convergence checks in GPU-resident blocks (eliminating per-iteration host scalar syncs while preserving conjugacy and rolling back on exact-zero breakdown), and supports `preconditioner="auto" | "none" | "jacobi" | "nystrom"`. Under `"auto"`, `MinSR` defaults to zero-allocation diagonal (`"jacobi"`) preconditioning for fast convergence on coalesced Monte Carlo weights; `"nystrom"` builds a low-rank randomized spectral preconditioner that accelerates severely ill-conditioned, small-shift kernel systems when the extra budget is available.

In this release, a sharded Gram matrix always uses CG. Leaving `gram_storage="auto"` and `solver="auto"` allows `MinSR` to select replicated Cholesky on smaller matrices when the workspace fits, automatically switch to row-sharded CG on multi-GPU CUDA runs once the Gram dimension reaches $M \ge 8192$ or when replicated storage exceeds budget, and fall back to an implicit dual CG solve (matvec $u \mapsto \lambda u + Y(Y^T u)$ directly on row-sharded derivatives $Y$, avoiding any $M \times M$ Gram allocation) when even sharded Gram storage exceeds the active memory budget; setting `gram_storage` or `solver` explicitly constrains the planner to your choice.

Compare sharded CG with replicated Cholesky using the same global sample count and precision. Sharding reduces Gram storage per rank and distributes both Gram construction and matvecs across GPUs, while each CG iteration exchanges an $O(N_s)$ vector. Measure the full step after warm-up to choose between them when both fit. Asynchronous Gram reduction overlap (`use_gram_overlap`) is enabled on Ada (SM89); Volta (SM70) keeps the verified synchronous reduction path.

---

Run the [standalone memory-budget VMC example](../examples/memory_budget_vmc.py) on CPU with `python examples/memory_budget_vmc.py` or in a two-GPU Slurm allocation with `bash tools/run.sbatch 2 examples/memory_budget_vmc.py --device cuda`.

The first launcher argument selects the number of active ranks. Prefer a Slurm job step that exposes exactly that many allocated GPUs. When a four-GPU allocation keeps all four cards visible, `NQS_ALLOW_VISIBLE_SUBSET=1 bash tools/run.sbatch 3 examples/memory_budget_vmc.py --device cuda` uses three of them. The launcher reports allocated GPUs, visible GPUs and active ranks separately.

For a four-card V100 reference check in the allocated job, run `bash tools/run.sbatch 4 tools/check_env.py --volta-reference --fp64-only`. The FP64-only smoke exercises double-precision, complex and integer arithmetic on the locked stack.
