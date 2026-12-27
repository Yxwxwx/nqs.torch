# Memory budgets

[简体中文](zh/memory.md) · [Documentation](README.md)

On NVIDIA GPUs, `MCState`, `MultiState`, and standalone `local_energy` default to `memory="auto"`: each rank queries free device memory, process allocator limits, and reusable idle segments in PyTorch's native CUDA pool, reserving ~10% headroom while sizing neighbor windows, forward tiles, derivative chunks, and CUDA Graphs to fit. Small workloads allocate only what they need; pass `memory=None` to disable planning (CPU leaves planning off by default).

```python
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.vqs import MCState

state = MCState(
    sampler, model, n_samples=1024, chunk_size="auto", memory=MemoryPolicy(budget_bytes=8 << 30)
)
estimator = LocalEnergyEstimator(chunk_size="auto", amplitude_cache_bytes="auto")
preconditioner = MinSR()
```

Inspect active limits at any time via `state.memory_report()` (or pass `cache_info={}` to standalone `local_energy`).

When a process limit drops below the existing CUDA pool, idle segments first
cover the excess. The next plan can use the remaining capacity. The planner
neither flushes the pool nor changes the caller's allocator settings.

An omitted `LocalEnergyEstimator.chunk_size` lets a tuned NVIDIA `MCState`
use its automatic forward tiles when the 4,096-row proposal window is unchanged.
An explicit `chunk_size=4096` keeps that cap for values too. Standalone estimators
and states without a plan keep the 4,096-row default.

With `memory_budget_bytes` omitted or set to `None`, `SR` and `MinSR` inherit
the solver workspace from a memory-managed VMC or excited-state step. Workers
use the smallest available budget. A number sets a hard upper limit even on
a larger device. Use `memory_budget_bytes=256 << 20` to retain the old cap.
Without a state plan, including standalone solver calls and the internal
solves of `AdamSR` and `MARCH`, the default stays at 256 MiB. Explicit
`MinSR(memory_budget_bytes="auto")` requires a state plan. These budgets
allow larger temporary arrays when needed. They do not preallocate the GPU.

## Lifecycle accounting and stage sizing

- **Storage-deduplicated live peaks.** A numeric `budget_bytes` caps plannable live workspaces without pre-reserving VRAM (`budget_bytes="auto"` derives the cap from live CUDA availability, or 2 GiB on non-CUDA devices). The planner deduplicates tensors by underlying `UntypedStorage`, accounts for first-step lazy optimizer states, and credits fully idle ordinary-pool CUDA allocator segments (excluding private pools, partially occupied segments, and pending frees). Because custom `forward` passes or third-party optimizers can allocate outside planner visibility, monitor `peak_gpu_bytes` and `peak_gpu_reserved_bytes` alongside `memory_report()`.
- **Real-phase Gram halving and segmented random draws.** In single-device Cholesky `MinSR`, derivative chunks size independently of the linear solve; for signed real wavefunctions returning complex logs with phase $0$ or $\pi$, the solver omits imaginary rows whenever phase derivatives are identically zero—halving Gram order without dropping samples. Packed `semistochastic` estimators pre-draw integer CDF levels before splitting oversized batches across smaller windows so trajectories match unsplit runs.
- **Independent neighbor and forward tiles.** Numeric `chunk_size`, `amplitude_cache_bytes` and model-specific workspace limits remain hard caps. Use `tune=False` to disable automatic tile tuning, multi-block exact windows and neighbor CUDA Graphs. On eligible packed runs, `MCState` times two bounded forward tiles on deduplicated configurations and checks numerical equivalence before caching the faster size.
- **Reuse across stochastic draws.** A tuned packed single-state estimator keeps complete proposal blocks together for one deduplicated wavefunction evaluation. It first reserves space for the next block and all event tables needed to join the blocks. The proposal order and generator calls stay fixed. With `memory=None` or `tune=False`, the original event window still applies.
- **Throughput with spare memory.** `MultiState` sizes the stochastic event window first, keeping the proposal stream independent of the value tile. For ordered spatial inference the plain `StateCollection` holds shared inputs and completed outputs while running one head at a time. The planner uses the largest head's activation estimate to admit larger tiles. On SM89 the planner tries multiples of 32,768 rows up to 98,304. If every plain FP64 spatial head can account for its ordered forward, stochastic NES can reach 196,608 rows. After accounting for connection buffers, each GPU uses at most one third of the remaining space to grow that tile. The rest is available for retained events, sorting, inter-rank sharing and determinants. An ordered charge window can feed multiple smaller determinant tiles. Grouped FP64 `SpinAdaptedNNBF` inference can use the available stage workspace when the model has no explicit limit. Inspect `neighbor_chunk_size`, `neighbor_workspace_bytes` and `stage_peaks_bytes` in the memory plan.
- **Model and TDVP integration.** `Transformer` forward tiles account for sequence length and attention buffers while releasing decode KV caches immediately after sampling. `FullSumState` charges retained CSR caches before assembling new operators, and sampled `TDVP` `MinSR` respects `min(solver_budget, remaining_state_workspace)`.

For packed stochastic NES actions on SM89, `neighbor_workspace_bytes`
sets the proposal partition. Once the forward tile is fixed, the planner can
lend `neighbor_extra_bytes` to retaining more sampled neighbors and evaluating
their distinct values. Sorting and evaluation use the same space in sequence.
The extra space stays within the step budget and does not change the draws.
For an ordered window with several orbital sets, indexed LU can process
all rows together when its polar buffers and spin plan fit. If the kernel
declines, gathered matrices still use the smaller bounded tiles.

On SM89, a factored MinSR calculation can use spare workspace before
Gram assembly to differentiate multiple orbital sets together. The same
applies to marginal Born NES after the Hamiltonian action finishes. The
existing backbone batch and spin term limits are kept. An explicit
`SpinAdaptedNNBF(memory_budget_bytes=...)` continues to bound the model.
Each call returns its temporary workspace before the next stage.

### Using additional memory for sampling and local energies

On SM89, a plain `MetropolisSampler` with 257–2,048 chains and a model
declared `cuda_graph_safe = True` can cache the forward pass for proposed
rows. Proposals, random draws and acceptance remain outside the graph.
`MCState` budgets 32 MiB plus four times the estimated forward storage
for the batch, up to one eighth of the remaining workspace. Inspect
`state.memory_report()["sampler_graph"]` for the plan, growth in reserved
memory, captures and replays. A smaller plan can drop the graph. Use
`MemoryPolicy(tune=False)` to disable this proposal cache.

For a large packed single-state evaluation on two SM89 devices, both workers
can share signed logs for repeated spatial occupations. Each keeps its own
edges and RNG. Both must have room for the exchange and no worker can own
more than 9/16 of the rows. The exchange uses at most a quarter of the
decode workspace or, with planning off, a quarter of available headroom.

## Multi-GPU row-sharded and implicit-dual `MinSR`

Across two or more ranks, `MinSR` can shard the sample-space Gram matrix by rows and solve via distributed conjugate gradients:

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

- **Symmetric `reduce_scatter_tensor` assembly.** Both factored-layer (`NNBF` / `SpinAdaptedNNBF`) and dense-derivative paths land each rank's Gram rows directly on the owning GPU via upper-triangular symmetric GEMMs and `reduce_scatter_tensor`. On Ada (SM89) NCCL runs, tile GEMMs overlap asynchronously with `reduce_scatter_tensor` while routing status-rendezvous checks onto a dedicated control stream (Volta SM70 uses synchronous reductions).
- **Zero-allocation GPU CG and preconditioning.** During CG, ranks exchange $O(N_s)$-length vectors while reusing matvec, padded-gather, and preconditioner buffers and batching convergence checks in GPU-resident blocks (eliminating per-iteration host syncs). `preconditioner` supports `"auto"` (default zero-allocation `"jacobi"` diagonal scaling), `"none"`, `"jacobi"`, and `"nystrom"` (low-rank randomized spectral preconditioning for ill-conditioned small-shift kernels when budget permits). Step diagnostics report recomputed primal `solver_residual` and dual `solver_dual_residual`.
- **Automatic three-tier fallback (`gram_storage="auto", solver="auto"`).** Selects replicated Cholesky when small and within budget, switches to row-sharded CG on multi-GPU CUDA once Gram dimension $M \ge 8192$ or replicated storage exceeds budget, and falls back to **implicit dual CG** ($u \mapsto \lambda u + Y(Y^\top u)$ directly on row-sharded derivatives $Y$ with zero $M\times M$ Gram allocation) under tight memory budgets.

---

Run [examples/memory_budget_vmc.py](../examples/memory_budget_vmc.py) on CPU (`python examples/memory_budget_vmc.py`) or across two GPUs under Slurm (`bash tools/run.sbatch 2 examples/memory_budget_vmc.py --device cuda`; set `NQS_ALLOW_VISIBLE_SUBSET=1` when intentionally using a subset of visible GPUs, or run `bash tools/run.sbatch 4 tools/check_env.py --volta-reference --fp64-only` to qualify a 4-GPU Volta node).
