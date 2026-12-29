# Memory budgets

[简体中文](zh/memory.md) · [Documentation](README.md)

On NVIDIA GPUs, `MCState`, `MultiState`, and standalone `local_energy` default to `memory="auto"`: each rank queries free device memory, process allocator limits, and reusable idle segments in PyTorch's native CUDA pool, reserving ~10% headroom while sizing neighbor windows, forward tiles, derivative chunks, and CUDA Graphs to fit without pre-allocating VRAM. Pass `memory=None` to disable planning (CPU leaves planning off by default).

```bash
python examples/memory_budget_vmc.py
torchrun --standalone --nproc-per-node=2 examples/memory_budget_vmc.py
```

```python
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.vqs import MCState

state = MCState(
    sampler, model, n_samples=1024, chunk_size="auto", memory=MemoryPolicy(budget_bytes=8 << 30)
)
estimator = LocalEnergyEstimator(chunk_size="auto", amplitude_cache_bytes="auto")
preconditioner = MinSR()  # automatically inherits remaining solver workspace from state
print(state.memory_report())
```

## Budget inheritance and configuration

| Component | Default / `"auto"` behavior | Explicit override |
| --- | --- | --- |
| `MemoryPolicy(budget_bytes="auto", tune=True)` | Derives per-rank cap from live CUDA availability + idle ordinary-pool segments (or 2 GiB off CUDA). | Pass an integer byte cap (e.g. `4 << 30`) or `tune=False` to disable tile auto-tuning and proposal CUDA Graphs. |
| `LocalEnergyEstimator(chunk_size="auto")` | Uses the `MCState` planned forward tile on tuned GPU runs (4,096 rows when unmanaged). | Pass integer `chunk_size` and `amplitude_cache_bytes` as hard upper bounds. |
| `SR` / `MinSR(memory_budget_bytes=None)` | Inherits the smallest available solver workspace across ranks from a memory-managed `VMC` / `ExcitedVMC` step (256 MiB when standalone or inside `AdamSR` / `MARCH`). | Pass an integer byte cap (e.g. `256 << 20`) to enforce a fixed ceiling, or `"auto"` when paired with a managed state. |
| `MatrixFreeSR(linearization_budget_bytes=128 << 20)` | Reserves up to 128 MiB for reusable derivative products. | With a managed `MCState`, `"auto"` uses the smallest available workspace across ranks. A zero cap disables retention. |

## Reading `state.memory_report()` and stage planning

- **Storage-deduplicated live peaks.** The planner deduplicates tensors by underlying `UntypedStorage`, reserves space for first-step lazy optimizer states, and credits fully idle ordinary-pool CUDA segments without flushing the allocator. After a step, inspect `state.memory_report()["plan"]` for `effective_budget_bytes` and `solver_budget_bytes`. For `MCState`, check `derivative_chunk`. For `MultiState`, check `neighbor_workspace_bytes` and `stage_peaks_bytes` (and monitor `peak_gpu_bytes` / `peak_gpu_reserved_bytes` when custom modules allocate outside planner visibility).
- **Sampler graph memory.** When `sampler_graph` is present, `planned_bytes` is its budget and `charged_bytes` is the amount withheld from other stages. With the native CUDA allocator, `reserved_growth_bytes` includes fixed inputs and private pool segments, counting each shared pool once. Row replay also accounts for any larger increase in device reservations during capture. If a graph exceeds its budget, sampling falls back to eager execution with the same RNG stream.
- **Decoupled proposal, forward, and derivative tiles.** Packed `semistochastic` and multi-state `NES` estimators size random-draw proposal windows independently of deduplicated wavefunction value tiles—preserving exact RNG trajectories across split windows while lending spare stage workspace to retained neighbor deduplication, spatial-occupation grouping, multi-orbital-set factored derivatives, and capture-safe Metropolis proposal CUDA Graphs (`model.cuda_graph_safe = True`).
- **Ordered neighbor replay.** For eligible FP64 `SpinAdaptedNNBF` models on SM89, `MCState` can reuse a CUDA Graph for a full tile of neighbors with repeated spatial occupations. For highly repetitive tiles, the planner reserves space for one, two or four graph sizes and replays the smallest one that holds the distinct occupations. Captures are lazy. A smaller budget releases any set that no longer fits. The report lists the live sizes under `spatial_capacities`. Tiles with too many unique occupations, shorter tails and custom forwards keep the regular path. Check `state.memory_report()["graph"]` for the planned bytes and observed allocator growth. Set `MemoryPolicy(tune=False)` to disable this capture.
- **Real-phase Gram halving.** For signed real wavefunctions returning complex logs with phase $0$ or $\pm\pi$ and zero phase derivatives, single-rank Cholesky `MinSR` omits imaginary rows automatically, halving Gram order without dropping samples.

## Multi-GPU row-sharded and implicit-dual `MinSR`

Across two or more ranks, `MinSR` automatically selects among three memory tiers (`gram_storage="auto", solver="auto"`), or accepts explicit configuration:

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

1. **Replicated Cholesky (`gram_storage="replicated"`):** Default when the $M \times M$ Gram matrix fits comfortably in every rank's solver budget ($M < 8192$).
2. **Row-sharded CG (`gram_storage="sharded", solver="cg"`):** Assembles each rank's Gram shard via upper-triangular symmetric GEMMs and `reduce_scatter_tensor` (overlapped asynchronously on SM89 NCCL), then runs zero-allocation GPU conjugate gradients with `"jacobi"` (default) or randomized `"nystrom"` spectral preconditioning and batched device-side convergence checks.
3. **Zero-Gram implicit-dual CG:** Activated automatically under tight budgets by applying $u \mapsto \lambda u + Y(Y^\top u)$ directly on row-sharded derivatives $Y$ without allocating an $M \times M$ Gram matrix.

---

Related: [Budgeted VMC example](../examples/memory_budget_vmc.py) · [Variational Monte Carlo](vmc.md) · [Wavefunction compute precision](precision.md)
