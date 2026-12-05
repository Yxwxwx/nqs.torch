# Memory budgets

[简体中文](zh/memory.md) · [Documentation](README.md)

Attach a per-rank `MemoryPolicy` to `MCState` to bound workspace memory across sampled VMC stages. For standalone local-energy evaluation, pass the same policy directly to `local_energy`.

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

If a step exhausts workspace after drawing configurations, the sampler and RNG streams may already have advanced; resume from an HDF5 checkpoint if you need to replay the exact sample stream.

## Chunking, caching, and tile calibration

- **Explicit caps and defaults.** Numeric `chunk_size` and `amplitude_cache_bytes` values remain hard upper bounds (`amplitude_cache_bytes=0` disables the optional neighbor amplitude table). Passing `memory=None` keeps the existing unmanaged execution path. Setting `tune=False` restricts exact local energy to single-block windows and disables the budget-managed neighbor CUDA Graph.
- **Exact vs. stochastic local energy.** Exact evaluation can group several bounded row blocks into one shared deduplication window. Stochastic estimators keep their original random-draw block layout and adjust only the subsequent deterministic evaluation. Planning never alters your chosen precision, Hamiltonian, sample count, or local-energy method.
- **Forward-tile calibration.** On eligible packed evaluations, `MCState` can benchmark two bounded forward tile sizes on deduplicated configurations from the current estimate, verify numerical agreement, reuse the faster tile, and report the one-time calibration time—without mutating sampler or optimizer state.
- **Built-in `Transformer` accounting.** Forward-tile sizing accounts for sequence length and attention buffers. Autoregressive decode sessions release their KV cache as soon as sampling completes so later stages can reuse that memory. On supported NVIDIA GPUs, large native `float64` Transformer inference runs with fused LayerNorm.

## Row-sharded distributed MinSR

With two or more ranks, `MinSR` can distribute the sample-space Gram matrix by rows and solve it with matrix-free distributed conjugate gradients:

```python
preconditioner = MinSR(
    diag_shift=0.05,
    memory_budget_bytes="auto",
    gram_storage="sharded",
    solver="cg",
    tolerance=1e-8,
    max_steps=200,
)
```

Both exact factorized and dense-derivative paths assemble each rank's Gram rows directly on the owning rank. During CG, the Gram matrix stays sharded and ranks exchange only vectors of length $O(N_s)$. Step diagnostics report both `solver_residual` (the parameter-space primal residual) and `solver_dual_residual` (the shifted sample-space residual), each independently recomputed from the returned direction.

In this release, a sharded Gram matrix always uses CG. Leaving `gram_storage="auto"` and `solver="auto"` allows `MinSR` to select replicated Cholesky when the estimated workspace fits the budget and switch to sharded CG when memory is tight; setting either option explicitly constrains the planner to your choice.

---

Example: [Standalone memory-budget VMC](../examples/memory_budget_vmc.py)
