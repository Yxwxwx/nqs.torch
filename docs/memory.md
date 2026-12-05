# Memory budgets

Set a per-rank planning budget on `MCState` for sampled VMC. For independent energy evaluation, pass the same policy to `local_energy`.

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

Pass these three objects and your PyTorch optimizer to `VMC`. Inspect the most recent limits with `state.memory_report()`. For standalone `local_energy`, supply a dictionary as `cache_info` to observe the row, window and forward limits and cache activity.

A numeric budget is an upper limit on the workspaces covered by the plan. It does not reserve GPU memory. `budget_bytes="auto"` uses current CUDA availability with headroom for other allocations. On other devices it starts from a 2 GiB planning limit. The plan counts backing tensor storage and estimates new optimizer state, so slices sharing storage do not each consume the size of their backing tensor. A custom forward, provider, or optimizer can allocate substantial workspace outside the plan. Treat device and allocator peaks as measurements in addition to the plan's estimates.

If a step runs out of workspace after drawing samples, the sampler and RNG may already have advanced. Resume from a checkpoint to replay the original sample stream.

Numeric chunk and cache arguments remain upper limits. `amplitude_cache_bytes=0` disables the optional table of neighbor amplitudes. The exact evaluator can hold several bounded row blocks together for deduplication. Stochastic proposal blocks keep their random-draw layout and only adjust the subsequent deterministic evaluation. These choices preserve the selected precision and do not change the Hamiltonian, sample counts or local-energy method. `memory=None` uses the existing unmanaged path. `tune=False` uses single-block exact windows and skips the optional managed neighbor CUDA Graph.

For eligible packed evaluations, MCState can time two bounded forward tiles on deduplicated configurations from the current estimate. It reuses the selected tile and reports the one-time calibration cost. Calibration leaves the sampler and optimizer state untouched.

The built-in Transformer accounts for sequence length and attention buffers when sizing forward tiles. Its autoregressive decode session releases the key/value cache after sampling, so the next stage can use that space. On supported NVIDIA devices, large native FP64 Transformer forwards use fused LayerNorm during inference.

## Distributed MinSR

With two or more ranks, request row-sharded Gram storage and a sharded matrix-vector solve:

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

Both exact factor and dense-derivative routes can form Gram blocks directly on their owners. CG keeps the Gram distributed and exchanges linear-size vectors. The reported `solver_residual` is the parameter-space primal residual, and `solver_dual_residual` is the residual of the shifted sample-space system. Both are recomputed from the solution. A sharded Gram requires CG in this release. You can also set each selector to `"auto"` to allow alternatives along that axis. With both set to `"auto"`, MinSR uses replicated Cholesky when the estimated work fits and can select sharded CG when it does not. Explicit storage and solver choices constrain that decision.

See [the standalone VMC example](../examples/memory_budget_vmc.py) and [the Chinese guide](zh/memory.md).
