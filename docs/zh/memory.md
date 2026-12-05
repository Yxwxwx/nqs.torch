# 显存预算

在 `MCState` 中为采样 VMC 设置每个 rank 的预算。独立计算局域能时，可把同一个 `MemoryPolicy` 传给 `local_energy`。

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

把这三个对象与 PyTorch optimizer 一起交给 `VMC`。`state.memory_report()` 返回最近一次规划的上限。独立调用 `local_energy` 时，可以传入 `cache_info` 字典查看行块、窗口、forward 分块和缓存统计。

数值预算约束规划涵盖的工作区，不会替进程预留显存。`budget_bytes="auto"` 根据 CUDA 当前可用空间留出余量，其他设备从 2 GiB 的规划上限起步。规划按 tensor 的底层 storage 计量，并估算 optimizer 第一次更新时创建的状态。自定义 forward、行生成器和 optimizer 可能分配规划无法估计的工作区，因此还要查看 allocator 和设备实测峰值。

如果一步计算在抽样后耗尽工作区，sampler 和 RNG 可能已经前进。需要重放原抽样序列时，从 checkpoint 恢复。

数值分块和缓存参数仍是上限。`amplitude_cache_bytes=0` 关闭可选的邻居振幅表。Exact 可在一个窗口中对多个有界行块共同去重。随机估计保留原来的抽样块布局，只调整后续确定性求值。资源选择保留调用者的精度、Hamiltonian、样本数和局域能方法。`memory=None` 沿用原有执行路径。`tune=False` 使用单块 exact 窗口，并跳过由预算管理的邻居 CUDA Graph。

对于符合条件的 packed 求值，MCState 可用当前 estimate 中去重后的真实组态测量两个有界 forward tile。它会复用选中的 tile，并报告一次性校准开销。校准不改变 sampler 或 optimizer 的状态。

内置 Transformer 按序列长度和 attention buffer 规划 forward tile。自回归 decode session 在抽样完成后释放 KV cache，后续阶段可以复用这部分显存。在经过验证的 NVIDIA 设备上，大批量 native FP64 Transformer 推理会使用 fused LayerNorm。

## 分布式 MinSR

两张或更多 GPU 可使用按行分片的 Gram 与分布式矩阵向量乘法。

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

Factor 和 dense derivative 路径都能直接构造各 rank 的 Gram 分片。CG 求解时保持分片，只交换线性大小的向量。报告中的 `solver_residual` 是参数空间的 primal residual，`solver_dual_residual` 是加 shift 后样本空间的残差，两者都用求得的解重新计算。当前 sharded 路径采用 CG。两个选项均为 `"auto"` 时，预算容纳得下就用复制 Gram 的 Cholesky，预算紧张时可选 sharded CG。显式指定存储或求解器后，只在用户允许的执行方案内选择。

参见[单文件 VMC 示例](../../examples/memory_budget_vmc.py)和[英文文档](../memory.md)。
