# 显存预算

[English](../memory.md) · [技术文档](README.md)

在 `MCState` 上传入每个 rank 的 `MemoryPolicy`，可对采样 VMC 各阶段的工作区显存进行统一规划；独立计算 local energy 时，可将同一 `MemoryPolicy` 直接传给 `local_energy`。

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

将 `state`、`estimator`、`preconditioner` 与 PyTorch optimizer 一并传给 `VMC`。调用 `state.memory_report()` 可查看最近一次规划得到的各项上限；独立调用 `local_energy` 时，传入 `cache_info={}` 可查看行块、去重窗口、前向分块上限及缓存命中统计。

## 预算规划机制

数值型 `budget_bytes` 用于约束规划覆盖范围内的活跃工作区上限，不会预先向 GPU 申请保留显存。设 `budget_bytes="auto"` 时，规划器会依据当前 CUDA 可用显存自动推导上限并留出余量；在非 CUDA 设备上，`"auto"` 默认从 2 GiB 的规划上限起步。

规划按张量的底层 storage 去重计数（共享同一底层存储的视图不会被重复计入），同时会估算首次更新时惰性创建的 optimizer 状态。由于自定义 `forward`、自定义矩阵行生成器或第三方 optimizer 可能在规划范围之外分配临时显存，实际运行时仍应结合设备峰值和分配器峰值统计一并观察。

若某一步在完成抽样后因工作区不足而失败，sampler 与 RNG 状态可能已经推进；如需重现原始抽样序列，请从 HDF5 checkpoint 恢复。

## 分块、缓存与前向 Tile 校准

- **显式上限与默认行为。** 数值型 `chunk_size` 与 `amplitude_cache_bytes` 始终作为硬上限生效（设 `amplitude_cache_bytes=0` 可关闭可选的邻居振幅缓存表）。设 `memory=None` 沿用原有的非托管执行路径；设 `tune=False` 时，exact local energy 仅使用单块窗口，并跳过由预算管理的邻居 CUDA Graph。
- **Exact 与随机 local energy。** Exact 路径可将多个有界行块合并到同一去重窗口中求值；随机估计器则保持原有的随机抽样块布局，仅调整后续确定性求值的分块。所有资源规划均不改变用户指定的计算精度、Hamiltonian、样本数及 local energy 方法。
- **前向 Tile 校准。** 在符合条件的位压缩求值中，`MCState` 可利用当前估计中去重后的真实组态，对两个有界前向 tile 尺寸做一次对比计时与数值一致性校验，随后复用更快的 tile 并报告一次性校准耗时，全程不改变 sampler 或 optimizer 状态。
- **内置 `Transformer` 规划。** 前向 tile 尺寸会结合序列长度与注意力缓冲区计算；自回归解码会话在抽样结束后立即释放 KV cache，供后续阶段复用显存。在受支持的 NVIDIA 设备上，大批量原生 `float64` Transformer 推理会自动启用融合 LayerNorm。

## 分布式行分片 MinSR

在两张及以上 GPU 上，`MinSR` 支持按行分片存储样本空间 Gram 矩阵，并通过分布式共轭梯度（CG）求解：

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

精确因子路径与稠密导数路径均可直接在各 rank 上组装所属的 Gram 行分片。CG 迭代期间，Gram 矩阵保持分片，rank 间交换 $O(N_s)$ 长度的向量。Gram 的维数取决于各 rank 合并重复组态后剩余的导数行。实参数的复数 log wavefunction 将每个保留组态展开成实部和虚部两行，因此 Gram 维数可能不同于 `MCState(n_samples=...)` 中的全局原始抽样次数。诊断信息给出参数空间的 `solver_residual` 和加 shift 后样本空间的 `solver_dual_residual`，分别用对应线性系统重新计算。

当前版本中，行分片 Gram 仅配合 CG 使用。将 `gram_storage` 与 `solver` 均设为 `"auto"` 时，预算充足会优先选用复制 Gram 的 Cholesky 分解，预算紧张时则可自动切换为分片 CG；显式指定存储或求解器会将规划限制在指定方案内。

比较分片 CG 和复制式 Cholesky 时，使用相同的全局样本数和精度。分片降低每 rank 的 Gram 存储，但每次 CG 迭代需要交换向量。两种方案均满足预算时，可以用预热后的完整 step 时间选择。

在使用 NCCL 的 NVIDIA SM70 和 SM89 上，FP64 分片 CG 会在一次求解中自动复用矩阵向量乘法和带 padding 的 gather 缓冲区。

---

在 CPU 上运行[单文件显存预算 VMC 示例](../../examples/memory_budget_vmc.py)可用 `python examples/memory_budget_vmc.py`。在已分配两张 GPU 的 Slurm 作业中可用 `bash tools/run.sbatch 2 examples/memory_budget_vmc.py --device cuda`。

启动脚本的第一个参数指定活跃 rank 数。优先让 Slurm job step 只暴露对应数量的已分配 GPU。若一个四卡 allocation 始终暴露四张卡，`NQS_ALLOW_VISIBLE_SUBSET=1 bash tools/run.sbatch 3 examples/memory_budget_vmc.py --device cuda` 可使用其中三张。启动脚本会分别报告已分配 GPU 数、可见 GPU 数和活跃 rank 数。

在已分配的四卡 V100 作业内，用 `bash tools/run.sbatch 4 tools/check_env.py --volta-reference --fp64-only` 检查锁定环境和 FP64、复数及整数运算。
