# 显存预算

[English](../memory.md) · [技术文档](README.md)

NVIDIA GPU 上的 `MCState`、`MultiState` 和独立 `local_energy` 默认使用 `memory="auto"`。每个 rank 根据空闲显存、进程分配上限与可复用的空闲段计算预算，为新增分配留出约 10% 余量。可用空间允许时，框架可扩大邻居批次、复用计算或保留 CUDA Graph。小任务只分配实际需要的空间。显式传入 `memory=None` 可关闭规划。CPU 默认不启用。

```python
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.memory import MemoryPolicy
from nqs_torch.optimizer import MinSR
from nqs_torch.vqs import MCState

state = MCState(
    sampler, model, n_samples=1024, chunk_size="auto", memory=MemoryPolicy(budget_bytes=8 << 30)
)
estimator = LocalEnergyEstimator(chunk_size="auto", amplitude_cache_bytes="auto")
preconditioner = MinSR(memory_budget_bytes="auto")
```

将 `state`、`estimator`、`preconditioner` 与 PyTorch optimizer 一并传给 `VMC`。调用 `state.memory_report()` 可查看最近一次规划得到的各项上限；独立调用 `local_energy` 时，传入 `cache_info={}` 可查看行块、去重窗口、前向分块上限及缓存命中统计。

## 预算规划机制

数值型 `budget_bytes` 用于约束规划覆盖范围内的活跃工作区上限，不会预先向 GPU 申请保留显存。设 `budget_bytes="auto"` 时，规划器会依据当前 CUDA 可用显存自动推导上限并留出余量；在非 CUDA 设备上，`"auto"` 默认从 2 GiB 的规划上限起步。

规划按张量的底层 storage 去重计数（共享同一底层存储的视图不会被重复计入），同时会估算首次更新时惰性创建的 optimizer 状态。由于自定义 `forward`、自定义矩阵行生成器或第三方 optimizer 可能在规划范围之外分配临时显存，实际运行时仍应结合设备峰值和分配器峰值统计一并观察。

使用 PyTorch 原生 CUDA allocator 时，`MCState` 和 `MultiState` 会将普通池中完全空闲的 segment 计入下一步可用空间，排除私有池、部分占用和仍在等待释放的 segment。显式预算上限始终生效。

单卡 dense MinSR 使用 replicated Cholesky 时，导数分块和求解分别计算峰值。预检预算仍需容纳完整加权设计矩阵和样本 Gram 矩阵。带符号的实波函数可以返回相位为 0 或 π 的复数 log ψ。大批量计算时，求解器会检查相位导数，仅在所有元素严格为零时省去对应行。这样可以将 Gram 矩阵阶数减半，同时保留全部样本。

位压缩 semistochastic local energy 可先生成原批次的随机数，再分块处理，保持抽样结果一致。工作区至少要能容纳这批随机数和一行计算。

若某一步在完成抽样后因工作区不足而失败，sampler 与 RNG 状态可能已经推进。如需重现原始抽样序列，请从 HDF5 checkpoint 恢复。

## 分块、缓存与前向 Tile 校准

- **显式上限与默认行为。** 数值型 `chunk_size` 与 `amplitude_cache_bytes` 始终作为硬上限生效（设 `amplitude_cache_bytes=0` 可关闭可选的邻居振幅缓存表）。设 `memory=None` 沿用原有的非托管执行路径；设 `tune=False` 时，exact local energy 仅使用单块窗口，并跳过由预算管理的邻居 CUDA Graph。
- **行窗口。** Exact 路径对多个有界行块合并去重。位压缩分子随机估计器先逐行抽样，再跨行块共享确定性的邻居求值。更换后端或抽样分块尺寸可能改变同一种子产生的样本。重放需使用相同的后端、资源设置及 generator 状态。
- **GPU 推理工作区。** 自动 forward tile 根据当前阶段的可用预算独立于 Hamiltonian row tile 定大小。多态算符先对 CUDA 压缩行的编码去重，再逐个 forward tile 解码。Ada 上的分组 FP64 spin-adapted determinant 最多可借用 4 GiB 当前阶段工作区，用户显式设置的 determinant 预算仍生效。用 `MultiState.memory_report()` 查看 `neighbor_chunk_size` 和 `neighbor_workspace_bytes`。
- **前向 Tile 校准。** 在符合条件的位压缩求值中，`MCState` 可利用当前估计中去重后的真实组态，对两个有界前向 tile 尺寸做一次对比计时与数值一致性校验，随后复用更快的 tile 并报告一次性校准耗时，全程不改变 sampler 或 optimizer 状态。
- **内置 `Transformer` 规划。** 前向 tile 尺寸会结合序列长度与注意力缓冲区计算；自回归解码会话在抽样结束后立即释放 KV cache，供后续阶段复用显存。在受支持的 NVIDIA 设备上，大批量原生 `float64` Transformer 推理会自动启用融合 LayerNorm。
- **Full-sum 和 TDVP。** 组装新 CSR 算符前计入仍缓存的算符。采样 TDVP 的 MinSR 同时受显式 solver 上限和 state 剩余工作区约束。solver 预算设为 `"auto"` 时继承 state 剩余工作区。

## 分布式行分片 MinSR

在两张及以上 GPU 上，`MinSR` 支持按行分片存储样本空间 Gram 矩阵，并通过分布式共轭梯度（CG）求解：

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

精确因子路径与稠密导数路径均可直接在各 rank 上组装所属的 Gram 行分片。在多卡 CUDA 运行时，Gram 构造利用对称性（仅计算上三角块并镜像下三角）、采用 `reduce_scatter_tensor` 将归约结果直接落盘到目标 rank；在已验证的 Ada（SM89）NCCL 环境下，进一步将块 GEMM 与异步 `reduce_scatter_tensor` 重叠流水执行，并把已知状态的失败协调检查分流至独立的控制 CUDA 流。精确因子 NTK 路径还会在显存预算内自动打包多个兼容因子项，并支持任意非整除的输出宽度。

CG 迭代期间，Gram 矩阵保持分片，rank 间交换 $O(N_s)$ 长度的向量。Gram 的维数取决于各 rank 合并重复组态后剩余的导数行。实参数的复数 log wavefunction 将每个保留组态展开成实部和虚部两行，因此 Gram 维数可能不同于 `MCState(n_samples=...)` 中的全局原始抽样次数。诊断信息给出参数空间的 `solver_residual` 和加 shift 后样本空间的 `solver_dual_residual`，分别用对应线性系统重新计算。

在 CUDA 上，分布式 CG 会在一次求解内复用矩阵向量乘、带 padding 的 gather 缓冲区和预条件缓冲区，以 GPU 驻留的分块收敛检查消除每步迭代的标量 host 同步（同时保持共轭性并在除零分解时自动回滚），并支持 `preconditioner="auto" | "none" | "jacobi" | "nystrom"`。`"auto"` 默认启用零额外分配的对角（`"jacobi"`）预条件以适配带非均匀权重的合并 MC 样本；在极小 shift 或谱衰减剧烈的病态核矩阵上，可在预算允许时显式选用低秩随机谱预条件 `"nystrom"`。

当前版本中，行分片 Gram 仅配合 CG 使用。将 `gram_storage` 与 `solver` 均设为 `"auto"` 时，小规模且预算充足会优先选用复制式 Cholesky；在多卡 CUDA 上，当 Gram 维数达到 $M \ge 8192$ 或复制式工作区超出预算时，规划器会自动切换为行分片 CG；若连行分片 Gram 仍超出当前预算，则进一步回退至隐式对偶 CG（直接在行分片导数 $Y$ 上执行 $u \mapsto \lambda u + Y(Y^T u)$，完全不分配 $M \times M$ 矩阵）。显式指定存储或求解器会将规划限制在指定方案内。

比较分片 CG 和复制式 Cholesky 时，使用相同的全局样本数和精度。分片降低每 rank 的 Gram 存储并把构造与矩阵向量乘分摊到多卡，但每次 CG 迭代需要交换 $O(N_s)$ 向量。两种方案均满足预算时，可以用预热后的完整 step 时间选择。异步 Gram 归约重叠（`use_gram_overlap`）在 Ada（SM89）上启用，Volta（SM70）继续使用已验证的同步归约路径。

---

在 CPU 上运行[单文件显存预算 VMC 示例](../../examples/memory_budget_vmc.py)可用 `python examples/memory_budget_vmc.py`。在已分配两张 GPU 的 Slurm 作业中可用 `bash tools/run.sbatch 2 examples/memory_budget_vmc.py --device cuda`。

启动脚本的第一个参数指定活跃 rank 数。优先让 Slurm job step 只暴露对应数量的已分配 GPU。若一个四卡 allocation 始终暴露四张卡，`NQS_ALLOW_VISIBLE_SUBSET=1 bash tools/run.sbatch 3 examples/memory_budget_vmc.py --device cuda` 可使用其中三张。启动脚本会分别报告已分配 GPU 数、可见 GPU 数和活跃 rank 数。

在已分配的四卡 V100 作业内，用 `bash tools/run.sbatch 4 tools/check_env.py --volta-reference --fp64-only` 检查锁定环境和 FP64、复数及整数运算。
