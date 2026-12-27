# 显存预算

[English](../memory.md) · [技术文档](README.md)

在 NVIDIA GPU 上，`MCState`、`MultiState` 与独立 `local_energy` 默认启用 `memory="auto"`：每个 rank 综合当前空闲显存、进程分配上限以及 PyTorch 原生 CUDA 分配池中可复用的完整空闲段（预留约 10% 余量），自动规划去重窗口、邻居前向分块、求导分块与 CUDA Graph 缓存。小规模任务仅按实际需求分配空间；传入 `memory=None` 可关闭显存规划（CPU 默认关闭）。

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

随时调用 `state.memory_report()`（或向独立 `local_energy` 传入 `cache_info={}`）即可查看规划得到的各项分块与工作区上限。

进程显存上限降到已有 CUDA 缓存池大小以下时，空闲段先抵扣超出的部分。
下一次规划只使用抵扣后的可用空间。规划器不会清空缓存池或改动调用者设置的分配器上限。

省略 `LocalEnergyEstimator.chunk_size` 时，NVIDIA 上启用自动分块和调优的
`MCState` 可在保持 4,096 行提议窗口的前提下扩大前向分块。
显式指定 `chunk_size=4096` 会同时限制前向分块。独立估计器和未开启规划的状态
沿用 4,096 行默认值。

省略 `memory_budget_bytes` 或传入 `None` 时，`SR` 和 `MinSR` 默认继承
VMC 或激发态训练当前步骤的求解工作区预算。多卡共同采用最小可用值。
显式数字始终为上限，可设置 `memory_budget_bytes=256 << 20` 保留原来的上限。
没有状态规划时，独立调用求解器以及 `AdamSR` 和 `MARCH` 内部求解的默认值仍为
256 MiB。显式指定 `MinSR(memory_budget_bytes="auto")` 要求状态开启显存规划。
预算决定可用工作区的大小，实际分配量取决于本步所需的临时张量。

## 全生命周期记账与分块校准

- **按底层存储去重的阶段峰值核算。** 数值型 `budget_bytes` 约束规划器纳管的活跃工作区峰值，不会预先向 GPU 申请占位显存（`budget_bytes="auto"` 在 CUDA 上按实时可用显存推导，非 CUDA 设备默认以 2 GiB 为基准）。规划器按底层 `UntypedStorage` 去重（共享存储的张量切片只计一次），计入首步惰性创建的优化器状态，并将原生 CUDA 普通池中完全空闲的 segment 纳入下一步可用预算（排除私有池、部分占用段与待释放段）。由于自定义 `forward` 或第三方优化器可能在规划视野外分配显存，请结合 `peak_gpu_bytes` 与 `peak_gpu_reserved_bytes` 监控实际峰值。
- **实相位 Gram 降维与分段随机流一致性。** 单卡复制式 Cholesky `MinSR` 将求导分块与线性求解峰值分开核算；对返回相位为 $0$ 或 $\pi$ 的带符号实波函数，当检查到相位导数恒为零时自动省去虚部行，在不丢弃任何样本的前提下将 Gram 维数减半。位压缩 `semistochastic` 局域能量先一次性抽取整批整数 CDF 随机数再切分小窗口执行，使分块轨迹与不分块严格一致。
- **独立规划邻居与前向分块。** 显式设置的 `chunk_size`、`amplitude_cache_bytes` 和模型工作区上限始终有效。`tune=False` 可关闭自动分块调优、多块合并窗口和邻居 CUDA Graph。对于符合条件的位压缩求值，`MCState` 在去重后的组态上对两种分块计时，检查数值一致后缓存更快的尺寸。
- **复用随机提议块之间的重复构型。** 自动调优的单态估计器先预留下一批提议和拼接时新旧事件表的空间，再按剩余预算合并紧凑编码的事件块，对邻居构型去重求值。提议顺序和随机数生成器的调用保持不变。使用 `memory=None` 或 `tune=False` 时保留原事件窗口。
- **利用空闲显存提高吞吐。** `MultiState` 先确定随机事件窗口，让抽样序列独立于求值分块。按空间占据排序推理时，普通 `StateCollection` 保留共享输入和已经算出的各列，逐个执行其余头。规划器按激活存储最大的头估算峰值。SM89 上以 32,768 行为一档，常规上限为 98,304 行。若普通 FP64 空间网络的所有头都能给出有序前向存储估计，随机 NES 最多合并 196,608 行。扣除连接缓冲后，每张卡至多把剩余空间的三分之一用于扩大前向分块，为事件保留、排序、跨卡共享和行列式计算留下足够空间。多个较小的行列式分块可复用同一批空间占据编码。未显式限制模型时，分组 FP64 `SpinAdaptedNNBF` 推理可使用该阶段的可用工作区。规划结果见 `neighbor_chunk_size`、`neighbor_workspace_bytes` 和 `stage_peaks_bytes`。
- **内置模型与 TDVP 联动。** `Transformer` 前向分块自动计入序列长度与注意力缓冲，并在自回归抽样结束后立即释放解码 KV 缓存；`FullSumState` 在组装新算符前先扣除已缓存 CSR 算符占用，抽样 `TDVP` 的 `MinSR` 则自动服从显式求解器上限与状态剩余工作区的较小者。

SM89 上，NES 的紧凑随机算符作用按 `neighbor_workspace_bytes` 划分提议批次。
前向分块确定后，规划器可以再借出 `neighbor_extra_bytes`，合并更多已抽样的邻居并对
不同构型求值。排序和求值先后使用同一片空间。这部分容量计入整步预算，不改变抽样。
多组轨道的有序窗口只要能容纳极坐标中间量和自旋展开，就可尝试用索引 LU
一次处理全部行。若内核不适用，仍按较小的分块收集矩阵。

SM89 上，MinSR 在组装 Gram 矩阵前可把空闲工作区借给仿射因子计算，
合并多组轨道的反向传播。边缘化 Born NES 也可在哈密顿量作用结束后复用这部分空间。
主干网络批次、自旋项分块和显式的 `SpinAdaptedNNBF(memory_budget_bytes=...)`
上限保持不变。临时工作区仅在本次因子计算中生效。

### 让采样和局域能量利用额外显存

在 SM89 上，使用普通 `MetropolisSampler`、257 至 2,048 条链且模型声明
`cuda_graph_safe = True` 时，可缓存候选组态的前向计算图。提议、随机数和接受判定
仍在图外执行。`MCState` 为此预留 32 MiB 加上整批前向存储估计的四倍，
上限为剩余工作区的八分之一。`state.memory_report()["sampler_graph"]` 提供
预算、保留显存增量、捕获和重放次数。下次规划时空间不足会释放图。
`MemoryPolicy(tune=False)` 可关闭此项优化。

两张 SM89 上的大批量位压缩单态求值可以共享相同空间占据对应的带符号对数振幅。
各卡保留本地边和随机流。两侧都要有充足空间，且每卡接收行数至多为总量的 9/16。
交换最多可使用解码工作区的四分之一，关闭规划时则为可用余量的四分之一。

## 多 GPU 行分片与隐式对偶 `MinSR`

在两张及以上 GPU 上，`MinSR` 支持将样本空间 Gram 矩阵按行分片存储，并通过分布式共轭梯度（CG）求解：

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

- **上三角对称 GEMM 与 `reduce_scatter_tensor` 组装。** 层激活因子路径（`NNBF` / `SpinAdaptedNNBF`）与稠密导数路径均利用对称性仅计算上三角块，并通过 `reduce_scatter_tensor` 将归约结果直接落盘至所属 rank；在 Ada（SM89）NCCL 运行时进一步将块 GEMM 与异步 `reduce_scatter_tensor` 流水重叠，同时将失败状态协调检查分流至独立控制 CUDA 流（Volta SM70 采用经验证的同步归约路径）。
- **零额外分配 GPU CG 与谱预条件。** CG 迭代期间各 rank 仅交换 $O(N_s)$ 向量，复用矩阵–向量乘、对齐 gather 与预条件缓冲区，并以 GPU 驻留分块收敛检查消除每步标量主机同步。`preconditioner` 支持 `"auto"`（默认零额外分配的 `"jacobi"` 对角预条件）、`"none"`、`"jacobi"` 与 `"nystrom"`（预算允许时构建低秩随机谱预条件，显著加速极小正则下的病态核矩阵收敛）。步诊断同时报告重算后的参数空间 `solver_residual` 与样本对偶空间 `solver_dual_residual`。
- **三档自适应回退（`gram_storage="auto", solver="auto"`）。** 小规模且预算充裕时选用复制式 Cholesky；多卡 CUDA 在 Gram 维数 $M \ge 8192$ 或复制式超预算时自动切至行分片 CG；若连分片 Gram 仍超出预算，则自动回退至**隐式对偶 CG**（直接在行分片导数 $Y$ 上计算 $u \mapsto \lambda u + Y(Y^\top u)$，完全免除 $M\times M$ 矩阵分配）。

---

可在 CPU 上运行 `python examples/memory_budget_vmc.py`（[examples/memory_budget_vmc.py](../../examples/memory_budget_vmc.py)），或在双卡 Slurm 分配中执行 `bash tools/run.sbatch 2 examples/memory_budget_vmc.py --device cuda`（有意使用可见显卡子集时设 `NQS_ALLOW_VISIBLE_SUBSET=1`；四卡 V100 环境资格校验可执行 `bash tools/run.sbatch 4 tools/check_env.py --volta-reference --fp64-only`）。
