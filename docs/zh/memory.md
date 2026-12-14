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
preconditioner = MinSR(memory_budget_bytes="auto")
```

随时调用 `state.memory_report()`（或向独立 `local_energy` 传入 `cache_info={}`）即可查看规划得到的各项分块与工作区上限。

## 全生命周期记账与分块校准

- **按底层存储去重的阶段峰值核算。** 数值型 `budget_bytes` 约束规划器纳管的活跃工作区峰值，不会预先向 GPU 申请占位显存（`budget_bytes="auto"` 在 CUDA 上按实时可用显存推导，非 CUDA 设备默认以 2 GiB 为基准）。规划器按底层 `UntypedStorage` 去重（共享存储的张量切片只计一次），计入首步惰性创建的优化器状态，并将原生 CUDA 普通池中完全空闲的 segment 纳入下一步可用预算（排除私有池、部分占用段与待释放段）。由于自定义 `forward` 或第三方优化器可能在规划视野外分配显存，请结合 `peak_gpu_bytes` 与 `peak_gpu_reserved_bytes` 监控实际峰值。
- **实相位 Gram 降维与分段随机流一致性。** 单卡复制式 Cholesky `MinSR` 将求导分块与线性求解峰值分开核算；对返回相位为 $0$ 或 $\pi$ 的带符号实波函数，当检查到相位导数恒为零时自动省去虚部行，在不丢弃任何样本的前提下将 Gram 维数减半。位压缩 `semistochastic` 局域能量先一次性抽取整批整数 CDF 随机数再切分小窗口执行，使分块轨迹与不分块严格一致。
- **独立的矩阵行窗口与前向 Tile 校准。** 显式数值 `chunk_size` 与 `amplitude_cache_bytes` 始终作为硬上限生效（设 `tune=False` 可关闭多块合并窗口与邻居 CUDA Graph）。GPU 邻居前向 tile 独立于 Hamiltonian 行窗口定尺寸（`MultiState` 先对位压缩邻居编码去重再按前向 tile 解码；Ada SM89 上分组 `float64` `SpinAdaptedNNBF` 行列式在未设更紧上限时最多可从当前阶段空闲预算借用 4 GiB）。在符合条件的位压缩评估中，`MCState` 会在去重后的真实组态上对两个候选前向 tile 做一次性计时与数值一致性对拍，自动锁定更快尺寸且不改动 sampler 或 optimizer 状态。
- **内置模型与 TDVP 联动。** `Transformer` 前向分块自动计入序列长度与注意力缓冲，并在自回归抽样结束后立即释放解码 KV 缓存；`FullSumState` 在组装新算符前先扣除已缓存 CSR 算符占用，抽样 `TDVP` 的 `MinSR` 则自动服从显式求解器上限与状态剩余工作区的较小者。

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
