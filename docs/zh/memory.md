# 显存预算

[English](../memory.md) · [技术文档](README.md)

在 NVIDIA GPU 上，`MCState`、`MultiState` 与独立 `local_energy` 默认启用 `memory="auto"`：每个 rank 自动查询当前设备可用显存、进程分配器上限以及 PyTorch 原生 CUDA 内存池中的空闲可复用分段，预留约 10% 余量，并据此自动规划邻居窗口、前向分块、导数分块与 CUDA Graph 大小而绝不预先占满显存。传入 `memory=None` 可关闭显存规划（CPU 上默认关闭）。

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
preconditioner = MinSR()  # 自动继承 state 剩余的求解器工作区预算
print(state.memory_report())
```

## 预算继承与配置规则

| 组件 | 默认 / `"auto"` 行为 | 显式覆盖方式 |
| --- | --- | --- |
| `MemoryPolicy(budget_bytes="auto", tune=True)` | 由当前 CUDA 可用显存 + 普通池空闲段推导单卡上限（非 CUDA 设备取 2 GiB）。 | 传入整数字节上限（如 `4 << 30`），或设 `tune=False` 关闭自动分块调优与提案 CUDA Graph。 |
| `LocalEnergyEstimator(chunk_size="auto")` | 在已调优的 GPU `MCState` 上复用其规划的前向分块（未托管时保持 4,096 行默认上限）。 | 传入整数 `chunk_size` 与 `amplitude_cache_bytes` 作为硬上限。 |
| `SR` / `MinSR(memory_budget_bytes=None)` | 从托管的 `VMC` / `ExcitedVMC` 步骤自动继承跨 rank 最小可用求解器工作区（独立调用或 `AdamSR` / `MARCH` 内部默认 256 MiB）。 | 传入整数字节数（如 `256 << 20`）设定固定上限，或在托管态下显式传 `"auto"`。 |
| `MatrixFreeSR(linearization_budget_bytes=128 << 20)` | 默认最多保留 128 MiB 的导数中间结果。 | 在开启显存规划的 `MCState` 中，`"auto"` 使用各 rank 可用工作区的最小值。设为 0 可关闭保留。 |

## 解读 `state.memory_report()` 与分阶段规划

- **按底层存储去重的活跃峰值核算。** 规划器按 `UntypedStorage` 去重共享张量、预留首步惰性优化器状态，并计入普通 CUDA 池中完全空闲的分段（不清空分配器）。完成一步后，可通过 `state.memory_report()["plan"]` 查看 `effective_budget_bytes` 和 `solver_budget_bytes`。`MCState` 还提供 `derivative_chunk`，`MultiState` 还提供 `neighbor_workspace_bytes` 和 `stage_peaks_bytes`（自定义模块若存在规划器视野外的分配，请同时关注 `peak_gpu_bytes` 与 `peak_gpu_reserved_bytes`）。
- **采样图显存。** 若报告中有 `sampler_graph`，`planned_bytes` 表示预算上限，`charged_bytes` 表示其他阶段暂时不能使用的额度。在原生 CUDA 分配器上，`reserved_growth_bytes` 计入固定输入和私有池的显存，共享池只计一次。逐行回放还会取该数值与捕获期间设备预留显存增量中的较大者。图超出预算时，采样回到常规执行路径，沿用同一随机数流。
- **解耦的提案窗口、前向分块与导数分块。** 位压缩 `semistochastic` 与多态 `NES` 将随机抽样提案窗口与去重波函数求值分块解耦——跨窗口拆分时严格保持相同的随机数轨迹，并将富余阶段显存按需借给保留邻居去重、空间占据分组、多轨道组因子化求导以及捕获安全的 Metropolis 提案 CUDA Graph（`model.cuda_graph_safe = True`）。
- **有序邻居重放。** 在 SM89 上，符合条件的 FP64 `SpinAdaptedNNBF` 可以通过 `MCState` 复用 CUDA Graph，处理空间占据重复的完整邻居分块。规划器按预算预留一档、两档或四档容量，按需捕获，并选取能容纳当前独立空间占据的最小一档。若缩减预算后已有的图超出上限，将释放整组图。报告中的 `spatial_capacities` 列出已捕获的容量。独立占据过多的分块、末尾不足一块的行和自定义前向仍按原路径求值。通过 `state.memory_report()["graph"]` 可查看计划字节数和显存池实际增量。设置 `MemoryPolicy(tune=False)` 可关闭该捕获。
- **实符号波函数 Gram 减半。** 对返回相位为 $0$ 或 $\pm\pi$ 的复对数且相位导数恒为零的带符号实波函数，单卡 Cholesky `MinSR` 自动省略虚部方程，在不丢弃任何样本的前提下将 Gram 阶数减半。

## 多 GPU 行分片与隐式对偶 `MinSR`

在两张及以上 GPU 并行时，`MinSR` 在三档显存策略间自动选择（`gram_storage="auto", solver="auto"`），亦支持显式指定：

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

1. **复制 Cholesky（`gram_storage="replicated"`）：** 当 $M \times M$ Gram 矩阵可轻松放入各卡求解器预算（$M < 8192$）时默认采用。
2. **行分片共轭梯度（`gram_storage="sharded", solver="cg"`）：** 通过上三角对称 GEMM 与 `reduce_scatter_tensor`（SM89 NCCL 下异步重叠计算与通信）直接将各行分片落到所属 GPU，随后以零额外分配的 GPU CG 配合 `"jacobi"`（默认）或随机化 `"nystrom"` 谱预条件与设备端分块收敛检测求解。
3. **零 Gram 隐式对偶 CG：** 在极紧显存预算下自动启用，直接在行分片导数 $Y$ 上计算算子积 $u \mapsto \lambda u + Y(Y^\top u)$，无需分配 $M \times M$ Gram 矩阵。

---

相关文档：[显存预算 VMC 示例](../../examples/memory_budget_vmc.py) · [Variational Monte Carlo](vmc.md) · [波函数计算精度](precision.md)
