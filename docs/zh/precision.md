# 波函数计算精度

[English](../precision.md) · [技术文档](README.md)

`MCState`、`evaluate` 与 `precision_scope` 默认严格保持模型原始数据类型（以 `torch.float64` 创建模型即全程运行于 `float64` / `complex128` 参考精度）。仅在显式指定 `precision="mixed"` 或自定义 `PrecisionPolicy` 时才降低神经网络层精度；在 RTX 4090 D 上，符合条件的 `float64` `NNBF` 轨道投影还可启用带逐组态误差上界的 INT8 Tensor Core 乘加与 `float64` 重建（传入 `precision="reference"` 可在任何场景强制使用纯原生算术）。

```python
from nqs_torch.vqs import MCState

state = MCState(sampler, model, precision="mixed")
print(state.precision_report())
```

完整的“混合精度预训练 $\to$ `float64` 无缝精修 $\to$ 独立参考测量”流程见 [examples/mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py)。

## 按计算区域与角色划分的精度边界

`PrecisionPolicy` 同时按**计算区域**（模块路径或代数阶段）和**计算角色**（抽样与局域能量前向对应的 `"value"`，以及梯度重放对应的 `"derivative"`）独立指定精度——让神经网络主干享受低精度吞吐，同时确保量子力学核心归约严格保持 `float64` / `complex128`：

| 计算区域 | 生效算术精度 |
| --- | --- |
| 符合资格的仿射网络层 | mixed 策略下默认 `float32`（SM80/SM89 显式开启 `float16` value 时采用 `float32` GEMM 累加） |
| 非线性激活与层归一化 | `float32` 或模型原精度（Volta 融合 LayerNorm 以 `float64` 计算并直写下一层所需 dtype） |
| `Transformer` 注意力、KV 缓存、对称掩码与 $\log P$ | 整数/布尔掩码 + `float64` 条件概率 + 模型原精度注意力 |
| 波函数相位、Slater 矩阵、行列式与自旋适配组装 | 模型原精度（轨道投影在组装行列式前先提升回原精度） |
| 局域能量比值、权重、力向量、QGT、线性求解与主参数 | 严格保持 `float64` / `complex128` 及主参数（master parameters）原始精度 |

抽样、中心态与连通邻居始终共享同一生效 `"value"` 策略。 V100（SM70）支持显式指定全连接层 FP32。FP16 请求仍由 `on_unsupported` 控制。对 `MultiState` 设置 `value_dtype=torch.float32` 可在采样及原始算符作用时降低适用全连接层的计算精度。导数、Gram 求解及 Ritz 代数维持原精度。该选择改变数值采样目标。使用 `state.precision_report()` 检查实际区域，默认保留模型精度。

- **普通 `nn.Module` 与内置模型的自动准入。** 只要静态追踪得到跨 train/grad/`inference_mode`/`autocast` 一致的无状态实数计算图，普通 `nn.Module` 即可自动以 `float32` 运行仿射层。内置 `NNBF` 与 `SpinAdaptedNNBF` 将空间/回流仿射层降为 `float32`；`Transformer` 仅将前馈扩展层降为 `float32`，注意力、残差与输出 logits 保持 `float64`（有界 CUDA 批次的梯度重放以 `float64` 本地归约重复 token 与相位梯度，避免参数表原子写冲突）。

## FP64 占据空间轨道

在 SM89 上，`SpinAdaptedNNBF(execution="auto")` 可以用整数 Tensor Core
计算占据空间轨道的最后一层仿射映射。适用范围为普通 FP64 顺序网络的无梯度求值，
隐藏层至少 1,024 行（捕获提议轨迹时为 256 行），12 至 32 个格点，每个格点 8 至 64 个输出，隐藏层宽度在
128 至 512 之间且为 64 的倍数。存在钩子、自动微分、显式精度覆盖或工作区不足时，
沿用原有路径。可在模型上设置 `execution="torch"` 使用 PyTorch 实现。

三值占据嵌入后接仿射层和 SiLU 时，SM89 的查表内核可以为至少 8,192 行的
大批次预计算前七个格点的全部前缀和。隐藏层宽度为 $H$ 时，额外查表空间为
$8\cdot 3^7 H$ 字节。FP64 加法保留原格点顺序。空间不足时仍逐格点查表。

工作区充足时，较窄的投影每次最多处理 20,480 行。为复用缓存，输入的整数编码
最多占 50 MiB。权重编码、指数、行索引、计数和重试标志一并计入预算。

输入和权重逐行选取二的整数次幂作为尺度。每个缩放值由十个有符号的 256 进制数字
精确表示。占据轨道投影用 int32 累加前十条乘积对角线，隐藏层宽度为 $H$ 时，
单条绝对值至多为 $10H\cdot128^2$。用 FP64 重建时先加偏置，再加低位。
以两行尺度的乘积为单位，最小接受幅值为 $T=12288H\cdot2^{-40}$。
舍弃的尾项上界为 $9H\cdot128^2\cdot2^{-96}\cdot256/255 < 1.51\cdot2^{-53}T$，
低位绝对值小于 $0.027T$。合并尾项和三次 FP64 舍入，单个通过检查的仿射输出相对误差
小于 $4\cdot2^{-53}$。指数越界、无法精确编码、抵消后低于阈值或结果非有限时，
按 16×8 的子块用直接 FP64 点积重算，只替换未通过的元素。行列式在节点附近可能放大轨道误差，
此界仅适用于仿射层。
采样和优化沿用原有数据类型。

## SM89 上的 FP64 自旋行列式

8 至 11 阶的索引矩阵达到 3,072 个时，每个线程处理一个矩阵，每个线程块使用一个线程束。
达到 12,288 个时，每块使用四个线程束。更小的批次每个矩阵由半个线程束处理。
先按无符号整数比较主元绝对值的高位字，高位相等再比较
低位字，完全相同时仍取原列顺序中第一列。两个半线程束使用互不重叠的
[CUDA 归约掩码](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#warp-reduce-functions)。

按行处理的索引内核让同一主元 $d$ 的多个分子 $x$ 复用舍入到最近值的倒数。
当 $2^{-400}\le |x|\le |d|<2^{401}$ 时，先求 $q=\mathrm{RN}(x\,\mathrm{RN}(1/d))$。
若 $|\mathrm{fma}(-q,d,x)|>|d|\,\mathrm{ulp}(q)/2$，将其幅值朝 $|x/d|$ 的方向
修正一个可表示值。范围外的非零主元沿用普通 FP64 除法，零主元沿用奇异矩阵处理。

令 $|x/d|=2^e A/B$，其中 $A,B$ 为 53 位整数有效数，$h=2^{e-52}$。
乘积舍入前，倒数误差的贡献至多为 $Ah/2^{54}<h/2$。当 $A>B$ 时相邻值间距为 $h$。
当 $A<B$ 时，间距为 $h/2$，舍入后的乘积离真值小于 $3h/4$。两种情况下最近值
都落在候选值或其紧邻值上。若乘积从下方向上舍入至 $2^e$，真值与 $2^e$ 至少相差
$2^e/B>h/2$，检查会选中前一个可表示值。若 $A=B$，乘积只会舍入至 $2^e$ 或其前一个值。

以 $|d|\,\mathrm{ulp}(q)/B$ 为单位，精确残差为整数，阈值为 $B/2$。
阈值附近的整数可以精确表示，恰落在中点要求最简分子的有效位数超过 53 位。
指数限制保证比较在正规数范围内完成。

## FP64 实数样本 Gram 矩阵

初始动量建立后，SM89 上各卡持有完整仿射导数因子时，$A A^\mathsf{T}$ 和
$D D^\mathsf{T}$ 复用上述十位输入，保留十一条乘积对角线。宽度不超过 512 时，
尾项小于 $3.33\cdot10^{-24}$，最小接受幅值为 $2^{-22}$。
各卡按最小可用工作区共同决策。样本行数 $n$ 在
1,792 至 22,528 之间且为 128 的倍数时，宽度在 32 至 $\min(1024,n/2)$ 之间的
各特征块可补零到 64 的倍数。宽度超过 512 时，累加上界和尾项上界均加倍，
接受阈值相应提高至 $2^{-21}$。相对误差界仅适用于满足条件的单次点积，
无法保证组装后的度量矩阵或病态系统的求解误差。预算不足时仍可用 cuBLAS
计算三角区域。求解器和阻尼保持原有设置。

对于 8,193 至 22,528 行的单态实数 Gram 矩阵，如果每个进程都有空间容纳导数因子、
通信缓冲区及四份 FP64 矩阵，规划器可以在各卡上复制窄因子。
两个特征乘积在 Cholesky 求解前释放，求解阶段可复用这部分工作区。

实数多态仿射因子的 FP64 伴随乘积 $D^\mathsf{T}A$ 也可复用上述面板。
样本数须在 512 至 2,048 之间且为 64 的倍数。展开前对每个样本的两侧分别乘以
互为倒数的二次幂。非零值下溢为零、缩放后为次正规数或溢出时，用原始 FP64
输入重算。样本数超过 1,024 时把接受阈值提高至 $2^{-20}$，
每条整数对角线的绝对值不超过 $10\cdot2048\cdot128^2$。
各卡独立计算同一全局伴随乘积时，共同采用最小可用工作区。

SM89 上各卡持有完整实数矩阵时，阶数在 3,584 至 8,192 之间且为 32 的倍数，
或在 8,193 至 22,528 之间的 Cholesky 求解也可用上述乘积更新剩余子矩阵。
合并重复样本后，按需缩短首个分块以保持剩余子矩阵对齐。对角块分解和三角求解保持 FP64。
分块内任意点积未通过检查时，该块用原始 FP64 面板重算并仅扣减一次。私有因子与
临时面板均计入已有的三份矩阵预算。任一卡出现主元或残差检查失败时，各卡共同重试。
直接求解的相对残差须同时满足 $10^{-11}$ 和用户容差的十分之一。消元后的系统
则用原始带阻尼方程验证。

SM89 上按列消元时，若实数首主元阶数满足对齐条件，求解器先独立求解
32 个三角块的逆，再逐层合并相邻块。最后一次合并可在耦合求解的预算内
复用上面的 FP64 乘积面板。完整带阻尼方程的残差通过检查后才能采用该结果。

## RTX 4090 D 误差受控 INT8 投影（`certified_projection`）

在 RTX 4090 D（SM89，PyTorch 2.12/2.14，CUDA 12.6 + Triton）上，`PrecisionPolicy.certified_projection()` 利用 INT8 Tensor Core（`int32` 分块累加 + `float64` 重建）加速大阶实数非限制 `float64` `NNBF` 的占据行轨道投影，并逐组态核算量化误差经行列式求和后的传播上界：凡对数模长误差界超过 `1e-9` 的组态（含近节点或符号临界行）均自动逐行回退至 `float64` 重算：

```python
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

state = MCState(sampler, model, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
print(state.precision_report())
```

准入形状为 Slater 阶数 $N \in [48, 64]$、1–2 个行列式、backflow 输入宽度 $[128, 256]$（自动触发要求 `128` 或 `256` 免填充）、$1.5N \le \text{modes} \le 128$ 且无梯度 eager 批次为 1024–2048 行；超出范围的批次与全部求导阶段保持 `float64`。

## 模块级精度覆盖、自定义模型与独立作用域

```python
import torch
from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")

values = evaluate(model, x, precision=policy)
replayed = evaluate(model, x, precision=policy, role="derivative")
with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

对于自定义复数模型，可实现或注册 `precision_regions(model) -> {模块路径: 是否纳入默认 mixed}`，在降精度区域内调用 `nqs_torch.precision.dense(layer, inputs)` 并在进入相位或行列式运算前提升回高精度。无梯度低精度权重副本随 PyTorch 参数 `_version` 自动刷新（仅在绕过版本计数原地改写张量后需调用 `state.invalidate_precision()`）。

## CUDA Graph 自动捕获与重放

在受支持的 PyTorch 2.12–2.14 CUDA 运行时上，符合条件的固定形状核心循环会在 `MemoryPolicy` 预算内自动捕获为 CUDA Graph 重放，严格保持数值与随机数流一致：

- **短程 Metropolis 提案块（RTX 4090 D）**：覆盖混合精度 `NNBF`、合格实网络及稳态 `float64` 链（通过多流 LRU 缓存隔离生产、观测与验证随机流）。
- **固定尺寸的 `local_energy` 邻居块与长程 `float64` Metropolis 热化块（A100 与 RTX 4090 D，PyTorch 2.14）**：配合提供原生 `float64` 批量 LU 的[预编译原生 wheel](native_development.md#安装预编译原生-wheel) 自动启用。
- **单卡纯张量 `Dense` FullSum TDVP 阶段（RTX 4090 D）**：详见[含时变分原理（TDVP / tVMC）](tdvp.md#已验证的执行加速与硬件支持范围)。

## 两阶段 `float64` 精修、协调回退与续算

- **混合精度预训练 $\to$ `float64` 精修。** 从 `float64` 主参数起步，先执行 `vmc.run(pretrain_steps)`，再调用 `state.set_precision("reference")`（完整保留主参数、优化器状态与随机流，同时丢弃旧游走链并在下一步前以 `float64` 重新热化），最后执行 `vmc.run(refine_steps)`。
- **协调异常回退与 v2 Checkpoint。** 设 `on_failure="reference"` 时，更新前若捕获数值异常会全 rank 协调丢弃旧链并在参考精度下重新热化重试一次，后续保持参考精度。V2 HDF5 checkpoint 同时记录请求策略、生效策略与主参数；最终汇报科学能量与误差棒时，请始终在冻结主参数上以 `"reference"` 精度与全新随机种子独立测量。
