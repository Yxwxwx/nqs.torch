# 内置波函数

`nqs_torch.models` 提供 `RBM`、`Jastrow`、`Slater`、`MultiSlater` 和
`SpinAdaptedNNBF`，以及已有的 `NNBF`。这些模型是普通 PyTorch `nn.Module`，
可直接传入 [`FullSumState` 或 `MCState`](vmc.md)。输入是同一设备上的
`int64[B, L]` 局部基序号，须属于构造模型时的物理空间及粒子数扇区。
输出是 `[B]` 的对数振幅；对带符号或复振幅，实部为 `log|ψ|`，虚部为相位。
默认实参数为 FP64，对应复振幅为 complex128。

## RBM、Jastrow 和 Slater

```python
from nqs_torch.models import RBM, Jastrow, Slater, MultiSlater

rbm = RBM(H_spin.space, alpha=2)
jas = Jastrow(H_spin.space, use_visible_bias=True)
rbm_sz = RBM(H_sz.space, encoding="occupation")
slater = Slater(H_sz.space, orbitals=C_occ, complex_orbitals=C_occ.is_complex())
expansion = MultiSlater(
    H_sz.space,
    4,
    orbitals=A,
    coefficients=c,
    complex_orbitals=A.is_complex(),
    complex_coefficients=c.is_complex(),
)
```

- `RBM` 对实可见变量 `v` 计算 `a·v + Σ log(2 cosh(b + Wv))`，只表示正振幅。
  隐单元数为 `alpha` 乘以可见变量数；`use_visible_bias` 和 `use_hidden_bias`
  控制偏置。
- `Jastrow` 计算 `Σ_{i<j} J_ij v_i v_j`，可加可见偏置。前两种模型默认把二态
  基映射到 `v = 2x − 1`；标准 SZ 四态空间须显式指定 `encoding="occupation"`，
  按站点展平 alpha、beta 占据后再映射到 ±1。
- `Slater` 的轨道形状是 `[L_so, N]`；`MultiSlater` 对 `[D, L_so, N]` 的轨道
  和 `[D]` 的系数计算 `Σ c_d det(A_d[x])`。行按 Fock 模式编号升序选取：
  SZ 为 `(0α, 0β, 1α, 1β, …)`，SGF 为站点基的声明顺序。复参数由独立的
  实部、虚部张量表示。`MultiSlater` 用 `memory_budget_bytes` 和
  `determinant_chunk_size` 限制显式行列式矩阵的工作区；反向按块重算。

行列式模型在节点返回 `-inf + 0j`。用 `amplitude(x, log_scale=s)` 直接计算
`exp(-s) ψ(x)` 和节点上的振幅导数。`log_scale` 是数值缩放量，求导时视作常量。
单行列式 `Slater(x)` 对非零振幅使用带主元的 `slogdet`。实参数的 JVP 和 VJP 可通过 LU 求解。需要在节点处求振幅导数时使用 `Slater.amplitude(x)`。多行列式展开保留每个子式的余子式贡献，包括值为零而导数非零的项。

在单张 V100 上，56 站点、40 费米子的复数 Slater 用 32 个样本做一次精确局域能、MinSR 和 SGD 更新，同轨迹配对复测从约 300 ms 降至 11–13 ms。耗时差主要来自梯度阶段。两个实数 14 阶行列式的 N₂ NNBF 在同样的样本数下，每步约 17–18 ms。

运行示例：`uv run --no-sync python examples/builtin_wavefunctions.py`。

### 自定义波函数的邻居求值

任意自定义波函数只需实现普通的 `forward(x)`（也可以是一个 callable）。
如果模型能复用中心构型的中间量，可以额外实现
`prepare_neighbors(x, *, n_neighbors)`。精确局域能在 `execution="auto"` 且
使用紧凑连接行时调用它；自定义 Hamiltonian 仍使用现有的 `dtype` 和
`connections(x, *, execution="auto")` 接口。

- `x` 是当前批次的中心构型 `[B,L]`，`n_neighbors` 是该批次的非对角连接总数。
  方法返回 `(center_logpsi, evaluate)`，或返回 `None` 走普通求值。
- `center_logpsi` 遵守 `forward` 的合同；`evaluate(parent, y)` 返回 `[M]` 的
  `logψ(y)`，包括相位。`parent` 为 `[M]` 的 `int64` 中心行号，`y` 为
  `[M,L]` 的 `int64` 邻居构型，均在输入设备上。可以用 `x[parent]` 确定改动。
  估计器可能分多批调用 `evaluate`，每批最多 `chunk_size` 个邻居。
- 缓存只用于这一次准备产生的调用，不需要写入模型或 checkpoint。
  求值无梯度，模型仍须保持确定性。采样、随机局域能和求导使用各自原有的接口。

内置 `Jastrow` 可复用中心局部场，`Slater` 可复用中心占据矩阵的分解。两者在
CPU FP64、连接足以摊销准备成本时使用快路径，并对不适合增量求值的连接回退
到普通求值。`RBM` 使用批量前向。

### 自定义波函数的推理分块和伴随求值

- `LocalEnergyEstimator` 在自动执行非零阈值的 `direct` 估计时，可调用模型的
  `inference_chunk_size(*, device, chunk_size)`。返回正整数建议上限，
  估计器同时遵守调用方传入的 `chunk_size`。
- `FullSumState.expect_and_grad` 可调用
  `prepare_log_adjoint(x, *, chunk_size, memory_budget_bytes)`。`x` 是本 rank 的
  构型，`chunk_size=None` 表示模型可以在给定内存预算内选择分块。方法返回
  `(logpsi, adjoint, invalid)`，或返回 `None` 使用自动微分。`invalid` 是输入设备上
  的标量 `int64` 张量，非零表示本批无法使用伴随；任一 rank 拒绝时共同回退。
  `adjoint(cotangent)` 返回实参数的平坦梯度，顺序与 `model.parameters()` 中
  `requires_grad=True` 的参数一致，计算的是
  固定 `cotangent` 后 `Re(sum(conj(cotangent) * logpsi))` 对参数的导数。
  准备和伴随均在无梯度模式下执行。

内置 `NNBF` 通过这两个接口控制推理工作区、复用 Slater LU。估计器和变分态
只依赖这些可选能力；在调用方设置 `execution="torch"` 会跳过相应接口。

## 自旋适配 backflow

```python
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin, prepare_spin_expansion

model = SpinAdaptedNNBF(H_sz.space, two_s=0, hidden_sizes=(128,))
```

模型要求标准 SZ `|0⟩, |α⟩, |β⟩, |αβ⟩` 局部基、固定电子数和 `two_sz=2M`。
额外守恒量的扇区须在自旋交换下封闭。分子计算须为两种自旋使用同一组空间
轨道；若希望以全自旋量子数标记 Hamiltonian 的本征态，还需要 `[H,S²]=0`。

`Spin(k)` 将连续的 `k` 个 spin-½ 槽耦合为最大自旋；`Couple(left, right, two_s)`
指定二叉树内部节点的 `2S`。槽从左到右；默认根节点将
`(N_active+two_s)//2` 和 `(N_active-two_s)//2` 个槽的最大自旋块耦合。

```python
# 四个有效粒子：两个局部 triplet 耦合为 singlet。
tree = Couple(Spin(2), Spin(2), two_s=0)
plan = prepare_spin_expansion(
    4, two_s=0, two_sz=0, spin_tree=tree, decomposition="projected_cp", spin_tol=1e-7
)
fitted = SpinAdaptedNNBF(H_four.space, two_s=0, decomposition="projected_cp", spin_expansion=plan)
```

默认 `decomposition="fourier"` 在固定 `M` 上精确重构 CG 自旋函数（浮点舍入
误差随行列式相消程度而变）。`decomposition="projected_cp"` 用固定 `M` 的投影
目标拟合固定秩或逐级增长的 CP 展开。两个最大自旋块耦合到最小总自旋时，
用 beta 积分的高斯求积初始化 CP，再按需要迭代 ALS。`spin_loss` 是自旋张量的平方误差，
不等于最终波函数的 S² 残差。拟合达不到 `spin_tol` 或超出预算时会报错；
Fourier 也不会自动切换为近似模式。用 `max_spin_terms`、`max_spin_rank`、
`memory_budget_bytes` 和 `determinant_chunk_size` 控制计划与行列式工作区。
工作区预算不包括自定义网络激活和 PyTorch 库分配的内部工作区。

默认 backbone 对空间占据做 3×3 embedding 和 SiLU MLP。自定义 `backbone`
接收 `q=(x&1)+(x>>1)`（空穴模式用空穴配置），形状 `[B,K]`、整数值 0–2。
它须逐配置确定性地返回同设备、同精度的 `[B,K,n_spatial_columns]` 浮点或
复数空间轨道张量，其可训练参数为实浮点。例如：

```python
import torch
from torch import nn


class SpatialBackflow(nn.Module):
    def __init__(self, sites, columns):
        super().__init__()
        self.orbitals = nn.Parameter(torch.randn(sites, columns, dtype=torch.float64))
        self.scale = nn.Embedding(3, columns, dtype=torch.float64)

    def forward(self, q):
        return self.orbitals * (1 + self.scale(q))
```

`representation="auto"` 选择电子与空穴中粒子数较少者，等量时用电子；
也可显式指定 `"electron"` 或 `"hole"`。空穴模式反转有效 `two_sz`，但模型
自动还原电子基的 Fock 相位。`n_core_pairs=p` 将末尾 `p` 个神经空间轨道各
复制为纯 alpha 和纯 beta 两列，组成 singlet 对；这些是可训练轨道，
与冻结物理轨道无关。此时 `N_active=N_eff−2p`，空间输出列数为 `N_eff−p`。
用 `n_effective_electrons`、`two_sz_effective`、`n_spatial_columns` 和
`n_spin_terms` 查看实际模型配置。

`prepare_spin_expansion` 可在一个进程中构造计划并供多个 rank 使用。
外部计划通过 `SpinExpansion(tree, two_sz, factors, coefficients, ...)` 导入；
因子形状 `[terms, active_slots, 2]`，末轴顺序为 alpha、beta，系数形状 `[terms]`。
构造模型时校验树、表示、系数、布局和投影误差。`state_dict` 保存计划张量和元数据，
可以从普通模型状态或 `load_model_state(path)` 恢复计划，再构造模型并
`load_checkpoint` 续跑，无须在每个 rank 重拟合：

```python
from nqs_torch.checkpoint import load_model_state
from nqs_torch.models.spin import SpinExpansion

plan = SpinExpansion.from_state_dict(load_model_state("state.chk"))
```

`execution="torch"` 使用可移植的 PyTorch 行列式。自动执行使用公共
`linalg.slogdet` 的分派条件。Volta 上 8–64 阶实 FP64 行列式的一阶余子式
可使用 Triton；需要对余子式继续求导、复数矩阵以及其他设备使用 PyTorch 路径。
精确 Fourier 对实轨道合并共轭项，对复轨道保留展开的所有项。两种自旋展开均可通过
`uv run --no-sync python examples/spin_adapted_vmc.py` 运行。

CPU 的逐批反向对常规枢轴的较大矩阵使用 LU，遇到异常枢轴仍计算节点的
真实余子式。以 4 线程、FP64、固定轨道权重、128 个构型和论文的 CP 因子为例，
H₅₀ 的前向加反向中位数从全 SVD 的 389 ms 降至 61 ms；
Fe₂S₂ 的 10 空穴测试从 7.28 ms 降至 1.79 ms。这些数字是固定输入上的
导数计算时间，完整 VMC 的耗时还包括采样和局域能。

CPU 实矩阵的批量自动微分也可使用 LU；异常枢轴、复矩阵的批量路径
和仍被其他变换包装的批次使用 SVD。在同节点的 FP64 CP 对照中（4 线程、
64 个训练观测），H₁₂ 两个种子的 MinSR 中位耗时从 6.64–6.76 ms 降至
4.47–4.84 ms，完整 VMC 更新约 24.4 ms，与同一驱动中的 PyNQS 相当。

在单张 V100 上，FP64 CP、64 个观测、相同采样器与 MinSR 设置下，Triton
余子式与现有 CUDA 行列式分派使 H₅₀ 两个种子的完整更新从 2.50–2.64 s
降至 0.41–0.45 s；两条配对轨迹的更新方向最大相对差为 `3.6e-13`。
H₁₂ 和 Fe₂S₂ 的完整更新耗时区间仍重叠。

同为 CPU、4 线程、FP64，H₅₀ 论文 CP 因子的 32 构型局域能估计，使用
`torch.compile` 编译 portable 模型后，中位数从 477 ms 降至 328 ms；
首次编译模型及估计所用的批次形状合计约 30 秒。模型默认即时执行，
不会在构造或第一次评估时自动编译。

高阶 Fourier 行列式求和可能严重相消。H₅₀ 的随机轨道对照中，FP32 相对振幅误差
约为 `0.77`。此类问题应使用默认 FP64，并单独检查波函数的 S² 残差。

## 为自定义 Ansatz 注册批次优化

普通 callable 和只实现 `forward(x)` 的模块可以直接用于局域能。
`nqs_torch.wavefunction` 中的每个操作也允许通过
`@prepare_neighbors.register(ExternalModel)` 等装饰器注册类外实现。
先按 Python 类型分派查找注册的适配器（含子类），否则使用实例的同名方法。
两者均可返回 `None` 请求通用路径，适配器拒绝后直接回退。实现异常会传给调用方。
应用在每个 rank 初始化时注册一次；同一类型的后续注册会覆盖前一次。
适配器负责检查所支持的子类、重写、hooks、精度、设备和布局。
包装模型可显式提供自身的能力。参见 [可运行的自定义示例](../examples/custom_ansatz_dispatch.py)。

邻居和 FullSum 操作分别返回 `PreparedNeighbors(logpsi, evaluate)`、
`PreparedLogAdjoint(logpsi, vjp, invalid)`。二元组与三元组也继续可用。
每次准备仅对当前参数、缓冲区和输入批次有效。

- MatrixFreeSR 按块调用 `linearize_log_wavefunction(model, x, *, memory_budget_bytes)`。
  返回 `(LogLinearization(jvp, vjp), retained_bytes)`。单个乘积可以是 `None`，
  此时该方向使用自动微分。输入方向和输出伴随使用可训练实参数的扁平顺序。
  JVP 返回每行的复对数导数，VJP 遵循上文的实内积。缓存总字节数受预算限制。
- MinSR 通过 `log_derivative_factors(model)` 取得 `FactorLayout`。
  `widths` 的每项是输入宽度、输出宽度和共享偏置数，`parameters` 对应
  `(weight, biases)`。各 rank 采用相同参数及布局。`components` 为 1 或 2，
  后者按样本交错排列对数模和相位。
  `evaluate(x, *, retain_products)` 返回 `(factors, products)` 或拒绝。
  每块因子为形状 `[B,in]` 的激活和可视作 `[B,components,out]` 的导数，
  两者外积给出权重梯度。`products` 可为 `None` 或本批的 `LogLinearization`。
  内存预算、样本权重、全局中心化与求解仍由求解器管理。

## 自回归波函数

`Autoregressive` 将用户的因果 logits 网络与可选相位网络组合起来。`Transformer` 提供全序列求导与逐位 KV 解码。两者都能直接传给现有变分态。[模型与采样接口](autoregressive.md)

quimb 的 MPS、树和小型 PEPS 可以作为普通波函数接入同一 VMC 接口；`ProductWavefunction` 支持与用户自己的 PyTorch 关联因子联合训练。[张量网络波函数](tensor_network.md)
