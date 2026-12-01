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
运行示例：`uv run --no-sync python examples/builtin_wavefunctions.py`。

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
