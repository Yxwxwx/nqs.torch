# 波函数模型与扩展接口

[English](../models.md) · [技术文档](README.md)

`nqs.torch` 中的每一个波函数 ansatz 都是普通的 `torch.nn.Module`，将局域态编号张量 `int64[B, L]` 映射为同设备上的 `logψ[B]`：实数返回值表示严格正波函数（$\log\psi$），复数返回值编码 $\log|\psi| + i\phi$。在固定参数下，每个构型的求值必须确定且无批内交叉依赖：

```python
import torch
from torch import nn


class CustomAnsatz(nn.Module):
    def __init__(self, n_sites: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_sites, width), nn.SiLU(), nn.Linear(width, 2)).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_abs, phase = self.net(2.0 * x.double() - 1.0).unbind(-1)
        return torch.complex(log_abs, phase)
```

这一统一合同直接连通 [批量 local energy](local_energy.md)、基态 [VMC](vmc.md)、多态 [ExcitedVMC](excited_states.md) 与 [TDVP / tVMC](tdvp.md)，无需继承框架基类（见 [examples/custom_vmc.py](../../examples/custom_vmc.py)）。

## 内置模型一览

| 模型 | 用途与核心选项 |
| --- | --- |
| `SpinAdaptedNNBF` | 严格保持总自旋 $SU(2)$ 守恒的自旋适配神经回流行列式，将 `n_orbital_sets` 与精确 `"spin_quadrature"`（高自旋与单重态 Gauss–Jacobi 求积）、`"fourier"`、`"singlet_quadrature"`、`"real_interpolation"` 或 `"projected_cp"` 结合。 |
| `SpinAdaptedTransformer` | 严格保持总自旋 $SU(2)$ 守恒的自旋适配自回归 Transformer，结合三值空间轨道解码器与相干 Clebsch–Gordan 自旋耦合（[Autoregressive 波函数](autoregressive.md#固定总自旋的行列式抽样)）。 |
| `NNBF` | 面向固定电子数扇区的自旋轨道神经回流行列式（`complex_phase=True` 启用连续复相位；`spin_restricted=True` 适用于 $N_\alpha = N_\beta$ 自旋交换对称扇区）。 |
| `SymmetryProjected` | 有限群一维酉表示相干投影包装器，支持格点置换、`AbelianPG` 轨道相位与 $S_z = 0$ 自旋反转宇称（[有限群对称性投影](symmetry_projected.md)）。 |
| `Transformer`、`RNN`、`MPSRNN`、`Autoregressive`、`AutoregressiveMixture`、`MLPPhase` | 因果 Born 条件概率解码器、后验密度混合与全构型相位网络（[Autoregressive 波函数](autoregressive.md)）。 |
| `NeuralTensorNetwork`、`TensorNetworkWavefunction`、`ProductWavefunction` | 可微 [`quimb` 张量网络、注意力修正张量与混合 TN × NN 关联因子](tensor_network.md)。 |
| `Slater`、`MultiSlater`、`RBM`、`Jastrow` | 参考行列式与正振幅关联因子，支持连通邻居增量更新（四态 $S_z$ 站点传 `encoding="occupation"`）。 |
| `StateCollection`、`SharedBackboneStates`、`FrozenState`、`LinearCombinationWavefunction` | 多态容器、存储隔离冻结态与线性叠加态，服务 [激发态 VMC](excited_states.md)、[`OneStepLanczos`](one_step_lanczos.md) 与 [`ModelSpaceRefinement`](model_space_refinement.md)。 |

加载 `RefinedWavefunction`、`LanczosWavefunction` 或 `SymmetryProjected` 时，传入结构相同的模型或工厂函数。加载会保留模板原有的参数和缓冲区。新存档保存每个嵌套 `FrozenState` 的 `log_scale_offset`，并将它纳入摘要校验。读取旧存档时，请在模板上设置原始偏移量。

### 节点安全振幅与行列式派发

- **节点安全导数（`amplitude`）。** 在波函数节点（$\psi(x) = 0$）处仍保持正则的全空间求和、多态、后处理与 TDVP 梯度通过 `model.amplitude(x, log_scale=s)` 直接对缩放振幅 $e^{-s}\psi(x)$ 求值与求导。
- **硬件感知的行列式与邻居复用。** `Slater` 与 `Jastrow` 在连通 Hamiltonian 邻居间复用中心 LU 分解与局域场。在 NVIDIA GPU 上，`NNBF` 与 `SpinAdaptedNNBF` 按矩阵阶数与批大小在 PyTorch、Triton、多 warp / warp 并行主元 LU 与 cuBLAS 批量 LU（[可选 CUDA 算子](native_development.md)）间自动派发；反向求导始终走可微 PyTorch 运算或经严格校验的精确伴随算子。

## 自旋适配神经回流（`SpinAdaptedNNBF`）

```python
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin

model = SpinAdaptedNNBF(
    H.space,
    two_s=0,
    hidden_sizes=(128,),
    n_orbital_sets=2,
    decomposition="fourier",  # 或 "spin_quadrature", "singlet_quadrature", "real_interpolation", "projected_cp"
)
```

`SpinAdaptedNNBF` 作用于 $\alpha$、$\beta$ 共享空间轨道的标准固定电子数 $S_z$ 空间（要求 $[H, S^2] = 0$）。

| 参数 | 行为说明 |
| --- | --- |
| `two_s`、`spin_tree` | 目标总自旋 $2S$ 及可选二叉耦合树 `Couple(Spin(left), Spin(right), two_s)`。 |
| `decomposition` | `"fourier"` 默认支持一般树。`"spin_quadrature"` 与 `"singlet_quadrature"` 使用精确实数求积。`"real_interpolation"` 适用于一到两个对称块。`"projected_cp"` 拟合到 `spin_tol`，需独立核查物理 $\langle S^2\rangle$。 |
| `n_orbital_sets` | 在共享自旋展开上相干求和的空间回流轨道组数。 |
| `representation` | `"auto"`（默认）、`"electron"` 或 `"hole"`——自动选择活性行列式阶数更小的表象并精确还原电子 Fock 符号。高阶行列式求和存在强相消，建议使用 `float64` 训练。 |
| `memory_budget_bytes` | 显式限制单次调用工作区（或与 [`MemoryPolicy`](memory.md) 自动共享）。 |

在启用 `MemoryPolicy` 且 `execution="auto"` 时，GPU 上的大批量 `float64` 求值会自动按空间轨道占据分组、利用 $M_S = 0$ 自旋反转奇偶性去重、融合小输入线性层与已占轨道投影、对 8–16 阶自旋矩阵调用索引 LU（节点处使用 Triton 多项式余子式求导），并直接由层激活值与输出敏感度组装单态/多态 `MinSR` 样本空间 Gram 矩阵而无需显式构造逐样本参数 Jacobian（设 `execution="torch"` 可切换至稠密 PyTorch 参考路径）。示例见 [examples/spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) 与 [examples/marginal_nes.py](../../examples/marginal_nes.py)。

若一个组态的单占空间轨道数小于 $2S$，其振幅及参数导数严格为零，对数模为 $-\infty$。这一筛选对电子和空穴等价，不会截断振幅很小的合法组态。其他因振幅相消形成的可移动节点仍保留原始振幅导数。

### 实数自旋求积

`decomposition="spin_quadrature"` 通过解析单重态嵌入（Analytic Singlet Embedding）与 Gauss–Jacobi 求积将精确实数分解推广至**任意高自旋体系**——**无需辅助物理轨道**，**无需数值拟合**，并严格保持 $SU(2)$ 自旋适配：

- **适用范围。** 支持默认耦合树的全部合法自旋投影 $2M$，以及含 $a, b$ 个有效自旋槽的两个对称块上取 $M = \pm S$ 或最小允许总自旋 $2S = |a - b|$（$S = 0$ 时精确复用 `singlet_quadrature` Gauss–Legendre 方案；不支持的耦合树立即报错）。
- **解析构造。** 在 $M = \pm S$ 时，将两块解析扩展至 $(a + b + 2S)/2$ 个槽并耦合成单重态，再将 $2S$ 个辅助自旋投影至 $\beta$（$M = S$）或 $\alpha$（$M = -S$）。令 $k = (a + b - 2S)/2$、$\beta$ 自旋数 $B = (a + b - 2M)/2$，投影后的物理乘积在 $[0, 1]$ 上按 Jacobi 权函数 $t^{|b - B|}(1 - t)^{|a - B|}$ 仅需 $\lfloor k/2 \rfloor + 1$ 个实数项即可精确积分，并在初始化时逐项与精确 Clebsch–Gordan 系数核对。

以十空穴活性空间（$M = S$）为例，`spin_quadrature` 相比 `real_interpolation` 最多将自旋展开项数减半（在双 RTX 4090 D 高自旋 Fe₂S₂ 上实测完整训练步最高加速 **1.285×**）：

| 总自旋 $S$ | 原实数插值项数（`real_interpolation`） | 新求积项数（`spin_quadrature`） |
| ---: | ---: | ---: |
| 0 | 6 | **3** |
| 1 | 5 | **3** |
| 2 | 4 | **2** |
| 3 | 3 | **2** |
| 4 | 2 | **1** |
| 5 | 1 | **1** |

```python
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import prepare_spin_expansion

# 1. 模型构造器接收电子投影（空穴表象内部自动反号）：
model = SpinAdaptedNNBF(H.space, two_s=4, decomposition="spin_quadrature")

# 2. 独立准备展开计划时直接传入有效（空穴）投影：
plan = prepare_spin_expansion(
    10, two_s=4, two_sz=-4, decomposition="spin_quadrature", representation="hole"
)
assert plan.factors.shape == (2, 10, 2)  # 十空穴 S = 2 仅需 2 个实数求积项
```

## 无侵入注册自定义 ansatz 加速钩子

普通的 `forward(x)` 已足以运行全部工作流。若自定义模型支持沿 Metropolis 轨迹、连通邻居、自回归前缀或自然梯度求解做增量复用，可在模块上实现可选方法，或通过 `nqs_torch.wavefunction` 在类外注册适配器（返回 `None` 自动回退至标准 `forward` / autograd）：

| 可选钩子（`nqs_torch.wavefunction`） | 加速目标 |
| --- | --- |
| `real_log_derivatives` | 当节点外所有可训练参数的相位导数恒为零时返回 `True`，使实数 `MinSR` Gram 维数减半。 |
| `prepare_metropolis(x)` | 面向 [Metropolis 链](sampler.md) 的轨迹内增量提案求值。 |
| `prepare_neighbors(x, *, n_neighbors)` | 紧凑精确 Hamiltonian 行的中心对数振幅与批量邻居增量求值。 |
| `packed_spatial_order()` | 返回 `SpatialOrder(flip_parity=None \| 0 \| 1)`，在分块前将 2-bit `SZ` 构型按空间电荷分组（及可选 $M_S=0$ 自旋反转去重）。 |
| `shared_log_values(x, *, cache)` | 在同一推理分块内跨 `StateCollection` 各头共享只读特征变换（见 [examples/custom_rows.py](../../examples/custom_rows.py)）。 |
| `state_columns()` / `reusable_signed_logs()` | 暴露标量列模块以启用分块 Jacobian / 因子化 Gram，并标记可安全复用全局列尺度的实符号对数振幅（相位 $0$ 或 $\pm\pi$）。 |
| `prepare_log_adjoint` / `linearize_log_wavefunction` / `log_derivative_factors` | 受预算约束的 `FullSumState` VJP、`MatrixFreeSR` 可复用 JVP/VJP，或 `MinSR` 因子化层导数。 |
| `prepare_recurrent` / `prepare_autoregressive` / `conditional_log_probs` | 面向 [自回归 sampler](autoregressive.md) 的单站递推解码与前缀缓存。 |

```python
from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order, shared_log_values


@packed_spatial_order.register(CustomAnsatz)
def order(model):
    return SpatialOrder()  # 仅在含节点的全体构型均满足自旋反转关系时传 flip_parity=0 或 1


@shared_log_values.register(CustomAnsatz)
def share(head, x, *, cache):
    if "spin_features" not in cache:
        cache["spin_features"] = 2.0 * x.double() - 1.0
    log_abs, phase = head.net(cache["spin_features"]).unbind(-1)
    return torch.complex(log_abs, phase)
```

各钩子的精确返回类型见 [src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py)，接入自定义适配器后请与 `execution="torch"` 对照校验。

---

相关文档：[有限群对称性投影](symmetry_projected.md) · [Autoregressive 波函数](autoregressive.md) · [Tensor network 与混合波函数](tensor_network.md)
