# 波函数模型与扩展接口

[English](../models.md) · [技术文档](README.md)

在 `nqs.torch` 中，波函数 ansatz 就是普通的 `torch.nn.Module`：输入 `int64[B, L]` 局域态编号张量，输出同设备上的 `logψ[B]`。实数输出表示严格正波函数（$\log\psi$），复数输出表示 $\log|\psi| + i\phi$。在参数固定时，同一组态的求值必须是确定性的。[批量 local energy](local_energy.md)、[VMC](vmc.md) 和 `FullSumState` 均遵循这一统一接口。

## 内置模型

| 模型 | 定位与常用选项 |
| --- | --- |
| `NNBF` | 面向固定电子数空间的 neural-network backflow 行列式。设 `complex_phase=True` 可学习连续相位；在电子数平衡（$N_\alpha = N_\beta$）且自旋交换不变的 SZ 扇区可设 `spin_restricted=True`。 |
| `SpinAdaptedNNBF` | 自旋适配 backflow，将空间轨道 backflow 与保持总自旋 $S$ 守恒的精确或紧凑 Clebsch–Gordan 自旋函数结合。 |
| `Transformer`、`RNN`、`MPSRNN`、`Autoregressive` | 因果条件概率模型，支持[无自相关独立抽样](autoregressive.md)。 |
| `NeuralTensorNetwork`、`TensorNetworkWavefunction`、`ProductWavefunction` | 基于 [`quimb` 的 tensor network 与混合 TN + NN 模型](tensor_network.md)，与标准 PyTorch 波函数完全兼容。 |
| `Slater`、`MultiSlater` | 单 Slater determinant 或加权行列式和。轨道张量按 Hamiltonian 的 Fock 模式顺序排列，形状为 `[modes, N]` 或 `[terms, modes, N]`。 |
| `RBM`、`Jastrow` | 正振幅模型；用于标准四态 SZ 格点时请设 `encoding="occupation"`。 |

以下示例演示常用 physical ansatz。

```bash
python examples/builtin_wavefunctions.py
```

### 内置模型的运行时优化

- **`NNBF`** 在推理阶段复用轨道缓冲；在 V100 GPU 上，符合条件的实数 `float64` 批次会将占据行选取与轨道投影融合。加载[可选 CUDA 扩展](native_development.md)后，`nqs_torch.linalg.slogdet` 会按矩阵阶数、批大小和数据类型自动在 PyTorch、warp 并行 LU 和 cuBLAS 批量 LU 之间分发。训练过程使用可微 PyTorch 算子或经过验证的精确伴随（adjoint）。
- **`Slater` 与 `Jastrow`** 在评估连通邻居时可摊薄中心态的计算开销——当矩阵行布局与邻居数量足以覆盖准备成本时，`Slater` 会复用中心态分解，`Jastrow` 会复用局域场。
- **`MultiSlater`** 通过 `memory_budget_bytes` 与 `determinant_chunk_size` 限制中间工作区显存。
- **节点安全求导。** 在 `FullSumState` 中需要对波函数节点（$\psi(x) = 0$）求精确振幅导数时，模型提供 `model.amplitude(x, log_scale=s)` 直接计算 $e^{-s}\psi(x)$。对于 `NNBF`，`s` 可以是标量或形状为 `[B]` 的逐组态缩放值。

## 自旋适配 backflow（`SpinAdaptedNNBF`）

```python
from nqs_torch.models import SpinAdaptedNNBF

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,))
```

`SpinAdaptedNNBF` 要求标准固定电子数 SZ 基矢，且 $\alpha$、$\beta$ 共用空间轨道。任何附加的扇区约束都必须对自旋交换封闭；若要以总自旋 $S$ 标记本征态，Hamiltonian 还需满足 $[H, S^2] = 0$。

- **自旋函数展开。** 默认的 `decomposition="fourier"` 在固定磁化扇区下精确重构自旋本征函数（误差仅来自浮点舍入）。设 `decomposition="projected_cp"` 则按容差 `spin_tol` 拟合紧凑的 CP 张量分解。需注意：自旋张量的拟合误差与最终波函数的 $S^2$ 残差是两个不同的量，应分别检查。可通过 `max_spin_terms`、`max_spin_rank` 和 `memory_budget_bytes` 控制展开规模。
- **电子–空穴对偶与精度。** `representation="auto"` 按有效粒子数较小的一侧自动在电子与空穴表示之间切换，并精确还原电子 Fock 相位。高阶行列式求和容易出现明显相消，建议使用 `float64` 并核查 $S^2$ 残差。
- **分块前的组态复用。** 启用显存规划后，大批量 packed 组态可先按空间占据分组，再分块计算。$M_S=0$ 时，若所有实波函数具有相同的精确自旋反转相位规则，一对反转组态只需计算一个代表。乘以 Hamiltonian 矩阵元前会恢复相位和原始行序。自定义 backbone 若输出确定、逐行独立且前向无副作用，可设置 `rowwise_occupations = True` 启用复用。
- **导数。** 上述复用仅用于冻结前向。符合条件的 V100 和 RTX 4090 D FP64 批次使用 Triton cofactor，保留行列式节点的多项式导数。用 `prepare_spin_expansion` 构建自旋展开计划，用 `SpinExpansion.from_state_dict` 恢复。
- **自旋矩阵组装。** 在 RTX 4090 D 上，8–16 阶的大批量实数 FP64 推理可用一个 Triton kernel 完成自旋选择和轨道相乘，直接写入 LU 工作区，保持行列式符号和求和顺序。
- **单态 MinSR。** 默认的实数 FP64 backbone 可用各 Linear 层的输入与输出端导数直接构造样本 Gram 矩阵，省去逐组态保存完整参数梯度的开销。自定义 `nn.Sequential` 若由无参数的占据数编码层和 MLP 构成，并满足 `real_orbitals = True` 与 `rowwise_occupations = True` 两项约定，也可自动启用。参数共享、冻结、安装 hook 或包含不支持的层时，使用通用求导路径。

[examples/spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) 演示了两种展开方式及自定义自旋耦合树（coupling tree）。

安装可选 native kernels 后，大阶实 FP64 行列式前向可使用多 warp 面板 LU。RTX 4090 D 上符合条件的大阶 complex128 批次使用 cuBLAS 批量 LU，并由 Triton 归约相位和对数模长。派发依据矩阵阶数、批量、布局、dtype 和 GPU 架构。

## 为自定义 ansatz 注册加速接口

任何自定义 PyTorch 模型只需实现普通 `forward` 即可投入使用。若你的模型在连通邻居求值、全空间伴随梯度或自然梯度求解中存在可复用的中间量，可以直接在模型上实现对应的可选方法，或通过 `nqs_torch.wavefunction` 在类外部注册适配器（adapter）。任一接口返回 `None` 时均自动回退到通用路径。准备好的缓存状态须严格限定在当前参数、缓冲区、设备与批次内有效。

| 可选操作 | 复用的计算内容 |
| --- | --- |
| `real_log_derivatives()` | 只有当所有非节点组态的相位对全部可训练参数的导数都为零时，才可返回 `True`。MinSR 可据此省去虚部。 |
| `prepare_metropolis(x)` | 为[持续链](sampler.md)准备候选组态求值函数。 |
| `prepare_recurrent()` | 可选的 decoder 接口，为 IID 和 tree 抽样提供[单步解码与每行内存上限](autoregressive.md)。 |
| `prepare_neighbors(x, *, n_neighbors)` | 紧凑 exact 矩阵行的中心对数振幅与邻居批量求值函数 `evaluate(parent, y)`。 |
| `inference_chunk_size(*, device, chunk_size)` | 为 direct local energy 推理提供模型专属的批大小上限。 |
| `prepare_log_adjoint(x, *, chunk_size, memory_budget_bytes)` | 为 `FullSumState` 准备对数振幅的 VJP。 |
| `linearize_log_wavefunction` / `log_derivative_factors` | 为 `MatrixFreeSR` 提供 JVP/VJP，或为 `MinSR` 提供因式分解后的 log derivative。 |

外部适配器注册示例见 [examples/custom_ansatz_dispatch.py](../../examples/custom_ansatz_dispatch.py)，完整函数签名与返回类型定义见 [src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py)。每个进程只需注册一次；接入后请先对照普通 `forward`，再在下游调用端以 `execution="torch"` 验证数值一致性。
