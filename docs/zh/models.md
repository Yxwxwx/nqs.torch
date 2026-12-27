# 波函数模型与扩展接口

[English](../models.md) · [技术文档](README.md)

在 `nqs.torch` 中，所有波函数 ansatz 均为普通的 `torch.nn.Module`：输入 `int64[B, L]` 局域态编号张量，输出同设备上的 `logψ[B]`。实数输出表示严格正波函数（$\log\psi$），复数输出表示 $\log|\psi| + i\phi$；参数固定时，同一组态的求值须保持确定性。[批量 local energy](local_energy.md)、基态 [VMC](vmc.md)、多态 [ExcitedVMC](excited_states.md) 与 [TDVP / tVMC](tdvp.md) 共享这一极简合同——用户可先用任意普通 PyTorch 模块快速验证物理想法，再无缝切换或扩展高性能模型，无需改动外层驱动与求解器。

## 内置模型概览

| 模型 | 定位与核心选项 |
| --- | --- |
| `NNBF` | 面向固定电子数扇区的神经回流行列式。设 `complex_phase=True` 学习连续相位；在自旋平衡（$N_\alpha = N_\beta$）且自旋交换不变的 $S_z$ 扇区可设 `spin_restricted=True`。 |
| `SpinAdaptedNNBF` | 自旋适配回流波函数，将多组空间回流轨道（`n_orbital_sets`）与精确 Fourier、投影 CP 或实数插值 Clebsch–Gordan 自旋本征函数结合，严格固定总自旋 $S$。 |
| `Transformer`、`RNN`、`MPSRNN`、`Autoregressive`、`MLPPhase` | 因果 Born 条件概率解码器与全组态相位网络，支持[无自相关独立抽样](autoregressive.md)。 |
| `NeuralTensorNetwork`、`TensorNetworkWavefunction`、`ProductWavefunction` | 可微 [`quimb` 张量网络、注意力张量修正与混合 TN × NN 波函数](tensor_network.md)。 |
| `Slater`、`MultiSlater` | 单 Slater 行列式或加权多行列式展开（轨道按 Hamiltonian Fock 模式序排列，形状 `[modes, N]` 或 `[terms, modes, N]`）。 |
| `RBM`、`Jastrow` | 正振幅关联因子；用于标准四态 $S_z$ 电子格点时传入 `encoding="occupation"`。 |
| `StateCollection`、`SharedBackboneStates`、`FrozenState` | 多态容器与存储隔离的不可变冻结参考态，用于[激发态与多态 VMC](excited_states.md)。 |

在 CPU 上直接运行单参数自定义 PyTorch 波函数示例：

```bash
python examples/custom_vmc.py
```

### 内置运行时加速与节点安全求导

- **行列式与轨道派发（`NNBF`、`SpinAdaptedNNBF`）。** 推理阶段自动复用轨道缓冲区；V100 上符合条件的实数 `float64` `NNBF` 批次融合占据行选取与轨道投影。加载[可选 CUDA 扩展](native_development.md)后，`nqs_torch.linalg.slogdet` 按矩阵阶数、批大小、内存布局、数据类型（`float64` / `complex128`）和 GPU 架构自动在 PyTorch、多 warp / 单 warp 主元 LU 与 cuBLAS 批量 LU + Triton 对数模长/相位归约之间派发；求导训练始终走可微 PyTorch 算子或经核验的精确伴随（adjoint）。
- **连通邻居增量复用（`Slater`、`Jastrow`、`MultiSlater`）。** 当矩阵行连接数足以摊薄准备开销时，`Slater` 跨邻居复用中心态 LU 分解，`Jastrow` 复用局域有效场；`MultiSlater` 通过 `memory_budget_bytes` 与 `determinant_chunk_size` 约束工作区峰值。
- **节点安全幅值接口。** 全求和、多态与 TDVP 在波函数节点（$\psi(x) = 0$）附近求导时，通过 `model.amplitude(x, log_scale=s)` 直接计算有限缩放幅值 $e^{-s}\psi(x)$（`s` 支持标量或逐行/逐态张量），避免 $\log 0$ 奇异性。

## 自旋适配回流（`SpinAdaptedNNBF`）

```python
from nqs_torch.models import SpinAdaptedNNBF

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,), n_orbital_sets=1)
```

`SpinAdaptedNNBF` 要求 $\alpha$、$\beta$ 共用空间轨道的标准固定电子数 $S_z$ 基矢，所有附加扇区约束须对自旋交换封闭；若按总自旋 $S$ 解释本征态，还要求 $[H, S^2] = 0$。

- **自旋本征函数展开。** 默认 `decomposition="fourier"` 在一般耦合树（`Couple(Spin(...), Spin(...), two_s)`）上精确重构固定 $M_S$ 自旋本征函数（仅含浮点舍入）；`decomposition="projected_cp"` 按容差 `spin_tol` 拟合紧凑 CP 张量（注意张量拟合误差与波函数物理 $\langle S^2\rangle$ 残差不同，应独立核验）；`decomposition="real_interpolation"` 为单叶或对称双叶树构造经 FP64 重构校验的实数乘积因子。可通过 `max_spin_terms`、`max_spin_rank` 与 `memory_budget_bytes` 控制展开规模，并用 `prepare_spin_expansion` / `SpinExpansion.from_state_dict` 持久化自旋计划。 当两个各含 $n$ 个活跃自旋的对称块耦合成单重态时，`decomposition="singlet_quadrature"` 只需 $\lfloor n/2\rfloor+1$ 个实数项。高斯–勒让德求积能精确重构固定投影下的自旋系数，仅含浮点舍入误差。
- **电子–空穴对偶。** `representation="auto"` 自动选用粒子数更少的一侧以缩小行列式阶数，并精确还原电子 Fock 相位。高阶行列式和常伴随显著相消，建议使用 `float64` 训练并核验 $\langle S^2\rangle$ 残差。
- **空间占据分组、融合组装与因式化 MinSR。** 启用 `MemoryPolicy` 后，大批量位压缩邻居会先按空间占据归并再分块（$M_S = 0$ 且具备一致自旋反转相位规则的实态还可成对折半求值）。在 V100 和 RTX 4090 D 上，符合条件的 8–16 阶 FP64 批次直接在 LU 分解中按索引读取占据自旋行，两类设备都使用 Triton 余子式保留节点处的多项式导数。模型的 `memory_budget_bytes` 限制分片大小，规划器可以进一步压低上限。改变分片可能影响浮点舍入。单态 `MinSR` 下，默认实 `float64` 主干（以及声明 `real_orbitals = True` 与 `rowwise_occupations = True` 的无参数编码器 + MLP `nn.Sequential` 自定义主干）直接由各层输入激活与输出端导数构造样本 Gram 矩阵，无需逐样本物化完整参数梯度。
- **V100 和 RTX 4090 D 上的 FP64 线性层。** 对未注册钩子、输入维度较小的空间 `nn.Sequential`，单个 CUDA 内核可以同时计算线性层、偏置和 SiLU，也可以计算 `nn.Unflatten` 前的末层投影。原生算子不可用时，激活层可用 PyTorch 矩阵乘法配合 Triton 的偏置和 SiLU 内核。求导、有钩子、指定精度策略或布局不满足条件时，保留原模块调用。在 RTX 4090 D 上，大批量求值可把三种占据的嵌入向量与第一层权重按站点预乘为小表。Triton 内核按占据查表求和，再加偏置并计算 SiLU。每次前向都按当前权重建表，受工作区预算限制。设置了 `max_norm` 的嵌入层保留原有的原地归一化。
- **V100 和 RTX 4090 D 上的占据轨道投影。** 安装与源码一致的原生算子后，无钩子的 FP64 空间骨干网络可以在末层线性投影中跳过空格点。重塑后的末两维必须是格点和轨道列，多组轨道还需要在前面保留组维。RTX 4090 D 也支持单组轨道和 CUDA 图内的采样小批次。部分输出只供自旋求和使用，直接调用骨干网络仍返回稠密结果。索引、隐藏层和输出的合计存储必须满足推理预算。预算不足、不支持的布局、求导、确定性算法与 `execution="torch"` 使用稠密路径。不同内核的 FP64 累加顺序可能有差异。

参见 [spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) 中 H₂ 单重态 VMC 与精确对角化的完整对照（需安装 `pyscf`）。

## 无侵入注册自定义 ansatz 加速钩子

任何模型仅凭标准 `forward(x)` 即可运行全部功能。若模型在 Metropolis 轨迹、连通邻居、自回归前缀或自然梯度迭代中存在可复用结构，既可在模块上直接定义同名方法，也可通过 `nqs_torch.wavefunction` 在类外部注册适配器而无需修改原模型代码；任一钩子返回 `None` 均安全回退至通用路径。所有预计算缓存须严格限定在当前参数版本、buffer、设备与批次内有效。

| 可选扩展操作（`nqs_torch.wavefunction`） | 加速与复用内容 |
| --- | --- |
| `real_log_derivatives` | 仅当非节点处相位对所有可训练参数导数恒为零时返回 `True`，使 `MinSR` 省去虚部 Gram 块。 |
| `prepare_metropolis(x)` | 为[持续链](sampler.md)返回轨迹局部求值器 `evaluate(current, log_psi, proposed)`。 |
| `prepare_neighbors(x, *, n_neighbors)` | 紧凑 exact 矩阵行的中心对数振幅与批量邻居求值器 `evaluate(parent, y)`。 |
| `packed_spatial_order()` | 对逐行独立求值的两比特 SZ 构型返回 `SpatialOrder()`，在分批前将空间占据相同的行排到一起。 |
| `shared_log_values(x, *, cache)` | 在同一推理块内共享只读输入变换。键需包含变换和全部约定。已排序的块可能在 `cache[SpatialOrder]` 中提供每格点两位编码的电子占据数和块内逆索引。不要缓存参数或轨道输出。返回通常的对数振幅或 `None` 以回退。 |
| `state_columns()` | 按输出顺序返回逐列生成原始振幅的单态模块，缩放振幅和导数也需一致。可用于分块雅可比和因子化样本 Gram 矩阵。混合列时返回 `None`，共享可训练参数时自动对整个多态模型求导。 |
| `reusable_signed_logs()` | 仅当求值确定且没有副作用、complex128 对数振幅的相位为 0 或 ±π 且能准确恢复任意列尺度下的实 FP64 振幅时返回 `True`。可复用整批探测值进行本地与全局列缩放。节点求导仍调用 `amplitude`。 |
| `inference_chunk_size(*, device, chunk_size)` | 为 `direct` 局域能量推理提供模型专属单批上限。 |
| `prepare_log_adjoint(x, *, chunk_size, memory_budget_bytes)` | 为 `FullSumState` 提供显存受控的对数振幅 VJP。 |
| `linearize_log_wavefunction` / `log_derivative_factors` | 为 `MatrixFreeSR` 提供 JVP/VJP 算子，或为 `MinSR` 提供层激活因子分解。 |
| `prepare_recurrent` / `prepare_autoregressive` / `conditional_log_probs` | 为[自回归 sampler](autoregressive.md) 提供单格点增量解码与前缀缓存。 |

精确返回类型（`PreparedNeighbors`、`PreparedLogAdjoint`、`LogLinearization`、`FactorLayout`、`RecurrentKernel`）见 [src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py)；新注册适配器后请结合 `execution="torch"` 核对数值一致性。

对于带 `n_states` 的多头 `nn.Module`，可按需在原模块类型上直接注册 `state_columns`、`packed_spatial_order`、`shared_log_values` 和 `reusable_signed_logs`。当内外两层均保留原前向计算时，自动创建的 `SharedBackboneStates` 会转发这些操作。安装前向钩子或改用包装器子类会关闭转发。复用有符号对数还需要原模块提供 `amplitude` 方法。

### 空间占据分组与自旋反转

逐行独立求值的模型可以声明支持按空间占据分组。每个格点占两比特，低位表示 alpha，高位表示 beta。外部适配器可以直接注册。

```python
from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order

@packed_spatial_order.register(MyAnsatz)
def order(model):
    return SpatialOrder()
```

只有当模型输出实振幅、声明 `real_amplitudes = True`，且全局交换 alpha 与 beta 后振幅乘以 $(-1)^{p+D}$ 时，才可返回 `SpatialOrder(flip_parity=p)`。其中 $D$ 为双占据格点数，$p$ 取 0 或 1。应在包含节点的样本上验证该关系。多态模型的各列必须声明相同的分组规则。

在两张 V100 或两张 RTX 4090 D 上，能在一个窗口内处理的大批量 NES 作用可以跨进程复用含符号的 ket 求值。样本并行的各进程需要相同的模型、参数和缓冲区。弱边抽样和 bra 行归约仍由各进程独立执行。在 RTX 4090 D 上，可将排序后的 ket 循环移位再等分，尽量让两卡的物理行数和不同空间占据数都接近。工作区不足、开启确定性算法、存在前向钩子或布局不兼容时，保留本地求值路径。改变分组可能影响浮点舍入。
