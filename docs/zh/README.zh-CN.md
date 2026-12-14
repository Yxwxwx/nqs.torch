# nqs.torch

[English](../../README.md) · [技术文档](README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [许可证](../../LICENSE)

**nqs.torch** 是一个基于 PyTorch 的量子多体与量子化学科学计算库，提供神经量子态（NQS）、稀疏精确对角化（ED）、基态与激发态变分蒙特卡洛（VMC）以及含时变分动力学（TDVP / tVMC），统一覆盖格点多体模型与从头算 / 相对论电子结构体系。

## 设计特色

- **高度解耦、自由组合（Flexible）。** Hilbert 空间、Abelian 与双群对称性、Hamiltonian、波函数 ansatz、抽样器（sampler）、局域能量估计器、自然梯度预条件器与时间积分器彼此正交。任何满足 `int64[batch, sites] -> logψ[batch]` 的确定性 PyTorch `nn.Module` 都无需继承框架基类即可直接接入 ED 对照、基态 `VMC`、多态 `ExcitedVMC` 与 `TDVP`；进阶的邻居缓存、轨迹增量求值与伴随分解亦可通过 `nqs_torch.wavefunction` 和 `nqs_torch.hamiltonian` 在类外无侵入注册。
- **兼顾数值严谨与硬件性能（Effective）。** 默认保持 `float64` / `complex128` 参考精度，并由 `MemoryPolicy` 自动按 rank 规划工作区显存；位压缩组态哈希去重、heat-bath `direct` 与占据加权 `semistochastic` 估计器、多 GPU 行分片及隐式对偶 `MinSR`、按模块/角色划分的可选混合精度与带逐组态误差上界的 INT8 Tensor Core 投影、CUDA Graph 重放以及原子 HDF5 checkpoint 均按模型能力与硬件惰性派发，同时完整保留可移植的 PyTorch 参考路径。

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,))
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=2048, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2)).run(100)
```

无需改动外围工作流，即可将 `model` 替换为 `Transformer`、`MPSRNN`、`NeuralTensorNetwork` 或任意自定义 `nn.Module`，或将同一 `H` 用于 `H.diagonalize(...)`、`ExcitedVMC` 与 `TDVP`。

## 环境要求

- Python 3.12 与 PyTorch `>=2.12,<3`
- NVIDIA GPU 运行需匹配显卡驱动；仅在从源码自行编译可选原生 CUDA 扩展时才需要 CUDA Toolkit

## 安装

```bash
pip install nqs-torch
```

在已安装 CUDA 版 PyTorch 的 NVIDIA GPU 环境中，安装 `cuda` extra 以启用 Triton 加速算子：

```bash
pip install 'nqs-torch[cuda]'
```

**Linux x86-64 上的 NVIDIA V100（SM70）** 建议使用 `cu126` extra 并指定官方 CUDA 12.6 索引，以锁定经过验证的 `torch==2.14.1+cu126` 运行时：

```bash
pip install 'nqs-torch[cu126]' --extra-index-url https://download.pytorch.org/whl/cu126
```

各领域可选依赖可按需组合，例如 `pip install 'nqs-torch[cuda,pyscf,tensor-network]'`：

| 可选依赖 | 用途 |
| --- | --- |
| `cuda` | NVIDIA GPU 加速所需的 Triton 算子依赖 |
| `cu126` | V100（SM70）验证所用的 Triton 与 PyTorch `2.14.1+cu126` |
| `sm70`、`sm80`、`sm89` | 面向 V100、A100 与 RTX 4090 D 的预编译原生 CUDA 算子 wheel（[可选 CUDA 算子指南](native_development.md)） |
| `pyscf` | 从 PySCF 提取活性空间积分（支持 RHF、UHF、GHF、DHF） |
| `tensor-network` | 通过 `quimb`、`cotengra` 与 `symmray` 支持张量网络与混合波函数 |

从本地仓库安装可执行 `pip install .`（或 `'.[pyscf,tensor-network]'`），在仓库根目录运行 `python examples/hubbard_2d.py` 即可在 CPU 上验证环境。

## 核心能力

### 波函数 ansatz

所有内置与自定义模型共用同一接口：接收 `int64[batch, sites]` 组态张量，返回同设备上的 $\log\psi(x)$（正波函数返回实数，带符号或复波函数返回 $\log|\psi(x)| + i\phi(x)$）。

- **神经回流波函数（`NNBF`、`SpinAdaptedNNBF`）。** 面向固定电子数扇区的组态依赖 Slater 行列式，支持连续复相位、自旋限制轨道、多空间轨道组（`n_orbital_sets`），以及保持总自旋 $S$ 严格守恒的精确 Fourier、投影 CP 或实数插值（`real_interpolation`）Clebsch–Gordan 自旋展开。（[SA-NNBF 基态](../../examples/spin_adapted_vmc.py)）
- **自回归解码器（`Transformer`、`RNN`、`MPSRNN`、`Autoregressive`、`MLPPhase`）。** 将 Born 分布分解为因果条件概率 $\prod_i P(x_i \mid x_{<i})$，可搭配局域相位或全组态 `MLPPhase` 相位网络，支持基于动态规划的精确 Abelian 对称掩码、由 MPS 初始化的矩阵递推（`MPSRNN`）以及无自相关的 IID 或前缀计数树（counted-tree）抽样。（[Autoregressive VMC](../../examples/autoregressive_vmc.py)）
- **张量网络与神经修正张量网络（`TensorNetworkWavefunction`、`ProductWavefunction`、`NeuralTensorNetwork`）。** 将 `quimb` 张量网络封装为可微 PyTorch 模块，支持乘积型 TN × NN correlator、基于全局注意力的组态依赖张量修正（`NeuralTensorNetwork`）、开边界矩形 PEPS 固定截断维收缩（`boundary_chi`）、开边界 MPS 扇区投影精确抽样以及 `symmray` Abelian 分块稀疏网络。（[混合 TN + NN VMC](../../examples/tensor_network_vmc.py)）
- **基础变分模型与外部加速钩子（`Slater`、`MultiSlater`、`RBM`、`Jastrow`）。** 标准参考 ansatz 支持连通邻居增量更新，并可通过 `nqs_torch.wavefunction` 为自定义模型注册专用加速算子。（[波函数模型](models.md) · [自定义 VMC](../../examples/custom_vmc.py)）

### Hamiltonian、求解器与动力学

- **格点、分子与相对论 Hamiltonian。** 基于局域基矢与有序算符串构建自旋、费米子、玻色子及耦合模型，支持任意 Abelian 对称群直积（`U1`、`U1Fermi`、`Zk`、`ZkFermi`、`AbelianPG`、`LZ`、`JZ`）；或直接由数值积分（及 PySCF）构建 RHF、UHF、GHF 与无对近似 DHF 的 Slater–Condon Hamiltonian（支持复旋量与 `AbelianDoubleGroup` 双群对称性）。（[Hubbard 模型](../../examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](../../examples/qc_hamiltonian.py)）
- **稀疏精确对角化（ED）。** CPU 调用 SciPy ARPACK，单卡及多卡 GPU 采用行分片 restarted block Rayleigh–Ritz，支持自动在直接二进制寻址、CSR 与 matrix-free 表示间选择并独立复核本征残差与正交性。（[分子 ED](../../examples/molecular_ed.py)）
- **批量局域能量。** 提供 `exact`、`semistochastic` 与基于 heat-bath 有序对表的 `direct` 重要性抽样估计器（同步支持多列算符作用 `apply_operator`），内置位压缩组态去重与有界显存流式窗口。（[批量局域能量](local_energy.md)）
- **可组合 VMC、显存规划与混合精度。** 自由组合 Metropolis 或自回归 sampler、`SR` / `MinSR` / `MatrixFreeSR` 自然梯度（支持相位目标速率 `phase_scale` 及 `AdamW` / `BoundedSGD`）、按 rank 规划的 `MemoryPolicy`、多 GPU 行分片与隐式对偶 CG、可选混合精度预训练与 `float64` 精修、统一日志输出及原子 HDF5 续算。（[显存预算](../../examples/memory_budget_vmc.py) · [混合精度](../../examples/mixed_precision_vmc.py) · [自定义 sampler](../../examples/custom_sampler.py)）
- **激发态与多态 VMC。** 提供针对存储隔离冻结态的顺序重叠惩罚（`OverlapPenalty` / `SubspaceProjectorPenalty`）与联合 Natural Excited States（`NES`），支持 guided 与纯 Born 元组抽样、节点安全的精确余子式作用、事务级原子步回滚，以及独立分块 jackknife Ritz 与跃迁矩阵估计（`estimate_subspace`、`estimate_nes_matrix`）。（[SA-NNBF 与 NES](../../examples/nes_sa_nnbf.py)）
- **实/虚时间 TDVP 与 tVMC。** 在静态、平滑含时 $H(t)$ 或分段淬火 Hamiltonian 下求解投影 McLachlan 动力学，同一驱动统一支持确定性 `FullSumState`（自适应 RK23/RK45 + FSAL）与随机 `MCState`（`ResampleEachStage`、`ReweightWithinStep`），提供 `Spectral` / `SVD` / `MinSR` / `MatrixFree` 切空间求解器、冻结参数子空间与隔离的观测随机数流。（[TDVP](../../examples/tdvp.py) · [tVMC](../../examples/tvmc.py)）

## 文档导航

完整的独立示例索引与专题技术指南请参阅 [docs/zh/README.md](README.md)（简体中文）或 [docs/README.md](../README.md)（English）。
