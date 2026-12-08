# nqs.torch

[English](../../README.md) · [技术文档](README.md) · [许可证](../../LICENSE)

**nqs.torch** 是一个基于 PyTorch 的科学计算库，面向格点模型与从头算量子化学中的 neural quantum states（NQS）、稀疏 exact diagonalization（ED）、variational Monte Carlo（VMC）以及含时变分动力学（TDVP / tVMC）。

库中的 Hamiltonian、对称扇区、波函数 ansatz、sampler、local energy 估计器、自然梯度 preconditioner 与时间积分器彼此解耦、按需组合。同一个编译好的 Hamiltonian 可同时用于 ED、批量 local energy 计算、VMC 训练以及实/虚时间 TDVP 演化；任何返回 $\log\psi(x)$ 的普通 PyTorch `nn.Module` 都可以直接接入整套工作流。

## 环境要求

- Python 3.12 与 PyTorch `>=2.12,<3`
- 在 NVIDIA GPU 上运行需要匹配的驱动；仅在自行编译可选的原生 CUDA 扩展时才需要 CUDA Toolkit

## 安装

从 PyPI 安装基础包。

```bash
pip install nqs-torch
```

[PyPI](https://pypi.org/project/nqs-torch/) · [技术文档](README.md) · [自定义 PyTorch 波函数示例](../../examples/custom_vmc.py)

对于已具备兼容 CUDA 版 PyTorch 的 NVIDIA GPU 环境，安装 `cuda` extra。

```bash
pip install 'nqs-torch[cuda]'
```

**Linux x86-64 上的 V100** 使用 `cu126` extra 和 PyTorch 官方 CUDA 12.6 软件包索引，以安装已验证的 `torch==2.14.1+cu126`。

```bash
pip install 'nqs-torch[cu126]' --extra-index-url https://download.pytorch.org/whl/cu126
```

其他 extra 可按需组合，例如 `pip install 'nqs-torch[pyscf,tensor-network]'`。

| 可选依赖 | 用途 |
| --- | --- |
| `cuda` | NVIDIA GPU 加速所需的 Triton 算子依赖 |
| `cu126` | V100 所用的 Triton 和 PyTorch `2.14.1+cu126` |
| `sm70`、`sm80`、`sm89` | 面向 V100、A100 与 RTX 4090 D 的预编译原生 CUDA 核函数 wheel |
| `pyscf` | 从 PySCF 提取活性空间分子积分 |
| `tensor-network` | 通过 `quimb`、`cotengra` 与 `symmray` 支持 tensor network 波函数 |

从本地检出的仓库安装时，用 `pip install .`，或在上面的 extra 命令中用 `.` 替换 `nqs-torch`。在仓库根目录运行 `python examples/hubbard_2d.py` 可在 CPU 上验证安装。

如需编译并加载可选的原生 CUDA 扩展（用于压缩组态去重与批量 `slogdet`），请参阅[可选 CUDA 算子指南](native_development.md)。

## 主要特性

### 波函数 ansatz

所有内置与自定义模型共用同一套 PyTorch 接口：接收 `int64[batch, sites]` 组态张量，返回同设备上的 $\log\psi(x)$（正波函数返回实数，带符号或复波函数返回 $\log|\psi(x)| + i\phi(x)$）。

- **Neural-network backflow（`NNBF`、`SpinAdaptedNNBF`）。** 面向固定电子数空间的组态依赖 Slater determinant，支持连续相位、自旋限制轨道，以及保持总自旋 $S$ 守恒的精确或紧凑 spin-adapted 展开。（[分子 VMC](../../examples/molecular_vmc.py) · [Spin-adapted VMC](../../examples/spin_adapted_vmc.py)）
- **Autoregressive 网络（`Transformer`、`Autoregressive`）。** 将 Born 概率 $|\psi(x)|^2$ 分解为因果条件概率之积，支持独立相位网络、精确的 Abelian 对称性掩码，以及直接 IID 或 counted-tree 精确抽样。（[Autoregressive VMC](../../examples/autoregressive_vmc.py)）
- **Tensor network 与混合 TN + NN（`TensorNetworkWavefunction`、`ProductWavefunction`）。** 将 `quimb` tensor network 封装为可微 PyTorch 模块，可冻结或与神经网络 correlator 联合训练；支持开边界 MPS 的扇区精确抽样，以及 `symmray` 的 Abelian 分块稀疏网络。（[混合 TN + NN VMC](../../examples/tensor_network_vmc.py) · [导入 block2 MPS](../../examples/block2_tensor_network_vmc.py)）
- **基础变分模型（`Slater`、`MultiSlater`、`RBM`、`Jastrow`）。** 常用参考 ansatz，支持针对邻居组态的增量更新复用。（[内置波函数示例](../../examples/builtin_wavefunctions.py)）

### Hamiltonian、ED、VMC 与 TDVP

- **自定义格点 Hamiltonian。** 通过局域基矢、局域算符矩阵和有序算符串构建自旋、费米子、玻色子及电声耦合模型，支持任意 Abelian 对称群直积（`U1`、`U1Fermi`、`Zk`、`ZkFermi`、`AbelianPG`、`LZ`、`JZ`），也支持接入自定义位压缩行算子。（[Heisenberg 链](../../examples/heisenberg.py) · [Hubbard–Holstein 模型](../../examples/electron_boson.py) · [自定义行算子](../../examples/custom_hamiltonian_rows.py)）
- **分子与相对论 Hamiltonian。** 直接从数值积分（或通过 PySCF）构造 RHF、UHF、GHF 与 no-pair DHF 的 Slater–Condon Hamiltonian，支持复 spinor、Abelian 点群与双群（double groups），以及守恒的 $L_z$、$J_z$。（[分子 ED](../../examples/molecular_ed.py) · [相对论 local energy](../../examples/relativistic_local_energy.py)）
- **稀疏 ED。** 在 CPU 上调用 SciPy ARPACK，在 GPU 和多卡场景下使用 restarted block Rayleigh–Ritz，支持组装 CSR 矩阵、matrix-free 算符以及按行切分的多 GPU 求解。（[多 GPU ED](../../examples/distributed_ed.py)）
- **批量 local energy。** 提供 `exact`、`semistochastic` 与 `direct` 重要性抽样估计器，自动对压缩组态去重并按显存预算流式求值。（[Semistochastic 与 direct local energy](../../examples/semistochastic_local_energy.py)）
- **可组合的 VMC、显存预算与精度控制。** 自由搭配 Metropolis 或 autoregressive sampler、local energy 估计器、标准 PyTorch optimizer 以及自然梯度 preconditioner（`SR`、`MinSR`、`MatrixFreeSR`），支持按 rank 规划显存的 `MemoryPolicy`、多 GPU 行分片与隐式对偶 CG 求解、可选混合精度训练与 `float64` 精修，以及原子写入的 HDF5 checkpoint 续算。（[自定义 VMC](../../examples/custom_vmc.py) · [显存预算 VMC](../../examples/memory_budget_vmc.py) · [混合精度 VMC](../../examples/mixed_precision_vmc.py)）
- **激发态与多态 VMC。** 支持顺序 `OverlapPenalty` / `SubspaceProjectorPenalty` 与联合 Natural Excited States（`NES`），通用兼容物理 `NNBF`/`SpinAdaptedNNBF`（含多空间轨道组 `n_orbital_sets`）、自回归 `Transformer`、混合 TN + NN 及普通 `nn.Module`，配备节点安全多列作用、公共测度与 tuple 采样、独立 Ritz 与跃迁估计及版本化 HDF5 续算。（[三类 ansatz 激发态示例](../../examples/excited_states.py) · [分子激发态示例](../../examples/molecular_excited_states.py)）
- **实/虚时间 TDVP 与 tVMC。** 在静态、平滑含时或分段 quench Hamiltonian 下演化任意 `nn.Module` 波函数，支持确定性 `FullSumState`（含自适应 RK23/RK45 + FSAL）与随机 `MCState`（`ResampleEachStage` / `ReweightWithinStep`），提供谱滤波/SVD/MinSR/MatrixFree 切空间求解器、冻结参数子空间与事务级 HDF5 动力学 checkpoint。（[1D Ising TDVP](../../examples/tdvp_netket_ising.py) · [Hofstadter tVMC](../../examples/tvmc_laqx_hofstadter.py)）

## 文档导航

完整的专题手册请查阅 [docs/zh/README.md](README.md)（简体中文）或 [docs/README.md](../README.md)（English）。
