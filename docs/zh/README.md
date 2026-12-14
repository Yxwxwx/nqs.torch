# 技术文档

[English](../README.md) · [安装指南](README.zh-CN.md#安装)

在 `nqs.torch` 中，Hamiltonian、波函数、sampler、估计器、优化器与时间积分器相互独立。编译后的 `Hamiltonian` 向 ED、批量 local energy 与动力学提供同一套 bra 行矩阵元 $H_{xy} = \langle x|H|y\rangle$；`VMC` 与 `TDVP` 则将变分态（`MCState` 或 `FullSumState`）、估计器以及求解器或优化器串联成基态优化或含时演化流程。

各篇指南先介绍物理约定与公开接口，再说明哪些底层优化会自动触发、哪些需要显式配置。文中所有示例命令均假定已安装依赖，并在仓库根目录执行。

## 目录

### Hamiltonian 与对称性

| 主题 | 文档 |
| --- | --- |
| 自旋、费米子、玻色子与混合格点模型 | [自定义 Hamiltonian](hamiltonian.md) |
| RHF、UHF、GHF、DHF 分子 Hamiltonian 与 PySCF 提取 | [分子 Hamiltonian](molecular_local_energy.md) |
| 轴向角动量（$L_z$、$J_z$）与 Abelian double groups | [轴向角动量与 Abelian double groups](symmetry.md) |

### 求解器与估计器

| 主题 | 文档 |
| --- | --- |
| CPU、单卡与多 GPU 稀疏低能本征求解 | [稀疏 exact diagonalization](exact.md) |
| exact、semistochastic 与 direct local energy 估计器 | [批量 local energy](local_energy.md) |
| Metropolis 提案、独立 Born 抽样、链运动与有效样本数 | [Sampler](sampler.md) |
| 抽样、SR / MinSR / MatrixFreeSR、多 GPU 并行与续算 | [Variational Monte Carlo](vmc.md) |
| 顺序重叠惩罚、NES 多态 VMC、Ritz 分析与自旋诊断 | [激发态与多态 VMC](excited_states.md) |
| 实/虚时间 FullSum TDVP、Monte Carlo tVMC 与续算 | [含时变分原理（TDVP / tVMC）](tdvp.md) |
| 每个 rank 的工作区预算与行分片 / 隐式对偶 MinSR | [显存预算](memory.md) |
| 终端、内存和 JSONL 输出，HDF5 恢复 | [训练日志与恢复](logging.md) |

### 波函数 ansatz

| 主题 | 文档 |
| --- | --- |
| 内置模型、spin-adapted NNBF 与自定义加速接口 | [波函数模型与扩展接口](models.md) |
| 混合精度求值、derivative replay 与 reference 续算 | [波函数计算精度](precision.md) |
| Autoregressive Transformer、对称性掩码与 counted-tree 抽样 | [Autoregressive 波函数](autoregressive.md) |
| `quimb` tensor network、混合 TN + NN 与开边界 MPS 精确抽样 | [Tensor network 与混合波函数](tensor_network.md) |

### 原生 GPU 算子

| 主题 | 文档 |
| --- | --- |
| 编译、加载与开发可选的 CUDA C++ 扩展 | [可选 CUDA 算子](native_development.md) |
