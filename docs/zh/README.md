# 技术文档

[English](../README.md) · [安装指南](README.zh-CN.md#安装)

先运行下表中的脚本，再查阅对应指南中的接口与性能选项。

## 可运行示例

所有示例默认使用 CPU。在仓库根目录执行 `python examples/hubbard_2d.py`，也可换成下表中的其他脚本。要运行全部 13 个示例，先执行 `pip install '.[pyscf,tensor-network]'`。

| 任务 | 脚本 | 可选依赖 |
| --- | --- | --- |
| 自定义格点、分子对称性与 ED | [hubbard_2d.py](../../examples/hubbard_2d.py) · [molecular_ed.py](../../examples/molecular_ed.py) | — |
| RHF、UHF、GHF 与 DHF 积分 | [qc_hamiltonian.py](../../examples/qc_hamiltonian.py) | `pyscf` |
| SA-NNBF 基态与激发态 | [spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) · [nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py) | `pyscf` |
| 自回归基态 | [autoregressive_vmc.py](../../examples/autoregressive_vmc.py) | 仅 `--model mps-rnn` 需要 `tensor-network` |
| TN + NN 基态 | [tensor_network_vmc.py](../../examples/tensor_network_vmc.py) | `tensor-network` |
| 实时演化，全空间求和与抽样 | [tdvp.py](../../examples/tdvp.py) · [tvmc.py](../../examples/tvmc.py) | — |
| 自定义 sampler 和 ansatz | [custom_sampler.py](../../examples/custom_sampler.py) · [custom_vmc.py](../../examples/custom_vmc.py) | — |
| 显存预算与混合精度 | [memory_budget_vmc.py](../../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py) | — |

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
| 抽样、MinSR + AdamW、多 GPU 并行与续算 | [Variational Monte Carlo](vmc.md) |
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
