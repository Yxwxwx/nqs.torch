# 技术文档

[English](../README.md) · [安装指南](README.zh-CN.md#安装)

`nqs.torch` 围绕四个正交层次构建，无需框架样板代码即可自由拼装：

1. **Hamiltonian 与对称性（`HamiltonianDriver`、`Space`、`Q`）** — 在精确 Abelian 或双群对称下编译格点、从头算分子或相对论旋量 `Hamiltonian`；同一 bra 行算符同时服务 ED、VMC、多态 `ExcitedVMC`、后处理读出与 `TDVP`。
2. **波函数（`torch.nn.Module`、`SymmetryProjected`）** — 以统一的 `int64[B, L] -> logψ[B]` 合同接入自旋适配回流、自回归、张量网络、有限群投影或自定义 PyTorch 模型，并通过 `nqs_torch.wavefunction` 无侵入挂载加速钩子。
3. **变分态与抽样（`FullSumState`、`MCState`、`MultiState`）** — 结合全空间求和、扇区感知 Metropolis / 并行回火或独立 Born 抽样，内置按 rank 显存规划（`MemoryPolicy`）与分层精度策略（`PrecisionPolicy`）。
4. **驱动、求解器与续算（`VMC`、`ExcitedVMC`、`TDVP`）** — 组合 `SR` / `MinSR` / `MatrixFreeSR` / `AdamSR` / `MARCH` 自然梯度、RK 时间积分器、按需开启的 `OneStepLanczos` / `ModelSpaceRefinement` 读出、结构化 `nqs_torch.logging` 与原子 HDF5 checkpoint。

## 可运行示例

`examples/` 下的全部 24 个独立脚本均可直接在 CPU 上开箱运行（并在可用时自动支持 CUDA 或 `torchrun` 多进程并行）。可在仓库根目录执行 `python examples/hubbard_2d.py`；涉及 PySCF 或 `quimb` 的脚本可通过 `pip install '.[pyscf,tensor-network]'` 启用。

| 计算任务 | 独立脚本 | 可选依赖 |
| --- | --- | --- |
| 格点模型与纯数组分子精确对角化（ED） | [hubbard_2d.py](../../examples/hubbard_2d.py) · [molecular_ed.py](../../examples/molecular_ed.py) | — |
| 从 PySCF 提取 RHF、UHF、GHF 与相对论 DHF 积分 | [qc_hamiltonian.py](../../examples/qc_hamiltonian.py) | `pyscf` |
| 自旋适配 `SpinAdaptedNNBF` 基态 VMC | [spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) | `pyscf` |
| 多态激发态 VMC（`NES`、加权 `NES`、边际 Born `NES`、`JointPenalty`） | [nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py) · [weighted_nes.py](../../examples/weighted_nes.py) · [marginal_nes.py](../../examples/marginal_nes.py) · [nes_ablation.py](../../examples/nes_ablation.py) · [joint_penalty.py](../../examples/joint_penalty.py) | `pyscf`（`nes_sa_nnbf`、`weighted_nes` 或 `--input FCIDUMP`） |
| 奇电子 Kramers 双重态与边际 NES | [kramers_marginal_nes.py](../../examples/kramers_marginal_nes.py) | 仅 `--h2s` 需要 `pyscf` |
| 有限群对称性投影（格点动量、`AbelianPG` 与自旋反转） | [symmetry_projected.py](../../examples/symmetry_projected.py) · [symmetry_projected_qc.py](../../examples/symmetry_projected_qc.py) | — |
| 按需开启的后处理精化（`OneStepLanczos`、`ModelSpaceRefinement`） | [one_step_lanczos.py](../../examples/one_step_lanczos.py) · [model_space_refinement.py](../../examples/model_space_refinement.py) | — |
| 自回归基态 VMC（`Transformer`、`RNN`、`MPSRNN`） | [autoregressive_vmc.py](../../examples/autoregressive_vmc.py) | 仅 `--model mps-rnn` 需要 `tensor-network` |
| 严格自旋适配 `SpinAdaptedTransformer`、分子 Transformer 与 AR Marginal NES / `DirectAR` | [spin_adapted_transformer.py](../../examples/spin_adapted_transformer.py) · [molecular_transformer.py](../../examples/molecular_transformer.py) · [ar_marginal_nes.py](../../examples/ar_marginal_nes.py) | — |
| 混合 `quimb` MPS × 神经关联因子 VMC | [tensor_network_vmc.py](../../examples/tensor_network_vmc.py) | `tensor-network` |
| 实时淬火动力学（全求和 `TDVP` 与抽样 `tVMC`） | [tdvp.py](../../examples/tdvp.py) · [tvmc.py](../../examples/tvmc.py) | — |
| 自定义 PyTorch 波函数、自定义 Metropolis 提案与位压缩 `@prepare_rows` | [custom_vmc.py](../../examples/custom_vmc.py) · [custom_sampler.py](../../examples/custom_sampler.py) · [custom_rows.py](../../examples/custom_rows.py) | — |
| 按 rank 显存预算与 FP32 → FP64 两阶段混合精度精修 | [memory_budget_vmc.py](../../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py) | — |

## 专题指南

### 1. Hamiltonian 与对称性

| 主题 | 文档 |
| --- | --- |
| 通过 `HamiltonianDriver` 构建自旋、费米子、玻色子与耦合格点算符 | [自定义 Hamiltonian](hamiltonian.md) |
| RHF、UHF、GHF、DHF Slater–Condon Hamiltonian 与 PySCF 提取 | [分子 Hamiltonian](molecular_local_energy.md) |
| 轴向角动量（$L_z$、$J_z$）、旋量与 `AbelianDoubleGroup` 双群 | [轴向角动量与 Abelian double groups](symmetry.md) |

### 2. 波函数与对称性投影

| 主题 | 文档 |
| --- | --- |
| 内置模型、`SpinAdaptedNNBF`（`spin_quadrature`）、`SpinAdaptedTransformer` 与 `nqs_torch.wavefunction` | [波函数模型与扩展接口](models.md) |
| 有限群一维对称性投影（`SymmetryProjected`，格点与量子化学对称扇区推荐默认开启） | [有限群对称性投影](symmetry_projected.md) |
| `SpinAdaptedTransformer`、`Transformer`、`RNN`、`MPSRNN`、`AutoregressiveMixture` 与计数树抽样 | [Autoregressive 波函数](autoregressive.md) |
| `TensorNetworkWavefunction`、`NeuralTensorNetwork`、PEPS `boundary_chi` 与 MPS 抽样 | [Tensor network 与混合波函数](tensor_network.md) |

### 3. 求解器、VMC、激发态、动力学与后处理

| 主题 | 文档 |
| --- | --- |
| CPU、单卡与多 GPU 稀疏低能本征求解与有限支撑观测量 | [稀疏 exact diagonalization](exact.md) |
| `exact`、`semistochastic`、`systematic` 与 heat-bath `direct` 局域能量估计器 | [批量 local energy](local_energy.md) |
| 扇区感知 Metropolis 提案、`ParallelTempering`、Born 抽样与链收敛诊断 | [Sampler](sampler.md) |
| 基态 `VMC`、`SR` / `MinSR` / `MatrixFreeSR`、`AdamSR` / `MARCH` / `DIIS` 与 CI-VMC | [Variational Monte Carlo](vmc.md) |
| 实用激发态求解：**Marginal NES**、`AutoregressiveBorn`、`DirectAR`、`OverlapPenalty` 与 `JointPenalty` | [激发态与多态 VMC](excited_states.md) |
| KA-NNBF、配对体积采样与合并 Ritz 复测 | [Kramers 双重态](kramers.md) |
| 独立科学审计（`vmc.audit`）、分块 jackknife 区间、全部能隙与物理根追踪 | [独立科学审计](audit.md) |
| 单基态一步 Lanczos 后处理（`OneStepLanczos`，默认关闭、按需开启） | [单基态一步 Lanczos 后处理](one_step_lanczos.md) |
| 模型空间 Rayleigh–Ritz 读出（`ModelSpaceRefinement`，默认关闭、按需开启） | [模型空间后处理读出](model_space_refinement.md) |
| 实/虚时间 FullSum `TDVP`、Monte Carlo `tVMC` 与淬火演化 | [含时变分原理（TDVP / tVMC）](tdvp.md) |

### 4. 运行控制、数值精度、续算与原生算子

| 主题 | 文档 |
| --- | --- |
| 按 rank 工作区显存规划与行分片 / 隐式对偶 `MinSR` | [显存预算](memory.md) |
| 按模块/角色混合精度、认证 INT8 投影与 CUDA Graph 重放 | [波函数计算精度](precision.md) |
| 终端、内存与 JSONL 结构化日志、平台期检查及原子 HDF5 恢复 | [训练日志与恢复](logging.md) |
| SM70/SM80/SM89 预编译 wheel、源码编译及批量 LU / 哈希去重算子 | [可选 CUDA 算子](native_development.md) |
