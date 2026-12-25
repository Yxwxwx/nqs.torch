# 技术文档

[English](../README.md) · [安装指南](README.zh-CN.md#安装)

`nqs.torch` 采用正交分层设计，各计算组件无需样板代码即可自由拼装：

1. **物理体系与对称扇区（`HamiltonianDriver`、`Space`）** — 在精确 Abelian 或双群对称下编译格点、分子或相对论 `Hamiltonian`，同一 bra 行接口同时服务 ED、基态 VMC、多态 VMC 与 TDVP。
2. **波函数（`torch.nn.Module`）** — 以统一的 `int64[B, L] -> logψ[B]` 合同接入内置回流、自回归、张量网络或自定义 PyTorch 模型，并可通过 `nqs_torch.wavefunction` 无侵入挂载加速钩子。
3. **变分态与抽样（`FullSumState`、`MCState`、`MultiState`）** — 结合精确求和、Metropolis 或自回归 / MPS 独立抽样，内置按 rank 显存规划（`MemoryPolicy`）与分层精度策略（`PrecisionPolicy`）。
4. **驱动、日志与续算（`VMC`、`ExcitedVMC`、`TDVP`）** — 组合 `SR` / `MinSR` / `MatrixFreeSR` 自然梯度、标准 PyTorch 优化器、RK 时间积分器、统一 `nqs_torch.logging` 与原子 HDF5 `checkpoint`。

## 可运行示例

`examples/` 下的 17 个脚本均为独立完整演示，默认在 CPU 上直接运行。可在仓库根目录执行 `python examples/hubbard_2d.py`；运行量子化学与张量网络示例前请先执行 `pip install '.[pyscf,tensor-network]'`。

| 任务 | 脚本 | 可选依赖 |
| --- | --- | --- |
| 自定义格点与带点群对称的分子 ED | [hubbard_2d.py](../../examples/hubbard_2d.py) · [molecular_ed.py](../../examples/molecular_ed.py) | — |
| RHF、UHF、GHF 与 DHF 积分提取与检验 | [qc_hamiltonian.py](../../examples/qc_hamiltonian.py) | `pyscf` |
| 自旋适配 SA-NNBF 基态与 NES 激发态 | [spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) · [nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py) | `pyscf` |
| 自回归基态（`Transformer`、`RNN`、`MPSRNN`） | [autoregressive_vmc.py](../../examples/autoregressive_vmc.py) | 仅 `--model mps-rnn` 需要 `tensor-network` |
| 混合 TN + NN 基态训练 | [tensor_network_vmc.py](../../examples/tensor_network_vmc.py) | `tensor-network` |
| 实时动力学：全求和 TDVP 与抽样 tVMC | [tdvp.py](../../examples/tdvp.py) · [tvmc.py](../../examples/tvmc.py) | — |
| 自定义 Metropolis 提案规则与自定义 PyTorch 波函数 | [custom_sampler.py](../../examples/custom_sampler.py) · [custom_vmc.py](../../examples/custom_vmc.py) | — |
| 显存预算管理与两阶段混合精度精修 | [memory_budget_vmc.py](../../examples/memory_budget_vmc.py) · [mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py) | — |
| 有限群对称性投影与可选后处理精化 | [symmetry_projected.py](../../examples/symmetry_projected.py) · [symmetry_projected_qc.py](../../examples/symmetry_projected_qc.py) · [one_step_lanczos.py](../../examples/one_step_lanczos.py) · [model_space_refinement.py](../../examples/model_space_refinement.py) | — |

## 专题指南

### Hamiltonian 与对称性

| 主题 | 文档 |
| --- | --- |
| 自旋、费米子、玻色子与耦合格点模型 | [自定义 Hamiltonian](hamiltonian.md) |
| RHF、UHF、GHF、DHF 分子 Hamiltonian 与 PySCF 提取 | [分子 Hamiltonian](molecular_local_energy.md) |
| 轴向角动量（$L_z$、$J_z$）、旋量与 Abelian 双群 | [轴向角动量与 Abelian double groups](symmetry.md) |

### 求解器、估计器与运行控制

| 主题 | 文档 |
| --- | --- |
| CPU、单卡与多 GPU 稀疏低能本征求解 | [稀疏 exact diagonalization](exact.md) |
| `exact`、`semistochastic` 与 heat-bath `direct` 局域能量估计器 | [批量 local energy](local_energy.md) |
| 扇区感知 Metropolis 提案、独立 Born 抽样与链收敛诊断 | [Sampler](sampler.md) |
| 基态 VMC、`MinSR` + `AdamW`、多 GPU 并行与续算 | [Variational Monte Carlo](vmc.md) |
| 顺序重叠惩罚、联合 `NES`、guided/Born 元组抽样与 Ritz 统计诊断 | [激发态与多态 VMC](excited_states.md) |
| 实/虚时间 FullSum TDVP、Monte Carlo tVMC 与淬火演化 | [含时变分原理（TDVP / tVMC）](tdvp.md) |
| 按 rank 工作区显存规划与行分片 / 隐式对偶 `MinSR` | [显存预算](memory.md) |
| 终端、内存与 JSONL 结构化日志及原子 HDF5 恢复 | [训练日志与恢复](logging.md) |

### 波函数与数值精度

| 主题 | 文档 |
| --- | --- |
| 内置模型、`SpinAdaptedNNBF` 与 `nqs_torch.wavefunction` 扩展接口 | [波函数模型与扩展接口](models.md) |
| 有限群一维对称性投影（`SymmetryProjected`，格点与量子化学对称扇区推荐默认开启） | [有限群对称性投影](symmetry_projected.md) |
| 单基态一步 Lanczos 后处理（`OneStepLanczos`，默认关闭、按需开启） | [单基态一步 Lanczos 后处理](one_step_lanczos.md) |
| 模型空间 Rayleigh–Ritz 读出（`ModelSpaceRefinement`，默认关闭、按需开启） | [模型空间后处理读出](model_space_refinement.md) |
| 按模块/角色混合精度、认证 INT8 投影与 CUDA Graph 重放 | [波函数计算精度](precision.md) |
| `Transformer`、`RNN`、`MPSRNN`、`MLPPhase` 与前缀计数树抽样 | [Autoregressive 波函数](autoregressive.md) |
| `TensorNetworkWavefunction`、`NeuralTensorNetwork`、PEPS `boundary_chi` 与 MPS 抽样 | [Tensor network 与混合波函数](tensor_network.md) |

### 原生 GPU 算子

| 主题 | 文档 |
| --- | --- |
| SM70/SM80/SM89 预编译 wheel、源码编译及批量 LU / 哈希去重算子 | [可选 CUDA 算子](native_development.md) |
