# nqs.torch

[English](../../README.md) · [技术文档](README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [许可证](../../LICENSE)

**nqs.torch** 是一个基于 PyTorch 的量子多体与量子化学科学计算库，统一支持神经量子态（NQS）、稀疏精确对角化（ED）、基态与激发态变分蒙特卡洛（VMC）以及含时变分动力学（TDVP / tVMC），覆盖格点多体模型与从头算 / 相对论电子结构体系。

## 设计特色

- **对称性优先的 Hamiltonian 编译。** 沿用 `block2` 的驱动范式，`HamiltonianDriver` 可在精确 Abelian（`U1`、`U1Fermi`、`Zk`、`AbelianPG`、`LZ`、`JZ`）与 `AbelianDoubleGroup` 双群对称下编译自旋/费米子/玻色子格点模型及 RHF、UHF、GHF、无对近似 DHF 分子积分；同一 `Hamiltonian` 的 bra 行接口统一驱动 ED、VMC、多态 `ExcitedVMC` 与 `TDVP`。
- **正交解耦、原生 PyTorch 组合。** Hilbert 空间、Hamiltonian、波函数 ansatz、抽样器（sampler）、局域能量估计器、自然梯度求解器与时间积分器彼此独立。任意满足 `int64[batch, sites] -> logψ[batch]` 的确定性 `torch.nn.Module` 无需继承框架基类即可直接运行；进阶邻居缓存与压缩行生成可通过 `nqs_torch.wavefunction` 与 `nqs_torch.hamiltonian` 在类外无侵入挂载。
- **参考级数值精度与自动硬件加速。** 默认保持 `float64` / `complex128` 精度并由 `MemoryPolicy` 按 rank 自动规划工作区显存；位压缩组态去重、heat-bath `direct` 与 `semistochastic` 估计器、多 GPU 行分片 `MinSR`、分层混合精度及 CUDA Graph 重放按模型能力惰性启用，同时完整保留可移植 PyTorch 参考路径。

## 快速上手

### 1. 从头算量子化学（自旋适配基态 VMC）

从 PySCF 提取活性空间积分（或直接传入 NumPy / FCIDUMP 数组），通过 `SpinAdaptedNNBF` 严格固定总自旋单重态（$S = 0$），并使用 `MinSR` + `AdamW` 优化：

```python
import torch
from pyscf import gto, scf

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.pyscf import get_rhf_integrals
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = get_rhf_integrals(mf, g2e_symm=8)

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(ncas, target=driver.Q(n_elec, ms2))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(64,))
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=1024, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2)).run(100)

print("VMC:", state.expect(H).real.item(), "ED:", H.diagonalize(k=1).eigenvalues.item())
```

### 2. 自定义格点模型与任意 PyTorch `nn.Module`

无需任何额外依赖，通过 `expr_builder()` 编译局域算符并直接优化普通 PyTorch 模块——同一 `H` 也可直接传入 `H.diagonalize(...)`、`ExcitedVMC` 或 `TDVP`：

```python
import numpy as np
import torch
from torch import nn

from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

L = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(L)
ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * L, [ops] * L)
bonds = [j for i in range(L) for j in (i, (i + 1) % L)]
H = driver.get_hamiltonian(
    driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(L), -1.0).finalize()
)


class Wavefunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L, 32), nn.SiLU(), nn.Linear(32, 1)).double()

    def forward(self, x):
        return self.net(2.0 * x.double() - 1.0).squeeze(-1)


model = Wavefunction()
state = MCState(MetropolisSampler(H.space, n_chains=16), model, n_samples=256, seed=42)
vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
vmc.run(10)
print(state.expect(H).real.item())
```

完整独立示例见 [`examples/`](README.md#可运行示例)。

## 环境要求

- Python 3.12 与 PyTorch `>=2.12,<3`
- NVIDIA GPU 运行需匹配显卡驱动；仅在从源码自行编译可选原生 CUDA 扩展时才需要 CUDA Toolkit

## 安装

```bash
pip install nqs-torch
```

在 NVIDIA GPU 环境中启用 Triton 加速算子可安装 `cuda` extra；Linux x86-64 上的 **NVIDIA V100（SM70）** 建议使用 `cu126` 锁定已验证的 `torch==2.14.1+cu126`：

```bash
pip install 'nqs-torch[cuda]'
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

### 波函数与对称性投影

所有波函数接收 `int64[batch, sites]` 组态张量并返回 $\log\psi(x)$（正态返回 `float64`，带符号或复态返回 `complex128` $\log|\psi(x)| + i\phi(x)$）。

- **自旋适配与非限制神经回流（`SpinAdaptedNNBF`、`NNBF`）。** 组态依赖 Slater 行列式，支持多空间轨道组（`n_orbital_sets`）、电子/空穴对偶，以及精确保持总自旋 $S$ 的 Fourier、Gauss–Jacobi `spin_quadrature`、Gauss–Legendre `singlet_quadrature`、`real_interpolation` 与 `projected_cp` Clebsch–Gordan 自旋展开。（[SA-NNBF 基态](../../examples/spin_adapted_vmc.py)）
- **有限群一维对称性投影（`SymmetryProjected`）。** 推荐包装器，将单态模型相干投影到格点平移/点群、分子轨道相位（`AbelianPG`）与 $S_z = 0$ 自旋反转宇称的一维酉不可约表示，内置单次前向纯对角快速路径。（[格点投影](../../examples/symmetry_projected.py) · [量子化学投影](../../examples/symmetry_projected_qc.py)）
- **自回归解码器（`Transformer`、`RNN`、`MPSRNN`、`Autoregressive`、`AutoregressiveMixture`、`MLPPhase`）。** 因果条件概率分解，支持动态规划 Abelian 对称掩码、MPS 初始化矩阵递推、后验密度混合以及无自相关的 IID 或前缀计数树抽样。（[Autoregressive VMC](../../examples/autoregressive_vmc.py)）
- **张量网络与混合模型（`TensorNetworkWavefunction`、`ProductWavefunction`、`NeuralTensorNetwork`）。** 可微 `quimb` MPS/PEPS、乘积型 TN × NN correlator、注意力修正张量、开边界 PEPS `boundary_chi` 收缩、开边界 MPS 扇区投影精确抽样以及 `symmray` 分块稀疏网络。（[混合 TN × NN VMC](../../examples/tensor_network_vmc.py)）
- **参考 ansatz 与无继承加速钩子（`Slater`、`MultiSlater`、`RBM`、`Jastrow`）。** 内置参考态，并可通过 `nqs_torch.wavefunction` 为自定义模型挂载专用加速算子。（[波函数指南](models.md) · [自定义 VMC](../../examples/custom_vmc.py)）

### Hamiltonian、求解器、激发态与动力学

- **格点、分子与相对论 Hamiltonian。** 编译多站算符串或 RHF、UHF、GHF、无对近似 DHF Slater–Condon Hamiltonian，或通过 `@prepare_rows` 接入外部位压缩行生成器。（[Hubbard 模型](../../examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](../../examples/qc_hamiltonian.py) · [自定义矩阵行](../../examples/custom_rows.py)）
- **稀疏精确对角化与批量局域能量。** 在 CPU（SciPy ARPACK）或单/多卡 GPU（restarted block Rayleigh–Ritz）求解低能本征对，并提供 `exact`、`semistochastic`、`systematic` 与 heat-bath `direct` 局域能量估计器。（[分子 ED](../../examples/molecular_ed.py) · [批量局域能量](local_energy.md)）
- **基态 VMC、自然梯度与运行控制。** 组合自定义 Metropolis、并行回火（`ParallelTempering`）或自回归抽样与 `SR`、`MinSR`、`MatrixFreeSR`、耦合 `AdamSR` / `MARCH` 及 `DIIS`，配备 `MemoryPolicy` 显存预算、分层混合精度与原子 HDF5 checkpoint。（[显存预算](../../examples/memory_budget_vmc.py) · [混合精度](../../examples/mixed_precision_vmc.py) · [自定义 sampler](../../examples/custom_sampler.py)）
- **激发态（`NES`、`OverlapPenalty`、`JointPenalty`）与可选后处理读出。** 支持顺序正交惩罚、等权 / 按根加权 / 边际 Born Natural Excited States（`NES`）及联合惩罚 `JointPenalty`，提供分块 jackknife `estimate_subspace` 认证及可选冻结态 `OneStepLanczos` 与 `ModelSpaceRefinement`（`MSR`）精化。（[NES](../../examples/nes_sa_nnbf.py) · [加权 NES](../../examples/weighted_nes.py) · [边际 Born NES](../../examples/marginal_nes.py) · [联合惩罚](../../examples/joint_penalty.py) · [一步 Lanczos](../../examples/one_step_lanczos.py) · [MSR](../../examples/model_space_refinement.py)）
- **实/虚时间 TDVP 与 tVMC。** 在静态、平滑含时 $H(t)$ 或分段淬火算符下统一驱动确定性 `FullSumState`（自适应 RK23/RK45）与随机 `MCState`（`ResampleEachStage`、`ReweightWithinStep`），严格隔离观测随机数流。（[TDVP](../../examples/tdvp.py) · [tVMC](../../examples/tvmc.py)）

## 文档导航

完整的教程、示例索引与专题技术指南请参阅 [docs/zh/README.md](README.md)（简体中文）或 [docs/README.md](../README.md)（English）。
