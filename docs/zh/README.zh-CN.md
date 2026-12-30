# nqs.torch

[English](../../README.md) · [技术文档](README.md) · [PyPI](https://pypi.org/project/nqs-torch/) · [许可证](../../LICENSE)

**nqs.torch** 是一个面向**严格自旋适配神经量子态（NQS）**与**高性能激发态 VMC** 的 PyTorch 科学计算框架，统一支持稀疏精确对角化（ED）、基态与多态激发态变分蒙特卡洛（VMC）及含时变分动力学（TDVP / tVMC），覆盖格点多体模型与从头算 / 相对论量子化学。

## 核心特色

- **两条独立的严格自旋适配神经网络路线。** 在保持精确 $SU(2)$ 总自旋守恒的前提下，同时提供自旋适配神经回流行列式（`SpinAdaptedNNBF`，内置基于解析单重态嵌入与 Gauss–Jacobi 求积的高自旋精确实数分解 **`spin_quadrature`**，无需辅助物理轨道与数值拟合）以及自旋适配自回归模型（**`SpinAdaptedTransformer`**）。
- **切实可行的多态激发态求解体系（以 Marginal NES 为核心）。** 通过 **`NES(born_estimator="marginal")`** 在单行物理样本上高效联合优化多个低能态，原生支持 `SpinAdaptedNNBF` 与自回归波函数（含 `AutoregressiveBorn` 拒绝/独立 MH 抽样、`DirectAR`、`coalesce_rows` 与加权 Marginal NES），同时保留 `OverlapPenalty` 与 `JointPenalty`。
- **独立科学审计系统（`vmc.audit(...)`）。** 训练后一行代码即可在独立物理样本上对 `VMC` 与 `ExcitedVMC` 进行无偏认证——返回全部 Ritz 能量与激发能隙、$\langle S^2\rangle$、分块 jackknife Bonferroni 联合置信区间、物理根身份追踪及链混合异常诊断。
- **对标 `block2` 的对称性优先编译与零继承 PyTorch 组合。** 通过 `HamiltonianDriver` 与公共 `nqs_torch.pyscf` 在精确 Abelian 及双群对称下编译格点与 RHF/UHF/GHF/DHF 分子体系；任意满足 `int64[batch, sites] -> logψ[batch]` 的确定性 `torch.nn.Module` 无需继承框架基类即可驱动 ED、VMC、`ExcitedVMC` 与 `TDVP`。
- **FP64 参考精度与实测 GPU 加速。** 默认 `float64` / `complex128` 精度并配合动态 `MemoryPolicy` 显存规划、位压缩去重、Triton 余子式、CUDA 子 warp 复数小矩阵 LU 及前缀树注意力——在双 RTX 4090 D（FP64，Fe₂S₂）上实现 SA-NNBF VMC / Marginal NES **1.26–1.29×**、SA-Transformer Marginal NES **1.84–1.89×** 及复数 Fourier SA-NNBF **3.59–3.88×** 热步加速。

## 快速上手

### 1. 从头算量子化学（自旋适配基态 VMC + 独立审计）

通过公共 `nqs_torch.pyscf` 接口提取活性空间积分（或直接传入 NumPy / FCIDUMP 数组），使用 `SpinAdaptedNNBF` 严格固定总自旋，经 `MinSR` + `AdamW` 优化后调用 `vmc.audit(...)` 在独立物理样本上认证：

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

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(64,), decomposition="spin_quadrature")
state = MCState(MetropolisSampler(H.space, n_chains=64), model, n_samples=1024, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(100)

report = vmc.audit(n_samples=4096, seed=99, measure_spin=True)
print(
    "Audit E:",
    report.values[0],
    "±",
    report.half_widths[0],
    "ED:",
    H.diagonalize(k=1).eigenvalues.item(),
)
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

全部 24 个完整独立示例见 [`examples/`](README.md#可运行示例)。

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

- **自旋适配与非限制神经回流（`SpinAdaptedNNBF`、`NNBF`）。** 组态依赖 Slater 行列式，支持 `n_orbital_sets`、电子/空穴对偶，以及高自旋与单重态精确解析 Gauss–Jacobi **`spin_quadrature`**（项数较实数插值最多减半，无需辅助轨道）、`"fourier"`、`"singlet_quadrature"`、`"real_interpolation"` 与 `"projected_cp"`。（[SA-NNBF 基态](../../examples/spin_adapted_vmc.py) · [实数自旋求积](models.md#实数自旋求积)）
- **自旋适配与因果自回归解码器（`SpinAdaptedTransformer`、`Transformer`、`RNN`、`MPSRNN`、`AutoregressiveMixture`、`MLPPhase`）。** 基于 Clebsch–Gordan 变换的严格 $SU(2)$ 自旋适配自回归抽样（`SpinAdaptedTransformer`）、四态分子 Transformer、MPS 初始化递推、后验密度混合与 IID / 计数树抽样。（[自旋适配 Transformer](../../examples/spin_adapted_transformer.py) · [分子 Transformer](../../examples/molecular_transformer.py) · [Autoregressive VMC](../../examples/autoregressive_vmc.py)）
- **有限群一维对称性投影（`SymmetryProjected`）。** 推荐包装器，将单态模型相干投影到格点置换、分子轨道相位（`AbelianPG`）与 $S_z = 0$ 自旋反转宇称的一维酉不可约表示，内置单次前向纯对角快速路径。（[格点投影](../../examples/symmetry_projected.py) · [量子化学投影](../../examples/symmetry_projected_qc.py)）
- **张量网络、混合模型与外部加速钩子（`TensorNetworkWavefunction`、`ProductWavefunction`、`NeuralTensorNetwork`、`Slater`、`RBM`、`Jastrow`）。** 可微 `quimb` MPS/PEPS、开边界 PEPS `boundary_chi`、开边界 MPS 精确抽样、`symmray` 分块稀疏网络及无继承 `nqs_torch.wavefunction` 适配器。（[混合 TN × NN VMC](../../examples/tensor_network_vmc.py) · [自定义 VMC](../../examples/custom_vmc.py)）

### Hamiltonian、激发态、科学审计与动力学

- **格点、分子与相对论 Hamiltonian。** 编译多站算符串或 RHF、UHF、GHF、无对近似 DHF Slater–Condon Hamiltonian（公共 `nqs_torch.pyscf` 接口），或通过 `@prepare_rows` 接入外部位压缩行生成器。（[Hubbard 模型](../../examples/hubbard_2d.py) · [RHF/UHF/GHF/DHF](../../examples/qc_hamiltonian.py) · [自定义矩阵行](../../examples/custom_rows.py)）
- **稀疏精确对角化与批量局域能量。** 在 CPU（SciPy ARPACK）或单/多卡 GPU（restarted block Rayleigh–Ritz）求解低能本征对，并提供 `exact`、`semistochastic`、`systematic` 与 heat-bath `direct` 局域能量估计器。（[分子 ED](../../examples/molecular_ed.py) · [批量局域能量](local_energy.md)）
- **以 Marginal NES 为核心的激发态求解（`NES`、`DirectAR`、`OverlapPenalty`、`JointPenalty`）。** 推荐使用 **Marginal NES**（`NES(born_estimator="marginal")`，同时支持 `SpinAdaptedNNBF` 与 `SpinAdaptedTransformer`，配合 `AutoregressiveBorn` 拒绝/独立 MH 抽样、`DirectAR`、`coalesce_rows` 与加权根优化），并辅以顺序正交惩罚、`JointPenalty` 及按需开启的 `OneStepLanczos` / `ModelSpaceRefinement` 读出。（[Marginal NES](../../examples/marginal_nes.py) · [AR Marginal NES 与 DirectAR](../../examples/ar_marginal_nes.py) · [加权 NES](../../examples/weighted_nes.py) · [NES](../../examples/nes_sa_nnbf.py) · [联合惩罚](../../examples/joint_penalty.py)）
- **独立科学审计系统（`vmc.audit`、`audit_subspace`）。** 冻结参数下统一输出 Ritz 谱、全部激发能隙、$\langle S^2\rangle$、分块 jackknife 协方差与 Bonferroni 联合置信区间、物理根身份追踪（`reference_states`）、链混合诊断及可选原始观测保留。（[独立科学审计指南](audit.md)）
- **基态 VMC、TDVP / tVMC 与运行控制。** 组合 Metropolis、`ParallelTempering` 或自回归抽样与 `SR` / `MinSR` / `MatrixFreeSR` / `AdamSR` / `MARCH` / `DIIS`、投影 McLachlan `TDVP` / `tVMC`、`MemoryPolicy`、`PrecisionPolicy`、`runtime_info()` 与事务级原子 HDF5 续算。（[显存预算](../../examples/memory_budget_vmc.py) · [混合精度](../../examples/mixed_precision_vmc.py) · [TDVP](../../examples/tdvp.py) · [tVMC](../../examples/tvmc.py)）

## 文档导航

完整的教程、全部 24 个可运行示例与专题技术指南请参阅 [docs/zh/README.md](README.md)（简体中文）或 [docs/README.md](../README.md)（English）。
