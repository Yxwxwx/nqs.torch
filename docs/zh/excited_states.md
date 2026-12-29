# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例](../../examples/nes_sa_nnbf.py)

`nqs.torch` 提供与具体 ansatz 解耦的格点与电子结构激发态求解框架，在同一多态基础设施上支持三条变分路线：

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）** — 针对存储隔离冻结低能态（`FrozenState`）逐态顺序正交惩罚。
- **路线 B（`NES`）** — 联合 Natural Excited States 子空间优化，最小化 $\operatorname{Tr}(S^{-1}H)$，支持等权迹、按根有序加权 `root_weights` 与单行边际 `born_estimator="marginal"` 估计器。
- **边际估计与根权重。** `NES(born_estimator="marginal", root_weights=(2., 1., 1.), energy_reduction="mean")` 优化 $(2E_0+E_1+E_2)/3$。`mean` 的分母始终为根数 $K$。若要加权平均，可传归一化权重与 `"sum"`。权重按白化矩阵厄米部分的 Ritz 能量升序排列，作用于正交补残差。Born 测度、行积分权、弱边分配和 Grassmann 度量不变。有限样本力是总体导数的代入估计，`relative_antihermitian` 记录白化矩阵反厄米部分的相对范数。不可分辨的根需要相同权重。
- **路线 C（`JointPenalty`）** — 多头同时优化，结合成对归一化重叠惩罚、`AdaptiveAlpha` 动态调度及可选总自旋惩罚。

## 快速上手

```bash
python examples/nes_sa_nnbf.py          # H2 双根单重态 NES vs FCI（需 pyscf）
python examples/weighted_nes.py         # H4 / O2 三根有序加权单重态 NES（需 pyscf）
python examples/marginal_nes.py         # 三根边际 Born NES（零额外依赖；FCIDUMP 可选）
python examples/joint_penalty.py        # Hubbard 双根单重态 JointPenalty（零额外依赖）
```

### Born NES 与 MinSR/AdamW

给定已编译的 `Hamiltonian` `H` 与由 $K$ 个波函数组成的 `StateCollection` `family`（完整构建见 [examples/nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py)）：

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
from nqs_torch.logging import ConsoleLogger
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState

sampler = NESMetropolis(mode="born", n_chains=64, n_discard=16, n_rethermalize=2)
state = MultiState(H.space, model=family, sampling=sampler, n_samples=512, seed=7)
vmc = ExcitedVMC(
    H,
    state=state,
    objective=NES(),
    preconditioner=MinSR(diag_shift=1e-2),
    optimizer=torch.optim.AdamW(family.parameters(), lr=2e-3, weight_decay=1e-2),
)
vmc.run(100, log=ConsoleLogger(), log_every=20)

# 在独立物理样本上解析各 Ritz 本征能量与 <S²>：
audit = estimate_subspace(
    H,
    states=family,
    sampling=GuidedMixture(n_chains=64),
    n_samples=4096,
    measure_spin=True,
    seed=99,
)
```

训练日志记录联合 NES 迹；各物理本征根与观测量在冻结参数下通过 `estimate_subspace` 独立解析（亦可进一步调用 [`ModelSpaceRefinement`](model_space_refinement.md) 做模型空间后处理精化）。

## 支持的波函数家族

`ExcitedVMC` 在独立态列表（`StateCollection`）与共享骨干多头模型（`SharedBackboneStates`）上保持单态合同（`int64[B, L] -> logψ[B]`）不变：

| 能力 | 普通 `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| 路线 A（`OverlapPenalty`）、路线 B（`NES`）与路线 C（`JointPenalty`） | 支持 | 支持 | 支持 | 支持 |
| 实数与复数（`float64` / `complex128`） | 支持 | 支持 | 支持 | 支持 |
| 节点安全 `amplitude(x, log_scale=...)` | 可选（节点处必需） | 支持 | 有限 log-softmax | 支持（含节点因子实现 `amplitude` 时） |
| 精确 AR 混合提案（`ar_mixture` / `ar_mh`） | 否 | 否 | 支持（配全支撑 guide） | 仅开边界 MPS（不含 `ProductWavefunction`） |
| 严格总自旋 $S^2$ 守恒 | 仅固定 $M_S$ | `SpinAdaptedNNBF` | 仅固定 $M_S$ | 仅自旋适配基底配自旋不变关联因子 |
| 共享骨干（`SharedBackboneStates`）、多卡 `MinSR` 与 HDF5 续算 | 支持 | 支持 | 支持 | 支持 |

### 多空间轨道组自旋适配回流（`n_orbital_sets`）

`SpinAdaptedNNBF` 支持 `n_orbital_sets=D`（默认 `1`），将 $D$ 组空间回流轨道与共享 Clebsch–Gordan 自旋展开相干结合，且与目标激发态根数 $K$ 完全解耦。可选 `decomposition="fourier"`（一般 `Couple(Spin(...), Spin(...), two_s)` 树上精确）、`"singlet_quadrature"`（两个对称 $n$ 自旋块耦合成 $S = 0$ 单重态时仅需 $\lfloor n/2\rfloor + 1$ 项精确 Gauss–Legendre 实积分）、`"real_interpolation"` 或 `"projected_cp"`。

## 目标泛函与数学合同

### 多列原始算符作用与节点安全

跨态矩阵元直接通过 `nqs_torch.local_energy.apply_operator`（支持 `exact`、`semistochastic`、`systematic`、`direct`）计算 $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$，在全部 $K$ 列间共享 bra 行连接且不除以 $\psi_a(x_i)$。

- **行列式节点处的精确余子式作用。** 在全局行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处，guided `NES` 直接计算精确余子式作用 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ 与多项式导数（`node_safe_det`），无需对角抖动或丢弃样本；对数域主元匹配可恢复跨极端动态范围的有限矩阵元。
- **系统分位数弱尾抽样（`systematic`）。** 设置 `MultiState(..., action_method="systematic", action_threshold=tau, action_draws=D)` 可在精确整数 CDF 概率网格上采用随机平移等距分位数抽样弱尾（需独立双副本方差检验时可调用 `apply_operator_pair`）。

### 路线 A：顺序正交惩罚（`OverlapPenalty`、`SubspaceProjectorPenalty`）

给定存储隔离的冻结低能态 $\phi_0, \ldots, \phi_{k-1}$（`state.freeze(index=0)`）与能量量纲惩罚系数 $\beta_j > E_{\text{target}} - E_j$，`OverlapPenalty` 在冻结公共测度（`GuidedMixture`）下最小化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}.$$

`SubspaceProjectorPenalty` 以基不变投影算符 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$ 替代逐态求和，`AdaptiveBetaSchedule` 提供可写入 checkpoint 的滑窗 $\beta$ 调节。对符号受挫自回归态，可将 `Transformer` 与 `MLPPhase` 组合并通过 `phase_spread_diagnostics(phase_model, probe_x)` 检查初始相位离散度。

### 路线 B：联合子空间优化（`NES`）

- **基础迹目标（`NES()`）。** 在 `ExactSum()` 下仅求值 $\mathcal{D} \times K$ 个物理振幅（不枚举 $\mathcal{D}^K$ 元组）并通过 $(I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ 正交投影切空间；在 `NESMetropolis` 下抽样 `[B, K, L]` 元组批次（`coalesce_tuples=True` 压缩重复无权 Born 元组；`energy_reduction="mean"` 将损失、力与度量同步除以 $K$，等效阻尼满足 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$）。
- **有序根权重（`root_weights`）。** 传入严格为正的权重（建议非递增） `NES(root_weights=(1.5, 1.0, 0.5))` 可在优化联合子空间的同时按能量升序固定各物理根（[examples/weighted_nes.py](../../examples/weighted_nes.py)），诊断字典记录加权 `objective_value`、无权 `raw_trace` 与逐根 `root_energies`。
- **边际 Born 单行估计器（`born_estimator="marginal"`）。** 配合 `NESMetropolis(mode="born")` 时，`NES(born_estimator="marginal", adaptive_draws=...)` 直接利用 $NK$ 个物理行的单行包含概率 $f_x S^{-1} f_x^\dagger$ 重建重叠矩阵 $S$（差全局常数因子），避免在残差中对每个随机元组求逆（[examples/marginal_nes.py](../../examples/marginal_nes.py)）。若跨元组的物理行张成空间掉秩，求解器会显式报错（`marginal_residual`），此时应增加独立链数 `n_chains` 或改用默认 `"tuple"` 估计器；配合 `action_method="systematic"` 时开启 `adaptive_draws=True` 可向小振幅行倾斜更多弱边抽样并严格无偏重加权。

### 自回归 Born 抽样与直接积分

各头分别归一化时，可按[三个单重态示例](../../examples/ar_marginal_nes.py)搭配 `NES(born_estimator="marginal")`。一个样本是完整的 $K$ 行元组。`AutoregressiveBorn(method="rejection")` 从均匀混合分布 $q(x)=\sum_r |\psi_r(x)|^2/K$ 独立提议各行，按逐行归一化后振幅矩阵的行列式模方接受。平均接受率是 $K!\det(S)/K^K$。各头近似平行时容易耗尽 `max_proposals`（默认为本进程元组数的 256 倍），此时程序报错。`draw_method="tree"` 会在计数展开后随机打乱行序，再组装元组。

拒绝抽样时，`proposal_margin` 可以按预计成功数的标准差给每轮提议留出余量。例如设为 `3.0` 可用额外候选换取更少的解码调用。采样器仍按原序保留先接受的元组，分块和提议总数上限依然生效。默认值为零。更改参数会改变随机数消耗，检查点记录此设置。

`AutoregressiveBorn(method="metropolis", row_updates=3)` 以拒绝抽样初始化，每次调用从混合分布提出三次单行替换，每次随机选行。逐行归一化后行列式模方之比已包含提议概率修正。链跨步保留，每步重算当前密度，相邻样本可能相关。

直接积分时用 `objective=DirectAR()`、`sampling=GuidedMixture(mode="ar_mixture", guide_strength=0.)` 和 `n_samples=B*K`，物理行数与 $B$ 个元组相同。这个等权目标在独立物理行上按 $n_x/(BKq(x))$ 积分，$n_x$ 是出现次数。它跳过元组构造和重叠矩阵形状估计，有限批结果与边际 NES 可能不同。

运行 `python examples/ar_marginal_nes.py --sampler rejection`，在四站点 Hubbard 链上训练三个单重态。示例每步保留 192 条物理行，最后用独立全求和读取能量和自旋。

| `--sampler` | 提议与更新 | 每步保留 |
|---|---|---|
| `local` | 以纯 Born 元组分布为目标的局部 Metropolis 移动 | 64 个元组 |
| `rejection` | 用 AR 独立提出各行，按行列式接受 | 64 个元组 |
| `metropolis`（默认） | 每条链随机选行替换三次，采用 AR 提议和 MH 校正 | 64 个元组 |
| `direct` | 从 AR 混合分布独立抽样，用 `DirectAR` 积分 | 192 行 |

只有前三种方式拟合边际行权。保留行数相同时，提议次数和有效独立样本数仍可能相差很大。例中的五步只演示接口，正式计算还要检查链的混合与训练收敛。

行列式重复较多时，可以在边际 `NES` 或 `DirectAR` 上设置 `coalesce_rows=True`。每次出现的行都保留各自的算符作用，求导时投影到每个不同构型的一行，保持力和 SR 正规方程不变。相对阻尼沿用压缩前的物理行数。各进程补齐后的数据合计不超过 8 MiB 时，先全局去重，再均分给各进程。更大的批次在各进程内去重。压缩后残差向量缩短，其范数可能改变。

### 路线 C：多头联合惩罚（`JointPenalty`）

`JointPenalty` 在 `ExactSum()` 或 `GuidedMixture`（`sampling="common"` 或 `"independent"`）下同时训练全部 $K$ 个输出头，施加成对归一化重叠惩罚与可选总自旋惩罚（[examples/joint_penalty.py](../../examples/joint_penalty.py)）：

```python
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.objective import AdaptiveAlpha, JointPenalty

objective = JointPenalty(
    energy_weights=(1.0, 0.5),
    alpha=AdaptiveAlpha(),
    beta=0.1,
    spin_operator=SpinSquaredOperator(H.space),
    sampling="common",
    sides="one",  # 每对重叠仅对高指标头求导，或设为 "both"
)
```

`AdaptiveAlpha()` 根据平滑能隙与局域能量标准差自动调整成对惩罚强度（`wheeler_lambda_c` 与 `wheeler_weights_from_lambda_c` 可计算双侧目标的临界均匀惩罚系数）。此外支持 `energy_mode="subspace"`（`subspace_hermitian=True` 对有限样本投影算符厄米化）以及梯度后基旋转 `mixing="ritz"` 或 `"projected"`（`complex_mixing="keep"` 在实波函数出现复旋转向量时安全跳过旋转）。

## 抽样器、提案混合与链诊断

- **物理混合测度（`GuidedMixture`）。** 为路线 A、路线 C 与 `estimate_subspace` 抽取单构型 `[B, L]`，引导分布权重满足与 Hilbert 维数无关的上界 $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$（当所有分量均为归一化自回归模型时，`mode="auto"` 自动选用精确 `ar_mixture`）。
- **元组 Metropolis（`NESMetropolis`）。** 支持 `mode="guided"`（节点安全的行列式 + 全支撑引导混合及跨卡协调 `anchor_probe_batches` 恢复）、`mode="born"`（无节点快速路径；当 `family.cuda_graph_safe = True` 时支持单 sweep 轨迹 CUDA Graph 重放）与 `mode="ar_mh"`。
- **可组合提案规则（`nqs_torch.sampler.rules`）。** 通过 `CompositeRule` 或顺序元组自由组合 `UniformExcitationRule`、`SpinExchangeRule`、`HamiltonianRule(H)`、`ConstrainedRule` 与 `IndependentRule`（`from_model`）。可通过 `engine.step(diagnostics=True)` 检查链移动计数，并用 `born_log_marginal_bound` 检测滞留在极低概率尾部的链。

## 自然梯度求解器、显存预检与事务级原子步

- **内置与自定义切空间求解器。** `ExcitedVMC` 可将 `SR`、`MinSR`（复制 Cholesky、经完整 FP64 位移残差校验的多头因子化 Schur/Chebyshev 或 `"refine32"` 求解、多卡 `"sharded"` CG 或零 Gram 隐式对偶 CG）或 `MatrixFreeSR` 与标准 PyTorch 优化器及 `BoundedSGD` 组合。无状态自定义求解器亦可实现 `solve_tangent(...) -> SolveResult` 与无集体通信的 `tangent_workspace(sizes, rows, samples, ranks)` 直接传入 `ExcitedVMC(preconditioner=...)`。
- **免通信显存预检与事务级原子更新（`atomic_step=True`）。** `MultiState` 在进入跨卡归约前先行核算本卡峰值显存；每步 `step()` 对参数、缓冲区、优化器状态、链与 RNG 做完整快照，仅对 `NumericalFailure` 做确定性有界重试，遇到异常立即跨全卡一致回滚。

## 独立子空间认证与 HDF5 续算

- **Ritz 本征谱与跃迁认证（`estimate_subspace`、`estimate_nes_matrix`）。** 在隔离 RNG 流上求解白化厄米广义本征问题（$C^\dagger\widetilde{S}C = I$）、$\langle S^2\rangle$（`measure_spin=True`）、跃迁矩阵元（`observables={...}`）以及严格满秩核验的分块留一 jackknife 误差棒（`energy_errors`、`gap_errors`、`energy_sum_error` 与 `sampling_diagnostics["statistical_status"]`）。
- **物理行与弱边噪声。** 分布式归一化前，估计器将存档的 `MeasureBatch` 或 `TupleBatch` 移到模型设备。积分权重的有效样本数与最大权重按单次抽样计算，合并行按计数还原。若 `ExactSum` 同时启用随机弱边，`statistical_status="stochastic_action"` 表示只枚举了物理行。残差使用两次独立作用的交叉乘积。评估不确定度时需另做独立弱边重抽。
- **版本化 HDF5 续算（`nqs-torch-excited` v2）。** `save_checkpoint` 与 `load_checkpoint` 原子保存模型权重、冻结态摘要、优化器状态、抽样/阶段配置、链与各 rank RNG 流（分阶段续算前可用 `load_checkpoint_metadata` 读取已存 `n_samples` 与 `diag_shift`）。

---

相关文档：[NES 示例](../../examples/nes_sa_nnbf.py) · [加权 NES](../../examples/weighted_nes.py) · [边际 Born NES](../../examples/marginal_nes.py) · [联合惩罚](../../examples/joint_penalty.py) · [模型空间后处理读出](model_space_refinement.md)
