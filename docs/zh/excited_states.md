# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例](../../examples/nes_sa_nnbf.py) · [Kramers 双重态](kramers.md)

`nqs.torch` 提供与具体 ansatz 解耦的格点与电子结构激发态求解框架，在同一多态基础设施上支持三条变分路线：

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）** — 针对存储隔离冻结低能态（`FrozenState`）逐态顺序正交惩罚。
- **路线 B（`NES` 与 **Marginal NES**）** — 联合 Natural Excited States 子空间优化，最小化 $\operatorname{Tr}(S^{-1}H)$；**`NES(born_estimator="marginal")`** 是面向大分子激发态的推荐实用路线，通过单行包含权同时支持 `SpinAdaptedNNBF` 与 `SpinAdaptedTransformer`（`AutoregressiveBorn` / `DirectAR`）。
- **路线 C（`JointPenalty`）** — 多头同时优化，结合成对归一化重叠惩罚、`AdaptiveAlpha` 动态调度及可选总自旋惩罚。

## 快速上手

```bash
python examples/marginal_nes.py         # 推荐首选：SA-NNBF Marginal NES（FCIDUMP 可选）
python examples/ar_marginal_nes.py      # SpinAdaptedTransformer AR Marginal NES 与 DirectAR
python examples/nes_sa_nnbf.py          # H2 双根单重态 NES vs FCI（需 pyscf）
python examples/weighted_nes.py         # H4 / O2 三根有序加权单重态 NES（需 pyscf）
python examples/joint_penalty.py        # Hubbard 双根单重态 JointPenalty（零额外依赖）
```

### Born NES 与 MinSR/AdamW

给定已编译的 `Hamiltonian` `H` 与由 $K$ 个波函数组成的 `StateCollection` `family`（完整构建见 [examples/nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py)）：

```python
import torch
from nqs_torch.driver import ExcitedVMC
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
audit = vmc.audit(
    sampling=GuidedMixture(n_chains=64),
    n_samples=4096,
    measure_spin=True,
    seed=99,
)
print(audit.values, audit.half_widths, audit.issues)
```

训练日志记录联合 NES 迹。用 [独立测量](audit.md) 解析物理根和能隙，用 [ModelSpaceRefinement](model_space_refinement.md) 做可选的模型空间精化。

## 支持的波函数家族

`ExcitedVMC` 在独立态列表（`StateCollection`）与共享骨干多头模型（`SharedBackboneStates`）上保持单态合同（`int64[B, L] -> logψ[B]`）不变：

| 能力 | 普通 `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `SpinAdaptedTransformer` / `Transformer` / `RNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| 路线 A（`OverlapPenalty`）、路线 B（`NES` / `DirectAR`）与路线 C（`JointPenalty`） | 支持 | 支持 | 支持 | 支持 |
| 实数与复数（`float64` / `complex128`） | 支持 | 支持 | 支持 | 支持 |
| 节点安全 `amplitude(x, log_scale=...)` | 可选（节点处必需） | 支持 | 支持（`SpinAdaptedTransformer` / 有限 log-softmax） | 支持（含节点因子实现 `amplitude` 时） |
| 精确 AR 抽样（`AutoregressiveBorn`、`ar_mixture`、`ar_mh`） | 否 | 否 | 支持 | 仅开边界 MPS（不含 `ProductWavefunction`） |
| 严格总自旋 $S^2$ 守恒 | 仅固定 $M_S$ | `SpinAdaptedNNBF` | `SpinAdaptedTransformer` | 仅自旋适配基底配自旋不变关联因子 |
| 共享骨干（`SharedBackboneStates`）、多卡 `MinSR` 与 HDF5 续算 | 支持 | 支持 | 支持 | 支持 |

### 多空间轨道组自旋适配回流（`n_orbital_sets`）

`SpinAdaptedNNBF` 的空间轨道组数 `n_orbital_sets` 与物理根数 $K$ 独立。各组共享同一自旋展开。[实数自旋求积](models.md#实数自旋求积) 支持默认树的全部投影。运行 `python examples/marginal_nes.py --two-s 2 --steps 3` 可训练三个三重态。加上 `--two-sz 0` 可切换到 $M=0$。

## 目标泛函与数学合同

### 多列原始算符作用与节点安全

跨态矩阵元直接通过 `nqs_torch.local_energy.apply_operator`（支持 `exact`、`semistochastic`、`systematic`、`direct`）计算 $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$，在全部 $K$ 列间共享 bra 行连接且不除以 $\psi_a(x_i)$。

普通 Born NES 和 Marginal NES 共用元组采样、多列 Hamiltonian 作用和物理振幅求导。普通 NES 将导数与每个元组的逆矩阵收缩。Marginal NES 拟合行权重，再把白化后的导数投影到态子空间的正交补。对 $B$ 个元组、$K$ 个实数态，未压缩的 MinSR 对偶系统分别有 $B$ 和 $BK^2$ 行。独立实数头可复用同一套 Gram 矩阵构造，最后按各自公式收缩。两种估计器的参数更新通常不同。

在双 RTX 4090 D 上，支持空间占据排序的模型可以在大批量下跨卡合并完全相同的邻居组态，非零自旋投影也适用。每个进程保留自己的弱边抽样、系数和物理行顺序。只有模型提供自旋翻转宇称时，翻转后的组态才共享求值结果。任一卡不满足交换条件时，两卡都回到本地求值。

- **行列式节点处的精确余子式作用。** 在全局行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处，guided `NES` 直接计算精确余子式作用 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ 与多项式导数（`node_safe_det`），无需对角抖动或丢弃样本；对数域主元匹配可恢复跨极端动态范围的有限矩阵元。
- **系统分位数弱尾抽样（`systematic`）。** 设置 `MultiState(..., action_method="systematic", action_threshold=tau, action_draws=D)` 可在精确整数 CDF 概率网格上采用随机平移等距分位数抽样弱尾（需独立双副本方差检验时可调用 `apply_operator_pair`）。

### 路线 A：顺序正交惩罚（`OverlapPenalty`、`SubspaceProjectorPenalty`）

给定存储隔离的冻结低能态 $\phi_0, \ldots, \phi_{k-1}$（`state.freeze(index=0)`）与能量量纲惩罚系数 $\beta_j > E_{\text{target}} - E_j$，`OverlapPenalty` 在冻结公共测度（`GuidedMixture`）下最小化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}.$$

`SubspaceProjectorPenalty` 以基不变投影算符 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$ 替代逐态求和，`AdaptiveBetaSchedule` 提供可写入 checkpoint 的滑窗 $\beta$ 调节。对符号受挫自回归态，可将 `Transformer` 与 `MLPPhase` 组合并通过 `phase_spread_diagnostics(phase_model, probe_x)` 检查初始相位离散度。

### 路线 B：联合子空间优化（`NES`）

- **基础迹目标（`NES()`）。** 在 `ExactSum()` 下仅求值 $\mathcal{D} \times K$ 个物理振幅（不枚举 $\mathcal{D}^K$ 元组）并通过 $(I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ 正交投影切空间；在 `NESMetropolis` 下抽样 `[B, K, L]` 元组批次（`coalesce_tuples=True` 压缩重复无权 Born 元组；`energy_reduction="mean"` 将损失、力与度量同步除以 $K$，等效阻尼满足 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$）。
- **有序根权重（`root_weights`）。** 传入严格为正的权重（建议非递增） `NES(root_weights=(1.5, 1.0, 0.5))` 可在优化联合子空间的同时按能量升序固定各物理根（[examples/weighted_nes.py](../../examples/weighted_nes.py)），诊断字典记录加权 `objective_value`、无权 `raw_trace` 与逐根 `root_energies`。
- **边际 Born 单行估计器（`born_estimator="marginal"`，推荐）。** 配合 `NESMetropolis(mode="born")` 或 `AutoregressiveBorn` 时，`NES(born_estimator="marginal", adaptive_draws=..., coalesce_rows=...)` 直接利用 $NK$ 个物理行的单行包含概率 $f_x S^{-1} f_x^\dagger$ 重建重叠矩阵 $S$（差全局常数因子），避免在残差中对每个随机元组求逆（[examples/marginal_nes.py](../../examples/marginal_nes.py)）。若跨元组的物理行张成空间掉秩，求解器会显式报错（`marginal_residual`），此时应增加独立链数 `n_chains` 或改用默认 `"tuple"` 估计器；配合 `action_method="systematic"` 时开启 `adaptive_draws=True` 可向小振幅行倾斜更多弱边抽样并严格无偏重加权。
- **非等权边际 NES（实验性 / 尚未系统验证）。** 同时传入 `root_weights` 与 `born_estimator="marginal"`（例如 `NES(born_estimator="marginal", root_weights=(2.0, 1.0, 1.0), energy_reduction="mean")`）可将权重施加在白化矩阵厄米部分的升序 Ritz 根上，同时保持 Born 测度与 Grassmann 度量不变（`relative_antihermitian` 监控反厄米误差；简并簇内需使用相同权重）。*注：非等权 Marginal NES 已完整实现，但尚未开展专门的大规模收敛基准验证，实际使用时请配合 `vmc.audit(...)` 独立核验。*

### 冻结批次的稳定性分析

使用 `NES(born_estimator="marginal", marginal_diagnostics=True)` 并打开步骤诊断。跨进程合并相同行后输出 `marginal_unique_rows`、`marginal_max_inclusion`、`marginal_effective_rows`。每行继承其所在元组的质量。各行包含率 $p_x$ 之和为 $K$，有效物理行数定义为 $K^2/\sum_x p_x^2$，度量行覆盖的集中程度。自相关仍需从有序链估计。

`marginal_tyler_curvature` 和 `marginal_tyler_condition` 是剔除整体尺度后的最小曲率和最大最小曲率比。`marginal_tyler_method` 区分无岭项的 Newton 谱（`eigh`）、大状态数下最多 24 步的矩阵自由估计（`krylov_estimate`）和无形状自由度的标量情形。Krylov 估计可能漏掉极端方向。无法定义的条件数为 `None`。诊断不改变拟合、断点或优化器。

对小规模冻结批次，在各个绝对阻尼下调用 `nqs_torch.stats.compare_sr_updates(g, G, reference_force=g0, reference_metric=G0, diag_shift=shift)`。输入应在同一实参数坐标系中，例如两份设计矩阵行空间的共同正交基。`force_change` 与 `metric_change` 两向量之和为更新误差，内积反映彼此的抵消。大模型应避免显式生成稠密参数度量。

### 自回归 Born 抽样（`AutoregressiveBorn`）、`DirectAR` 与 `coalesce_rows`

对于各头独立归一化的自回归波函数（`SpinAdaptedTransformer`、`Transformer`、`RNN`），[examples/ar_marginal_nes.py](../../examples/ar_marginal_nes.py) 在固定每步 192 条物理行下对比了四种抽样路线：

| `--sampler` | 抽样器与目标泛函 | 提议与更新规则 | 每步样本 |
| --- | --- | --- | --- |
| `local` | `NESMetropolis(mode="born")` + Marginal `NES` | 以纯 Born 元组分布为目标的局部 Metropolis 移动 | 64 元组 |
| `rejection` | `AutoregressiveBorn(method="rejection")` + Marginal `NES` | 从均匀混合 $q(x) = \frac{1}{K}\sum_r|\psi_r(x)|^2$ 独立抽行并按行归一化行列式模方拒绝接受（可选 `proposal_margin=3.0` 减少解码轮数） | 64 元组 |
| `metropolis`（默认） | `AutoregressiveBorn(method="metropolis", row_updates=3)` + Marginal `NES` | 拒绝抽样初始化 + 每链随机替换 3 行的 AR 混合独立提议 MH 更新 | 64 元组 |
| `direct` | `GuidedMixture(mode="ar_mixture", guide_strength=0.0)` + `DirectAR()` | 直接在独立物理行上按 $n_x/(BKq(x))$ 积分，跳过元组构造与重叠矩阵拟合 | 192 行 |

- **重复物理行导数压缩（`coalesce_rows=True`）。** 在重复行列式较多的自回归批次上，在边际 `NES` 或 `DirectAR` 上开启 `coalesce_rows=True` 会保留每次出现的原始算符作用，同时将求导投影到每个互异构型一行——严格保持力与 SR 正规方程不变，并显著缩短残差向量、降低 Jacobian 显存开销。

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
- **实数独立头的 Born NES。** 复制式 MinSR 可在力、Gram 矩阵和参数更新之间复用仿射层的振幅导数。元组 NES 将各头导数与采样振幅矩阵的逆转置收缩，再按全局权重跨进程中心化。边际 NES 先投影到采样子空间的正交补，再混合物理列。共享参数、复数振幅、不支持导数因子的网络或工作空间不足时保留原有求解路径。
- **Ada 上的 FP64 边际估计。** 对二至四个实数列，CUDA 扩展可在各卡上用同一组短行拟合 Tyler 形状矩阵。若存在稠密的基变换，就能排除饱和子空间。无法判定、曲率过小或拟合失败时，所有卡共同回到通用检查和求解路径。通用求解器同时检查矩残差与形状修正量，避免近正交元组的相对行权过早收敛。启用诊断时对同一次拟合计算曲率。
- **参数分块。** 普通 Born NES 与 Marginal NES 都能按参数分块累加 MinSR 的 Gram 矩阵。使用复制式 Cholesky 求解时，自定义模型也能在完整导数矩阵超出预算时走这条路径。预算仍须容纳 Gram 求解及包含最大可训练张量的分块。复数导数的实部和虚部分行存储。
- **投影 MinSR。** 选择 `MinSR(solver="auto")` 时，Ada 上满足条件的独立 FP64 列可使用分块预条件共轭梯度。Nyström 近似仅用于预条件，实际矩阵作用保留全部样本和跨列耦合。每张卡都要校验原始加阻尼方程的残差。任一卡未通过时，全体改用直接求解。默认选项仍为 `solver="cholesky"`。
- **免通信显存预检与事务级原子更新（`atomic_step=True`）。** `MultiState` 在进入跨卡归约前先行核算本卡峰值显存；每步 `step()` 对参数、缓冲区、优化器状态、链与 RNG 做完整快照，仅对 `NumericalFailure` 做确定性有界重试，遇到异常立即跨全卡一致回滚。

## 独立子空间认证与 HDF5 续算

- **Ritz 本征谱与跃迁认证（`estimate_subspace`、`estimate_nes_matrix`）。** 在隔离 RNG 流上求解白化厄米广义本征问题（$C^\dagger\widetilde{S}C = I$）、$\langle S^2\rangle$（`measure_spin=True`）、跃迁矩阵元（`observables={...}`）以及严格满秩核验的分块留一 jackknife 误差棒（`energy_errors`、`gap_errors`、`energy_sum_error` 与 `sampling_diagnostics["statistical_status"]`）。
- **物理行与弱边噪声。** 分布式归一化前，估计器将存档的 `MeasureBatch` 或 `TupleBatch` 移到模型设备。积分权重的有效样本数与最大权重按单次抽样计算，合并行按计数还原。若 `ExactSum` 同时启用随机弱边，`statistical_status="stochastic_action"` 表示只枚举了物理行。残差使用两次独立作用的交叉乘积。评估不确定度时需另做独立弱边重抽。
- **版本化 HDF5 续算（`nqs-torch-excited` v2）。** `save_checkpoint` 与 `load_checkpoint` 原子保存模型权重、冻结态摘要、优化器状态、抽样/阶段配置、链与各 rank RNG 流（分阶段续算前可用 `load_checkpoint_metadata` 读取已存 `n_samples` 与 `diag_shift`）。

## 四组配对消融

[三根 SA-NNBF 对照示例](../../examples/nes_ablation.py)固定双对称块、最高投影 $M=S$、三个独立头、单位根权、FP64、Born 元组数、MinSR 和 AdamW 日程。第一位 R/Q 选择实数插值或自旋求积，第二位 T/M 选择普通元组或边际估计量。每组使用新进程和独立输出目录。默认运行四站点 Hubbard 开链。

```bash
for arm in RT RM QT QM; do
    python examples/nes_ablation.py "$arm" --out "results/$arm" --seed 6151
done
```

- 两组同时使用 `--solver auto` 可开启求解器自动选择。若物理行重复较多，`--coalesce-rows` 可在随机作用结束后压缩边际导数，对元组得分没有影响。配对实验应记录这些选项。
- 用相同的硬件、软件栈和种子运行四组。多卡用 `torchrun --standalone --nproc-per-node=2` 替换 `python`。`--tuples` 是全局批量。逐秩核对 `rank-*.jsonl` 的 `pair_id`、`initial` 参数哈希和运行环境。相同种子不保证模型更新后的马尔可夫轨迹相同。
- `--input` 接受含 `h`、`g`、`nelec`、`ecore` 的 NPZ。可提供从输入积分独立生成的实数 `orbital_seed[轨道数, 有效自旋槽数]`。大空间使用正的 `--audit-samples`。小空间全求和时，在各审计点后的第一步，将实际传给 AdamW 的 MinSR 方向与相同参数上的全求和解对照。
- `--reference` 只用于审计。NPZ 中的 `energies` 按物理根升序排列，可选的 `table` 是按 `H.index` 和交错电子相位排列的外部态系数。每隔 `--audit-every` 步及末步检查三根和三个能隙。默认 `--tol 0.001` 使用哈密顿量的能量单位。首次通过是离散检查点，不触发早停。缺少参照或没有通过时 `first_certified` 为空。
- `update.seconds` 是一次完整更新的最慢秩用时。`training` 含冷启动更新，审计与精确方向检查单列。`wall` 包含初始化、检查、记录与末步保存。用 `final.h5` 和各秩的 `audit-*.pt` 复核最终模型和独立测量。

---

相关文档：[NES 示例](../../examples/nes_sa_nnbf.py) · [加权 NES](../../examples/weighted_nes.py) · [边际 Born NES](../../examples/marginal_nes.py) · [联合惩罚](../../examples/joint_penalty.py) · [模型空间后处理读出](model_space_refinement.md)
