# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例脚本](../../examples/nes_sa_nnbf.py)

各类格点与分子 Hamiltonian 可通过同一套 MultiState 与 ExcitedVMC 接口使用以下方法。

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）** — 针对不可变、存储隔离的冻结低态（`FrozenState`）逐态顺序正交惩罚（deflation）。
- **路线 B（`NES`）** — Natural Excited States 联合子空间优化，最小化迹目标 $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$（或按态平均 $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$，同步缩放梯度力与度量）。
- **路线 C（`ShiftedTarget`）** 在已知谱窗内优化单态，无需保存低态。
- **实验性 [Block IPI](ipi.md)** 可沿已知起始分支跟踪单态或目标簇。

## 快速上手

安装 `pyscf` 可选依赖后，直接运行 H₂ 单重态独立示例（联合优化两个 `SpinAdaptedNNBF` 单重态，并与单重态 FCI 精确本征值对照）：

```bash
python examples/nes_sa_nnbf.py
```

### Born NES 与 MinSR、AdamW

若要将上述示例中的 `ExactSum` 切换为行列式 Born 蒙特卡洛抽样并结合 `MinSR` + `AdamW`，只需替换 `MultiState` 与 `ExcitedVMC` 构造段（保留末尾独立 Ritz 评价）：

```python
from nqs_torch.logging import ConsoleLogger
from nqs_torch.sampler import NESMetropolis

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
```

每步抽取 512 个 $K$ 元组（tuple），由 `MinSR` 解出联合自然梯度方向写入 `.grad`，再交由 `AdamW` 更新参数。训练日志记录联合 NES 能量和；逐根物理能量与 $\langle S^2\rangle$ 应在冻结参数上通过 `estimate_subspace` 独立评估。

## 支持的波函数家族与能力矩阵

`ExcitedVMC` 完整保留普通单态 `nn.Module` 合同（`int64[B, L] -> logψ[B]`），统一支持独立模型列表（`StateCollection`）与共享主干多头模型（`SharedBackboneStates`）：

| 能力 | 普通 `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| 路线 A、B、C | 支持 | 支持 | 支持 | 支持 |
| 实数与复数（`float64` / `complex128`） | 支持 | 支持 | 支持 | 支持 |
| 节点安全 `amplitude(x, log_scale=...)` | 可选（节点求导必需） | 支持 | 有限 log-softmax | 支持（节点因子提供 `amplitude` 时） |
| 精确自回归混合提议（`ar_mixture` / `ar_mh`） | 否 | 否 | 支持（配合全支撑 guide） | 仅稠密开边界 MPS（不含 `ProductWavefunction`） |
| 严格总自旋 $S^2$ 守恒 | 仅固定 $M_S$ | `SpinAdaptedNNBF` | 仅固定 $M_S$ | 仅自旋适配基底乘自旋不变 correlator |
| 共享主干（`SharedBackboneStates`）、多卡 `MinSR` 与 HDF5 续算 | 支持 | 支持 | 支持 | 支持 |

### 多空间轨道组自旋适配回流（`n_orbital_sets`）

`SpinAdaptedNNBF` 支持 `n_orbital_sets=D`（默认 `1`），令 $D$ 组空间回流轨道共享同一固定 Clebsch–Gordan 自旋展开（$R_{\mathrm{spin}}$ 项），且 $D$、$R_{\mathrm{spin}}$ 与目标物理根数 $K$ 彼此独立；对 $(d, r)$ 的求和完整保留对数域符号稳定性、复相位相消以及节点处的多项式余子式导数。可通过 `spin_tree=Couple(Spin(left), Spin(right), two_s)` 指定自旋耦合树：默认 `decomposition="fourier"` 在一般树上精确守恒 $S^2$，`"projected_cp"` 按容差拟合紧凑 CP 展开，`"real_interpolation"` 则为单叶或对称双叶耦合构造经 FP64 重构校验的实数乘积因子（参见 [SA-NNBF 论文](https://arxiv.org/abs/2611.22735v1)）。在 V100 与 RTX 4090 D 上，显存预算充裕时实数 `float64` 前向会自动合并多组空间轨道的批量计算。

## 目标函数与数学合同

### 多列原始算符作用与节点安全

跨态矩阵元与 NES 目标统一通过 `nqs_torch.local_energy.apply_operator`（支持 `exact`、`semistochastic` 与 `direct`）直接计算 $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$：每个唯一物理组态 $x_i$ 的 Hamiltonian bra 行连接仅生成一次并复用于全部 $K$ 列，绝不除以 $\psi_a(x_i)$，从而彻底避免节点处的 $0\times\infty$：

- **单矩阵元零点与整体行列式节点。** 当 $\Phi(X)$ 可逆时，单个元素 $\Phi_{ia} = 0$ 自然精确；在整体行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处，guided `NES` 采用无对角微扰（jitter）、不丢弃样本、无伪逆的精确余子式公式 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ 与多项式导数 `node_safe_det`。
- **极大动态范围的主元缩放恢复。** `log_scale` 接受标量、`[B, 1]`、`[1, M]` 或 `[B, M]`（单态方法可声明 `amplitude_supports_row_scale = True`；以相位编码符号的实态可声明 `real_amplitudes = True`）。当公共列尺度令某 tuple 行或有限主元在浮点下溢时，`NES` 自动在对数域做主元匹配重选行列尺度并完整保留复相位；若超出 `float64` 指数表示范围则明确抛出 `NumericalValueError`。

### 路线 A：顺序正交惩罚（`OverlapPenalty`、`SubspaceProjectorPenalty`）

给定冻结低态 $\phi_0, \ldots, \phi_{k-1}$ 与能量量纲罚系数 $\beta_j > 0$（每个 $\beta_j$ 应大于目标态与第 $j$ 低态的能差），`OverlapPenalty` 在冻结公共测度 $q(x) = u(x)/Z_u$ 下最小化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}。$$

记 $f = \psi/\sqrt{u}$、$f_j = \phi_j/\sqrt{u}$、$h = (\hat{H}\psi)/\sqrt{u}$、$s_j = \langle f_j^* f\rangle_q$、$p_j = |s_j|^2/(N_j N)$ 及保留虚部的复均值 $E_c = \langle f^* h\rangle_q/N$，实参数梯度为 $g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q$，其中 $v = (h - E_c f)/N + \sum_j \beta_j [s_j f_j/(N_j N) - p_j f/N]$。

- **存储隔离冻结。** `state.freeze(index=0)` 深拷贝参数与 buffer 生成不可变的 `FrozenState`（`eval()` 且 `requires_grad=False`），杜绝共享主干继续改动参考低态；未冻结或共享存储的普通模块会被显式拒绝。
- **子空间投影惩罚与 $\beta$ 调度。** `SubspaceProjectorPenalty` 在核验参考态 Gram 满秩后构造基变换不变的投影算子 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$；`AdaptiveBetaSchedule` 提供可写入 checkpoint 的滑动窗口自适应调度。
- **符号阻挫自回归相位（`MLPPhase`）。** 可为 `Transformer` 注入全组态相位网络 `MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi)` 并配合 `GuidedMixture(mode="auto")`，同时用 `phase_spread_diagnostics(phase_model, probe_x)` 检查初始相位圆周色散 $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$。

### 路线 B：联合子空间优化（`NES`）

- **全求和（`ExactSum`）。** 仅在物理基 $\mathcal{D}$ 上求值 $\mathcal{D}\times K$ 幅值矩阵（绝不枚举 $\mathcal{D}^K$ 元组），计算 $S = \Psi^\dagger\Psi$ 与 $H_{\mathrm{sub}} = \Psi^\dagger(H\Psi)$，并通过 $P_{\mathrm{sub}}v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ 隐式施加正交补投影 $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$（不构造 $\mathcal{D}\times\mathcal{D}$ 矩阵）。
- **蒙特卡洛（`NESMetropolis`）。** 在显式 `[B, K, L]` `TupleBatch` 上采样（全局样本数 $N$ 计 **tuple 个数**，去重前对应 $NK$ 个物理组态）。启用 `NES(coalesce_tuples=True)` 可按整数重数仅对唯一无权 Born tuple 求值一次，同时保留原始链时序。
- **`energy_reduction="sum"` 与 `"mean"`。** `"mean"` 将损失、梯度力 $g$ 与联合度量 $G$ 同步乘以 $1/K$；在绝对对角正则 $\lambda I$ 下，保持严格相同的更新方向 $(G + \lambda I)^{-1}g$ 须同步取 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$。

### 路线 C 单态移位法（`ShiftedTarget`）

使用一个确定性模型，把移位放在目标能级正下方的能隙中。[三格点 Hubbard 示例](../../examples/shifted_target.py) 用 ED 选择谱窗并核验最终结果。目标函数本身不会执行 ED。

```python
import torch

from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

state = MultiState(H.space, model=model, sampling=ExactSum())
vmc = ExcitedVMC(
    H,
    state=state,
    objective=ShiftedTarget(omega),
    preconditioner=MinSR(diag_shift=1e-3),
    optimizer=torch.optim.SGD(model.parameters(), lr=0.046),
)
vmc.run(70)
result = estimate_shifted_target(H, state, omega=omega)
print(result.physical_energy, result.variance_phys, result.root_status)
```

令 $A=\omega I-H$，训练最小化 $\Omega=\operatorname{Re}\langle\psi|A|\psi\rangle/(\|A\psi\|^2+\eta^2\|\psi\|^2)$。每步的 `loss` 是**更新前**的商，训练结束后应独立评价最终参数。度量先把 $(A\psi,\eta\psi)$ 的导数投影到该复向量的正交补，再实化。精确 bra 行及其伴随只需一跳连接。可用 `MatrixFreeSR` 避免显式设计矩阵，样本空间较小时可用 `MinSR`。

- **谱窗与单位**。$H$ 和 $\omega$ 应包含同一能量常数，避开极点和谱顶以上的移位。正的 `eta` 会增加第二通道。设上方最近两个不同能级距移位分别为 $d_1<d_2$，仅当 $\eta^2<d_1d_2$ 时保留第一个能级，等号处并列，越界会换根。求解器的 `diag_shift` 独立设置。续算须匹配移位、正则、求解设置与 Hamiltonian 指纹。
- **采样支撑**。仅使用 `action_method="exact"` 和物理组态。MC 可设 `sampling=GuidedMixture(mode="auto", guide_strength=0.1)` 并指定 `n_samples`。即便 $\psi=0$，$A\psi$ 仍可能非零，因此 guide 要覆盖整个扇区，节点处须提供可微的 `amplitude`。固定 `MeasureBatch` 按自身权重与计数重放，续算前需在各 rank 设置与保存时完全相同的批次。复中心零方差力与有限批次商的直接导数可能不同。
- **覆盖不足时**。小扇区优先用 `ExactSum` 校验。若链只访问少数组态，可用 `GuidedMixture(mode="importance")` 从全支撑 guide 独立抽样作对照，比较 `n_distinct_physical_rows_global`、方差和验根结果。大扇区中 guide 可能与目标错配，需同时检查权重集中度。
- **统计**。除固定批次外，评价器使用独立采样随机流。检查 `statistical_status`、`standard_errors` 以及 `diagnostics` 中物理态和变换态的 ESS。Jackknife 按 IID 块或整条链删除并重算各个比值。链序缺失或链全部冻结时无法给出可信标准误。可计算误差棒也不能证明采样已充分混合。
- **验根**。错误本征态也能有零方差。无参考谱时返回 `unverified`。可传入同扇区完整升序的 `spectrum` 和从零计数的 `target_index`。MC 仅检查谱窗。精确求和时，以目标本征子空间到最近外部能级的间隙 $\Delta$ 计算上界，满足 $(\sigma_H^2+(E-E_t)^2)/\Delta^2\le10^{-3}$ 才标记为 `consistent`。这一判断依赖所给参考谱，简并时只能识别子空间。无相互作用的旁观片段若自身有方差，即使平移其平均能量也会影响目标函数。

### 实验性多态 Block ST

在 `MultiState` 中放入 $m$ 个模型，使用物理组态、全支撑测度与精确一跳作用。将下方的 `target` 传给 `ExcitedVMC(objective=target, ...)`。固定窗指向 $\omega$ 上方最近的 $m$ 个态。窗边界应避开极点和简并簇。

```python
from nqs_torch.objective._block_shifted import BlockShiftedTarget

target = BlockShiftedTarget(omega, metric="shifted", force_estimator="horizontal_zv")
```

默认的 `frozen_two_channel` 对固定批次的迹求导。`horizontal_zv` 利用全空间自伴性，先推导力再采样。两者全求和时一致。随机批次下，水平力通常有有限样本偏差，同批 loss 的变化不能可靠判断这一步是否有效。使用限步更新与独立复测。Shifted SR 的切向和 MinSR 目标共用白化基，Physical SR 使用一般右端。

精确不变簇在满秩批次上的水平力为零，错根也满足。正权不同组态数不超过 $m$ 的随机批次会触发 `support_saturated`。检查 `positive_support`、`leverage_ess`、`column_ess` 和独立物理 Ritz 结果。恢复训练时需匹配估计器。缺少该字段的旧 Block ST 检查点按默认值读取。

## 抽样测度、提案混合与链运动诊断

- **物理组态混合测度（`GuidedMixture`）。** 为路线 A、C 与 `estimate_subspace` 抽取 `[B, L]` 物理样本。基于归一化全支撑 guide $r(x)$（默认 `H.space.constrained_proposal`）与有限非零分量 witness，真实 guide 占比满足与空间维数无关的上界 $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$。可通过 `component_weights`（如预采样估算的各态质量倒数）与 `fixed_component_log_scales` 均衡多态评估权重；当所有分量均为归一化自回归模型时，`mode="auto"` 自动启用精确 `ar_mixture`。
- **元组 Metropolis（`NESMetropolis`）。**
  - `mode="guided"`（默认）对 $u(X) = e^{-2s_\Omega}|\det\Phi(X)|^2 + \varepsilon\prod_{i=1}^K r(x_i)$ 采样，存在非零行列式 witness 时严格保证 $\pi_g \le \varepsilon/(K! + \varepsilon)$。若初始链在所有 rank 上均落于节点，采样器从全支撑 guide 执行有界独立探测（`anchor_probe_batches`、`anchor_probe_size`），跨 rank 更新列尺度并冻结唯一一致的 $u$；探测耗尽仍无 witness 时协调抛出 `NumericalValueError("anchor_not_found: ...")`（正常非节点步完全跳过探测，零额外 RNG 或通信开销）。
  - `mode="born"` 为满足非节点支撑条件时的显式快路径（遇到奇异 $\Phi$ 全 rank 协调抛出 `NumericalFailure`）；固定电子数扇区未显式传 `rule` 时自动等权混合单双激发与单粒子跳跃，并按 `guide_jump_prob` 穿插全扇区跳转。
  - `mode="ar_mh"`（要求 `guide_strength > 0`）从自回归与 guide 的全支撑混合分布提议单行并用精确 Hastings 比校正。
  - 支持持续链步间再热化 `n_rethermalize`、`replica_order="random" | "cyclic"`、初态注入 `state.initialize_chains(tuples, weights=...)`、阶段边界一次性预热 `state.warmup_chains(n_sweeps, seed=...)`，以及在满足图捕获约束的 `StateCollection` 上设 `family.cuda_graph_safe = True` 以启用 Born 前向 CUDA Graph 重放。
- **提案规则（`nqs_torch.sampler.rules`）。** 可通过 `CompositeRule(rules, probabilities)` 随机混合 `UniformExcitationRule(include_doubles=...)`、`SpinExchangeRule()`、`HamiltonianRule(H)` 与 `ConstrainedRule()`，或传入有序元组 `(local_rule, jump_rule)`（配 `guide_jump_prob=0`）按固定顺序逐项判定。针对高度集中的分子态，`IndependentRule(space, rows, weights, table_probability=0.5)` 或 `IndependentRule.from_model(space, rows, model)` 以 $2^{52}$ 级整数 CDF 构建冻结边缘提议表并与全扇区提议混合（`retry_occupied=True` 最多重抽 4 次以避开 tuple 内已占据行；`rule.expected_distinct_rows(n_tuples)` 给出表内独立覆盖期望）。
- **单步与 Born 支撑集诊断。** `engine.step(diagnostics=True)` 输出 `n_distinct_physical_rows_local`、`n_distinct_unordered_tuples_local` 及 `record.sampling` 链移动指标（`row_changes_local`、`chains_moved_local`、`chains_changed_local`、`n_static_replica_slots_local`）。在冻结纯 Born 批次上，`born_log_marginal_bound(model, batch.configurations)` 可计算单行边缘概率上界，用于识别滞留在极低概率尾区的游走链。

## 自然梯度求解、显存预检与事务级原子步

- **自然梯度与位移监控。** `ExcitedVMC` 统一支持 `SR`（稠密 $P\times P$）、`MinSR`（复制式 Cholesky、独立态参数分块 Cholesky 配合 `verify_blocked_residual`、多卡 `gram_storage="sharded"` CG 与免显式 Gram 隐式对偶 CG）以及 `MatrixFreeSR`（纯 JVP/VJP CG，绝不构造设计矩阵）；可搭配标准 `SGD`、`AdamW` 或对学习率加权位移全局限幅保向的 `nqs_torch.optimizer.BoundedSGD(params, lr=..., max_displacement=...)`。调用 `engine.step(monitor_update=True)` 可同时记录优化器前的 `direction_norm` 与参数实际变化的 `displacement_norm`。
- **无死锁分阶段显存规划。** `MultiState` 将无 collective 的本地阶段峰值核算（常驻权重、冻结参考态、事务快照、目标缓冲、设计矩阵构造、邻居分块及优化器状态）与跨 rank 预算归约解耦，杜绝单卡超预算引发通信挂起；可通过 `state.memory_report()` 查看 `neighbor_chunk_size` 与 `neighbor_workspace_bytes`。
- **默认原子事务步（`atomic_step=True`）。** 每步 `step()` 自动为参数、buffer、梯度、优化器状态、采样链、全部 RNG 流与调度器建立快照：仅已分类的 `NumericalFailure` 进入 `max_retries` 有界重试（按尝试号确定性推进随机流，超限后完整恢复入步状态），而 OOM 与普通异常立即全 rank 一致回滚并抛出；`run()` 的 callback 严格置于提交后边界。

## 独立冻结子空间与 Born 矩阵评估

训练完成后应在冻结参数与独立随机流上核验物理收敛质量：

- **物理 Ritz 与跃迁观测（`estimate_subspace`）。** 在单一公共测度与列平衡尺度下全局归约 $\widetilde{S}_{ab}$、$\widetilde{H}_{ab}$ 与 $\widetilde{O}_{ab}$（未知归一化常数 $Z_u$ 严格相消），通过白化求解广义厄米本征方程（满足 $C^\dagger\widetilde{S}C = I$），并支持总自旋测量（`measure_spin=True`）与任意跃迁矩阵元计算（`observables={...}`）。
- **严格分块 Jackknife 误差合同。** Leave-one-block-out jackknife 基于全局可加充分统计量 $(S_b, H_b)$（通信量仅 $O(n_{\mathrm{blocks}}K^2)$，单/多卡及空 rank 结果严格一致）。所有副本均须保持目标满秩；一旦任一副本降秩或样本已合并去重 / 链长不等，`energy_errors` 与 `gap_errors` 均明确返回 `None` 并标注 `sampling_diagnostics["statistical_status"]`（`"valid"`、`"rank_unstable"`、`"invalid_blocks"`、`"insufficient_samples"`、`"unavailable_metadata"`、`"disabled"`），绝不静默删块或填零。有效统计返回逐根 `energy_errors`、含跨根协方差的 `energy_sum_error`、`gap_errors`、`jackknife_energies[block, root]` 及最大单块方差占比 `ritz_max_jackknife_variance_share`；在同一 `MeasureBatch` 上对两个相近模型的 `jackknife_energies` 作差还可低方差评估步间能量变化。
- **ESS、混合与能量零点不变的简并诊断。** 分别报告 `quadrature_weight_ess`、`state_importance_ess`、`state_chain_importance_ess`、`mcmc_tau_int` 与 `n_static_chains_local`；物理简并簇 `degenerate_clusters` 采用对常数能量偏移（如 `ecore`）严格不变的绝对能隙阈值 `degeneracy_gap_tol`，并与统计未分辨相邻对 `mc_unresolved_adjacent_pairs` 分离（含精确或统计未分辨简并簇时，应使用基于 $(S_b, H_b - E_c S_b)$ 的矩阵级联合置信上界认证）。
- **行列式 Born 谱估计（`estimate_nes_matrix`）。** 在冻结参数与 `NESMetropolis(mode="born")` 下流式平均各块的 $\Phi^{-1}(H\Phi)$，完整保留复特征值与分块矩阵，可与物理 `estimate_subspace` 交叉对照。

## 分阶段调度、版本化 HDF5 续算与分子工具脚本

- **版本化原子 Checkpoint（`nqs-torch-excited` v2）。** `save_checkpoint` / `load_checkpoint` 原子持久化模型权重、子模块语义身份（如 `MLPPhase`）、参数共享关系、冻结参考态指纹、优化器状态、阶段与采样设置（`n_samples`、`anchor_probe_batches`、`anchor_probe_size`、`coalesce_tuples`）、事务选项、`AdaptiveBetaSchedule`、采样链及各 rank 全部随机流（旧 v1 文件仍可通过 `load_model_state` 导入权重；`load_tuple_configurations` 可提取已保存的 tuple 坐标）。
- **跨阶段原子恢复。** 续算前先用 `load_checkpoint_metadata(path)` 读取已保存阶段的 `n_samples` 与 `diag_shift` 以构造匹配的 `MinSR`；`load_checkpoint` 会在修改任何活跃状态前按待恢复的 `n_samples` 完成显存预检（OOM 时零状态污染）。跨阶段调整 `(n_samples, lr, diag_shift)` 时，用 `dataclasses.replace` 更新 `MinSR` 并调用 `state.warmup_chains(n_sweeps)` 预热持续链。
- **分子验证与多阶段命令行驱动。** 除基础示例 [examples/nes_sa_nnbf.py](../../examples/nes_sa_nnbf.py) 外，仓库还提供 [tools/validation/molecular_excited_states.py](../../tools/validation/molecular_excited_states.py)（H₄ 单/三重态与 PySCF FCI 对照及 `--stop-at` / `--resume` 跨阶段续算验证）与 [tools/nes_sa_nnbf.py](../../tools/nes_sa_nnbf.py)（基于 JSON 配置的多阶段分子 NES 训练驱动，支持预采样质量均衡 `GuidedMixture` 独立评价、冻结 `independent_proposal` 表、`spatial_mlp` 主干、`--monitor-updates` 及单/多卡 `torchrun` 运行）：

```bash
python tools/validation/molecular_excited_states.py --two-s 0 --n-roots 2
python tools/nes_sa_nnbf.py --config run.json --output results --device cuda
```

当前激发态求解层已在本地 CPU 与 1–2× NVIDIA RTX 4090 D（`float64` / `complex128`，CUDA 12.6）上完成数值与多卡验证，同时保留 Volta（SM70）可移植代码路径。
