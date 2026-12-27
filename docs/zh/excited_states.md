# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例脚本](../../examples/nes_sa_nnbf.py)

`nqs.torch` 提供与具体 ansatz 解耦的激发态与多态 VMC 求解层，面向格点多体与分子电子结构 Hamiltonian，在同一基础设施上支持三条变分路线。

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）** — 针对不可变、存储隔离的冻结低态（`FrozenState`）逐态顺序正交惩罚（deflation）。
- **路线 B（`NES`）** — Natural Excited States 联合子空间优化，最小化迹目标 $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$（或按态平均 $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$，同步缩放梯度力与度量）。
- **路线 C（`JointPenalty`）** 利用归一化重叠惩罚和可选的自旋项联合训练所有输出态。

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

在 Ada（SM89）上自动执行时，如果 PyTorch 的 `Adam` 或 `AdamW` 状态为空，`ExcitedVMC` 会在采样图以外沿用原有的空间网络求值路径。二阶矩从零开始时，微小的梯度对舍入误差特别敏感。载入已有动量的优化器状态后，会直接恢复常规内核选择。优化器参数和随机抽取方式保持不变。

## 支持的波函数家族与能力矩阵

`ExcitedVMC` 完整保留普通单态 `nn.Module` 合同（`int64[B, L] -> logψ[B]`），统一支持独立模型列表（`StateCollection`）与共享主干多头模型（`SharedBackboneStates`）：

| 能力 | 普通 `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| 路线 A（`OverlapPenalty`）与路线 B（`NES`） | 支持 | 支持 | 支持 | 支持 |
| 实数与复数（`float64` / `complex128`） | 支持 | 支持 | 支持 | 支持 |
| 节点安全 `amplitude(x, log_scale=...)` | 可选（节点求导必需） | 支持 | 有限 log-softmax | 支持（节点因子提供 `amplitude` 时） |
| 精确自回归混合提议（`ar_mixture` / `ar_mh`） | 否 | 否 | 支持（配合全支撑 guide） | 仅稠密开边界 MPS（不含 `ProductWavefunction`） |
| 严格总自旋 $S^2$ 守恒 | 仅固定 $M_S$ | `SpinAdaptedNNBF` | 仅固定 $M_S$ | 仅自旋适配基底乘自旋不变 correlator |
| 共享主干（`SharedBackboneStates`）、多卡 `MinSR` 与 HDF5 续算 | 支持 | 支持 | 支持 | 支持 |

### 多空间轨道组自旋适配回流（`n_orbital_sets`）

`SpinAdaptedNNBF` 支持 `n_orbital_sets=D`（默认 `1`），令 $D$ 组空间回流轨道共享同一固定 Clebsch–Gordan 自旋展开（$R_{\mathrm{spin}}$ 项），且 $D$、$R_{\mathrm{spin}}$ 与目标物理根数 $K$ 彼此独立；对 $(d, r)$ 的求和完整保留对数域符号稳定性、复相位相消以及节点处的多项式余子式导数。可通过 `spin_tree=Couple(Spin(left), Spin(right), two_s)` 指定自旋耦合树：默认 `decomposition="fourier"` 在一般树上精确守恒 $S^2$，`"projected_cp"` 按容差拟合紧凑 CP 展开，`"real_interpolation"` 则为单叶或对称双叶耦合构造经 FP64 重构校验的实数乘积因子（参见 [SA-NNBF 论文](https://arxiv.org/abs/2611.22735v1)）。在 V100 与 RTX 4090 D 上，显存预算充裕时实数 `float64` 前向会自动合并多组空间轨道的批量计算。

## 目标函数与数学合同

### 多列原始算符作用与节点安全

跨态矩阵元与 NES 目标统一通过 `nqs_torch.local_energy.apply_operator`（支持 `exact`、`semistochastic`、`systematic` 与 `direct`）直接计算 $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$：全部 $K$ 列共享 Hamiltonian 的 bra 行连接。精确作用可合并重复的中心组态，随机作用逐行独立抽样，绝不除以 $\psi_a(x_i)$，从而彻底避免节点处的 $0\times\infty$：

- **单矩阵元零点与整体行列式节点。** 当 $\Phi(X)$ 可逆时，单个元素 $\Phi_{ia} = 0$ 自然精确；在整体行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处，guided `NES` 采用无对角微扰（jitter）、不丢弃样本、无伪逆的精确余子式公式 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ 与多项式导数 `node_safe_det`。
- **极大动态范围的主元缩放恢复。** `log_scale` 接受标量、`[B, 1]`、`[1, M]` 或 `[B, M]`（单态方法可声明 `amplitude_supports_row_scale = True`；以相位编码符号的实态可声明 `real_amplitudes = True`）。当公共列尺度令某 tuple 行或有限主元在浮点下溢时，`NES` 自动在对数域做主元匹配重选行列尺度并完整保留复相位；若超出 `float64` 指数表示范围则明确抛出 `NumericalValueError`。

设置 `MultiState(..., action_method="systematic", action_threshold=threshold, action_draws=draws)` 或调用 `apply_operator(..., method="systematic")`，可用随机平移的等距分位点抽取弱边。强边仍精确计算，弱边按实际整数网格概率重加权。同一行的抽样相关，方差可能受连接排序影响。用 `apply_operator_pair` 独立重抽两次检查方差。阈值为零时使用精确作用。 对可用的 CUDA 压缩行，系统抽样可用单轨道占据频率调整提议，限制大权重以减少重复抽取同一组态。提议仍保留正比于 Hamiltonian 元素绝对值的分量，以覆盖罕见占据。

### 路线 A：顺序正交惩罚（`OverlapPenalty`、`SubspaceProjectorPenalty`）

给定冻结低态 $\phi_0, \ldots, \phi_{k-1}$ 与能量量纲罚系数 $\beta_j > 0$（每个 $\beta_j$ 应大于目标态与第 $j$ 低态的能差），`OverlapPenalty` 在冻结公共测度 $q(x) = u(x)/Z_u$ 下最小化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}。$$

记 $f = \psi/\sqrt{u}$、$f_j = \phi_j/\sqrt{u}$、$h = (\hat{H}\psi)/\sqrt{u}$、$s_j = \langle f_j^* f\rangle_q$、$p_j = |s_j|^2/(N_j N)$ 及保留虚部的复均值 $E_c = \langle f^* h\rangle_q/N$，实参数梯度为 $g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q$，其中 $v = (h - E_c f)/N + \sum_j \beta_j [s_j f_j/(N_j N) - p_j f/N]$。

- **存储隔离冻结。** `state.freeze(index=0)` 深拷贝参数与 buffer 生成不可变的 `FrozenState`（`eval()` 且 `requires_grad=False`），杜绝共享主干继续改动参考低态；未冻结或共享存储的普通模块会被显式拒绝。
- **子空间投影惩罚与 $\beta$ 调度。** `SubspaceProjectorPenalty` 在核验参考态 Gram 满秩后构造基变换不变的投影算子 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$；`AdaptiveBetaSchedule` 提供可写入 checkpoint 的滑动窗口自适应调度。
- **符号阻挫自回归相位（`MLPPhase`）。** 可为 `Transformer` 注入全组态相位网络 `MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi)` 并配合 `GuidedMixture(mode="auto")`，同时用 `phase_spread_diagnostics(phase_model, probe_x)` 检查初始相位圆周色散 $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$。

### 路线 B：联合子空间优化（`NES`）

[非等权单重态示例](../../examples/weighted_nes.py) 使用 PySCF 构建 H₄ 或 O₂ CAS(8e,6o)。

三个根可用 `NES(root_weights=(1.5, 0.75, 0.75))`，权重按物理能量升序指定，必须有限且严格为正。递增权重没有有序变分保证。省略或全 1 时沿用原迹算法。全求和、Born 与 guided 均保留原采样测度和度量。存在可移动行列式节点时请使用 guided。

用 `NES(born_estimator="marginal")` 和 `NESMetropolis(mode="born")` 可以从 Born 元组中的物理行估计等权迹。给定振幅行 $f_x$ 和重叠矩阵 $S$，行的包含概率为 $f_x S^{-1} f_x^\dagger$。如果不存在一个 $d$ 维子空间在每个正权元组中都恰好包含 $d$ 行（$0 < d < K$），矩方程即可确定 $S$ 至一个整体因子。若存在这样的子空间，即使每个元组都可逆，估计器仍会报错。例如，若同一组态出现在所有元组中，该行的方向已知，但与其余行的相对尺度可能仍无法确定。

若出现 `saturated row span` 报错，可以增加独立链数（示例的 `--chains`），并检查哪些物理行反复出现在不同元组中。增加弱边抽样数只能改善哈密顿量作用的估计。若覆盖仍不足，可使用默认的 `NES()` 元组估计器。需要引导采样时，将 `NES()` 与 `NESMetropolis(mode="guided")` 搭配使用。边际估计器要求 Born 元组。

态数较少时在白化基中用牛顿法迭代，态数较多时用不动点迭代限制工作区大小。力和切向量使用冻结的逆概率权重及全求和投影，计算残差时无需逐个求逆随机行列式。有限样本下估计可能有偏，遇到奇异元组或迭代未收敛时显式报错。可检查 `marginal_iterations`、`marginal_residual`，并用独立链检验结果。默认 `"tuple"` 路径保持不变。

精确作用或阈值为零时维持原行为。使用正阈值的系统抽样时，`NES(born_estimator="marginal", adaptive_draws=True)` 可以向小振幅行分配更多弱边抽样。每个进程在抽边前，按统一列尺度下的振幅范数把有效物理行从大到小排序。平均预算为 D，令 u 为 D/8 向下取整，四个等大分组分别抽 D−4u、D−2u、D+u、D+5u 次。中间剩余的行保持 D 次。每行按实际抽样数做重要性校正。少于四行、D 小于八或需特殊行尺度恢复时保留均匀分配。该选项改变抽样和协方差，续算时会核对设置。换工作负载时，先比较整步时间和方差。示例使用 `--adaptive-draws` 开启。

[等权训练示例](../../examples/marginal_nes.py) 可直接运行 Hubbard 链，也可传入分子积分。示例用 MinSR 联合训练所有列，再用独立测度求排序后的 Ritz 根。当相互独立的实数头提供仿射层导数因子时，MinSR 可直接构造对偶 Gram 矩阵，省去稠密参数雅可比矩阵。求解器跨卡投影两个样本轴，并保留白化产生的列间耦合。

若每个进程的本地构型能放入一个求导批次，复制式 Cholesky MinSR 可以在下一次构造 Gram 矩阵时复用计算力所用的仿射因子。显存规划用 `factor_workspace_bytes` 标明临时可用空间。空间不足、开启确定性算法或多个态共享参数时，仍使用常规自动微分计算力。

示例按 `--decay-start` 设置初始阶段所占比例，默认在前 40% 的更新中固定学习率与 MinSR 阻尼。之后学习率按指数衰减至初始值的 `--final-lr-factor` 倍，阻尼从 0.01 按几何序列变化至 `--final-shift`，默认保持 0.01。训练至少 201 步时，用 `--weak-at 100 0.005 512 --weak-at 201 0.002 1024` 可分别在第 100、201 次更新前改变阈值与平均抽样数。示例中的独立蒙特卡洛读出也使用末段预算。用 `--sampling-seed` 可以单独改变链的随机种子，保留初始模型。示例在 CUDA 上将模型工作区上限设为 4 GiB，规划器可按剩余显存缩小分片。比较训练轨迹时应固定这一上限。

非单位权重下，`objective_value` 为归约后的加权目标，`raw_trace` 为未归约的无权总和，`root_energies` 为各物理根能量。原字段 `physical_energy` 保留归约后的无权总和。`energy_reduction="mean"` 将目标和 `physical_energy` 都除以 K。如需按总权重归一，请先归一化权重并使用 `"sum"`。恢复断点时权重须匹配。谱虚部超出数值容差、基病态或异权根间隙无法分辨时停止更新。统计分辨率仍需独立检验。

- **全求和（`ExactSum`）。** 仅在物理基 $\mathcal{D}$ 上求值 $\mathcal{D}\times K$ 幅值矩阵（绝不枚举 $\mathcal{D}^K$ 元组），计算 $S = \Psi^\dagger\Psi$ 与 $H_{\mathrm{sub}} = \Psi^\dagger(H\Psi)$，并通过 $P_{\mathrm{sub}}v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ 隐式施加正交补投影 $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$（不构造 $\mathcal{D}\times\mathcal{D}$ 矩阵）。
- **蒙特卡洛（`NESMetropolis`）。** 在显式 `[B, K, L]` `TupleBatch` 上采样（全局样本数 $N$ 计 **tuple 个数**，去重前对应 $NK$ 个物理组态）。启用 `NES(coalesce_tuples=True)` 可按整数重数仅对唯一无权 Born tuple 求值一次，同时保留原始链时序。
- **`energy_reduction="sum"` 与 `"mean"`。** `"mean"` 将损失、梯度力 $g$ 与联合度量 $G$ 同步乘以 $1/K$；在绝对对角正则 $\lambda I$ 下，保持严格相同的更新方向 $(G + \lambda I)^{-1}g$ 须同步取 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$。

## 抽样测度、提案混合与链运动诊断

外部采样器可提供 `sample_tuples` 供 NES 使用，也可提供 `sample_measure` 来抽取物理行。关键字参数、返回的批次和后续链状态分别遵循 `NESMetropolis` 或 `GuidedMixture` 的接口。显存规划将每个元组计作 $K$ 个物理行，边缘估计下每个物理行再贡献 $K$ 个残差。固定批次按本进程的实际长度计数，并计入视图保留的完整底层存储。对于实哈密顿量，只有各个头的振幅始终为实数时，才应在各头声明 `real_amplitudes = True`。未声明时，即使参数都是实数，规划器也会为残差的实部和虚部预留空间。

- **物理组态混合测度（`GuidedMixture`）。** 为路线 A 与 `estimate_subspace` 抽取 `[B, L]` 物理样本。基于归一化全支撑 guide $r(x)$（默认 `H.space.constrained_proposal`）与有限非零分量 witness，真实 guide 占比满足与空间维数无关的上界 $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$。可通过 `component_weights`（如预采样估算的各态质量倒数）与 `fixed_component_log_scales` 均衡多态评估权重；当所有分量均为归一化自回归模型时，`mode="auto"` 自动启用精确 `ar_mixture`。
- **元组 Metropolis（`NESMetropolis`）。**
  - `mode="guided"`（默认）对 $u(X) = e^{-2s_\Omega}|\det\Phi(X)|^2 + \varepsilon\prod_{i=1}^K r(x_i)$ 采样，存在非零行列式 witness 时严格保证 $\pi_g \le \varepsilon/(K! + \varepsilon)$。若初始链在所有 rank 上均落于节点，采样器从全支撑 guide 执行有界独立探测（`anchor_probe_batches`、`anchor_probe_size`），跨 rank 更新列尺度并冻结唯一一致的 $u$；探测耗尽仍无 witness 时协调抛出 `NumericalValueError("anchor_not_found: ...")`（正常非节点步完全跳过探测，零额外 RNG 或通信开销）。
  - `mode="born"` 为满足非节点支撑条件时的显式快路径（遇到奇异 $\Phi$ 全 rank 协调抛出 `NumericalFailure`）；固定电子数扇区未显式传 `rule` 时自动等权混合单双激发与单粒子跳跃，并按 `guide_jump_prob` 穿插全扇区跳转。
  - `mode="ar_mh"`（要求 `guide_strength > 0`）从自回归与 guide 的全支撑混合分布提议单行并用精确 Hastings 比校正。
  - 支持持续链步间再热化 `n_rethermalize`、`replica_order="random" | "cyclic"`、初态注入 `state.initialize_chains(tuples, weights=...)`、阶段边界一次性预热 `state.warmup_chains(n_sweeps, seed=...)`，以及在满足图捕获约束的 `StateCollection` 上设 `family.cuda_graph_safe = True` 以启用 Born 前向 CUDA Graph 重放。
  - 对采用随机副本顺序且只保留一轮的实数 FP64 链，显存足够时可重放整个提议。设 `sweep_size=1`、`guide_jump_prob=0.0`，提议用 `UniformExcitationRule`、`SpinExchangeRule` 或二者的混合。用 `record.sampling["trajectory_graph"]` 检查实际启用情况。如有提议需要重新缩放振幅，采样器恢复起始随机数状态，用常规数值保护重新计算该批。
- **提案规则（`nqs_torch.sampler.rules`）。** 可通过 `CompositeRule(rules, probabilities)` 随机混合 `UniformExcitationRule(include_doubles=...)`、`SpinExchangeRule()`、`HamiltonianRule(H)` 与 `ConstrainedRule()`，或传入有序元组 `(local_rule, jump_rule)`（配 `guide_jump_prob=0`）按固定顺序逐项判定。针对高度集中的分子态，`IndependentRule(space, rows, weights, table_probability=0.5)` 或 `IndependentRule.from_model(space, rows, model)` 以 $2^{52}$ 级整数 CDF 构建冻结边缘提议表并与全扇区提议混合（`retry_occupied=True` 最多重抽 4 次以避开 tuple 内已占据行；`rule.expected_distinct_rows(n_tuples)` 给出表内独立覆盖期望）。
- **单步与 Born 支撑集诊断。** `engine.step(diagnostics=True)` 输出 `n_distinct_physical_rows_local`、`n_distinct_unordered_tuples_local` 及 `record.sampling` 链移动指标（`row_changes_local`、`chains_moved_local`、`chains_changed_local`、`n_static_replica_slots_local`）。在冻结纯 Born 批次上，`born_log_marginal_bound(model, batch.configurations)` 可计算单行边缘概率上界，用于识别滞留在极低概率尾区的游走链。

## 自然梯度求解、显存预检与事务级原子步

在 RTX 4090 D 上，当各态的参数相互独立时，边缘 Born 估计的复制式 MinSR 可分别保留各态的实数 FP64 Gram 矩阵。求解器用 Schur 补消去一个分块，保留对角阻尼经过基变换后的全部耦合。绝对阻尼与相对阻尼均按原始度量定义。混合矩阵条件不佳、主块分解失败或原方程残差超限时，所有进程共同回到稠密求解。确定性模式保留原路径。

同时设置 `gram_storage="replicated"`、`solver="auto"` 和 `preconditioner="auto"` 后，MinSR 也可复用计算力时的仿射因子。对于上述独立分块，求解器会先尝试以对角块精确解为预条件的切比雪夫半迭代。归一化非对角耦合的最大绝对行和须不超过 0.2，预估迭代次数须在 `max_steps` 之内。每个进程都会检查原始带阻尼方程的相对残差，限值为 `min(1e-10, 0.1 * tolerance)`。若任一进程拒绝迭代结果，所有进程共同尝试 Schur 消元。默认的 `solver="cholesky"` 跳过迭代。

可选的 `MinSR(solver="refine32")` 对符合条件的复制式边缘估计方程采用[与 VMC 相同的校正上限](vmc.md)。它只用 FP32 构造耦合预条件器并求校正量，每次校正均用原始 FP64 分块和变换后的阻尼计算残差。变换前后的方程都必须满足更严格的相对残差上限 `min(2e-14, 0.01 * tolerance)`。任一进程拒绝结果，所有进程都会重试 Schur 消元，必要时回退到稠密 FP64 求解。

可将无状态对象传给 `ExcitedVMC(preconditioner=...)`。对象只需实现 `solve_tangent(*, force, tangent, target, parallel, memory_budget_bytes)`。在参数空间求解时使用全局实数力和 `tangent.matvec(v)`。在样本空间求解时，如有 `target`，它是本进程的欧氏右端项。返回 `nqs_torch.optimizer.solver.SolveResult`，其中包含与力同设备、同形状的扁平 FP64 方向、有限相对残差和迭代次数。所有进程须按同一顺序参加集合通信。驱动会在更新前协调失败并拒绝无效结果。额外的求解器配置可通过 `checkpoint_metadata()` 纳入恢复检查。

用 `tangent_workspace(sizes, rows, samples, ranks)` 声明显存需求。输入分别是各张量的实参数量、本地设计矩阵行数、本地采样单元数和进程数。返回模式与额外工作区字节数的二元组。显式构建设计矩阵用 `"dense"`，仅做切空间乘积用 `"matrix_free"`，能切换到更省内存的表示时用 `"bounded"`。求解过程须遵守各进程协商后的 `memory_budget_bytes`，包括矩阵构造临时量。估算阶段只做本地计算。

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

## 用 JointPenalty 联合训练所有输出态

[三格点 Hubbard 示例](../../examples/joint_penalty.py) 联合训练两个单重态，每步更新前打印各头能量与归一化重叠模方，最后独立全求和并对角化得到物理根。

```bash
torchrun --standalone --nproc-per-node=2 examples/joint_penalty.py --sampling common --sides one
```

下面给出双头 `ExcitedVMC` 的目标配置。每个正能量权重固定跟随对应输出头，能量交叉时也不交换。空间轨道扇区的 $S^2$ 算符已经包含固定磁量子数的贡献。

```python
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.objective import AdaptiveAlpha, JointPenalty

objective = JointPenalty(
    energy_weights=(1.0, 0.5),
    alpha=AdaptiveAlpha(),
    beta=0.1,
    spin_operator=SpinSquaredOperator(H.space),
    sampling="common",
    sides="one",
)
```

每对态的归一化重叠模方只计一次。`sides="both"` 对两端求导。`sides="one"` 只在当前配对项中冻结低编号端，低编号态仍按自身能量、自旋和更低编号态的约束更新。共享参数可以改变所有输出。用 `diagnostics["energy_order"]` 查看各头的测量能量排序，用 `estimate_subspace` 辨识物理根。

| 采样策略 | `n_samples` 的含义及支撑 |
| --- | --- |
| `ExactSum()` | 枚举全部物理组态，每行一次。两种采样设置共用全求和表达式。 |
| `GuidedMixture(mode="metropolis", guide_strength=0)` 与 `sampling="common"` | 原始振幅模方之和对应一份全局样本预算。参数更新后刷新密度。正引导强度提供全支撑并校正测度。 |
| 同一策略与 `sampling="independent"` | 每头按各自 Born 密度采一份全局样本。有限样本下双向重叠比值的乘积可能为负，按原值报告。 |

独立链可能遗漏可移动节点处的导数。探测到节点时，各 rank 同步告警并改用引导强度为 0.001 的共同测度重新采样该步，详见 `diagnostics["node_fallback"]`。有限探测不能证明全支撑。已知有节点时建议使用正引导共同测度并实现可微的 `amplitude`。

标量 `alpha` 作用于全部配对，矩阵须为实对称、非负、对角零。`AdaptiveAlpha()` 以 0.05 的更新率平滑能量和局域能标准差。每对系数取平滑后能量差的绝对值、低编号端平滑后的标准差、哈密顿量单位下的 0.001 三者最大值的四倍。指定 `alpha_init` 后再对系数做一层平滑。固定双侧目标可用 `wheeler_lambda_c(energies, weights)` 求临界统一惩罚系数，用 `wheeler_weights_from_lambda_c(energies, lambda_c)` 反求归一化权重。

全 1 权重时，`energy_mode="subspace"` 将能量和替换为子空间迹。可独立设置 `mixing="ritz"`，在求导后、优化器更新前累积基变换。所有混合模式仅支持一阶优化器。原始振幅矩阵右乘 `objective.mixing_matrix` 得到混合后的输出。

驱动器一起提交步号、滑动统计和混合矩阵，断点保存这些状态。保留 `atomic_step=True` 可在失败后回滚。自定义 `alpha`、`beta` 调度应为已提交步号的纯函数。保存断点前需实现 `checkpoint_config()` 返回兼容 JSON 的调度配置，并将自旋算符及其他训练输入纳入断点指纹。

### 有限样本矩阵约定

在共同测度下，记样本权重为 $W$，即使算符厄米，投影作用 $A=F^\dagger W H F$ 也可能非厄米。子空间梯度力默认使用原始 $A$。在 `energy_mode="subspace"` 下设 `subspace_hermitian=True`，归一化项改用 $(A+A^\dagger)/2$。全求和时两种表达式一致。

对角能量模式下，`mixing="projected"` 求解未经对称化的广义本征问题，按实部排序，另报虚部、本征向量条件数及残差。实模型默认拒绝原始系数矩阵中虚部分量超过 $10^{-8}$ 的基变换。设 `complex_mixing="keep"` 后，主进程会告警、保留当前基并广播决定，优化器仍应用原梯度。用每步诊断中的 `mixing_applied` 统计实际基变换次数，`mixing_max_abs_imag` 和 `mixing_skip_reason` 记录跳过原因。若需厄米正交化则使用 `mixing="ritz"`。两种配置在断点中分别校验。

使用独立 Born 链时，子空间估计量以首条链上测得的振幅模方比确定各头相对范数，随后对重叠矩阵和哈密顿量做厄米化并求迹。对角能量与 `mixing="projected"` 联用时，每个矩阵元采用反向链的范数比和左矢所在链的局域能，保留非对称估计量。可在 `scaled_norm_ratios` 中查看数值缩放后的范数比。支撑缺失、无法分辨的重叠谱以及实数态不兼容的复数本征向量都可能使更新失败。无法确定支撑时，建议选用带正引导的共同测度。
