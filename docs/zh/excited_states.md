# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例脚本](../../examples/excited_states.py)

`nqs.torch` 提供了一套可由用户自由组合的通用激发态与多态 VMC 求解层，面向静态电子结构与格点 Hamiltonian，两条优化路线共享同一套方法中立的基础设施：

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）**：针对不可变、存储隔离的冻结低态进行重叠惩罚与顺序 deflation。
- **路线 B（`NES`）**：Natural Excited States 联合子空间优化，最小化能量和 $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$（或按态平均 $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$，并同步缩放 force 与 metric）。

两条路线共用波函数集合（`StateCollection`、`SharedBackboneStates`）、节点安全多列算符作用（`apply_operator`）、显式测度采样器（`ExactSum`、`GuidedMixture`、`NESMetropolis`）、冻结独立子空间 Ritz 与跃迁估计（`estimate_subspace`、`SpinSquaredOperator`、`OneBodyOperator`）、自然梯度求解器（`SR`、`MinSR`、`MatrixFreeSR`）、全生命周期显存规划（`MemoryPolicy`）、完整原子 step 事务（`ExcitedVMC`）以及版本化 HDF5 续算（`save_checkpoint` / `load_checkpoint`）。

## 支持的波函数类别与能力矩阵

激发态求解层完整保留原有的单态 `nn.Module` 合同（`int64[B, L] -> logψ[B]`），不将任何求解器绑定到特定 ansatz。

| 能力 | 普通 `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `Autoregressive` | `TensorNetworkWavefunction` + `ProductWavefunction` |
| --- | --- | --- | --- | --- |
| 路线 A（`OverlapPenalty`）与路线 B（`NES`） | 支持 | 支持 | 支持 | 支持 |
| 实数与复数（`float64` / `complex128`） | 支持 | 支持 | 支持 | 支持 |
| 节点安全 `amplitude(x, log_scale=...)` | 可选（节点求导缺失时报错） | 支持 | 有限 log-softmax | 支持（节点因子提供 `amplitude` 时） |
| 精确 AR 混合提议（`GuidedMixture` / `NESMetropolis(mode="ar_mh")`） | 否 | 否 | 支持（需配合全支持 guide） | 否（`ProductWavefunction` 不自动继承 AR 归一化） |
| 精确总自旋 $S^2$ 守恒 | 否（仅固定 $M_S$） | `SpinAdaptedNNBF`（Fourier 精确；CP 为受控近似） | 否（仅固定 $M_S$） | 否（除非在自旋适配基上乘自旋不变 correlator） |
| 共享主干多头（`SharedBackboneStates`） | 支持 | 支持 | 支持 | 支持 |
| 多 GPU 样本/tuple 并行与行分片 `MinSR` | 支持 | 支持 | 支持 | 支持 |
| 版本化 HDF5 checkpoint（`save_checkpoint`） | 支持 | 支持 | 支持 | 支持 |

## 数学合同与关键细节

### 公共测度的原始多列作用与节点安全

跨态矩阵元与 NES 局域作用统一通过 `nqs_torch.local_energy.apply_operator` 计算 $B_{ia} = e^{-s_{ia}} (\hat{H}\psi_a)(x_i)$。系统对每个唯一物理组态 $x_i$ 只生成一次 Hamiltonian bra 行连接并复用到全部 $K$ 个候选列，绝不通过 $E_{\mathrm{loc},a}(x_i)\psi_a(x_i)$ 恢复，避免节点处的 $0\times\infty$。

- 当单个矩阵元 $\Phi_{ia} = 0$ 而 $\Phi(X)$ 仍可逆时，原始作用与幅值导数完全精确。
- 在离散 Hilbert 空间中，整体行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处的导数不能直接忽略。默认 `NESMetropolis(mode="guided")` 直接使用归一化全支持 guide $r(x)$（`guide_anchor_mode="normalized_guide"`，默认 `H.space.constrained_proposal`）构造目标测度 $u(X) = e^{-2 s_\Omega}|\Omega(X)|^2 + \varepsilon \prod_{i=1}^K r(x_i)$，其中 $s_\Omega$ 为活跃链上全局同步的行列式对数锚点。不再减去参考组态的 `log r` 锚点，保证跨步延续链上的真实 guide 质量具备与 Hilbert 空间维度无关的上界 $\pi_g \le \varepsilon / (K! + \varepsilon)$（`GuidedMixture` 在默认单位权重或归一化权重 $\sum_a w_a \ge 1$ 下满足 $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon) \le \varepsilon / (1 + \varepsilon)$），同时保持整体节点处的全支持；梯度与 metric 仍通过无 jitter、无伪逆的精确余子式公式 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia} \operatorname{cof}_{ia}(\Phi) B_{ia}$ 及多项式导数 `node_safe_det` 计算。
- 纯行列式 Born 路径（`mode="born"`）是具有明确支持条件的显式快路径；遇到奇异 $\Phi$ 时在所有 rank 协调抛出 `NumericalFailure`，不会静默修改目标。

### 路线 A：顺序 Overlap Penalty 与冻结低态

给定冻结低态 $\phi_0, \ldots, \phi_{k-1}$ 与能量量纲罚项系数 $\beta_j > 0$，`OverlapPenalty` 优化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k} \beta_j \frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

在同一冻结公共测度 $q(x) = u(x)/Z_u$ 下，记 $f = \psi/\sqrt{u}$、$f_j = \phi_j/\sqrt{u}$、$h = (\hat{H}\psi)/\sqrt{u}$、$s_j = \langle f_j^* f \rangle_q$、$p_j = |s_j|^2/(N_j N)$ 及保留虚部的复均值 $E_c = \langle f^* h \rangle_q / N$，复幅值源项与实坐标梯度为：

$$v(x) = \frac{h(x) - E_c f(x)}{N} + \sum_j \beta_j \left[\frac{s_j f_j(x)}{N_j N} - \frac{p_j f(x)}{N}\right], \qquad g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q.$$

- `state.freeze(index=0)` 生成完全不可变（`eval()` 且 `requires_grad=False`）、与活跃模型存储隔离的 `FrozenState`（完整深拷贝参数、buffer、共享主干、自旋展开与 TN 张量）。传入未冻结或共享存储的普通 `nn.Module` 会被显式拒绝。
- `SubspaceProjectorPenalty` 提供对参考态基变换不变的子空间投影罚项 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1} \Phi_{\mathrm{low}}^\dagger$，显式检查参考 Gram 秩，不与 `OverlapPenalty(mode="state_sum")` 静默互换。
- `AdaptiveBetaSchedule` 为显式可选的窗口自适应调度器，可写入 checkpoint，不会因单批噪声随意修改 $\beta$。
- **自回归 `Transformer` 相位表达**：在存在符号阻挫的电子 Hamiltonian 上，默认一体加性相位无法表达多体符号关联，且极小初始相位位于实 Hamiltonian 驻点附近。建议通过组合式 `phase_model` 参数传入带 $O(\pi)$ 初始散布的多体非线性相位网络（参见 `examples/excited_states.py`），并配合 `GuidedMixture(mode="auto")` 自动启用精确 `ar_mixture` 抽样。

### 路线 B：Natural Excited States（NES）与 `sum`/`mean` 正则化尺度

- **FullSum（`ExactSum`）** 仅枚举物理基 $\mathcal{D}$（构造 $\mathcal{D}\times K$ 幅值，绝不枚举 $\mathcal{D}^K$ tuple），计算 $S = \Psi^\dagger \Psi$ 与 $H_{\mathrm{sub}} = \Psi^\dagger (H\Psi)$，并通过 $P_{\mathrm{sub}} v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ 构造联合切空间 $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$（不构造 $\mathcal{D}\times\mathcal{D}$ 投影矩阵）。
- **Monte Carlo（`NESMetropolis`）** 使用显式 `[B, K, L]` `TupleBatch`（全局样本单位为 **tuple 数** $N$，每个 tuple 对应 $K$ 个物理组态，去重前物理行数为 $NK$）。逐态独立的自回归抽样 $\prod_i |\psi_i(x_i)|^2$ **不是** NES Born 分布，甚至会在 $\det\Phi \ne 0$ 处遗漏支持集。针对自回归模型，`NESMetropolis(mode="ar_mh")` 要求 `guide_strength > 0`，采用全支持混合提议 $r_{\mathrm{mix}}(x) = \sum_a \alpha_a p_a(x) + \alpha_g r(x)$ 并做精确 Metropolis–Hastings 校正。对分子活性空间体系，建议通过 `CompositeRule` 将 `UniformExcitationRule` 与少量全局 `ConstrainedRule` 组合，相比单一全局均匀提议可显著改善混合效率。
- **`energy_reduction="sum"` 与 `"mean"`**：`mean` 将目标、force $g$ 与联合 metric $G$ 同步缩放 $1/K$。若使用绝对正则化 $\lambda I$，保持相同更新方向 $(G + \lambda I)^{-1} g$ 必须同步缩放 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}} / K$；固定相同绝对 $\lambda$ 会产生不同的正则化方向。

### 自然梯度求解器与内存生命周期（`SR`、`MinSR`、`MatrixFreeSR`）

`ExcitedVMC` 通过 `solve_natural_gradient` 显式传递 `(force, tangent, target)`，复用 `QGT.from_design(X, parallel=parallel, complex_rows=False)` 与 `MinSR.solve_target(qgt, y, euclidean=True)`，满足 $X^\top X = G$ 与 $X^\top y = g$：

- **稠密 `SR`**：显式构造本地实化设计矩阵 $X$（`[R_local, P]`）与 $P \times P$ Gram 矩阵（约 $24 P^2$ 字节加 $X$ 构造峰值）。
- **`MinSR`**：显式构造本地 $X$（MC NES 标量行列式导数实数为 $B$ 行、复数为 $2B$ 行，FullSum NES 为 $DK$ 或 $2DK$ 行）。当 `gram_storage="auto"` 配合非 Cholesky 求解器在紧预算下回退到隐式对偶路径时，仅避免存储 $R \times R$ 对偶 Gram，**不等于**无本地 $X$；`gram_storage="sharded"` 跨 rank 分片对偶 Gram 以降低每卡峰值显存，而参数与冻结参考态仍按卡复制。
- **`MatrixFreeSR`**：完全通过 `tangent.matvec(v)`（JVP/VJP）求解，**绝不调用 `tangent.design_matrix()`**。
- **`MultiState.prepare_memory_plan` / `plan_memory`**：将无 collective 的本地阶段峰值预检（常驻存储、冻结参考态、事务快照、objective 缓冲、预分配 $X$ 构造峰值与优化器状态）与跨 rank 预算归约分离，避免单 rank 预算不足导致其他 rank 挂起。`MemoryPolicy` 约束可规划 live storage，CUDA allocator 保留显存单独报告（`peak_gpu_bytes` 与 `peak_gpu_reserved_bytes`）。

### 完整原子 Step、有界重试与多卡失败协调

- **默认原子 step（`atomic_step=True`，即使 `max_retries=0` 仍启用）**：每步 `ExcitedVMC.step()` 在进入计算前协调创建参数、buffer、梯度、优化器状态、采样器状态、sampler/estimator/CPU/CUDA 随机流、beta schedule 与驱动历史的完整快照。采样、objective、solver、`optimizer.step()` 或更新后有限性校验中任何一步失败，所有 rank 均原子回滚到入步前已提交状态。
- **异常分类与 peak 前向协调**：仅 `NumericalFailure`（非有限 loss/force/方向/更新后状态、非有限 peak 前向探针、纯 Born 奇异 $\Phi$、求解器失败）进入 `max_retries` 有界重试（每次重试确定性推进 `sampler_rng` 与 `estimator_rng`；耗尽上限后恢复包含原 RNG 在内的入步已提交状态）。所有跨 rank 峰值尺度归约（`_global_col_peaks`、`_global_peak_log_abs`、`_column_log_scales` 及采样器峰值探针）均在 `before_collective` 内完成本地前向与有限性检查后再进入 `parallel.max_`，避免单 rank 故障或空/不均 rank 引发 collective 死锁。`MemoryError`、`torch.OutOfMemoryError` 与普通 Python/optimizer 异常恢复后立即抛出，不进入数值重试循环。
- **回滚失败与回调边界**：若回滚本身失败，驱动标记 `uncontinuable=True` 并禁止后续 `step()` 或 `save_checkpoint()`（需从上一个持久化 checkpoint 重启）。`run()` 的 callback 严格位于提交后边界，callback 抛错不会回滚或重放已提交 step。`atomic_step=False` 为显式非事务性能模式（禁止与 `max_retries > 0` 联用，绝不因 OOM 自动关闭事务）。
- **优化器合同**：`atomic_step=True` 要求优化器支持 `state_dict()` / `load_state_dict()`（更新前预检；带未序列化外部副作用的自定义优化器不在事务支持范围内）。

### 独立冻结评估、统计误差棒与分布式分块

训练结束后使用 `estimate_subspace(H, states=..., sampling=...)` 在冻结参数和独立随机流上计算最终物理结果：

- 在同一公共测度与列平衡尺度下全局归约 $\widetilde{S}_{ab}$、$\widetilde{H}_{ab}$ 与 $\widetilde{O}_{ab}$，公共未知比例 $Z_u$ 精确消去。
- 通过 Hermitian 白化求解广义特征值问题 $W^\dagger \widetilde{H} W V = V \operatorname{diag}(E)$，$C = W V$ 满足 $C^\dagger \widetilde{S} C = I$；显式报告反 Hermitian 分量、Gram 谱、有效秩与秩不足标志，绝不对负 Gram 特征值或负 MC 方差估计做静默 clamp。
- 非 Hermitian 直接矩阵 $\widetilde{S}^{-1}\widetilde{H}$ 的特征值保留完整复数诊断，不做静默 `.real` 截断。
- **严格的 Jackknife 误差棒合同**：
  - 留一块 jackknife 使用可组合全局块充分统计量 $S_b, H_b$（仅 $O(n_{\mathrm{blocks}} K^2)$ 通信，多 rank 及空/不均 rank 与单 rank 结果一致）。
  - 每个副本必须保持主估计的目标秩；只要**任一**副本降秩或求解失败，`energy_errors` 与 `gap_errors` 均返回 `None`，并在 `sampling_diagnostics` 中显式给出 `statistical_status`（`"rank_unstable"` / `"invalid_blocks"` / `"insufficient_samples"` / `"unavailable_metadata"` / `"disabled"`）、`requested_rank`、`full_rank`、`min_replica_rank`、`n_blocks_used`、`invalid_blocks` 与 `invalid_reasons`，绝不删副本或按 `min_len` 截断后继续输出普通 SE。
  - 等长多链按整链分块；单链需提供连续 `time_ids`；经 `.coalesce()` 去重丢失链/时间结构或链长不等时返回 `energy_errors=None`。
  - 分别报告 `quadrature_weight_ess`、逐态 `state_importance_ess` 与基于链的 `mcmc_tau_int`（局域 trace 代理的正序列自相关时间），不将相关样本数混报为 ESS。
  - **能量平移不变的简并聚类**：`degenerate_clusters` 采用绝对能量间隔阈值 `degeneracy_gap_tol`（默认 `1e-5`，Hamiltonian 能量单位，对核排斥能 / `ecore` 常数平移严格不变），记录为 `degeneracy_clustering_basis="point_estimate_absolute_gap"`；MC 误差棒区间重叠则单独报告于 `mc_unresolved_adjacent_pairs`，不与物理近简并标签混用。

## 自旋适配模型的多空间轨道组扩展（`n_orbital_sets`）

`SpinAdaptedNNBF` 新增 `n_orbital_sets=D` 参数（默认 `1`，保持既有 API、参数/checkpoint 布局与正确前向行为；提交 `197a218` 修复了历史 2×2 余子式转置与负指数 `ldexp` 反向导数缺陷）。全部 $D$ 组空间轨道共享同一固定自旋展开（$R_{\mathrm{spin}}$ 项），对 $(d, r)$ 的求和保留符号、复相位、抵消与节点多项式导数。$D_{\mathrm{orb}}$、$R_{\mathrm{spin}}$ 与 $K$ 彼此独立。

固定 $M_S$ 不等于固定总自旋 $S$：普通 `Transformer` 或依赖自旋占据的神经乘子一般混合不同自旋扇区；精确 Fourier `SpinAdaptedNNBF` 构造上保持精确 $S^2$（$r_S = \|(\hat{S}^2 - S(S+1))\psi\|/\|\psi\| \approx 0$）。

## 快速上手

在同一 3 轨道 2 电子 Hubbard 模型上运行三类 ansatz（物理 `NNBF`、`Transformer`、`quimb` TN + NN 混合）的路线 A 与路线 B：

```bash
python examples/excited_states.py --ansatz all --route both
```

运行冻结积分 H₄ 分子示例（`SpinAdaptedNNBF` $D=2$、PySCF FCI 参考、$\langle S^2\rangle$ 与跃迁偶极矩）：

```bash
python examples/molecular_excited_states.py --two-s 0 --n-roots 2
python examples/molecular_excited_states.py --two-s 2 --n-roots 2
```

## Checkpoint、硬件资格与论文复现边界

- `save_checkpoint` / `load_checkpoint` 支持版本化原子 HDF5 格式（`nqs-torch-excited` v1），保存模型权重、参数共享映射、冻结参考态指纹、优化器状态、求解器/采样/guide 配置、事务选项（`atomic_step`、`max_retries`）、`AdaptiveBetaSchedule` 状态、`MeasureSamplerState` / `TupleSamplerState` 及各 rank 的 CPU/CUDA/sampler/estimator 随机流。
- **已验证硬件**：本地 Slurm CPU 与自有 1–2× NVIDIA RTX 4090 D（`float64`/`complex128`，CUDA 12.6，PyTorch 2.12.1+cu126）。保留 SM70（Volta V100）可移植路径，但本轮未运行 Volta 硬件资格验证。
- **从头 MC 训练与冻结快照分离**：从头 MC 训练使用独立随机初始化并记录初态哈希，不读取 FullSum 预训练参数冒充从头 MC；任何 FullSum 预训练快照均单独标注 `fullsum_pretrain_frozen_snapshot`。
- **基准标签**：严格区分 `unit_oracle`、`same_hamiltonian`、`adapted_protocol`、`short_prefix` 与 `paper_protocol_pending`，公开 arXiv:2611.22735v1 缺失的 SI 项绝不猜测或误标 `paper_reproduction`。对于 Fe₂S₂（`CAS(30e,20o)`、$2M_S=0$、`ECORE=0.0`），公开 Li–Chan FCIDUMP 提供单重态基态 DMRG 参考值（`-116.6056091 Eh`，不含核能量偏置），而 $S_0$–$S_2$ 多态论文精确复现仍保持 `paper_protocol_pending`。
