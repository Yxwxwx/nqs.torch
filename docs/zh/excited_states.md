# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例脚本](../../examples/nes_sa_nnbf.py)

`nqs.torch` 提供了一套可由用户自由组合的通用激发态与多态 VMC 求解层，面向静态电子结构与格点 Hamiltonian，两条优化路线共享同一套方法中立的基础设施：

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）**：针对不可变、存储隔离的冻结低态进行重叠惩罚与顺序 deflation。
- **路线 B（`NES`）**：Natural Excited States 联合子空间优化，最小化能量和 $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$（或按态平均 $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$，并同步缩放 force 与 metric）。

## 快速上手

安装 `pyscf` 可选依赖后，运行 [H₂ 示例](../../examples/nes_sa_nnbf.py)。它在全部 16 个组态上联合优化两个 SA-NNBF 单重态，再将 Ritz 能量与单重态 FCI 比较。

```bash
python examples/nes_sa_nnbf.py
```

### Born NES 与 MinSR、AdamW

将示例中从 `state = MultiState(...)` 到 `vmc.run(...)` 的部分替换为下列代码。保留末尾的 `ExactSum()` 独立评价。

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

每步抽取 512 个 tuple，MinSR 求出联合更新方向，driver 将它写入 `.grad`，再调用 AdamW。日志中的 NES 能量是各态能量之和。逐根能量看末尾的 Ritz 评价。 短训练用于演示接口，收敛性需另行验证。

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
- 在离散 Hilbert 空间中，整体行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处的导数不能直接忽略。默认 `NESMetropolis(mode="guided")` 直接使用归一化全支持 guide $r(x)$（`guide_anchor_mode="normalized_guide"`，默认 `H.space.constrained_proposal`）构造目标测度 $u(X) = e^{-2 s_\Omega}|\Omega(X)|^2 + \varepsilon \prod_{i=1}^K r(x_i)$，其中 $s_\Omega$ 来自实际非零 witness 元组的全局同步对数锚点。在离散有序元组上存在有效非零 witness（$A = |\Omega(X_*)|^2 \le \det S$）时，真实 guide 质量具备与 Hilbert 空间维度无关的上界 $\pi_g \le \varepsilon / (K! + \varepsilon)$（`GuidedMixture` 在每个分量均具非零 witness 时满足 $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$），同时保持整体节点处的全支持。若初始探针在所有 rank 上全为节点/奇异，采样器会从归一化全支持 guide 执行有界独立探测（`anchor_probe_batches`、`anchor_probe_size`），先跨 rank 安全更新统一列缩放再评估行列式，并在最终冻结的同一 $u$ 下重算初末概率；达到探测上限仍无 witness 时全 rank 协调抛出 `NumericalValueError`（`anchor_not_found`，不宣称证明全局秩亏）。正常有限 witness 路径完全跳过探测，不增加任何 RNG 消耗或 collective。梯度与 metric 仍通过无 jitter、无伪逆的精确余子式公式 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia} \operatorname{cof}_{ia}(\Phi) B_{ia}$ 及多项式导数 `node_safe_det` 计算。
- 纯行列式 Born 路径（`mode="born"`）是具有明确支持条件的显式快路径；遇到奇异 $\Phi$ 时在所有 rank 协调抛出 `NumericalFailure`，不会静默修改目标。

当统一缩放使 tuple 的整行或整列舍入为零时，NES 检查对数振幅，并在与 Hamiltonian action 共用的尺度下恢复有限项。采样器在行列式概率中还原尺度，沿用原来的提议随机数。训练与冻结评价共用 action 约定，半随机路径保留原有抽样。

当 tuple 因有限主元下溢而表现为奇异时，NES 在对数域通过主元匹配选择行和列尺度。恢复过程保留复相位。如果匹配得到的尺度无法在 FP64 中保留有限项，会抛出 `NumericalValueError`。

恢复后的 tuple 若仍出现行列式乘积溢出，guided NES 会先应用测度归一化，再生成结果。该路径保留复相位，并通过带符号余子式计算节点处的导数。

`log_scale` 接收标量、`[B, 1]`（物理行）、`[1, M]`（态）或 `[B, M]`（两轴）。含义明确的一维输入仍可用。`B == M > 1` 时必须显式写出轴。单态模型可用 `amplitude_supports_row_scale = True` 声明直接接收逐行 scale。用 log phase 编码符号的实波函数可声明 `real_amplitudes = True`，任意复波函数的相位则完整保留。

### 路线 A：顺序 Overlap Penalty 与冻结低态

给定冻结低态 $\phi_0, \ldots, \phi_{k-1}$ 与能量量纲罚项系数 $\beta_j > 0$，`OverlapPenalty` 优化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k} \beta_j \frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

在同一冻结公共测度 $q(x) = u(x)/Z_u$ 下，记 $f = \psi/\sqrt{u}$、$f_j = \phi_j/\sqrt{u}$、$h = (\hat{H}\psi)/\sqrt{u}$、$s_j = \langle f_j^* f \rangle_q$、$p_j = |s_j|^2/(N_j N)$ 及保留虚部的复均值 $E_c = \langle f^* h \rangle_q / N$，复幅值源项与实坐标梯度为：

$$v(x) = \frac{h(x) - E_c f(x)}{N} + \sum_j \beta_j \left[\frac{s_j f_j(x)}{N_j N} - \frac{p_j f(x)}{N}\right], \qquad g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q.$$

- `state.freeze(index=0)` 生成完全不可变（`eval()` 且 `requires_grad=False`）、与活跃模型存储隔离的 `FrozenState`（完整深拷贝参数、buffer、共享主干、自旋展开与 TN 张量）。传入未冻结或共享存储的普通 `nn.Module` 会被显式拒绝。
- `SubspaceProjectorPenalty` 提供对参考态基变换不变的子空间投影罚项 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1} \Phi_{\mathrm{low}}^\dagger$，显式检查参考 Gram 秩，不与 `OverlapPenalty(mode="state_sum")` 静默互换。
- `AdaptiveBetaSchedule` 为显式可选的窗口自适应调度器，可写入 checkpoint，不会因单批噪声随意修改 $\beta$。
- **自回归 `Transformer` 相位表达（`MLPPhase`）**：在存在符号阻挫的电子 Hamiltonian 上，默认一体加性相位无法表达多体符号关联，且极小初始相位位于实 Hamiltonian 驻点附近。可通过 `Transformer(..., phase_model=MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi))` 注入公共全组态非线性相位网络，并配合 `GuidedMixture(mode="auto")` 自动启用精确 `ar_mixture` 抽样。`init_output_weight_scale` 控制输出线性层权重标准差（`scale / sqrt(last_hidden)`），不等同于输出相位 $\phi(x)$ 的精确标准差；可使用 `phase_spread_diagnostics(phase_model, probe_x)` 在无 ED 探针批次上测量实际相位散布与圆周色散 $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$。`MLPPhase` 支持异构 `local_dims`、空 batch、`vmap`/JVP/VJP、`Transformer` 设备一致性校验、`MemoryPolicy` 工作区计费以及包含激活/编码/初始化语义的 checkpoint 身份；为波函数附加任意相位不保持总自旋 $S^2$ 纯度。

### 路线 B：Natural Excited States（NES）与 `sum`/`mean` 正则化尺度

- **FullSum（`ExactSum`）** 仅枚举物理基 $\mathcal{D}$（构造 $\mathcal{D}\times K$ 幅值，绝不枚举 $\mathcal{D}^K$ tuple），计算 $S = \Psi^\dagger \Psi$ 与 $H_{\mathrm{sub}} = \Psi^\dagger (H\Psi)$，并通过 $P_{\mathrm{sub}} v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ 构造联合切空间 $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$（不构造 $\mathcal{D}\times\mathcal{D}$ 投影矩阵）。
- **Monte Carlo（`NESMetropolis`）** 使用显式 `[B, K, L]` `TupleBatch`（全局样本单位为 **tuple 数** $N$，每个 tuple 对应 $K$ 个物理组态，去重前物理行数为 $NK$）。逐态独立的自回归抽样 $\prod_i |\psi_i(x_i)|^2$ **不是** NES Born 分布，甚至会在 $\det\Phi \ne 0$ 处遗漏支持集。针对自回归模型，`NESMetropolis(mode="ar_mh")` 要求 `guide_strength > 0`，采用全支持混合提议 $r_{\mathrm{mix}}(x) = \sum_a \alpha_a p_a(x) + \alpha_g r(x)$ 并做精确 Metropolis–Hastings 校正。对分子活性空间体系，建议通过 `CompositeRule` 将 `UniformExcitationRule` 与少量全局 `ConstrainedRule` 组合，相比单一全局均匀提议可显著改善混合效率。
- **`energy_reduction="sum"` 与 `"mean"`**：`mean` 将目标、force $g$ 与联合 metric $G$ 同步缩放 $1/K$。若使用绝对正则化 $\lambda I$，保持相同更新方向 $(G + \lambda I)^{-1} g$ 必须同步缩放 $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}} / K$；固定相同绝对 $\lambda$ 会产生不同的正则化方向。

### 自然梯度求解器与内存生命周期（`SR`、`MinSR`、`MatrixFreeSR`）

`ExcitedVMC` 通过 `solve_natural_gradient` 显式传递 `(force, tangent, target)`，复用 `QGT.from_design(X, parallel=parallel, complex_rows=False)` 与 `MinSR.solve_target(qgt, y, euclidean=True)`，满足 $X^\top X = G$ 与 $X^\top y = g$：

- **稠密 `SR`**：显式构造本地实化设计矩阵 $X$（`[R_local, P]`）与 $P \times P$ Gram 矩阵（约 $24 P^2$ 字节加 $X$ 构造峰值）。
- **`MinSR`** 通常构造本地实化设计矩阵。预算较紧且各 Born NES 态的参数互不共享时，replicated Cholesky 可按参数块累计 Gram。预算进一步收紧时按参数张量继续拆分。允许 CG 的求解器可直接使用 tangent 的 JVP/VJP 计算对偶系统，省去完整设计矩阵和 Gram。显式 Gram 能放下时，`gram_storage="sharded"` 可跨 rank 分片。
- **`MatrixFreeSR`**：完全通过 `tangent.matvec(v)`（JVP/VJP）求解，**绝不调用 `tangent.design_matrix()`**。
- **`MultiState.prepare_memory_plan` / `plan_memory`**：将无 collective 的本地阶段峰值预检（常驻存储、冻结参考态、事务快照、objective 缓冲、预分配 $X$ 构造峰值与优化器状态）与跨 rank 预算归约分离，避免单 rank 预算不足导致其他 rank 挂起。`MemoryPolicy` 约束可规划 live storage，CUDA allocator 保留显存单独报告（`peak_gpu_bytes` 与 `peak_gpu_reserved_bytes`）。
- 数值型 `chunk_size` 限制每次前向的批量。使用 `chunk_size="auto"` 和 `MemoryPolicy()` 时，CUDA 邻居前向、采样和求导分别规划批量。分子 `action_method="semistochastic"` 在冻结波函数上通过 GPU 整数 CDF 抽取弱连接，按实际抽取概率重加权，并在显存预算允许的窗口内只计算一次同一目标组态的振幅。重复出现的样本行各自独立抽取。可在 `memory_report()` 中查看 `neighbor_chunk_size` 和 `neighbor_workspace_bytes`。
- 对于支持打包的多态矩阵行，弱连接抽样可结合矩阵元绝对值和整批输入的格点占据频率。候选缓冲区放不下整批时，程序会分块处理候选连接，复用同一批随机数。若连一个加权行也放不下，则按矩阵元绝对值抽样。两条路径都按实际提议概率重加权。
- 复现打包的 semistochastic action 时，请固定软件版本、设备、输入顺序、chunk size 和随机数生成器状态。GPU 先生成整批抽样所需的整数，再分块处理连接。每行每次弱项抽样需要两个整数，共 16 字节。若随机数缓冲区超过连接工作区的八分之一，程序可缩小抽样批次。抽样批次或提议分布改变时，训练轨迹可能变化。

对确定性的 GPU 模型，可在构造状态前为 `StateCollection` 设置 `family.cuda_graph_safe = True`。显存允许时，Born Metropolis 在 NVIDIA GPU 上用 CUDA Graph 重放固定批量的振幅前向。所有 head 都要满足捕获条件，只使用可捕获的张量操作和已注册的参数或 buffer，前向不能抽样、产生副作用或依赖变化的 Python 状态。每步都会读取原位更新的参数与新尺度。提案、接受判定和优化器更新都在图外执行。其他模型保留默认关闭。显存计划中的 `sampler_graph_bytes` 包含这部分开销。

显式 MinSR 会把返回的方向代回参数方程。分块 Cholesky 正常时只估计残差，在方向异常、正则项接近数值分辨率或估计不可靠时额外执行一次切向量乘法。可在分块路径使用 `MinSR(verify_blocked_residual=True)` 强制复算。查看 `step.diagnostics` 的 `estimated_primal_residual`、`independently_recomputed_residual`、`residual_check_reason` 和 `diag_shift`。未复算时第二项为 `None`。超过 `min(tolerance, 1e-6)` 或非有限的残差会触发失败，求解器不会自动增大正则项。

### 完整原子 Step、有界重试与多卡失败协调

- **默认原子 step（`atomic_step=True`，即使 `max_retries=0` 仍启用）**：每步 `ExcitedVMC.step()` 在进入计算前协调创建参数、buffer、梯度、优化器状态、采样器状态、sampler/estimator/CPU/CUDA 随机流、beta schedule 与驱动历史的完整快照。采样、objective、solver、`optimizer.step()` 或更新后有限性校验中任何一步失败，所有 rank 均原子回滚到入步前已提交状态。
- **异常分类与 peak 前向协调**：仅 `NumericalFailure`（非有限 loss/force/方向/更新后状态、非有限 peak 前向探针、纯 Born 奇异 $\Phi$、求解器失败）进入 `max_retries` 有界重试（每次重试确定性推进 `sampler_rng` 与 `estimator_rng`；耗尽上限后恢复包含原 RNG 在内的入步已提交状态）。所有跨 rank 峰值尺度归约（`_global_col_peaks`、`_global_peak_log_abs`、`_column_log_scales` 及采样器峰值探针）均在 `before_collective` 内完成本地前向与有限性检查后再进入 `parallel.max_`，避免单 rank 故障或空/不均 rank 引发 collective 死锁。`MemoryError`、`torch.OutOfMemoryError` 与普通 Python/optimizer 异常恢复后立即抛出，不进入数值重试循环。
- **回滚失败与回调边界**：若回滚本身失败，驱动标记 `uncontinuable=True` 并禁止后续 `step()` 或 `save_checkpoint()`（需从上一个持久化 checkpoint 重启）。`run()` 的 callback 严格位于提交后边界，callback 抛错不会回滚或重放已提交 step。`atomic_step=False` 为显式非事务性能模式（禁止与 `max_retries > 0` 联用，绝不因 OOM 自动关闭事务）。
- **优化器合同**：`atomic_step=True` 要求优化器支持 `state_dict()` / `load_state_dict()`（更新前预检；带未序列化外部副作用的自定义优化器不在事务支持范围内）。

### 独立冻结评估、统计误差棒与分布式分块

训练结束后使用 `estimate_subspace(H, states=..., sampling=...)` 在冻结参数和独立随机流上计算最终物理结果：

- 在同一公共测度与列平衡尺度下全局归约 $\widetilde{S}_{ab}$、$\widetilde{H}_{ab}$ 与 $\widetilde{O}_{ab}$，公共未知比例 $Z_u$ 精确消去。
- 通过 Hermitian 白化求解广义特征值问题。秩在单位范数的波函数列坐标中判定，返回的系数在原坐标中满足 $C^\dagger \widetilde{S} C = I$。结果保留原始 Gram 谱、反 Hermitian 分量范数、有效秩和采样诊断。分块 jackknife 直接对保留的块求和，避免删除主导块时因减法舍入丢失弱方向。
- 非 Hermitian 直接矩阵 $\widetilde{S}^{-1}\widetilde{H}$ 的特征值保留完整复数诊断，不做静默 `.real` 截断。
- **严格的 Jackknife 误差棒合同**：
  - 留一块 jackknife 使用可组合全局块充分统计量 $S_b, H_b$（仅 $O(n_{\mathrm{blocks}} K^2)$ 通信，多 rank 及空/不均 rank 与单 rank 结果一致）。
  - 每个副本必须保持主估计的目标秩；只要**任一**副本降秩或求解失败，`energy_errors` 与 `gap_errors` 均返回 `None`，并在 `sampling_diagnostics` 中显式给出 `statistical_status`（`"rank_unstable"` / `"invalid_blocks"` / `"insufficient_samples"` / `"unavailable_metadata"` / `"disabled"`）、`requested_rank`、`full_rank`、`min_replica_rank`、`n_blocks_used`、`invalid_blocks` 与 `invalid_reasons`，绝不删副本或按 `min_len` 截断后继续输出普通 SE。
  - 等长多链按整链分块；单链需提供连续 `time_ids`；经 `.coalesce()` 去重丢失链/时间结构或链长不等时返回 `energy_errors=None`。
  - 分别报告求积权重 ESS、逐态重要性 ESS 和局域 trace 的自相关时间。使用按链分块的 jackknife 时，`state_chain_importance_ess` 衡量每个输入态的范数由多少条链有效支撑，重采样掉秩时仍会报告。 `statistical_status="valid"` 表示分块统计可计算，精度仍须结合误差棒和目标容差判定。
  - **能量平移不变的简并聚类与简并统计边界**：`degenerate_clusters` 采用绝对能量间隔阈值 `degeneracy_gap_tol`（默认 `1e-5`，Hamiltonian 能量单位，对核排斥能 / `ecore` 常数平移严格不变），记录为 `degeneracy_clustering_basis="point_estimate_absolute_gap"`；MC 误差棒区间重叠则单独报告于 `mc_unresolved_adjacent_pairs`，不与物理近简并标签混用。逐根 Bonferroni jackknife 区间适用于间隔充分的非简并根；对精确简并或统计未分辨简并簇，应基于公共测度链块充分统计量 $(S_b, H_b - E_c S_b)$ 构造矩阵层联合名义置信集合并做广义谱确定性传播，不对物理 $S$ 添加正则化也不删根。

初态使用 `state.initialize_chains(tuples)`，输入一个完整的 `[K,L]` tuple 或每条本地链各一个 `[C,K,L]`。对 `[N,K,L]` 加 `weights=probabilities` 可按权重抽取完整 tuple。初次抽样仍执行冷热化。独立 importance 模式没有持续链。固定电子数下，`mode="born"` 未指定规则时，局域提案等概率选择均匀单/双激发池（含空步）或单激发，另保留 `guide_jump_prob` 全局跳转。其他空间沿用扇区提案。重放旧默认值时显式指定 `ConstrainedRule()`。

`NESMetropolis(n_rethermalize=2)` 用当前模型更新持续链，并丢弃两个 sweep。每个 sweep 在每条链上尝试 `K * sweep_size` 次单行移动。冷链使用 `n_discard`，默认 `n_rethermalize=0` 保持原有抽样序列。`ExcitedVMC` 把丢弃和保留的 sweep 放在同一个 step 事务中。相同协议可直接续算。改变协议时可导入模型权重并重新初始化链。

在阶段配置中设置 `warmup_sweeps`，可在阶段开始时额外热化一次。加入 `warmup_seed` 或直接调用 `state.warmup_chains(n_sweeps, seed=seed)`，即可用独立的随机流推进 walker，保持训练采样器和估计器的 RNG 状态不变。省略种子时沿用采样器的随机流。请为每次干预指定不同的种子，并避开训练种子。同一种子会在各 rank 上重启各自的随机流。热化改变下一批采样的起点，是否达到平衡仍需独立检查。

`UniformExcitationRule(include_doubles=False)` 在全部单激发和一次原地不动中等概率抽样。SA-NNBF 示例中对应 `"uniform_single"`。`"single"` 先等概率选自旋通道，当两个通道的可选激发数不同时，每个激发的概率也不同。默认的 `UniformExcitationRule()` 还包含双激发。保存 checkpoint 时请将提议规则计入 fingerprint。

空间轨道采用 `[empty, up, down, double]` 编码时，`SpinExchangeRule()` 从仅有自旋向上的轨道和仅有自旋向下的轨道中各均匀选一个，交换两者的自旋。任一集合为空时保持原组态。它能降低部分体系的自旋自相关，但可能减慢电荷混合。请搭配能改变空间占据的提议，例如在 SA-NNBF 示例中设置 `"proposal_rules": ["uniform", "single", "spin_exchange"]`，并分别检查自旋与电荷观测量。

`NESMetropolis(replica_order="random")` 在每次尝试时为每条链随机选一行。默认 `"cyclic"` 依序遍历。`NES(coalesce_tuples=True)` 按出现次数合并重复的等权 Born tuples，只计算一次，并保留原始链记录。使用 semistochastic action 时，重复项共用一次估计。两项设置都会记录在 checkpoint 中。

通过 `engine.step(diagnostics=True).diagnostics` 查看当前 rank 的不同物理组态数 `n_distinct_physical_rows_local` 和不同无序 tuple 数 `n_distinct_unordered_tuples_local`。交换行只改变行列式符号，log 导数相同，因此后一项把行排列不同的同一个 tuple 只计一次。两项均排除权重或次数为零的观测，用于检查批内重复。不同 rank 之间可能有重叠，不能相加估算全局覆盖或有效样本数。已有批次可直接调用 `batch.local_support_counts()`，训练时用 `diagnostics=False` 跳过额外排序。

查看同一步的 `record.sampling`。原地不动的提议也可能被接受。`row_changes_local` 只统计被接受且实际换行的次数，`chains_moved_local` 统计至少动过一次的链数。两项都包括热化和保留样本的 sweeps，中途返回起点也算动过。MCMC 的 `chains_changed_local` 统计最终有序 tuple 与起点不同的链数，`replica_slots_changed_local` 统计相同位置上发生变化的行数。起点取初始化和节点重试完成后的组态，终点取最后一次 sweep 结束时的组态。即使末批只保留部分链，这两项也统计全部活跃链。可分别与 `row_proposals_local`、`active_chains_local` 对照。还需比较不同起点的独立链，仅靠组态数无法判断是否达到平稳分布。

对于离散 Hamiltonian，`HamiltonianRule(H)` 按非对角矩阵元的绝对值抽取相邻组态，并向 Metropolis 提供反向提议概率修正。如果 Hamiltonian 的连接图有多个连通分量，可以混入其它提议以跨越分量。在费米子空间可使用 `CompositeRule((UniformExcitationRule(), HamiltonianRule(H)))`，这些规则均从 `nqs_torch.sampler.rules` 导入。SA-NNBF 示例的 `proposal_rules` 用 `"hamiltonian"` 选择这条规则。

如果链在少量组态间反复停留，可以用固定表提议一次替换一行。`rows` 是同一设备上的互异合法组态 `int64[N, L]`，`weights` 是至少有一个正值的非负权重 `[N]`。

```python
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler.rules import IndependentRule

rule = IndependentRule(H.space, rows, weights, table_probability=0.5)
sampler = NESMetropolis(mode="born", rule=rule, guide_jump_prob=0)
```

每次提议以概率 `p` 从权重表抽取，其余从 `H.space.constrained_proposal` 抽取。取 `0 < p < 1` 可保留完整扇区的支持。Hastings 比值使用两项相加后的正反向概率，目标仍为联合 Born 分布。表只影响提议，不能用于筛除样本或修改计数。独立提议仍可能被拒绝，保留的样本仍可能相关。

设 `local` 和 `jump` 为两个提案规则。`NESMetropolis(mode="born", rule=(local, jump), guide_jump_prob=0)` 在每轮 sweep 中对每个 tuple 先尝试 K 次局部移动，再尝试 K 次跳转。每次单独做 Hastings 修正，最后每条链保留一个 tuple。严格按序时设置 `guide_jump_prob=0`，正值会允许 guide 随机替换任一次提案。重启指纹应包含规则顺序与冻结提案表的哈希。

用 `IndependentRule.from_model(H.space, rows, model, chunk_size=4096)` 从冻结的 log 振幅构表。单列权重正比于 $|\psi|^2$。多列时取表内振幅矩阵列空间投影的对角元，归一化后等于限制在表内的 Born tuple 单行边缘分布。表内需要满列秩。模型后续更新不会修改表。

抽样器将 $2^{52}$ 个整数分配给表中各项，每个正权重至少分到一个。抽样和 Hastings 校正使用同一组区间宽度，避免单个 FP32 均匀随机数跳过极窄的区间。`rule.fingerprint()` 包含组态、整数区间、混合比例和重试策略。切换抽样实现会改变 RNG 序列。精确重放旧版浮点提案表的 checkpoint 时，请使用保存时的软件版本。

独立物理 Ritz 评价可参考[分子示例](../../tools/nes_sa_nnbf.py)。先用只算振幅的 pilot 估计各分量质量，再取质量的倒数作为新 `GuidedMixture` 的 `component_weights`。有训练链时，用已保存的组态初始化独立的 pilot 链和正式评价链。两条抽样流各用独立随机数，在各自冻结的测度下完成热化后才保留样本。传入 `fixed_component_log_scales` 后，Metropolis 热化和正式采样对同一组冻结态使用固定尺度。`ritz_importance_ess` 与 `ritz_max_importance_weight` 衡量逐根的抽样权重集中程度。`ritz_time_halves` 复用同一批算符作用，比较时间前后两半的投影矩阵和 Ritz 根。覆盖和漂移诊断独立于 jackknife 标准误。

示例的 pilot 和正式评价共用一次可选的 `supplement_rows` 补样额度。若任一分量的有效样本数低于 `min_pilot_ess`，且首次拟合给出严格正的权重、补样量足以满足门槛，就用这些权重重新热化，只用新 pilot 拟合最终权重。若无法拟合或额度太小，则在原测度下延长 pilot。`pilot_rows` 记录总抽样量，`pilot_fit_rows` 记录最终拟合用量。若覆盖仍不足，评价会在计算 Hamiltonian 作用前停止。

除了权重，还要检查链有没有移动。`result.sampling_diagnostics` 中的 `n_distinct_physical_rows_local` 统计本 rank 上正权重的不同组态数。有链编号时，`n_chains_with_multiple_draws_local` 统计至少保留两次正权重观测的链，`n_static_chains_local` 统计其中只出现过一种组态的链。即使 importance ESS 很高，链也可能没有移动。判断误差棒是否可信时，还要对比前后半段和独立初态的结果。

分子示例的 `evaluation_issues` 保留所有未通过的检查。至少有两次有效观测的链若全部静止，会标记 `underresolved_mixing`。链数跨 rank 求和，不同组态数只报本地值。jackknife 无效或标准误缺失、非有限时会标记 `underresolved_statistics`，细节见 `ritz_statistics_issues`。精确求和单独标为 `exact_sum`。`resolved` 仅说明上述统计检查、秩、覆盖和时间漂移检查通过，仍需逐根比较能量与参考值。

在分子示例的 `"evaluation"` 中设置 `"proposal_rules": ["uniform_single"]`，即可单独在评价阶段尝试单激发提议。未指定时，评价沿用顶层提议规则，不叠加恢复训练时构造的提议表。更换提议会保留目标密度，使用前需核对组合后的移动能否遍历整个目标扇区。

物理评价链很少移动时，可以在 `evaluation` 的 `pilot_rows` 旁加入下面的字段，并保持 `guide_jump_prob` 小于 1。

```json
{"independent_proposal": {"max_rows": 200000, "max_centers": 16, "rule_probability": 0.5, "table_probability": 0.5}}
```

每个 rank 保留本地 pilot 和训练末态的所有组态，对出现最频繁的 `max_centers` 个组态加入 Hamiltonian 邻居。填 0 跳过邻居扩展，省略则扩展所有组态。不同组态数超过 `max_rows` 时停止构表。表权重通过 `sampler.fixed_log_measure(space, model, rows)` 计算，与正式 Metropolis 采样共用包含 guide 的未归一化对数密度。未触发 guide 跳转时，以 `rule_probability` 选择独立提议。独立提议以 `table_probability` 从表内抽取，其余从完整扇区抽取。Hastings 比值计入两个来源。

从构表到评价结束，请固定模型、各分量的尺度和权重，并使用同一个 guide 实例。目标变化后需重建 sampler。自定义 guide 要在此期间保持概率分布不变。

`missing_mass_lower_bound_local` 比较本 rank 正式样本去重后的总权重与冻结表的总权重，给出未观测组态概率的下界。正值说明至少遗漏了这么多概率，零值仍需结合前后半段漂移和逐根误差判断。

查看各根误差用 `result.energy_errors`。查看能量和的误差用 `result.energy_sum_error`，它保留根之间的相关性，示例日志中对应 `ritz_sum_se_eh`。有效的 jackknife 会保留 `result.jackknife_energies[block, root]`。精确枚举、缺少必要的分块信息或 jackknife 失败时，这些统计量返回 `None`。

在 `execution="auto"` 下，精确评价可以复用相同冻结测度下重复组态的波函数值和算符作用结果。统计时保留每次观测的权重、链编号与时间。满秩 jackknife 副本批量求解，秩检查失败时逐个求解，保留丢根诊断。

用 `result.sampling_diagnostics["ritz_max_jackknife_variance_share"]` 检查每根的误差是否集中在单个块上。例如 0.8 表示逐块删去观测后，各副本能量相对均值的偏差平方和有 80% 来自同一个块。即使 importance ESS 很高，也应检查对应的链或时间段，保留全部观测。若某根的所有副本能量相同，该根返回 `None`。没有有效副本时整个字段返回 `None`。

比较相近的冻结模型时，复用同一批物理样本，保持原始 `MeasureBatch.log_measure`、链编号、时间编号和分块一致。分别检查两个模型的覆盖和漂移。确认均为满秩且分块一致后，先对逐块删去观测得到的能量作差，再计算差值的标准误。

```python
a = estimate_subspace(H, states=before, sampling=batch)
b = estimate_subspace(H, states=after, sampling=batch)
if a.jackknife_energies is not None and b.jackknife_energies is not None:
    delta = (b.jackknife_energies - a.jackknife_energies).sum(dim=1)
    se = delta.std(unbiased=False) * (len(delta) - 1) ** 0.5
    print((b.energies - a.energies).sum().item(), se.item())
```

这个标准误描述共用测量样本带来的不确定性。不同训练随机种子之间的波动需要单独估计。

冻结末态后，可用 `estimate_nes_matrix(H, states=..., sampling=NESMetropolis(mode="born"))` 配合独立 seed，分块累积 `solve(Phi, H_Phi)` 的 Born 均值。结果保留复特征值和各块矩阵。极端块值采用有界二进制缩放求谱，缩放无法保留矩阵动态范围时会报告数值错误。逐根分块误差按实部排序，近简并时根标签可能交换。`estimate_subspace` 独立检查物理 Gram、Ritz 谱和自旋。Born 训练要求行列式支持集覆盖非零的一阶贡献。可移动节点即使对 Born 能量的贡献为零，仍可能影响 force 和 metric，此时使用 guided sampling。

检查 Born 链的初始化时，冻结模型，让一组链从上次的 walkers 出发，另一组从同一扇区独立起链。设原始批量包含 $B$ 次观测，$d$ 是 `batch.log_measure` 的最大值与最小值之差，$K$ 是目标态数，$D$ 是物理扇区维数。若每条链具有正确的平稳边缘分布，观测到至少这么大跨度的概率上界为 $\min(1,B\binom{D}{K}e^{-d})$。交换 tuple 的行保持行列式模长，因此非零无序 tuple 最多有 $\binom{D}{K}$ 个。这个界允许链之间相关。上界很小提示批次仍在热化，上界为一时无法判断。计算时需固定同一模型，使用精确的 determinant Born 目标，并将重复观测计入 $B$。

### 检查 Born 采样中的单个组态

冻结生成样本时的模型。即使 walker 一直在动，也可能长期停留在 Born 概率极低的区域。可以在判断收敛之前检查这些组态出现了多少次。

```python
import math
from nqs_torch.sampler import born_log_marginal_bound

log_upper = born_log_marginal_bound(model, batch.configurations)
rare = log_upper <= math.log(1e-3) - math.log(H.space.index.dimension)
print(rare.sum().item(), rare.numel())
```

传入基态原始组态 `[B,L]` 或有序 determinant tuple `[B,K,L]`。模型返回 `[B]` 或 `[B,K]` 的 log 振幅。结果形状为 `[B]` 或 `[B,K]`，保留每次重复访问。函数默认每块计算 4096 个不同组态，仅使用本 rank 提供的数据，要求振幅矩阵在这些组态上列满秩。

对于 $K$ 列波函数，每个 tuple 位置的边缘概率等于列空间投影矩阵对应的对角元除以 $K$。仅用已观测的不同组态构造 Gram 矩阵可得到该概率的上界。固定 Born 分布下，若每次观测都具有平稳边缘分布，概率不超过 $10^{-3}/D$ 的组态的预期出现比例至多为 $10^{-3}$，即使观测之间存在相关性。$D$ 取实际扇区维数或已知上界。没有触发这一诊断也可能混合不足。保留所有标记的样本，不对 guided 样本套用该判据。检查历史批次时要恢复抽样当时的权重。

## 自旋适配模型的多空间轨道组扩展（`n_orbital_sets`）

`SpinAdaptedNNBF` 新增 `n_orbital_sets=D` 参数（默认 `1`，保持既有 API、参数/checkpoint 布局与正确前向行为；提交 `197a218` 修复了历史 2×2 余子式转置与负指数 `ldexp` 反向导数缺陷）。全部 $D$ 组空间轨道共享同一固定自旋展开（$R_{\mathrm{spin}}$ 项），对 $(d, r)$ 的求和保留符号、复相位、抵消与节点多项式导数。$D_{\mathrm{orb}}$、$R_{\mathrm{spin}}$ 与 $K$ 彼此独立。

在 NVIDIA V100 和 RTX 4090 D 上，行列式工作区满足内存预算时，实数 FP64 前向会自动合并多个轨道集合的计算。行块规划计入仍在使用的已收集轨道与芯轨道列展开，在保持 backbone 调用次数的前提下，缩小行块可减少行列式调用时才调整。Ansatz 和 sampler 的用法相同。

固定 $M_S$ 不等于固定总自旋 $S$：普通 `Transformer` 或依赖自旋占据的神经乘子一般混合不同自旋扇区；精确 Fourier `SpinAdaptedNNBF` 构造上保持精确 $S^2$（$r_S = \|(\hat{S}^2 - S(S+1))\psi\|/\|\psi\| \approx 0$）。

通过 `spin_tree=Couple(Spin(left), Spin(right), two_s)` 显式选择固定自旋函数。对一叶或两叶对称树，`decomposition="real_interpolation"` 用有界节点构造实值乘积因子，并验证加权 FP64 重建。空间轨道仍可为复数，Fourier 保持默认并支持一般树。该分解独立实现了 [SA-NNBF 论文](https://arxiv.org/abs/2611.22735v1) 所述的实值插值。

## 分子验证与分阶段训练

运行冻结积分 H₄ 分子示例（`SpinAdaptedNNBF` $D=2$、PySCF FCI 参考、$\langle S^2\rangle$、跃迁偶极矩以及跨阶段保存/恢复）：

```bash
python tools/validation/molecular_excited_states.py --two-s 0 --n-roots 2
python tools/validation/molecular_excited_states.py --two-s 2 --n-roots 2
python tools/validation/molecular_excited_states.py --mc --n-steps 40 --stop-at 20 --output h4_stage.chk
python tools/validation/molecular_excited_states.py --mc --n-steps 40 --resume h4_stage.chk --output h4_final.chk
```

[冻结积分 NES 示例](../../tools/nes_sa_nnbf.py) 读取 JSON 配置，使用独立随机流评估 Born 矩阵和物理 Ritz 能量。准备采用电子约定的 NPZ，提供 `h1e`、`g2e` 和标量 `ecore`。输入 manifest 记录 NPZ 的 SHA-256、电子扇区、自旋树与模型大小。训练配置固定 seed、阶段、action、sampler、solver 与评价工作量，分别记录 tuple 和物理行数。通过 `proposal_rules`（`single`、`uniform_single`、`spin_exchange`、`uniform`、`global`、`hamiltonian`）和 `proposal_probabilities` 指定提议混合，日志记录初始训练参数的哈希以核对配对运行。

对拍 PyNQS 的 SA-NNBF 时，在 manifest 的 `ansatz` 中设置 `"backbone": "spatial_mlp"`。每个态将电子或空穴占据数变换为 `2 * (n - 1)`，经过实数 SiLU MLP，用线性输出生成全部空间轨道集合。示例按 `seed + root` 在 CPU 上初始化 FP64 线性层，再将各态移到计算设备。跨库比较时要对齐电子或空穴表示、自旋树、隐藏层宽度、轨道集合数和初始权重。固定自旋函数允许相差一个整体相位。旧 manifest 省略 `backbone` 时仍使用 embedding 模型。

使用 `--monitor-updates` 比较 checkpoint 边界的参数哈希，并逐步记录两个 L2 范数。使用默认的原子更新时，也可直接调用 `engine.step(monitor_update=True)`。返回的 `diagnostics` 中，`direction_norm` 衡量 optimizer hook 执行前的更新方向，`displacement_norm` 衡量可训练参数的实际变化。例如，MinSR 方向范数从峰值回落后，AdamW 的动量仍可能推动参数继续移动。监测复用回滚快照，仅在开启时增加归约计算。

`no_parameter_progress` 表示所记录区间两端的参数逐位相同。训练会继续，可通过独立的 Ritz 评价区分停滞与收敛。

在示例配置中显式设置 `max_sgd_displacement` 可启用 `nqs_torch.optimizer.BoundedSGD`。它在自然梯度求解后对各参数组乘以学习率得到的 SGD 位移统一限幅，保留更新方向。上限和触发次数随 SGD 参数组写入 checkpoint，日志记录参数舍入前的原始和限幅位移范数。

长训练可将以下字段合入 `tools/nes_sa_nnbf.py` 的 JSON 配置。此例每步使用 256 个 tuple，第 3000 步后学习率按等比递减。checkpoint 保存 AdamW 的一阶矩和二阶矩。

```json
{
  "adamw": {"betas": [0.9, 0.999], "eps": 2e-8, "weight_decay": 0.01},
  "coalesce_tuples": true,
  "stages": [
    {"until": 3000, "n_tuples": 256, "diag_shift": 0.001, "learning_rate": 0.001},
    {"until": 4000, "n_tuples": 256, "diag_shift": 0.001, "learning_rate": 0.001, "final_learning_rate": 0.0001}
  ]
}
```

这里用 `eps=2e-8` 是为了对照每一步 MinSR 方向都相差两倍的情形。若初始矩为零且其余设置一致，将 `eps` 同比例缩放即可保持 AdamW 更新一致。

若要保持每条链的观测次数并增加独立轨迹，同时增加每个 rank 的 `sampler.n_chains` 和全局 `n_tuples`。单卡下，64 条链采 256 个元组与 256 条链采 1024 个元组，每条链都保留 4 次观测。只增加 `n_tuples` 会延长原有轨迹。若链几乎不移动，应先检查混合情况。

每个阶段可单独设置 `n_chains`、`sweep_size`、`n_rethermalize` 和 `action_method`。省略的字段沿用顶层 sampler 和 action 配置，重启后也一样。增加 `n_chains` 时，示例按原顺序循环复制各 rank 现有的 tuple，减少时保留前面的 tuple。副本共享起点。可用 `warmup_sweeps` 在阶段切换时额外热化一次，并检查后续混合情况。在阶段内重启时，程序直接恢复保存的链。

在 Born 训练的第二阶段或后续阶段中加入同样的 `independent_proposal` 字段，即可从上一阶段所有 rank 的 walkers 构建冻结提议表。训练用 `IndependentRule.from_model` 计算 determinant 的单行边缘分布，优化器、随机流和 walkers 连续保留。在该阶段重启时，请将 `proposal-<step>.chk` 和 `state.chk` 一起保留，程序会用阶段起点重建提议表并校验哈希。省略该字段的阶段恢复本次训练的原始规则。训练和物理评价分别开启。

阶段日志会把已存 walker 的不同组态数 `source_distinct_rows` 与相同 tuple 数 `source_tuples` 下的表内独立抽样预期 `table_iid_expected_rows` 放在一起。也可以对 `from_model` 构造的提案调用 `rule.expected_distinct_rows(n_tuples)`。若表内各行被一个 tuple 包含的概率为 $l_i$，独立抽取 $n$ 个 tuple 后的不同组态数期望为 $\sum_i[1-(1-l_i)^n]$。波函数本身高度集中时，即使独立抽样也可能只得到很少的组态。这个预期未计入表外分布，接近预期不能证明链已平衡或能量准确。

如果表内提案经常抽到 tuple 中已有的行，可在训练阶段的 `independent_proposal` 内设置 `"retry_occupied": true`。Born NES 从最多四次独立抽取中选第一个未占用的行，四次都重复则留在原位。每次只评价一个候选，保留覆盖整个 sector 的分支。设已占用行的表内总概率为 $c$，未占用行的表内提案概率会乘以 $1+c+c^2+c^3$。Hastings 比分别使用更新前后 tuple 的占用概率。此选项默认关闭。重抽会增加查表开销，更多链发生移动时训练波动也可能增大，采用前请核对独立能量评价。

连续几个阶段都设置这个字段，程序就会在每个阶段开始时重新构表。随着波函数变化，旧表可能越来越难提议出有效组态。检查链移动情况时，还要看不同无序 tuple 数和独立评价结果。

排查弱项抽样噪声时，可以在最后一个阶段设置 `"action_method": "exact"`，保持采样配置不变。此时每个抽到的物理组态都计算全部 Hamiltonian 连接，仍有 tuple 抽样误差。单独排查链混合时，可设置 `"proposal_rules": ["uniform_single"]` 和 `"proposal_probabilities": [1.0]`，将 Born sampler 的 `guide_jump_prob` 设为零，保持 action 不变。

从此示例的 checkpoint 续跑时，使用原来的输入 manifest 和运行配置。

```bash
python tools/nes_sa_nnbf.py --config run.json --output results --device cpu
torchrun --standalone --nproc-per-node=2 tools/nes_sa_nnbf.py --config run.json --output multi --device cuda
```

MinSR 的独立上限放不下设计矩阵时，可用 `MinSR(memory_budget_bytes="auto")` 配合显式 `MemoryPolicy`。示例在已提交的 step 后保存，支持用 `--stop-at` 分段执行，再以同一配置、输出目录和 rank 数传入 `--resume` 续算。

新训练的 `initialize_from` 默认只加载权重。Born NES 可以用下列配置导入已核验的 tuple 坐标，按当前模型重新计算概率并热化。优化器和随机流仍从头开始。只有 `--resume` 会恢复整套训练状态。

```json
{
  "proposal_rules": ["uniform_single"],
  "initialize_from": {
    "path": "previous/state.chk",
    "sha256": "<SHA-256 of previous/state.chk>",
    "use_checkpoint_walkers": true,
    "independent_proposal": {
      "max_rows": 2000000,
      "table_probability": 0.5,
      "rule_probability": 0.5
    }
  }
}
```

只导入坐标时可省略 `independent_proposal`。启用时用源组态和 Hamiltonian 邻居构表，去重行数超过 `max_rows` 会停止。`rule_probability` 是选择独立 MH 转移的概率，默认 1，其余使用顶层提议规则。`table_probability` 控制独立转移中从表内抽取的概率。恢复时仍需原始文件来重建并校验提议表。表外组态若提议概率很低，链仍可能滞留。先在相同冻结模型上核对不同起点的覆盖。

如需使用固定的预采样组态集，在 `independent_proposal` 中加入 `"support": {"path": "rows.npy", "sha256": "<文件哈希>"}`。路径相对于配置文件。用单个 NumPy 数组保存不重复、符合扇区约束的 `int64[N,L]` 组态，不保存权重。关闭 `use_checkpoint_walkers` 时，源 checkpoint 只需提供模型状态。示例会校验两个文件，用源模型计算提议概率。采样器按当前模型重算目标概率，仍可访问整个扇区。恢复时请保留两个原始文件。

使用 `step(diagnostics=True)` 时，可对照查看 `n_static_replica_slots_local` 与 `n_replica_slots_with_multiple_draws_local`。每条链的有序 tuple 中，每个位置分别计数。即使整条链在动，个别位置也可能一直保持原样。统计只使用正权重观测，排除仅观测一次的链。各 rank 的计数反映移动情况，不能证明采样已平衡。

## Checkpoint、分阶段调度、硬件资格与论文复现边界

包含 NES 链的 v1 checkpoint 仍可通过 `load_model_state` 读取权重。v2 的振幅缩放合同已变更，从旧权重起步时请重新初始化并预热采样链。

- `save_checkpoint` / `load_checkpoint` 支持版本化原子 HDF5 格式（`nqs-torch-excited` v2），保存模型权重、子模块语义身份（如 `MLPPhase`）、参数共享映射、冻结参考态指纹、优化器状态、求解器/采样/guide 配置（含 `n_samples`、`anchor_probe_batches`、`anchor_probe_size`）、事务选项（`atomic_step`、`max_retries`）、`AdaptiveBetaSchedule` 状态、`MeasureSamplerState` / `TupleSamplerState`、`iteration` / `next_iteration` 及各 rank 的 CPU/CUDA/sampler/estimator 随机流。
- **分阶段 `N / lr / diag_shift` 续算与显式链预热**：checkpoint 保存已完成 `iteration` 步后实际应用的配置（`next_iteration == iteration`）。恢复时先通过 `load_checkpoint_metadata(path)` 读取保存阶段的 `diag_shift`/`n_samples` 构造匹配的 `MinSR`，再调用严格校验身份的 `load_checkpoint(engine, path, fingerprint=...)`；后者在修改任何活跃状态前先按待恢复的 `n_samples` 完成内存预检（预算不足时抛出 `MemoryError` 且保持模型、优化器、RNG 与链零污染）。跨阶段切换冻结 `MinSR` 请使用 `dataclasses.replace`；持续链在阶段边界需要额外混合时，调用显式 `state.warmup_chains(n_sweeps)`（或 `state.reset(chains=True)` 重置冷链），仅修改 `n_discard` 不会对已有持续链重新热化。
- **已验证硬件**：本地 Slurm CPU 与自有 1–2× NVIDIA RTX 4090 D（`float64`/`complex128`，CUDA 12.6，PyTorch 2.12.1+cu126）。保留 SM70（Volta V100）可移植路径，但本轮未运行 Volta 硬件资格验证。
- **从头 MC 训练与冻结快照分离**：从头 MC 训练使用独立随机初始化并记录初态哈希，不读取 FullSum 预训练参数冒充从头 MC；任何 FullSum 预训练快照均单独标注 `fullsum_pretrain_frozen_snapshot`。
- **基准标签**：严格区分 `unit_oracle`、`same_hamiltonian`、`adapted_protocol`、`short_prefix` 与 `paper_protocol_pending`，公开 arXiv:2611.22735v1 缺失的 SI 项绝不猜测或误标 `paper_reproduction`。对于 Fe₂S₂（`CAS(30e,20o)`、$2M_S=0$、`ECORE=0.0`），公开 Li–Chan FCIDUMP 提供单重态基态 DMRG 参考值（`-116.6056091 Eh`，不含核能量偏置），而 $S_0$–$S_2$ 多态论文精确复现仍保持 `paper_protocol_pending`。
