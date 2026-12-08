# 激发态与多态 VMC

[English](../excited_states.md) · [技术文档](README.md) · [示例脚本](../../examples/excited_states.py)

`nqs.torch` 提供了一套可由用户自由组合的通用激发态与多态 VMC 求解层，面向静态电子结构与格点 Hamiltonian，两条优化路线共享同一套方法中立的基础设施：

- **路线 A（`OverlapPenalty` / `SubspaceProjectorPenalty`）**：针对不可变、存储隔离的冻结低态进行重叠惩罚与顺序 deflation。
- **路线 B（`NES`）**：Natural Excited States 联合子空间优化，最小化能量和 $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$（或按态平均 $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$，并同步缩放 force 与 metric）。

两条路线共用波函数集合（`StateCollection`、`SharedBackboneStates`）、节点安全多列算符作用（`apply_operator`）、显式测度采样器（`ExactSum`、`GuidedMixture`、`NESMetropolis`）、冻结独立子空间 Ritz 与跃迁估计（`estimate_subspace`、`SpinSquaredOperator`、`OneBodyOperator`）、自然梯度求解器（`SR`、`MinSR`、`MatrixFreeSR`）、显存规划（`MemoryPolicy`）以及原子 HDF5 续算（`save_checkpoint` / `load_checkpoint`）。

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
- 在离散 Hilbert 空间中，整体行列式节点 $\Omega(X) = \det\Phi(X) = 0$ 处的导数不能直接忽略。默认 `NESMetropolis(mode="guided")` 对带全支持 guide $r(x)$（默认 `H.space.constrained_proposal`）的测度 $u(X) = |\Omega(X)|^2 + \varepsilon \prod_{i=1}^K r(x_i)$ 抽样，用无 jitter、无伪逆的精确余子式公式 $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia} \operatorname{cof}_{ia}(\Phi) B_{ia}$ 及多项式导数 `node_safe_det` 计算梯度与 metric。
- 纯行列式 Born 路径（`mode="born"`）仅适用于满足非节点支持条件的情形；遇到奇异 $\Phi$ 时抛出 `NumericalValueError`，不会静默修改目标。

### 路线 A：顺序 Overlap Penalty 与冻结低态

给定冻结低态 $\phi_0, \ldots, \phi_{k-1}$ 与能量量纲罚项系数 $\beta_j > 0$，`OverlapPenalty` 优化

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k} \beta_j \frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

在同一冻结公共测度 $q(x) = u(x)/Z_u$ 下，记 $f = \psi/\sqrt{u}$、$f_j = \phi_j/\sqrt{u}$、$h = (\hat{H}\psi)/\sqrt{u}$、$s_j = \langle f_j^* f \rangle_q$、$p_j = |s_j|^2/(N_j N)$ 及保留虚部的复均值 $E_c = \langle f^* h \rangle_q / N$，复幅值源项与实坐标梯度为：

$$v(x) = \frac{h(x) - E_c f(x)}{N} + \sum_j \beta_j \left[\frac{s_j f_j(x)}{N_j N} - \frac{p_j f(x)}{N}\right], \qquad g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q.$$

- `state.freeze(index=0)` 生成完全不可变、与活跃模型存储隔离的 `FrozenState`（完整深拷贝参数、buffer、共享主干、自旋展开与 TN 张量），后续根训练绝不会修改旧根。
- `SubspaceProjectorPenalty` 提供对参考态基变换不变的子空间投影罚项 $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1} \Phi_{\mathrm{low}}^\dagger$，显式检查参考 Gram 秩，不与 `OverlapPenalty(mode="state_sum")` 静默互换。
- `AdaptiveBetaSchedule` 为显式可选的窗口自适应调度器，可写入 checkpoint，不会因单批噪声随意修改 $\beta$。

### 路线 B：Natural Excited States（NES）

- **FullSum（`ExactSum`）** 仅枚举物理基 $\mathcal{D}$（构造 $\mathcal{D}\times K$ 幅值，绝不枚举 $\mathcal{D}^K$ tuple），计算 $S = \Psi^\dagger \Psi$ 与 $H_{\mathrm{sub}} = \Psi^\dagger (H\Psi)$，并通过 $P_{\mathrm{sub}} v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ 构造联合切空间 $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$（不构造 $\mathcal{D}\times\mathcal{D}$ 投影矩阵）。
- **Monte Carlo（`NESMetropolis`）** 使用显式 `[B, K, L]` `TupleBatch`。逐态独立的自回归抽样 $\prod_i |\psi_i(x_i)|^2$ **不是** NES Born 分布，甚至会在 $\det\Phi \ne 0$ 处遗漏支持集（如 $\Phi = \begin{pmatrix}0&1\\1&0\end{pmatrix}$）。针对自回归模型，`NESMetropolis(mode="ar_mh")` 使用全支持混合提议 $r_{\mathrm{mix}}(x) = \sum_a \alpha_a p_a(x) + \alpha_g r(x)$ 并做精确 Metropolis–Hastings 校正；`mode="importance"` 显式记录提议密度与 ESS 诊断。
- `NES(energy_reduction="sum")`（默认）与 `NES(energy_reduction="mean")` 同步缩放目标、force 与联合 metric，保持与正则化尺度的约定一致。

### 自然梯度求解器（`SR`、`MinSR`、`MatrixFreeSR`）

`ExcitedVMC` 通过 `solve_natural_gradient` 显式传递 `(force, tangent, target)`，直接复用已有的 `QGT.from_design(X, parallel=parallel, complex_rows=False)` 与 `MinSR.solve_target(qgt, y, euclidean=True)`（包括行分片通信计算重叠、块检查 CG、预条件与隐式对偶回退），满足 $X^\top X = G$ 与 $X^\top y = g$，绝不回退到单态能量协方差 RHS，确保罚项与跨态耦合完整进入求解器。

### 独立冻结评估、Ritz 求根与跃迁矩阵元

训练结束后使用 `estimate_subspace(H, states=..., sampling=...)` 在冻结参数和独立随机流上计算最终物理结果：

- 在同一公共测度与列平衡尺度下全局归约 $\widetilde{S}_{ab}$、$\widetilde{H}_{ab}$ 与 $\widetilde{O}_{ab}$，公共未知比例 $Z_u$ 精确消去。
- 通过 Hermitian 白化求解广义特征值问题 $W^\dagger \widetilde{H} W V = V \operatorname{diag}(E)$，$C = W V$ 满足 $C^\dagger \widetilde{S} C = I$；显式报告反 Hermitian 分量、Gram 谱、有效秩与秩不足标志，绝不对负 Gram 特征值做 `abs` 或 `clamp`。
- 非 Hermitian 直接矩阵 $\widetilde{S}^{-1}\widetilde{H}$ 的特征值保留完整复数诊断，不做静默 `.real` 截断。
- 任意跃迁算符通过 $O^{\mathrm{Ritz}} = C^\dagger \widetilde{O} C$ 变换（内置 `SpinSquaredOperator` 与 `OneBodyOperator`），简并子空间通过 `subspace_principal_angles` 检验。

## 自旋适配模型的多空间轨道组扩展（`n_orbital_sets`）

`SpinAdaptedNNBF` 新增 `n_orbital_sets=D` 参数（默认 `1`，完全兼容既有行为与 checkpoint）。全部 $D$ 组空间轨道共享同一固定自旋展开（$R_{\mathrm{spin}}$ 项），对 $(d, r)$ 的求和保留符号、复相位、抵消与节点多项式导数。单态轨道组数 $D_{\mathrm{orb}}$、自旋展开秩 $R_{\mathrm{spin}}$ 与 NES 根数 $K$ 彼此独立。

固定 $M_S$ 不等于固定总自旋 $S$：普通 `Transformer` 或依赖自旋占据的神经乘子一般混合不同自旋扇区；精确 Fourier `SpinAdaptedNNBF` 构造上保持精确 $S^2$（$r_S = \|(\hat{S}^2 - S(S+1))\psi\|/\|\psi\| \approx 0$）。Projected-CP 为受控近似，其 `spin_loss` 与实测波函数 $\langle S^2\rangle$、$\operatorname{Var}(S^2)$ 分别报告。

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

## Checkpoint、显存预算与论文复现边界

- `save_checkpoint` / `load_checkpoint` 支持版本化原子 HDF5 格式（`nqs-torch-excited` v1），保存模型权重、参数共享映射、冻结参考态指纹、优化器状态、求解器与采样配置、`AdaptiveBetaSchedule` 状态、`MeasureSamplerState` / `TupleSamplerState` 及各 rank 的 CPU/CUDA/sampler/estimator 随机流。
- `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` 按底层存储去重统计全部候选态、冻结低态、优化器、TN 计划与同时存活的 `[B, K, K]` 矩阵工作区，预算不足时提前缩块或抛出 `MemoryError`。
- 针对 arXiv:2611.22735v1 中的大体系（O₂ 6-31G 16e/18o 与 Fe₂S₂ 30e/20o），由于公开 arXiv v1 未附 SI（缺少精确 O₂ 几何、轨道排序、训练超参数与多根 FCI/DMRG 参考值），基准清单严格区分 `unit_oracle`、`same_hamiltonian`、`adapted_protocol`、`short_prefix` 与 `paper_protocol_pending`，不以猜测值冒充完整论文复现。
