# 神经波算符（NWO）

[English](../nwo.md) · [技术文档](README.md) · [激发态与多态 VMC](excited_states.md)

**神经波算符（Neural Wave Operator, NWO）**将自旋完备的 Löwdin 参考空间 $T$ 与独立学习的神经网络外空间响应 $z_i = a_i Q \psi_{\theta_i}$（$Q = I - T T^\dagger$）相结合，用于在同一对称与总自旋扇区内同时求解多个低能本征态。

## 数学与算法合同

在目标 $(N, S, M_S = S)$ 扇区内，由完整空间占据图样张成正交归一参考基 $T$（$T^\dagger T = I_p$），精确构造 $A = T^\dagger H T$、稀疏表 $HT$ 与 $B = QHT = HT - TA$。

对目标根 $i = 0, \dots, m - 1$，给定参考系数 $u_i$、移位 $\sigma_i = \vartheta_i - s$ 及源项 $r_i = B u_i$，每个响应头独立最小化带源半 Hylleraas 泛函：

$$
\mathcal{L}_i(z_i) = \frac{1}{2}\langle z_i | (Q H Q - \sigma_i I_Q) | z_i \rangle + \operatorname{Re}\langle z_i | r_i \rangle.
$$

- **严格凸性边界**：仅当 $\sigma_i < \lambda_{\min}(Q H Q|_Q)$ 时自由振幅泛函存在唯一极小解；外空间谱底未知时标记为 `empirical_only`，并通过强源外空间自旋完备图样上的确定性负曲率探针保护。
- **未中心化振幅 MinSR**：仅在中心组态上构造加权、未中心化的实化设计矩阵 $X = \mathcal{R}(\sqrt{w}\,J_Q)$ 与残差 $y = \mathcal{R}(\sqrt{w}\,d^{\mathrm{raw}})$（参考行置零），保留振幅节点处的多项式导数且不计算邻居 Jacobian。
- **物理读出与源刷新**：在扩展空间 $V = [T, Z]$ 中对包含参考行和节点在内的全体行评估物理能量与归一化本征残差 $\|(H - E_i) X_i\| / \|X_i\|$；可选的周期源刷新保持 $T$ 不变，按 $R' = B U'$、$\sigma'_i = \lambda_i - s$ 更新冻结源块。

## 快速上手

完整单文件示例见 [nwo_sa_nnbf.py](../../examples/nwo_sa_nnbf.py)：

```python
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import NWOReference, estimate_nwo
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

ref = NWOReference.from_patterns(H, patterns, two_s=0)
block = ref.initial(n_roots=2, downshift=0.0)
state = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
vmc = ExcitedVMC(
    H,
    state=state,
    objective=NWO(block=block, log_scales=ell, columns=(0, 1)),
    optimizer=torch.optim.SGD(family.parameters(), lr=0.2),
    preconditioner=MinSR(diag_shift=1e-3),
)
vmc.run(20)
result = estimate_nwo(H, reference=ref, states=family, log_scales=ell, n_roots=2)
```

## 当前支持范围

- 单进程单设备 `float64`/`complex128`，要求 `action_method="exact"` 与 `action_threshold=0.0`。
- 支持 `ExactSum`、`StratifiedMeasure` 及显式标记的固定面板（要求 `weights=None`、`counts=None`）。
- 逐头独立求解要求各头参数严格不共享，检测到共享存储时显式拒绝。
- 独立 A/B 面板读数（`readout_nwo_ab_panels`）分离选系数（A）与物理评估（B），提供分流留一法误差棒及同样本原始非厄米 $K$ 诊断。

## Phase 1 双层随机扩展

面向无法枚举全扇区与精确全邻居收缩的更大活性空间，Phase 1 在完整保留 Phase 0 精确路径与旧 A/B 接口的基础上新增以下非枚举组件：

- **冻结图样平均解析锚点（`NWOAnalyticAnchor`、`pattern_mean_diagonal`）**：利用闭式空间占据图样对角平均 $\bar D_\omega$，仅在初始 $v=0$ 源的非零外空间支撑上构造 $Z_i^0(x) = -R_{0i}(x)/(\bar D_{\omega(x)}-\sigma_{0i})$。分母不安全时直接报错（禁止取绝对值掩盖）。总外空间响应为 $Z = Z^0 + F$，参数导数仅作用于 $F$。
- **Q 投影包装器（`QProjectedFamily`）**：在 `amplitude(...)` 中将 core 行置为精确零、在 `forward(...)` 中置为实部 $-\infty$ 与零相位，使 `apply_operator` 与 `apply_operator_pair` 严格作用于 $Q$ 且不复制参数。
- **非枚举激发阶数中心 MC（`ExcitationRankMeasure`）**：按激发阶数 $d \ge 2$ 进行有放回 Hansen–Hurwitz 分层抽样，在 $d \in \{2, 3\}$ 使用混合提议 $q_d(x) = \alpha / N_d + (1-\alpha) a(x)/\sum a$，对每条样本计算精确总混合概率，不构造任何 $O(D)$ 数组。
- **稀疏锚点行作用（`anchor_action_on_rows`）与半随机弱边**：按需在抽中 bra 行上二分查找 `anchor_keys` 精确收缩 $\sum_y H_{xy} Z^0(y)$，网络部分复用 `apply_operator(..., method="semistochastic", threshold=..., n_draws=...)`。
- **A1/A2 实 Schur 选态与无偏 A/B/C 审计（`select_nwo_a1_a2`、`audit_nwo_abc`）**：求解单侧白化问题 $F = U^\dagger K_{A1} U$，对每个完整簇独立重排到实 Schur 左上角（拒绝跨边界共轭对与掉秩），在独立 A2 面板定簇内实规范，B 端定比值能量，C 端利用 `apply_operator_pair` 抽取两套条件独立弱边计算保留符号的无偏交叉残差二次矩与 Bonferroni 单侧上界。

完整单文件 H₂O 示例（支持 `W9`、`W12`、`W23`）见 [nwo_h2o_phase1.py](../../examples/nwo_h2o_phase1.py)。

## Phase 2 预条件优化、多参考分层采样与缓存加速

Phase 2 在保持 Phase 0 与 Phase 1 全部接口向后兼容的前提下，新增以下通用能力：

- **块 Jacobi 预条件振幅 MinSR（`nwo_block_jacobi_metric_and_pullback`、`build_nwo_preconditioned_design_and_target`、`unpreconditioned_tangent_change`）**：对 $Y = Z V$ 构造逐头对角度量 $M_a(x) = \sum_i |V_{ai}|^2 (\bar D_{\omega(x)} - \sigma_i)$ 与拉回残差 $G = R V^\dagger$，支持外空间重复中心行的代数精确合并（`deduplicate_centers=True`，保持法方程完全一致），并无需额外自动求导即可恢复未预条件物理切向步长 $\|\sqrt{w}(Jd)V\|_F$ 用于物理截步。
- **自洽 `UV` 源刷新（`match_refreshed_uv`、`NWOBlock.V`）**：按匈牙利最大重叠与相位对齐将刷新后的 $[C_P, C_Z]$ 与上轮参考块匹配，对病态混合矩阵 $V$ 显式拒收，且不旋转网络参数。
- **多参考全支撑四分量混合采样（`ExcitationRankMeasure`、`LaggedResidualTable`）**：支持 `rank_start=0` 与 `zero_core_in_random_ranks=True`（随机层命中 core 行直接置零而不拒收重抽，确定性 core 仅加入一次），混合均匀保底、冻结锚点、当前源与仅在提交后更新的有界版本化滞后残差表。
- **有界锚点缓存与双副本融合作用（`AnchorActionCache`、`apply_operator_pair(..., generator2=...)`）**：对精确 $(H Z^0)(x)$ 提供按激发阶数距离剪枝（$|d(x)-d(y)| > 2 \Rightarrow 0$）的确定性缓存；`audit_nwo_abc` 支持批量面板推理与 `compute_c_screen`（$U_C$ 上界）；并提供面向原生 NES 等无参考基线的无遮罩物理残差审计入口 `audit_unmasked_states_abc`。
- **流式参考空间建表**：`NWOReference.from_patterns` 在分块扫描 `OneHop` 时增量归并，控制大核心（如 Fe₂S₂ 252 个 core 行、42 个 CSF）的主机内存峰值。

完整 Phase 2 单文件示例见 [nwo_phase2.py](../../examples/nwo_phase2.py)。

## Phase 3 外列分离读出与 SDS 收缩

Phase 3 将物理读出与训练参数化解耦，并引入受 SDS 启发的一次内部回代收缩（`src/nqs_torch/estimator/_nwo_sds.py`）：

- **外列分离与受保护保秩变换（`eval_split_panel_vy`、`collect_split_panel_moments`、`build_protected_external_transform`）**：每张面板仅求值一次原始 $V = [T, Z^0, F]$ 与 $H V = [HT, HZ^0, HF]$，不再过早合并 $Z^0 + F$。外空间正交化严格先保留 $Z^0$，再通过 Schur 补筛选 $F$ 的独立方向，防止噪声网络列破坏解析锚点。
- **SDS 一次内部回代（`build_sds_basis_map`、`decompose_p_residual`）**：在独立构基面板 $M$ 上由 $[\Phi, Z^0, F]$ 初步解经一次能量依赖内部回代构造次级静态块 $\Theta = T U_s Q_\theta$（对次级能隙不足显式返回 `sds_unresolved`），将缩减系数映回原始 $(p + 2m)$ 坐标，并将精确 $P$ 空间残差分解为主空间（$\Phi$）、次级块（$\Theta$）与被省略块（$P_s \setminus \Theta$）。
- **锚点 Galerkin 训练目标（`solve_anchor_galerkin`、`anchor_exact_gram_and_b_overlap`）**：以 $Y_{\mathrm{tr}} = Z^0 a + F$（单位锚点或逐根 Galerkin 解）训练，物理系数 $(A_z, W)$ 不进入自动求导；源刷新配以分裂半组投影曲率检查（`check_projected_curvature`）和基于 $U$ 的匈牙利根追踪（`track_roots_by_u`）。
- **统一分块 A/B/C 盲审（`audit_nwo_split_abc`、`subspace_overlap_cos2`）**：严格隔离 $M / M'$、$A_1 / A_1'$、$A_2$（规范与留出度量 $S_v$）、$B$（比值能量与留一法误差棒）及双副本 $C$（保留符号的交叉残差、单组占比与删组稳定性诊断），并在同一批原始面板上同步对照 `anchor`、`rigid`、`full`、`preliminary` 与 `sds` 五种读出。

完整 Phase 3 单文件示例见 [nwo_phase3.py](../../examples/nwo_phase3.py)。
