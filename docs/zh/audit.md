# 独立科学审计（`vmc.audit`）

[English](../audit.md) · [技术文档](README.md) · [可运行示例](../../examples/ar_marginal_nes.py)

训练日志记录的是更新前参数在相关优化批次上的估计值。在 [VMC](vmc.md) 或 [ExcitedVMC](excited_states.md) 任一已提交参数更新后，可在所有进程上调用 `vmc.audit(...)`，在全新、隔离的物理样本上对**当前**参数进行统一科学认证——完全不改动训练链、梯度、优化器动量或训练随机数流：

```python
from nqs_torch.sampler import GuidedMixture

report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
)
print("Values (根能量 + 能隙):", report.values)
print("95% 联合置信半宽:      ", report.half_widths)
print("自旋纯度 <S²>:         ", report.estimate.spin_squared)
print("诊断告警:              ", report.issues)
```

在驱动外部可直接调用 `nqs_torch.estimator.audit_subspace(H, states=model, ...)`，支持单个模块、模块序列或 `StateCollection`（分布式调用时所有 rank 需传入一致的 `parallel` 组、抽样配置、全局 `n_samples`、`seed` 与同名观测量；默认使用全新 `GuidedMixture` 抽取全局 2,048 行）。

## 解读 `AuditReport`

| 字段 | 科学含义 |
| --- | --- |
| `values`、`gaps` | 按能量升序排列的 Ritz 本征能量及全部成对激发能隙（单位与 Hamiltonian 一致；三态依次为 $E_0, E_1, E_2, E_1{-}E_0, E_2{-}E_0, E_2{-}E_1$，`gaps` 对应后三项）。 |
| `root_covariance`、`half_widths` | 各根能量的分块留一 jackknife 协方差（每份留一副本同时重解谱与全部能隙），以及覆盖全部根与能隙的 Bonferroni 校正双侧 Student 联合置信区间半宽（默认 95% 联合置信水平）。 |
| `estimate` | 完整物理 `SubspaceEstimate`，包含能量、能量方差、`spin_squared`（`measure_spin=True` 时）、自定义 `observables` 以及 `sampling_diagnostics`（重要性权重、满秩稳定性、单块方差占比）。 |
| `mixing`、`issues` | 按根统计的实部能量影响函数有效样本量与分裂 $\hat{R}$。静止链、历史不足或分裂 $\hat{R} > \text{max\_r\_hat}$（默认 `1.05`）均记入 `issues` 并阻止误判达标。 |
| `gap_mixing` | 在同一批行上先将两根的影响函数作差，再按 `gaps` 顺序计算有效样本数和分裂 R̂。能隙混合不良也会阻止认证。 |
| `max_chain_shift`、`influential_chain_ids` | 依次留出单条链，报告 `values` 每一项的最大绝对位移（与 Hamiltonian 同单位）及对应原始链号。没有有效的逐链副本时为 `None`。此诊断保留全部原始样本。 |
| `within_tolerance` | 传入升序 `reference_energies` 与同单位 `tolerance` 后的三值裁决（`True` / `False` / `None`）：诊断有效且每项 $|e_i| + h_i \le \text{tol}$ 时为 `True`；任一项 $|e_i| - h_i > \text{tol}$ 时为 `False`；未分辨或诊断失效时为 `None`。 |
| `tracking` | 传入 `reference_states` 在同一批物理行上评估时，`tracking.assignment` 按最大总重叠模方匹配参照根与当前根，`tracking.cluster_cosines` 报告近简并簇的主角余弦子空间重叠。 |

## 参考能量认证、根身份追踪与原始观测保留

```python
# 相对升序参考能量认证（严禁将参考值用于训练调参），并与历史冻结快照做根身份追踪：
report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
    reference_energies=[-1.13728, -0.53109],
    tolerance=1.6e-3,
    reference_states=previous_frozen_family,
    retain_observations=True,
)
print(report.within_tolerance, report.tracking.assignment, report.tracking.cluster_cosines)
```

- **可枚举小扇区（`ExactSum`）。** 传入 `sampling=ExactSum()`（省略 `n_samples`）可在精确算符作用下获得零抽样半宽的精确认证（若在枚举物理行上启用随机弱边，仍需重复抽样估计弱边方差）。
- **保留原始物理观测（`retain_observations=True`）。** 在 `report.estimate.observations` 中保留当前 rank 的局域样本、积分权重、缩放振幅与算符作用（抽弱边时含独立第二副本作用），便于离线复核或跨快照配对比较。

## 子空间密度与外部参考态

下例适用于可枚举的四轨道体系和至少两根的子空间。轨道组由实际轨道定义，需独立说明其与原子中心的对应关系。

```python
from nqs_torch.estimator import SpinCorrelationOperator, SpinSquaredOperator, reference_overlap
from nqs_torch.sampler import ExactSum

A, B = [0, 1], [2, 3]
report = vmc.audit(
    sampling=ExactSum(),
    seed=41,
    measure_spin=True,
    measure_one_rdm=True,
    retain_observations=True,
    observables={
        "A2": SpinSquaredOperator(H.space, orbitals=A),
        "AB": SpinCorrelationOperator(H.space, A, B),
    },
)
est = report.estimate
print(est.observables["A2"], est.observables["AB"])
print(est.one_rdm.natural_occupations)
print(est.one_rdm.transitions[0, 1])
```
`one_rdm.transitions[i,j,s,p,q]` 按电子表象返回 $\langle i|c^\dagger_{qs} c_{ps}|j\rangle$，依次为 α、β。对角根块见 `spin_resolved`，自旋求和见 `spatial`。逐根对自旋求和的厄米部分对角化，按占据数降序给出自然轨道列向量，保留原始跃迁块和统计噪声。只测一个矩阵时可用 `OneBodyOperator(H.space, matrix, spin="alpha")`。大体系用独立物理行采样并以 `chunk_size` 控制邻居批量。

将 FCI 或 DMRG 在 `est.observations.batch.configurations` 上的原始系数整理为 `[本地行数, 参考态数]` 的张量 `coeff`，再调用 `reference_overlap(est, coeff, parallel=parallel)`。保持相同的轨道顺序、交错费米相位和并行组。每秩需保留重复行，测度需覆盖两个子空间。外部列在该测度上应线性独立。`overlap_squared` 给出逐态重叠模方，`captured_weight` 给出每个参考态投影到整个子空间的权重。近简并时优先比较 `principal_cosines`，单个跃迁矩阵随态相位和简并子空间旋转而变。

---

相关文档：[AR Marginal NES 示例](../../examples/ar_marginal_nes.py) · [Marginal NES 示例](../../examples/marginal_nes.py) · [激发态与多态 VMC](excited_states.md) · [Variational Monte Carlo](vmc.md)
