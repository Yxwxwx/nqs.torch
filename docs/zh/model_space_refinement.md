# 模型空间后处理读出（`ModelSpaceRefinement`）

[English](../model_space_refinement.md) · [技术文档](README.md)

`ModelSpaceRefinement` 是面向冻结单态（`VMC`）与多态（`ExcitedVMC`）波函数的可选（默认关闭）模型空间 Rayleigh–Ritz 精化读出器。原生训练流程保持完全不变。

```bash
python examples/model_space_refinement.py
```

## 方法概述

给定冻结波函数（单态 `MCState` / `FullSumState` / `nn.Module`，或多态 `MultiState` / `StateCollection` / `SharedBackboneStates`）以及用户提供的参考子空间 `T`（例如薄自旋完备 CSF `SparseBasis`），`ModelSpaceRefinement` 在嵌套子空间上求解低维广义本征值问题：

- **单基态**：对比裸态 `[f]` 与 `[T, f]`
- **多激发态**：对比裸态 `[F]` 与 `[T, F]`（显式传入 `anchors=Z0` 时同时对比 `[T, Z0, F]`）

单态和多态都可以单独传入 `anchors=Z0`。省略 `reference` 时，精确求解和蒙特卡洛求解都比较裸态与扩展空间 `[Z0, F]`（标签 `reference_anchor`），V 板只做一次配对检验。若两者同时给出，三个空间共计划三次配对检验。

蒙特卡洛求解要求 `0 <= alpha < 1`、`0 < family_alpha < 1`，V、B 各至少分两组。完整的固定粒子数和自旋投影扇区使用自旋激发先验。附加点群约束或使用其他局域空间时，先验在合法扇区内均匀抽样，并保留可选的核心行分量。

单态自回归模型的 A 板从物理 Born 分布与先验的混合分布直接抽样，支持逐站条件概率和 `SpinAdaptedTransformer` 等模型的物理行采样。未归一化模型需提供 `log_born_normalizer`。提议概率会除去平方范数，Ritz 矩阵保留原始振幅。V、B 两板仍各自独立运行采样链。

系数拟合、候选择优与最终报告严格拆分在三张独立样本板上：

1. **A 板（仅拟合）**：在中心化、按列平衡的基上组装 $S = B^\dagger B$ 与 $K_c = B^\dagger(H - cI)B$（核心 `T` 上精确计算 `DD`，跨边界采用源端无偏半随机 `DO`，外部空间采用非枚举 MC `OO`），并冻结各候选 `RefinedWavefunction`。
2. **V 板（仅配对择优）**：在全新的公共防御提案分布与配对弱边随机流上同步评估冻结候选，执行带 5% Bonferroni 族错误率控制的联合留一 jackknife 检验、基态漂移保护与链级质量门控（`split-Rhat`、链 ESS、权重集中度）。只要增益统计不可分辨或任一门控未通过，立即安全回退至冻结原态。
3. **B 板（独立终审报告）**：在全新样本板上输出最终能量、标准误、配对增益、链收敛诊断及可选的双副本交叉物理残差（`apply_operator_pair`），不再二次择优。

## 最小用法

```python
from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis
from nqs_torch.models import RefinedWavefunction

# 由空间轨道占据图样 (2, 1, 0) 构造自旋完备的单重态 CSF 参考空间：
T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0], [2, 1, 1, 0]], two_s=0)
refiner = ModelSpaceRefinement(
    H, reference=T, method="semistochastic", threshold=1e-3, n_draws=1000
)

ground = refiner.solve(vmc.state, seed=123)
multi = refiner.solve(nes_state, n_roots=3, seed=456)
with_anchor = refiner.solve(nes_state, anchors=Z0, n_roots=3, seed=456)

psi = ground.state  # 冻结且与原训练存储完全隔离的 RefinedWavefunction
ground.save("refined.pt")
reloaded = RefinedWavefunction.load("refined.pt", H.space, network=model_template, verify=True)
```

亦可通过 `SparseBasis.from_arrays(H.space, rows, values, orthonormalize=True)` 传入任意稀疏行列式表；`ModelSpaceRefinementResult` 提供 `state`、`selected`、`status`、`reason`、`a_fits`、`v_selection` 与 `b_audit`。

## 适用边界与安全保证

- 调用 `refiner.solve(...)` 绝不修改原模型的参数、缓冲区、`train`/`eval` 状态、优化器、采样链或 RNG 流。
- 单根 `RefinedWavefunction` 遵循一维 `[B]` 波函数合同（不暴露 `n_states`）；多根 `RefinedWavefunction` 暴露 `n_states == n_roots`（`[B, M]` 合同）。
- 将 `T` 与自回归模型线性组合后的 `RefinedWavefunction` 不再具备因果归一化 Born 概率，因此不暴露 `conditional_log_probs`。
- 对已充分收敛的多态 NES 波函数，后处理通常无统计可分辨的额外增益，此时会安全返回冻结裸态。

---

相关文档：[模型空间精化示例](../../examples/model_space_refinement.py) · [单基态一步 Lanczos 后处理](one_step_lanczos.md) · [Variational Monte Carlo](vmc.md) · [激发态与多态 VMC](excited_states.md)
