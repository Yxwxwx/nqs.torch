# 模型空间后处理读出（Model-Space Refinement, MSR）

`ModelSpaceRefinement` 是面向已冻结单态（VMC）与多态（NES）波函数的可选后处理 Rayleigh–Ritz 精化工具。原生训练流程默认完全关闭该功能且不受任何影响。

## 原理与流程

给定一个冻结波函数（单态 `MCState` / `FullSumState` / `nn.Module`，或多态 `MultiState` / `StateCollection` / `SharedBackboneStates`）以及调用者显式提供的参考空间 `T`（如自旋完备 CSF 稀疏基 `SparseBasis`），`ModelSpaceRefinement` 在嵌套子空间上求解低维广义特征问题：

- **单态**：裸态 `[f]` 对照 `[T, f]`；
- **多态**：裸空间 `[F]` 对照 `[T, F]`；仅当调用者显式传入 `anchors=Z0` 时才在同一矩矩阵中抽取 `[T, Z0, F]` 嵌套子块。

全过程严格隔离三张独立面板：

1. **A 面板（仅拟合）**：在中心化与列平衡下组装 `S = B†B` 和 `K_c = B†(H - cI)B`（`T` 核内 `DD` 精确计算，外部使用真实 MC 与节点安全的半随机 `apply_operator`，不枚举全 Hilbert 空间），冻结所有候选 `RefinedWavefunction`。
2. **V 面板（仅配对选择）**：在独立于 A 的共同防御性提议上共享中心与配对弱边随机数，用联合整组 jackknife 与 5% 家族错误率 Bonferroni 校验及基态漂移保护完成选择；无统计可分辨收益或未解析时自动回退至冻结裸基线。
3. **B 面板（仅独立报告）**：在全新独立面板上报告终审能量、SE、同板配对差以及可选双副本物理残差（`apply_operator_pair`）与 $\langle S^2 \rangle$，绝不二次选态。

## 最小用法

```python
from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis

T = SparseBasis.from_patterns(H.space, patterns, two_s=0)
refiner = ModelSpaceRefinement(
    H, reference=T, method="semistochastic", threshold=1e-3, n_draws=1000
)

ground = refiner.solve(vmc.state, seed=123)
multi = refiner.solve(nes_state, n_roots=3, seed=456)
with_anchor = refiner.solve(nes_state, anchors=Z0, n_roots=3, seed=456)

psi = ground.state          # 冻结且存储隔离的 RefinedWavefunction
ground.save("refined.pt")   # 带逐张量 SHA-256 校验的序列化
```

## 注意事项

- 调用 `refiner.solve(...)` 不会修改调用方的模型参数、缓冲区、训练模式、优化器、采样链或随机流。
- 线性组合后的 `RefinedWavefunction` 不再保持自回归模型的 Born 精确归一化，因此不暴露 `conditional_log_probs`。
- 完整独立示例见 [examples/model_space_refinement.py](../../examples/model_space_refinement.py)。
