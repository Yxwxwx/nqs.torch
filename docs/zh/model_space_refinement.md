# 模型空间后处理读出（Model-Space Refinement, MSR）

`ModelSpaceRefinement` 是面向已冻结单态（VMC）与多态（NES）波函数的可选后处理 Rayleigh–Ritz 精化工具。原生训练流程默认完全关闭该功能且不受任何影响。

若状态容器通过 `model` 提供 PyTorch 模型，且实现了 `normalized_state()` 和 `rayleigh_data(H)`，默认对整个扇区求和。直接传入普通模块时默认采用抽样。小扇区可显式设置 `exact=True`，需要抽样时可指定 `exact=False`。

## 原理与流程

给定一个冻结波函数（单态 `MCState` / `FullSumState` / `nn.Module`，或多态 `MultiState` / `StateCollection` / `SharedBackboneStates`）以及调用者显式提供的参考空间 `T`（如自旋完备 CSF 稀疏基 `SparseBasis`），`ModelSpaceRefinement` 在嵌套子空间上求解低维广义特征问题：

- **单态**：裸态 `[f]` 对照 `[T, f]`；
- **多态**：裸空间 `[F]` 对照 `[T, F]`；仅当调用者显式传入 `anchors=Z0` 时才在同一矩矩阵中抽取 `[T, Z0, F]` 嵌套子块。

全过程严格隔离三张独立面板：

1. **A 面板（仅拟合）**：在中心化与列平衡下组装 `S = B†B` 和 `K_c = B†(H - cI)B`（`T` 核内 `DD` 精确计算，跨核 `DO` 采用源端无偏半随机估计，外部使用真实 MC 与节点安全的半随机 `apply_operator`，不枚举全 Hilbert 空间），冻结所有候选 `RefinedWavefunction`。
2. **V 面板（仅配对选择）**：在独立于 A 的共同防御性提议（均值尺度标定 + 对称单跳/异自旋双跳）上共享中心与配对弱边随机数，用联合整组 jackknife、5% 家族错误率 Bonferroni 校验、基态漂移保护以及链级质量门（真实 `split-Rhat`、链 ESS、权重集中度）完成选择；无统计可分辨收益或质量不达标时自动回退至冻结裸基线。
3. **B 面板（仅独立报告）**：在全新独立面板上报告终审能量、SE、同板配对差、真实链诊断以及可选交叉拟合双副本物理残差（`apply_operator_pair`）与非负 $\langle S^2 \rangle$ 上界，绝不二次选态；若 B 面板质量不达标则自动回退裸态并标记 `status="unresolved"`。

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

## 保证与统计边界

- 调用 `refiner.solve(...)` 不会修改调用方的模型参数、缓冲区、训练模式、优化器、采样链或随机流。
- 单根 `RefinedWavefunction` 遵循普通单态一维 `[B]` 算符协议（不暴露 `n_states`）；多根 `RefinedWavefunction` 暴露 `n_states == n_roots` 并遵循 `[B, M]` 协议。
- 线性组合后的 `RefinedWavefunction` 不再保持自回归模型的 Born 精确归一化，因此不暴露 `conditional_log_probs`。
- 对已充分收敛的成熟多态 NES，后处理精化通常无统计显著增益，求解器会自动保留冻结裸态；显式大支撑锚点 `Z0` 必须经由独立 V 面板与基态漂移保护检验后方可部署。
- 完整独立示例见 [examples/model_space_refinement.py](../../examples/model_space_refinement.py)。
