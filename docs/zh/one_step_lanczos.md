# 单基态一步 Lanczos 后处理（`OneStepLanczos`）

`OneStepLanczos` 是面向已冻结单基态波函数 $f$ 的可选后处理精化器。原生 VMC 训练、采样器与优化器默认保持原样。

若状态容器通过 `model` 提供 PyTorch 模型，且实现了 `normalized_state()` 和 `rayleigh_data(H)`，默认对整个扇区求和。直接传入普通模块时默认采用抽样。小扇区可显式设置 `exact=True`，需要抽样时可指定 `exact=False`。

## 原理与路径

给定冻结单态 $f$、厄米哈密顿量 $H$ 与实移位 $c$，在两列 Krylov 基 $D = [f, r]$（$r = (H - cI)f$）上构造 $2\times 2$ 广义特征问题：

$$
S = \begin{pmatrix} m_0 & m_1 \\ m_1 & m_2 \end{pmatrix}, \qquad
K_c = \begin{pmatrix} m_1 & m_2 \\ m_2 & m_3 \end{pmatrix}, \qquad
m_j = \langle f | (H - cI)^j | f \rangle.
$$

- **小空间全求和参照**（`FullSumState` 或 `exact=True`）：精确计算四矩，并在精确本征态上安全回退为 `rank_one` / `no_gain`。
- **MC 中心 + 精确行作用**（`method="exact"`）：从全支撑防御性 MH 提议（均值尺度标定 $\tau = \mathbb{E}_\pi[|f|^2/\pi]$ + 对称单跳/异自旋双跳）采样中心，按块对一跳邻居去重计算精确 $r_x$ 与 $(Ar)_x$，不枚举全空间也不构造 $H^2$。
- **MC 中心 + 半随机四矩估计**（`method="semistochastic"`）：采用条件独立双副本（`apply_operator_pair`）估计有符号 $m_2$，并用独立外边与独立端点随机流估计 $m_3$。当确定性推理 $Hf(x)$ 代价过高时，可使用 `deploy_mode="estimate_only"` 仅输出诊断与冻结裸态，绝不部署带噪随机伪态。

全流程严格隔离 **A 面板**（仅拟合）、**V 面板**（单侧 95% 配对 jackknife + Vehtari rank-normalized/folded split-$\hat{R}$ 与 bulk/tail ESS 质量门）和 **B 面板**（独立终审，不二次选态）。

## 最小用法

```python
from nqs_torch.estimator import OneStepLanczos

solver = OneStepLanczos(H, method="exact", chunk_size=1024)
out = solver.solve(vmc.state, seed=1709)
print(out.status, out.reason, out.selected, out.audit)
psi = out.state          # 确定性冻结 LanczosWavefunction 或冻结原态
out.save("lanczos.pt")
```

## 适用范围与保证

- 仅面向**单基态**；多态输入（`MultiState`、`n_states`）与 `method="direct"` 会被显式拒绝。
- 调用 `solve(...)` 不会修改调用方的参数、缓冲区、训练模式、优化器、采样链或随机流。
- `LanczosWavefunction.load(path, H=H, model=template)` 校验逐张量 SHA-256 摘要与哈密顿量指纹，自动拒绝积分、`ecore`、轨道顺序或空间错配。
- 完整独立 CPU 示例见 [examples/one_step_lanczos.py](../../examples/one_step_lanczos.py)。
