# 单基态一步 Lanczos 后处理（`OneStepLanczos`）

[English](../one_step_lanczos.md) · [技术文档](README.md)

`OneStepLanczos` 是面向冻结单基态波函数 $f$ 的可选（默认关闭）一步 Krylov 后处理精化工具。原生 VMC 训练、抽样器与优化器保持完全不变。

```bash
python examples/one_step_lanczos.py
```

## 方法概述

给定冻结单基态波函数 $f$ 与带实位移 $c$ 的厄米 Hamiltonian $H$，`OneStepLanczos` 在两列子空间 $D = [f, r]$（$r = (H - cI)f$）上求解 $2 \times 2$ 广义本征值问题：

$$
S = \begin{pmatrix} m_0 & m_1 \\ m_1 & m_2 \end{pmatrix}, \qquad
K_c = \begin{pmatrix} m_1 & m_2 \\ m_2 & m_3 \end{pmatrix}, \qquad
m_j = \langle f | (H - cI)^j | f \rangle.
$$

- **全扇区精确参照**（`FullSumState` 或小体系传 `exact=True`）：确定性计算全部四阶矩，并在精确本征态上自动执行秩 1 安全回退。
- **MC 中心抽样 + 精确行作用**（`method="exact"`，`exact=False`）：从均值校准尺度的防御混合分布（$\tau = \mathbb{E}_\pi[|f|^2/\pi]$ + 对称单激发与异自旋双激发跃迁）抽取中心构型，按分块去重一跳邻居计算精确 $r_x$ 与 $((H - cI)r)_x$，无需构造 $H^2$ 或枚举整个 Hilbert 空间。
- **MC 中心抽样 + 半随机四阶矩估计**（`method="semistochastic"`）：在 $m_2$ 上使用条件独立双副本（`apply_operator_pair`），在 $m_3$ 上使用独立外边与端点流；支持 `deploy_mode="estimate_only"`（当确定性推理 $Hf(x)$ 代价过高时仅输出认证能量，绝不将带噪随机振幅充当可部署波函数）。

拟合与评估严格隔离为三张独立面板：**A 板**（仅拟合系数）、**V 板**（单侧 95% 配对留一 jackknife + Vehtari 秩归一化/折叠 split-$\hat{R}$ 与 bulk/tail ESS 质量门控）以及 **B 板**（独立终审报告，不再重新择优）。

## 最小用法

```python
from nqs_torch.estimator import LanczosWavefunction, OneStepLanczos

# 给定已编译的 Hamiltonian H 与训练好的 VMC 状态（或单态 nn.Module）：
solver = OneStepLanczos(H, method="exact", chunk_size=1024)
out = solver.solve(vmc.state, seed=1709)

print(out.status, out.selected, out.bare_energy_Eh, "->", out.candidate_energy_Eh)
psi = out.state  # 冻结的确定性 LanczosWavefunction 或回退后的原冻结态
out.save("lanczos.pt")
reloaded = LanczosWavefunction.load("lanczos.pt", H=H, model=model_factory, verify=True)
```

`OneStepLanczosResult` 包含 `state`、`selected`（`"lanczos"` 或 `"bare"`）、`status`、`reason`、`bare_energy_Eh`、`candidate_energy_Eh`、`v_selection` 与 `audit`。

## 适用边界与安全保证

- 仅限冻结**单基态**；多态输入（`MultiState`、`n_states`）及 `method="direct"` 会被显式拒绝。
- 调用 `solve(...)` 绝不改动调用方的模型参数、缓冲区、`train`/`eval` 模式、优化器、抽样链或 CPU/CUDA 全局随机数状态。
- `LanczosWavefunction.load(path, H=H, model=template)` 严格校验 SHA-256 参数摘要与 Hamiltonian 指纹，自动拒绝不匹配的积分、`ecore`、轨道顺序或 Hilbert 空间。

---

相关文档：[一步 Lanczos 示例](../../examples/one_step_lanczos.py) · [模型空间后处理读出](model_space_refinement.md) · [Variational Monte Carlo](vmc.md)
