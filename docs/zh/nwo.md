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
