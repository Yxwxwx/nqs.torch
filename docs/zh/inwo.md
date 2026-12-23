# 迭代神经网络波算符（iNWO）

`IterativeNeuralWaveOperator` 实现了受 iCI 启发的有限容量迭代神经网络波算符方法，在保持极小自旋完备核心空间 $T$ 和解析锚点 $Z^0$ 固定的前提下，仅用单组 $m$ 个独立 `SpinAdaptedNNBF` 头完成多态激发态计算。

## 核心特点

- **固定极小 CSF 核**：保持参考空间 $T$ 极小且不扩张（例如 $\text{Fe}_2\text{S}_2$ CAS(30e, 20o) 仅 42 CSF / 252 个核心行），让神经网络承担外空间 $Q$ 的主要关联表达。
- **正定对角残差修正**：在严格正定的图样平均对角预条件算子 $M_i(x) = \max(\bar D_{\omega(x)} - \epsilon_i, \delta)$ 下，逐头直接拟合当前物理残差 $h_i - E_i x_i$，规避固定下移 resolvent 的外空间负曲率锁死。
- **两阶段嵌套度量/力估计**：在较大的 $b_J$ 中心池上估计投影振幅度量 $K = A^\top A$，仅在嵌套子集 $b_H$（$b_J / b_H \in \{1, 2, 4\}$）上执行昂贵的 $HX_k$ 作用，并在同一加权投影 $\mathcal Q$ 下保持线性力条件无偏。
- **变分 $3m$ 维扩展与有限容量重启**：构造次级块 $\Theta = (P_k - P_{X_k}) H \Xi$，在 $V = [X_k, \Xi, \Theta]$ 中求受保护的厄米 Ritz。首轮采用无损代数折叠（$X^+ \equiv B_0 D^+ + G W^+$）；后续轮次通过有限容量蒸馏压缩回单组可部署网络（训练期最多两组在线、一组可训练、交付仅一组）。
- **独立 A/B/C 审计**：B 角色评估冻结列 Rayleigh 商、能隙与联合删一组协方差；C 角色采用全支撑双副本有符号交叉残差，严禁将负平方估计截断为零。

## 快速上手

完整单文件示例见 [examples/inwo.py](../../examples/inwo.py)（仅依赖公开 `nqs_torch` 接口）：

```python
from nqs_torch.driver import (
    INWOActionConfig,
    INWOCompressionConfig,
    INWOCorrectionConfig,
    INWOSamplingConfig,
    IterativeNeuralWaveOperator,
)

solver = IterativeNeuralWaveOperator(
    hamiltonian=H,
    reference=T,
    anchor=Z0,
    states=sa_nnbf_heads,
    n_roots=3,
    action=INWOActionConfig(method="semistochastic", threshold=0.02, train_weak_draws=128),
    sampling=INWOSamplingConfig(mode="mc", b_source=512, metric_ratio=2),
    correction=INWOCorrectionConfig(floor_Eh=0.05, micro_steps=4),
    compression=INWOCompressionConfig(min_keep=0.70, distill_steps=8),
)
solver.initialize(start="anchor")
reports = solver.run(max_cycles=4)
solver.save_checkpoint("inwo_deploy.pt", deploy_only=True)
```

## 适用边界

- 大活性空间（如 $\text{H}_2\text{O}$ W23、$\text{Fe}_2\text{S}_2$ Fe20）强制使用非枚举 `mode="mc"` 并禁止隐藏的全空间回退。
- 独立 FCI/DMRG 参照仅用于离线盲审，严禁进入训练、移位选择或在线选根。
- 基础 NWO 参考与锚点构造见 [nwo.md](nwo.md)，原生 NES 与 Route A 见 [excited_states.md](excited_states.md)。
