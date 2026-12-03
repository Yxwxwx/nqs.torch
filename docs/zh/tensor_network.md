# Tensor network 与混合波函数

[English](../tensor_network.md) · [技术文档](README.md)

`TensorNetworkWavefunction` 将 `quimb` tensor network 封装为可微的 PyTorch 模块，并由 PyTorch 张量持有其可训练参数。通过 `ProductWavefunction` 与神经网络 correlator 相乘，即可构成混合 ansatz $\psi(x) = \psi_{\mathrm{TN}}(x)\,\psi_{\mathrm{NN}}(x)$，与 `NNBF`、`Transformer` 一样直接接入 `MCState`、`local_energy` 和 `VMC` 工作流。

```bash
pip install 'nqs-torch[tensor-network]'
python examples/tensor_network_vmc.py
```

```python
from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction

tn = TensorNetworkWavefunction(H.space, mps, site_inds=mps.site_inds, trainable=False)
model = ProductWavefunction(tn, correlator)
```

其中 `mps` 为 `quimb` `TensorNetwork` 对象，`correlator` 为任意 PyTorch 波函数模块。`site_inds` 须按 `H.space` 的格点顺序恰好列出每一条开放物理指标，且各指标维数与局域基一致。设 `trainable=False` 会冻结 tensor network 参数，仅训练神经网络 correlator；设 `trainable=True` 则联合优化两者。`ProductWavefunction` 将各因子的对数振幅直接相加，完整保留原始尺度和相位。只要 correlator 会改变 Born 权重 $|\psi(x)|^2$，抽样就应使用 `MetropolisSampler`。

## 支持的网络结构

| 网络类型 | 求值与抽样方式 |
| --- | --- |
| 稠密开边界 MPS | 精确振幅与梯度，支持精确 IID 或 counted-tree autoregressive 抽样。 |
| 稠密树网络、小型 PEPS 与周期 MPS | 通过 `cotengra` 在 `memory_budget_bytes` 预算内精确收缩；使用 `MetropolisSampler`。 |
| `symmray` 块稀疏 `U1` 或 `U1 × U1` | 在显式完整目标扇区内精确选块收缩；使用 `MetropolisSampler`。含费米子对称块时，需通过 `site_basis[site][local_id] = (external_id, sign)` 声明映射与符号。 |

[examples/block2_tensor_network_vmc.py](../../examples/block2_tensor_network_vmc.py) 演示了从 `block2` 导入 `C1` SZ MPS 的完整流程（该示例需单独安装 `block2`）：先对齐基矢顺序与费米子符号、验证振幅与能量无误，再接上神经网络训练混合模型。由于 `symmray` 稀疏路径根据输入组态动态选择张量块，可能会将块标签传回主机端，但实际数值张量收缩仍在模型所在设备上执行。

## 开边界 MPS 精确抽样

当稠密开边界 MPS 的 `site_inds` 按链序排列时，可将 `TensorNetworkWavefunction` 直接传给 `AutoregressiveSampler(H.space, method="tree", validate=True)`。抽样前，sampler 利用无截断 LQ 分解构造按量子数分块的右环境，并在整批抽样过程中复用，从而直接给出投影到目标 Abelian 扇区内的精确条件 Born 概率。每次新调用都会基于当前参数重新构造右环境。

调用 `log_born_normalizer(model, space=H.space, device=device)` 可计算该扇区的归一化常数 $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$。模型本身保持原始未归一化振幅与相位不变，条件概率归一化由 sampler 内部处理。示例见 [examples/tensor_network_autoregressive.py](../../examples/tensor_network_autoregressive.py)。

## 收缩复用、求导与续算

- **一般张量网络图。** `cotengra` 一次性规划固定的精确收缩路径；求值时按 `memory_budget_bytes` 分块，开启自动求导时也会为保留的中间张量预留空间。
- **开边界链快速路径。** 对于符合条件的稠密开边界 MPS，批量的物理指标切片避免了为每个组态复制整块虚指标矩阵。在紧凑 exact local energy 求值中，模型会复用中心组态的单层左右环境，每个连通邻居只需重新收缩首个与末个变化格点之间的区段。
- **复参数与节点求导。** 复张量以独立的实数 `float64` 实部与虚部参数存储。调用 `model.amplitude(x, log_scale=s)` 可得到缩放振幅 $e^{-s}\psi(x)$，并在波函数节点处保持导数良定义。
- **HDF5 Checkpoint 续算。** 加载 checkpoint 前，须先以完全一致的网络拓扑、`site_inds` 顺序、`site_basis` 及参数共享结构重新构造模型。

---

相关内容：[稠密一般图示例](../../examples/tensor_network_graphs.py) · [批量 local energy](local_energy.md) · [VMC 与 checkpoint](vmc.md)
