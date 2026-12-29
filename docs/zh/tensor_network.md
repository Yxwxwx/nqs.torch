# Tensor network 与混合波函数

[English](../tensor_network.md) · [技术文档](README.md)

`TensorNetworkWavefunction` 将 `quimb` 张量网络封装为带标准注册参数的可微 PyTorch 模块。通过 `ProductWavefunction` 与神经关联因子乘积组合，或使用 `NeuralTensorNetwork` 学习组态依赖的动态张量修正后，均可直接接入与 `NNBF`、`Transformer` 完全一致的 `MCState`、`local_energy`、`VMC`、`ExcitedVMC` 与 `TDVP` 工作流。

```bash
pip install 'nqs-torch[tensor-network]'
python examples/tensor_network_vmc.py
```

```python
import quimb.tensor as qtn
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import Jastrow, ProductWavefunction, TensorNetworkWavefunction

L = 6
space = Space([[Q(), Q()]] * L)
mps = qtn.MPS_rand_state(L, bond_dim=4, dtype="float64", seed=7)
tn = TensorNetworkWavefunction(space, mps, site_inds=mps.site_inds, trainable=False)
model = ProductWavefunction(tn, Jastrow(space))
```

`site_inds` 必须按 `space` 站点顺序逐一列出所有物理开指标且局域维数匹配。设 `trainable=False` 冻结张量网络、仅优化神经关联因子，设 `trainable=True` 则联合训练二者。`ProductWavefunction` 相加各分量的对数振幅（$\psi(x) = \psi_{\mathrm{TN}}(x)\,\psi_{\mathrm{NN}}(x)$），精确保持尺度与相位；只要关联因子改变了 $|\psi(x)|^2$，即应使用 `MetropolisSampler` 抽样。

## 组态依赖张量网络（`NeuralTensorNetwork`）

遵循 [Du, Chen, and Chan](https://arxiv.org/abs/2506.08329)，`NeuralTensorNetwork` 在张量收缩前为每个张量学习可加的组态依赖修正。默认四头全局注意力模块读取完整构型，并派发批量站点 MLP 生成逐张量修正量：

```python
from nqs_torch.models import NeuralTensorNetwork

model = NeuralTensorNetwork(H.space, peps, site_inds=peps.site_inds, site_basis=site_basis)
log_psi = model(x)
```

- **自定义修正网络。** 稠密张量网络无需传 `site_basis`。传入 `correction=module` 可替换为自定义修正网络，按 `quimb` 打包顺序返回与 `model.tensor_sizes` 匹配的同设备 `float64[B, size]` 张量元组（复基底网络返回 `complex128`；`symmray` 分块稀疏张量按排序块键拼接），并通过 `module.row_bytes` 声明额外逐行工作区字节数。
- **抽样与混合。** 单站点翻转可能更新全部张量，因此使用 `MetropolisSampler` 并对每个邻居重新收缩。在标准四态电子站点（`up + 2 * down`）上，沿连通晶格键有序排列的 `FermionExchangeRule` sweep 可严格保持 $(N_\alpha, N_\beta)$：

```python
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import FermionExchangeRule

sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=512, n_discard=20)
```

请从独立链初态检验遍历性；必要时可在冻结参数下用温化 `sampling_power=1.0`（按 $|\psi|$ 抽样并自动做 Born 重要性重加权）交叉核对，同时监控链移动率与权重有效样本数。

## 开边界矩形 PEPS 边界收缩（`boundary_chi`）

默认执行精确收缩。对开边界矩形 PEPS（每站点单张量、最近邻单键；分块稀疏模式下要求偶费米宇称且无哑模式），向 `TensorNetworkWavefunction` 或 `NeuralTensorNetwork` 传入 `boundary_chi` 可沿长轴按固定扫描顺序逐行截断收缩（[Du et al.](https://arxiv.org/abs/2608.27861)）：

```python
model = NeuralTensorNetwork(
    H.space, peps, site_inds=peps.site_inds, site_basis=site_basis, boundary_chi=8
)
discarded = model.boundary_error(x)  # [B]，每行最大相对平方边界范数截断损失
```

同一近似振幅同时驱动抽样比值、局域能量与一阶梯度（投影子一阶导数要求截断处奇异值能隙可分辨；不支持高阶导数）。建议在冻结构型上递增 `boundary_chi` 比对 `boundary_error(x)`、振幅与局域能量收敛性。

## 支持的张量网络拓扑

| 拓扑布局 | 求值与抽样支持 |
| --- | --- |
| 稠密开边界 MPS | 精确振幅与梯度；同时支持 `MetropolisSampler` 与精确 IID / 计数树 `AutoregressiveSampler`。 |
| 稠密树网络、小规模 PEPS 与周期 MPS | 在 `memory_budget_bytes` 预算内由 `cotengra` 精确收缩；配合 `MetropolisSampler` 抽样。 |
| `symmray` 分块稀疏 `Z2`、`U1` 或 `U1 × U1` | 显式目标扇区下的精确对称块收缩；配合 `MetropolisSampler` 抽样（费米块需传 `site_basis[site][local_id] = (external_id, sign)`）。 |

对于布局不规则的 `symmray` 分块，`model(x)` 可直接接收一批物理配置。也可以用 `torch.vmap(lambda row: model(row[None])[0])(x)` 逐行求值，再与对实参数求导的 `torch.func.jacrev` 组合。适配器把映射维度展开成物理行，稀疏收缩后按原顺序取回结果。重复行各自保留缩放量和梯度。显存预算包含映射维度，可用 `vmap(..., chunk_size=...)` 限制每次处理的行数。分块选择仍在 Python 中完成，在 CUDA 上可能触发同步。

从 `block2` 导入 `C1` $S_z$ MPS 时，请先对齐轨道顺序与费米相位约定，并在训练前核对振幅与期望能量。

## 开边界 MPS 精确抽样

当稠密开边界 MPS 的 `site_inds` 按链顺序排列时，`TensorNetworkWavefunction` 可直接配合 `AutoregressiveSampler(H.space, method="tree", validate=True)` 使用。每次抽样前，sampler 通过无截断 LQ 分解构造按守恒电荷分辨的右环境并在整个批次内复用，从而对全局投影到目标 Abelian 扇区后的精确条件 Born 概率抽样。可通过 `log_born_normalizer(model, space=H.space, device=device)` 查看扇区归一化常数 $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$。

## 收缩复用、节点安全与续算

- **批量费米与通用收缩。** 偶宇称 `Z2` / `U1` 费米网络预计算分级置换符号并以批量矩阵乘执行 `cotengra` 收缩路径；一般图拓扑规划一次固定路径并在 `memory_budget_bytes` 内自动分块。
- **开链邻居环境复用。** 稠密开边界 MPS 在紧凑精确 `local_energy` 求值时复用左右中心环境，每个连通邻居仅重新收缩首末变化站点之间的区段。
- **复参数、节点与 HDF5 恢复。** 复张量元以成对实 `float64` 参数存储，`model.amplitude(x, log_scale=s)` 提供节点安全的 $e^{-s}\psi(x)$ 导数。调用 `load_checkpoint` 前需重建完全一致的图拓扑、`site_inds`、`site_basis`、`boundary_chi` 与参数共享结构。

---

相关文档：[混合 TN × NN VMC 示例](../../examples/tensor_network_vmc.py) · [批量 local energy](local_energy.md) · [Variational Monte Carlo](vmc.md)
