# Tensor network 与混合波函数

[English](../tensor_network.md) · [技术文档](README.md)

`TensorNetworkWavefunction` 将 `quimb` 张量网络封装为持有原生 PyTorch 可训练参数的 `nn.Module`。无论是通过 `ProductWavefunction` 与神经网络 correlator 构成乘积型混合波函数，还是通过 `NeuralTensorNetwork` 引入组态依赖的动态张量修正，均可与 `NNBF`、`Transformer` 一样直接接入 `MCState`、`local_energy`、`VMC`、`ExcitedVMC` 与 `TDVP`。

```bash
pip install 'nqs-torch[tensor-network]'
python examples/tensor_network_vmc.py
```

```python
from nqs_torch.models import ProductWavefunction, TensorNetworkWavefunction

tn = TensorNetworkWavefunction(H.space, mps, site_inds=mps.site_inds, trainable=False)
model = ProductWavefunction(tn, correlator)
```

`site_inds` 须按 `H.space` 的格点顺序恰好列出每一条开放物理指标且局域维数一致。设 `trainable=False` 可冻结张量网络、仅优化神经网络 `correlator`；设 `trainable=True` 则联合训练两者。`ProductWavefunction` 直接累加各因子的对数振幅（$\psi(x) = \psi_{\mathrm{TN}}(x)\,\psi_{\mathrm{NN}}(x)$），完整保留尺度与复相位；只要 correlator 改变了 Born 分布 $|\psi(x)|^2$，即使用 `MetropolisSampler` 抽样。

## 组态依赖的神经修正张量网络（`NeuralTensorNetwork`）

沿用 [Du、Chen 与 Chan](https://arxiv.org/abs/2506.08329) 的思路，`NeuralTensorNetwork` 在张量收缩前为每个张量加上由完整组态预测的动态修正量。默认结构使用四头全局注意力读取整行组态（先按局域态出现重数合并重复 token，再还原格点顺序），随后将输出尺寸相同的独立格点 MLP 合并做批量投影：

```python
from nqs_torch.models import NeuralTensorNetwork

model = NeuralTensorNetwork(H.space, peps, site_inds=peps.site_inds, site_basis=site_basis)
log_psi = model(x)
```

- **自定义修正网络。** 稠密张量网络可省略 `site_basis`。传入 `correction=module` 即可替换神经网络：其 `forward(x)` 按 `quimb` pack 顺序返回与 `model.tensor_sizes` 对应的同设备 `float64[B, size]` 张量 tuple（复数底层网络亦支持 `complex128`；`symmray` 分块网络按排序后的 block key 拼接），并可通过 `module.row_bytes` 声明每行额外工作区。
- **Metropolis 抽样与遍历性。** 由于单格点变化可能同时改变所有张量，应使用 `MetropolisSampler` 并对每个连通邻居重新收缩修正后的网络。在标准四态电子基（`up + 2 * down`）上，沿连通键图按序执行 `FermionExchangeRule` 可同时保持自旋向上与向下粒子数守恒：

```python
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import FermionExchangeRule

sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=512, n_discard=20)
```

请从独立初态与分块统计检验链的混合程度；若观测值对初态敏感，可在冻结参数下设 `sampling_power=1.0`（按 $|\psi|$ 抽样并自动附加 Born 重要性权重）复测，同时监控链的跃迁与权重有效样本数 $N_{\mathrm{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$。

## 开边界矩形 PEPS 边界收缩（`boundary_chi`）

模型默认执行精确收缩。对于每个格点含一个张量、最近邻单键连接的开边界矩形 PEPS（稀疏模式下要求偶宇称费米子张量且无 dummy mode），可向 `TensorNetworkWavefunction` 或 `NeuralTensorNetwork` 传入 `boundary_chi` 以按固定扫描顺序沿长轴逐行吸收收缩（参见 [Du 等](https://arxiv.org/abs/2608.27861)）：

```python
model = NeuralTensorNetwork(
    H.space, peps, site_inds=peps.site_inds, site_basis=site_basis, boundary_chi=8
)
discarded = model.boundary_error(x)  # [B]，逐行吸收中丢弃的最大相对边界范数平方占比
```

抽样接受率、局域能量与一阶梯度统一基于同一近似振幅（投影算子一阶求导要求截断切口两侧谱隙可分辨，不支持高阶导数）。由于振幅符号相消可能放大小截断损失，建议在冻结组态上逐步增大 `boundary_chi`（可行时包含精确收缩）核对 `boundary_error(x)`、振幅与局域能量。训练时可分别为 `LocalEnergyEstimator(chunk_size=4096)` 与求导端 `MCState(..., chunk_size=128)` 设置不同分块上限；对相位导数为零的带符号实网络，单进程 Cholesky `MinSR` 仅存储一份实数设计矩阵。

## 支持的张量网络结构

| 网络结构 | 求值与抽样方式 |
| --- | --- |
| 稠密开边界 MPS | 精确振幅与梯度；同时支持 `MetropolisSampler` 与精确 IID / counted-tree `AutoregressiveSampler`。 |
| 稠密树网络、小型 PEPS 与周期 MPS | 由 `cotengra` 在 `memory_budget_bytes` 预算内精确收缩；使用 `MetropolisSampler`。 |
| `symmray` 分块稀疏 `Z2`、`U1` 或 `U1 × U1` | 在显式目标扇区内精确选块收缩；使用 `MetropolisSampler`。费米子分块须提供 `site_basis[site][local_id] = (external_id, sign)`。 |

从 `block2` 导入 `C1` $S_z$ MPS 时，请先对齐轨道顺序与费米子符号约定，并与原 MPS 核对振幅和能量。

## 开边界 MPS 精确抽样

当稠密开边界 MPS 的 `site_inds` 按链序排列时，可直接将 `TensorNetworkWavefunction` 传给 `AutoregressiveSampler(H.space, method="tree", validate=True)`。每次抽样前，sampler 利用无截断 LQ 分解在当前参数下构造按守恒荷分块的右环境并在整批抽样中复用，从而直接生成全局投影到目标 Abelian 扇区的精确条件 Born 分布。可通过 `log_born_normalizer(model, space=H.space, device=device)` 查看目标扇区的归一化常数 $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$。

## 收缩复用、节点安全求导与续算

- **费米子与一般图的批量收缩。** 对每个张量为偶宇称、单物理腿且无 dummy mode 的费米子网络，规划器一次性预计算分级置换符号，沿 `cotengra` 路径执行批量矩阵乘（稠密切片超预算时自动回退至 `symmray` 选块收缩）。一般图结构一次性固定 `cotengra` 路径，并按 `memory_budget_bytes`（含自动求导保留张量）自动分块。
- **开边界链邻居环境复用。** 稠密开边界 MPS 通过物理指标切片避免逐组态复制完整虚键矩阵；在紧凑 exact `local_energy` 求值中复用中心态的单层左右环境，使每个连通邻居仅重收缩首末变化格点之间的区段。
- **复坐标、节点与 HDF5 续算。** 复张量以成对实数 `float64` 参数存储，并由 `model.amplitude(x, log_scale=s)` 保证节点处 $e^{-s}\psi(x)$ 导数良定义。调用 `load_checkpoint` 前须重建完全一致的图拓扑、`site_inds`、`site_basis`、`boundary_chi` 与参数共享结构。

---

[批量 local energy](local_energy.md) · [Variational Monte Carlo](vmc.md)
