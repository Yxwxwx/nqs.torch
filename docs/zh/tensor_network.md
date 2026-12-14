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

## 组态依赖的张量

[Du、Chen 和 Chan](https://arxiv.org/abs/2506.08329) 在收缩前对每个张量加上神经网络预测的修正。`NeuralTensorNetwork` 用四头 attention 读取完整组态，再由独立的格点 MLP 生成修正，输出尺寸相同的 MLP 合并批量计算。一次局域变化可能影响全部张量，因此请使用 Metropolis 抽样，并为每个邻居重新计算修正后的网络。

```python
from nqs_torch.models import NeuralTensorNetwork

model = NeuralTensorNetwork(H.space, peps, site_inds=peps.site_inds, site_basis=site_basis)
log_psi = model(x)
```

稠密网络省略 `site_basis`。传入 `correction=module` 即可更换神经网络。`forward(x)` 按 quimb pack 顺序返回同设备的 `float64[B, size]` 张量 tuple，复数底层网络也接受 `complex128`。`model.tensor_sizes` 只统计存储的元素，symmray 按排序后的 block key 拼接。可用 `module.row_bytes` 声明每行额外工作区。

[4 × 2 Hubbard 示例](../../examples/neural_tensor_network.py) 从 quimb simple update 出发，联合训练 fermionic PEPS 和神经网络。运行 `python examples/neural_tensor_network.py --device cuda --steps 500 --samples 32768 --seed 41`。训练和独立端点评价都使用 Markov 链，无需枚举扇区。

```python
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.sampler.rules import FermionExchangeRule

sweep = tuple(FermionExchangeRule(int(i), int(j)) for i, j in bonds)
sampler = MetropolisSampler(H.space, rule=sweep, n_chains=512, n_discard=20)
```

当局域编码为 `up + 2 * down` 时，每条键对称提议单自旋跳跃、整站交换或原地不动，分别保持两种自旋粒子数。键图需要连通。每次 sweep 按顺序对每条键单独做 Metropolis 接受检验。用独立链、更长热化和分块估计检查混合情况。若每次参数更新后目标分布变化明显，可增大 `n_rethermalize`。

若结果明显依赖起点，可冻结权重，用 `sampling_power=1.0` 重做对照。此时按 $|\psi|$ 抽样，批次中附带 Born 重要性权重。估计时保留这些权重，同时检查链的运动和 $N_{\rm eff}=(\sum_i w_i)^2/\sum_i w_i^2$。扩大抽样范围可能降低权重有效样本量。只有两种自旋粒子数都固定且这些移动连通目标空间时，才可单独使用这组交换。

## 选择 PEPS 边界秩

默认精确收缩。对于开边界矩形 PEPS，可向两种模型传入 `boundary_chi=8`，沿长轴逐行吸收。这条路径参考了 [Du 等人](https://arxiv.org/abs/2608.27861) 的固定扫描顺序。采样比值、局域能和梯度始终使用同一个近似振幅。每个格点需有一个张量，每对最近邻之间有一条键。稀疏路径要求偶宇称 fermionic 张量且无 dummy modes。

```python
model = NeuralTensorNetwork(
    H.space, peps, site_inds=peps.site_inds, site_basis=site_basis, boundary_chi=8
)
discarded = model.boundary_error(x)  # [B]，取各次行吸收的最大值
```

该指标给出逐行吸收时丢弃的**边界范数平方占比**的最大值。振幅相消会放大小截断误差。请固定权重和组态，逐步增大 χ 比较振幅及局域能，可行时加入精确收缩对照。初始模型可用同一 PEPS 重建并复制神经网络权重，训练后的模型需复制所有同名参数。严格续算会核对 χ 和扫描顺序。投影算子在谱隙可分辨时支持一阶导数，若截断切开数值简并的正谱应增大 χ。当前不支持投影算子的高阶导数。

全局 attention 按局域 ID 的出现次数合并重复 token，再恢复格点顺序，各格点保留独立输出头。批量推理根据中间张量的实际存活期安排工作区。可用 `LocalEnergyEstimator(chunk_size=4096)` 批量处理邻居，同时用 `MCState(..., chunk_size=128)` 控制求导显存。对符号可变且相位导数为零的实数网络，单进程 replicated Cholesky MinSR 只存一份实数设计矩阵。复数或自定义修正保留通用求导路径。

## 支持的网络结构

| 网络类型 | 求值与抽样方式 |
| --- | --- |
| 稠密开边界 MPS | 精确振幅与梯度，支持精确 IID 或 counted-tree autoregressive 抽样。 |
| 稠密树网络、小型 PEPS 与周期 MPS | 通过 `cotengra` 在 `memory_budget_bytes` 预算内精确收缩；使用 `MetropolisSampler`。 |
| `symmray` 块稀疏 `Z2`、`U1` 或 `U1 × U1` | 在显式完整目标扇区内精确选块收缩；使用 `MetropolisSampler`。含费米子对称块时，需通过 `site_basis[site][local_id] = (external_id, sign)` 声明映射与符号。 |

[examples/block2_tensor_network_vmc.py](../../examples/block2_tensor_network_vmc.py) 演示了从 `block2` 导入 `C1` SZ MPS 的完整流程（该示例需单独安装 `block2`）：先对齐基矢顺序与费米子符号、验证振幅与能量无误，再接上神经网络训练混合模型。由于回退的 `symmray` 稀疏路径根据输入组态动态选择张量块，可能会将块标签传回主机端，但实际数值张量收缩仍在模型所在设备上执行。

## 开边界 MPS 精确抽样

当稠密开边界 MPS 的 `site_inds` 按链序排列时，可将 `TensorNetworkWavefunction` 直接传给 `AutoregressiveSampler(H.space, method="tree", validate=True)`。抽样前，sampler 利用无截断 LQ 分解构造按量子数分块的右环境，并在整批抽样过程中复用，从而直接给出投影到目标 Abelian 扇区内的精确条件 Born 概率。每次新调用都会基于当前参数重新构造右环境。

调用 `log_born_normalizer(model, space=H.space, device=device)` 可计算该扇区的归一化常数 $\log Z = \log \sum_{x \in \mathcal{S}} |\psi(x)|^2$。模型本身保持原始未归一化振幅与相位不变，条件概率归一化由 sampler 内部处理。示例见 [examples/tensor_network_autoregressive.py](../../examples/tensor_network_autoregressive.py)。

## 收缩复用、求导与续算

- **Fermionic networks** 的 `Z2` 来自全部 Fermi 量子数的合并宇称。每个张量为偶宇称、恰有一条物理腿且无 dummy mode 时，可预计算置换符号，沿 cotengra 路径执行批量矩阵乘。虚拟腿稠密切片超出规划预算或布局不适用时，回到 symmray 分块收缩。
- **一般张量网络图。** `cotengra` 一次性规划固定的精确收缩路径；求值时按 `memory_budget_bytes` 分块，开启自动求导时也会为保留的中间张量预留空间。
- **开边界链快速路径。** 对于符合条件的稠密开边界 MPS，批量的物理指标切片避免了为每个组态复制整块虚指标矩阵。在紧凑 exact local energy 求值中，模型会复用中心组态的单层左右环境，每个连通邻居只需重新收缩首个与末个变化格点之间的区段。
- **复参数与节点求导。** 复张量以独立的实数 `float64` 实部与虚部参数存储。调用 `model.amplitude(x, log_scale=s)` 可得到缩放振幅 $e^{-s}\psi(x)$，并在波函数节点处保持导数良定义。
- **HDF5 Checkpoint 续算。** 加载 checkpoint 前，须先以完全一致的网络拓扑、`site_inds` 顺序、`site_basis` 及参数共享结构重新构造模型。

---

相关内容：[稠密一般图示例](../../examples/tensor_network_graphs.py) · [批量 local energy](local_energy.md) · [VMC 与 checkpoint](vmc.md)
