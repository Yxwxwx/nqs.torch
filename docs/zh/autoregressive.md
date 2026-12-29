# Autoregressive 波函数

[English](../autoregressive.md) · [技术文档](README.md)

`Transformer`、`RNN` 与 `MPSRNN` 将 Born 概率分布分解为因果条件概率乘积：

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

并可搭配学习的相位函数 $\phi(x)$。`AutoregressiveSampler` 直接从 $|\psi(x)|^2$ 抽取严格独立的构型——彻底消除马尔可夫链自相关与预烧开销——而局域能量与参数梯度则在完整复波函数上求值。

```bash
python examples/autoregressive_vmc.py --model transformer
python examples/autoregressive_vmc.py --model rnn
python examples/autoregressive_vmc.py --model mps-rnn  # 需要 nqs-torch[tensor-network]
```

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

L = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups()
driver.initialize_system(L)
ops = {"": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
driver.ghamil = driver.get_custom_hamiltonian([[(driver.Q(), 2)]] * L, [ops] * L)
bonds = [j for i in range(L) for j in (i, (i + 1) % L)]
H = driver.get_hamiltonian(
    driver.expr_builder().add_term("ZZ", bonds, -0.5).add_term("X", range(L), -1.0).finalize()
)

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
state = MCState(sampler, model, n_samples=2048, seed=42)
VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=1e-3)).run(n_steps=10)
```

## 选择解码器与相位架构

外围 `AutoregressiveSampler` 与 `VMC` 保持不变，可直接替换以下解码器架构：

- **因果 Transformer + 全构型相位（`Transformer`、`MLPPhase`）。** 对单体可加相位难以表达多站符号结构的受挫分子或费米体系，可将因果概率解码器与 `MLPPhase` 组合：`Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))`（[QiankunNet](https://www.nature.com/articles/s41467-025-63219-2)）。符合条件的 RTX 4090 D `float64` 解码器在增量采样期自动启用连续 KV 缓存与融合 LayerNorm。
- **循环 GRU（`RNN`）。** `RNN(H.space, hidden_size=64)` 在 Born logits 与局域站点相位间共享 GRU（[Hibat-Allah et al.](https://arxiv.org/abs/2002.02973)）；传 `phase_model=module` 可改用独立全局相位，正态体系传 `complex_phase=False`。
- **MPS 初始化矩阵递推（`MPSRNN`）。** `MPSRNN(H.space, mps, edges=[(0, 3)])` 将开边界 `quimb` MPS 右正则化后作为递推初值，并以零初值引入长程前向边（[Wu et al.](https://arxiv.org/abs/2507.19276)）。扇区内的 MPS 初值精确重现原 MPS 的归一化振幅与相位；若需对未适配 MPS 做全局扇区投影抽样，请使用 [开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样)。
- **归一化密度后验混合（`AutoregressiveMixture`）。** `AutoregressiveMixture(H.space, [decoder_a, decoder_b], weights=(3, 1))` 构造 Born 密度为凸组合 $0.75\,P_a + 0.25\,P_b$ 的正波函数（丢弃各分量相位，并在 `"iid"` 与 `"tree"` 抽样中按前缀动态更新各分量的后验权重）。

### 四态空间轨道

[分子 Transformer 示例](../../examples/molecular_transformer.py) 将空、α、β 和双占编码为 0、1、2、3。BOS 与右移输入保证每一步只看到前缀。归一化前，后缀可达性表排除无法满足粒子数、自旋投影与所选点群的分支。该模型允许不同总自旋。

[公开的固定分子配方](https://arxiv.org/abs/2609.02929) 使用四头 Pre-LN 解码器、四倍宽 GELU 前馈层和零 dropout。示例用 `MLPPhase(H.space.dims, hidden_sizes=(32,) * 4, activation="relu")` 在完整 one-hot 组态上单独计算相位。这是库内独立实现，未使用跨分子预训练。

### 固定总自旋的行列式抽样

[SpinAdaptedTransformer 示例](../../examples/spin_adapted_transformer.py) 使用标准交错的空间轨道基，要求固定粒子数和 $2M$。传入 `two_s=2*S`，并使用与总自旋对易的 Hamiltonian。先抽取三值空间占据 $a$，前缀表只允许存在合法补全的分支，包含已选择的点群扇区。完整空间串的末态输出归一化的复自旋耦合系数 $c$，单占轨道按序耦合。自旋串 $\sigma$ 的条件概率为 $|(C c)_\sigma|^2$，一维块也保留相位。额外依赖自旋串的任意相位会破坏自旋纯度。

若不同头的空间占据分布几乎分离，可用 `spatial_prior=ε` 将学习到的空间概率与固定分布混合。固定分布在每个前缀的合法下一步中等概率选择。默认值为零。开启后波函数本身会改变，抽样和任意行求值都使用同一混合概率，振幅取其平方根，自旋条件态保持相干。这可能改善重叠，也会给低概率构型分配质量，无法保证每批样本都能确定边际估计量。

当很多物理行共享同一空间占据时，复数 MinSR 可先对自旋系数求导，再用固定的实线性映射恢复缩放后的行列式雅可比。每个占据需要求导的值数取物理行数和自旋空间维数中的较小者。投影保留所有物理行之间的交叉项。抽样、Hamiltonian 作用和可训练参数量都不变。

`AutoregressiveSampler` 返回物理行列式，`2 * batch.log_psi.real` 是逐行对数概率，树模式另返回重数。该模型实现 `sample_physical_rows`，只在内部对空间占据做逐位条件抽样。用 `model.amplitude(x)` 取得包含零节点导数的原始振幅。`execution="auto"` 在兼容的批次中对空间串去重，`execution="torch"` 可用于逐行对照。构建时若完整自旋基超出 `memory_budget_bytes` 将显式失败。即使高填充时也沿用电子表象，无需调用者翻转粒子或补费米相位。

符合条件的 FP64 推理批次可在不同空间串之间共享前缀。只有一个合法后继时，该步的对数概率为零。末层可以跳过这个位置的查询，同时保留后续位置要用的键和值。每个完整空间串仍单独计算自旋耦合系数。

在 Ada GPU（SM 8.9）上，前缀树可用剩余推理工作区加速 FP64 稠密投影。内核把输入拆成有符号字节进行整数矩阵乘，对尺度异常或严重抵消的结果用 FP64 重算。自定义线性层仍会执行自己的前向方法。形状不匹配或工作区不足时沿用 PyTorch。

## 稳定早期相位与振幅训练

当某构型的相位尚未对准时，压低其振幅也能暂时降低变分能量；一旦若干前缀条件概率坍缩至零附近，Born 抽样便极难再次访问该构型（[Ou et al.](https://arxiv.org/abs/2510.02051)；[Jreissaty et al.](https://arxiv.org/abs/2509.12365)）。以下三项内置机制可避免早期符号坍缩：

- **分离振幅与相位目标速率（`phase_scale`）。** 单态 `SR`、`MinSR` 与 `MatrixFreeSR` 支持 `phase_scale=s`（默认 `1.0`），在保持精确量子几何张量（QGT）不变的同时将中心化局域能量的虚部目标缩放为 $2(u + i s v)$。
- **物理初态热启动（`MPSRNN`、`autoregressive_loss`）。** `MPSRNN(space, mps, init_noise=0.01)` 对截断 DMRG 初值的精确零元施加微扰以维持探索；`nqs_torch.objective.autoregressive_loss(model, x, c)` 则在互异基矢行 `x` 上以实/复 CI 系数 `c` 做监督预训练（结合 Born KL 散度与按教师权重加权的包裹相位误差）。
- **振幅步长渐进升温。** 在渐增学习率的同时反比下调 `phase_scale`，使相位在振幅大幅移动前先行对准：

```python
from nqs_torch.optimizer import MinSR

steps, warmup_steps = 500, 100
vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.05))
for step in range(steps):
    ramp = 0.25 + 0.75 * min(step / warmup_steps, 1.0)
    vmc.optimizer.param_groups[0]["lr"] = 0.05 * ramp
    vmc.preconditioner = MinSR(diag_shift=1e-3, phase_scale=2 / ramp)
    vmc.step(diagnostics=False)
```

### 固定样本直接相位求导

对具精确 `connections` 的厄米 Hamiltonian 与确定性固定支撑模型，`direct_energy_gradient` 在固定 Born 样本上沿连通边直接对相位差 $\phi(y) - \phi(x)$ 反向求导，同时保留标准对数模协方差项（[直接相位微分](https://arxiv.org/abs/2606.13912)）：

```python
from nqs_torch.estimator import direct_energy_gradient
from nqs_torch.gradient import trainable_parameters

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
energy, grads = direct_energy_gradient(H, model, state.sample(), parallel=state.parallel)
for p, g in zip(trainable_parameters(model), grads, strict=True):
    p.grad = g
optimizer.step()
state.reset()
```

## 抽样模式、精确对称掩码与自定义解码器

| `AutoregressiveSampler` 选项 | 行为说明 |
| --- | --- |
| `method="iid"` | 抽取 `n_samples` 条独立轨迹并按抽取顺序逐行返回。 |
| `method="tree"` | 以条件多项分布沿前缀树向下传播样本计数，每个互异叶节点仅返回一次并附带整数重数 `counts`，在集中分布上大幅减少重复前向。 |
| `chunk_size`、`memory_budget_bytes` | 限制并发前缀批大小、KV 解码缓存与抽样器工作区。 |
| `validate=True` | 逐批核对对称掩码、条件概率归一化以及采样 $\log\psi$ 与完整 `forward` 的一致性。 |

- **免枚举 Abelian 对称掩码。** `PrefixConstraint` 通过守恒电荷上的动态规划表屏蔽无法到达目标扇区的局域态，在远超枚举极限的 Hilbert 空间上严格保持 Abelian 对称。
- **前缀复用与自定义解码器。** `MCState` 将采样得到的中心 $\log\psi(x)$ 直接传入 `local_energy`，`Transformer(..., neighbor_cache_bytes=...)` 进一步在紧凑邻居间复用共享前缀历史。可通过 `Autoregressive(space, amplitude_model, phase_model=None)` 封装自定义因果网络，或实现 `conditional_log_probs` / `prepare_recurrent`（[src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py)）并开启 `validate=True` 核验。

---

相关文档：[Autoregressive VMC 示例](../../examples/autoregressive_vmc.py) · [开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样) · [Variational Monte Carlo](vmc.md) · [显存预算](memory.md)
