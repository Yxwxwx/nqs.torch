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

### 四态分子 Transformer

[examples/molecular_transformer.py](../../examples/molecular_transformer.py) 将每个空间轨道的占据编码为 `0=空, 1=α, 2=β, 3=双占`，采用四头 Pre-LN 因果解码器并搭配全构型相位网络 `MLPPhase(H.space.dims, hidden_sizes=(32,) * 4, activation="relu")`（参考 [公开架构](https://arxiv.org/abs/2609.02929)）。归一化前，后缀可达性表精确屏蔽非法分支以严格保持 $(N_e, 2S_z)$ 与已声明的 `AbelianPG` 点群不可约表示（总自旋 $S$ 不受约束）。

### 固定总自旋的行列式抽样

`SpinAdaptedTransformer` 提供与 `SpinAdaptedNNBF` 互补的**严格 $SU(2)$ 自旋适配自回归路线**——同时守恒总自旋 $S$、粒子数 $N_e$、自旋投影 $2M$ 与点群对称性，并支持基态 VMC 与多态 `ExcitedVMC` 中的直接归一化物理构型抽样（[examples/spin_adapted_transformer.py](../../examples/spin_adapted_transformer.py)、[examples/ar_marginal_nes.py](../../examples/ar_marginal_nes.py)）：

```python
from nqs_torch.models import SpinAdaptedTransformer
from nqs_torch.sampler import AutoregressiveSampler

model = SpinAdaptedTransformer(H.space, two_s=0, d_model=16, n_layers=2, tail_hidden=32)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
batch, _ = sampler.sample(model, n_samples=4096)  # 直接抽取精确归一化单重态行列式
```

- **相干 Clebsch–Gordan 自旋耦合。** 三值因果解码器在精确后缀对称掩码下先抽取空间占据 $a$，再输出顺序耦合自旋基 $C$ 下的归一化复系数 $c$，按条件概率 $|(Cc)_\sigma|^2$ 相干抽取自旋串 $\sigma$（即使一维自旋块也保留物理相位；高填充时沿用电子表象，无需粒子—空穴变换）。
- **支撑正则化（`spatial_prior`）。** 可选 `spatial_prior=ε`（默认 `0.0`）在归一化波函数内部将学习到的空间概率与前缀均匀合法分布混合（抽样与振幅求值均使用同一混合分布的平方根），用于改善高度分离支撑上的重叠。
- **前缀树注意力与压缩自旋 MinSR。** 在 `execution="auto"` 下，兼容的 FP64 推理批次跨空间占据共享公共前缀（启用动态前沿 Triton 内核与 Ada SM89 受预算约束的 FP64 投影），复数 `MinSR` 对共享占据的自旋系数仅求导一次并经固定实线性映射还原行列式 Jacobian（`execution="torch"` 强制走逐行参考路径）。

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
