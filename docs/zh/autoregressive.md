# Autoregressive 波函数

[English](../autoregressive.md) · [技术文档](README.md)

`Transformer`、`RNN` 与 `MPSRNN` 将 Born 概率分布分解为因果条件概率之积：

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

并配以可选的可训练相位 $\phi(x)$。`AutoregressiveSampler` 直接按 $|\psi(x)|^2$ 抽取严格独立的组态样本，从根本上消除马尔可夫链的自相关与热化开销；局域能量与参数梯度则在完整的复波函数上求值。

```bash
python examples/autoregressive_vmc.py --model transformer
python examples/autoregressive_vmc.py --model rnn
python examples/autoregressive_vmc.py --model mps-rnn  # 需要安装 tensor-network 可选依赖
```

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
state = MCState(sampler, model, n_samples=2048, seed=42)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
VMC(H, state=state, optimizer=optimizer).run(n_steps=10)
```

## 解码器与相位网络选型

在保持同一 `AutoregressiveSampler` 与 `VMC` 驱动不变的前提下，可按体系结构自由切换模型：

- **因果 Transformer + 全组态相位（`Transformer`、`MLPPhase`）。** 对于具有复杂费米子符号结构的分子或关联体系，一体加性相位无法表达多体符号关联；可沿用 [QiankunNet](https://www.nature.com/articles/s41467-025-63219-2) 的因果概率 / 全局相位分工，传入 `Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))`。RTX 4090 D 上符合条件的 `float64` 增量推理会自动启用连续 KV 缓存与融合 LayerNorm。恢复历史 checkpoint 时请使用与保存时一致的相位结构。
- **循环门控网络（`RNN`）。** `RNN(H.space, hidden_size=64)` 通过共享 GRU 隐状态同时输出 Born 条件概率与局域相位（对各格点选中态输出做 $\pi\,\mathrm{Softsign}$ 求和；参见 [Hibat-Allah 等](https://arxiv.org/abs/2002.02973)）。亦可通过 `phase_model=module` 接入独立全局相位网络，或设 `complex_phase=False` 表示正波函数。整序列前向调用原生 PyTorch GRU，函数式求导变换则采用显式门控方程。
- **MPS 初始化的矩阵递推（`MPSRNN`）。** `MPSRNN(H.space, mps, edges=[(0, 3)])` 基于按格点排序的稠密开边界 `quimb` MPS 构造 [Wu 等](https://arxiv.org/abs/2507.19276) 的矩阵递推模型：构造时对 MPS 副本做右规范化，将额外长程前向边初始化为零，并在每个隐向量最后一次被消费后立即释放。若种子 MPS 完全位于目标扇区内，模型可精确重现归一化 MPS 的振幅与相位；若种子跨扇区，前缀掩码会逐格点局部重归一化（需要对未投影 MPS 做严格全局扇区投影抽样时，请改用[开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样)）。

## 稳定早期相位与振幅训练

当某组态的相位符号尚未对齐时，压低其振幅同样可能暂时降低能量期望；一旦若干前缀条件概率连乘变小，后续 Born 抽样便极难重新访问该组态（参见 [Ou 等](https://arxiv.org/abs/2510.02051) 与 [Jreissaty 等](https://arxiv.org/abs/2509.12365)）。库内提供三项机制改善初期收敛：

- **振幅/相位分速自然梯度（`phase_scale`）。** 单态 `SR`、`MinSR` 与 `MatrixFreeSR` 均支持 `phase_scale=s`（默认 `1.0`）：记中心化局域能量为 $u + iv$，自然梯度右端项缩放为 $2(u + i\,s v)$，同时保持完整 QGT 不变。独立振幅与相位网络可按受控的目标相对速率演进，共享主干则获得统一的联合方向（显式 TDVP 目标不受影响，多态求解要求 `phase_scale=1.0`）。
- **物理热启动（`MPSRNN`、`autoregressive_loss`）。** `MPSRNN(space, mps, init_noise=0.01)` 支持对右规范化张量施加一次性微扰（每行均方根范数 `0.01`，默认 `0.0`），防止截断 MPS 的严格零元阻断空间探索。对于一般自回归模型，`nqs_torch.objective.autoregressive_loss(model, x, c)` 接收互异基矢 `x` 与未归一化实/复 CI 系数 `c`，联合最小化 Born KL 散度与相对于最大权重组态的加权包裹相位平方误差（每次调用内部自动归一化教师权重，请传入完整稀疏 CI 表）。
- **振幅步长渐进预热。** 配合 SGD 逐步放大总学习率并成反比缩小 `phase_scale`，让相位在大幅度振幅迁移前率先对齐（续算时须按保存时的 `phase_scale` 重建求解器）：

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

### 有限样本下的直接相位微分

对于支撑集固定的确定性模型以及具备精确 `connections` 的厄米 Hamiltonian，`direct_energy_gradient` 在固定 Born 样本上沿非对角连接直接对相位差 $\phi(y) - \phi(x)$ 求导，振幅部分仍保留对数模长协方差（参见[直接相位微分](https://arxiv.org/abs/2606.13912)）。该一阶梯度接口需对邻居做反向传播、不经过 `MinSR`，且与 `local_energy(..., method="direct")` 相互独立：

```python
from nqs_torch.estimator import direct_energy_gradient
from nqs_torch.gradient import trainable_parameters

optimizer.zero_grad(set_to_none=True)
energy, grads = direct_energy_gradient(H, model, state.sample(), parallel=state.parallel)
for p, g in zip(trainable_parameters(model), grads, strict=True):
    p.grad = g
optimizer.step()
state.reset()
```

## 抽样模式、精确对称掩码与前缀复用

| `AutoregressiveSampler` 选项 | 行为说明 |
| --- | --- |
| `method="iid"` | 独立抽取 `n_samples` 条轨迹，按抽样顺序逐行返回。 |
| `method="tree"` | 沿前缀树用条件多项分布向下分配样本计数，每个唯一叶子组态仅返回一次并附带整数 `counts`——在严格保持同一 Born 分布的同时，大幅削减波函数高度集中体系（如分子活性空间）的重复前向求值。 |
| `chunk_size`、`memory_budget_bytes` | 约束并发前缀批大小、KV 解码缓存与抽样工作区显存。 |
| `validate=True` | 逐批核验对称性掩码、条件概率归一化以及抽样输出的 $\log\psi$ 是否与完整 `forward` 一致（接入自定义模型时建议开启）。 |

- **免枚举的 Abelian 对称性动态规划掩码。** 在归一化每一步条件概率前，`PrefixConstraint` 通过守恒量子数的动态规划可达表实时屏蔽无法抵达目标扇区的局域态，无需全局基矢编号即可支持异构局域维数与远超枚举极限的希尔伯特空间（每个可达前缀须至少保留一个 logit 有限的合法后继）。
- **KV 缓存与 `torch.compile`。** V100 上符合条件的 `float64` 形状在 counted-tree 抽样中使用跨兄弟分支共享的分页 KV cache，其余形状默认采用连续 KV cache（`cache="none"` 关闭缓存重算前缀；同时在模型与 sampler 设 `execution="torch"` 可切换至可移植参考实现）。对固定形状、二态局域基的纯张量条件模型，可通过 `AutoregressiveSampler(space, cache="none").compile()` 编译 IID 循环。
- **抽样至局域能量的对数振幅直通复用。** `MCState` 会将抽样阶段已算出的中心态 $\log\psi(x)$ 直接传入本步 `local_energy`：配合 `method="tree"` 与 `method="exact"` 时每个唯一中心仅求值一次（随机局域能量仍按 `counts` 为每次出现独立抽取弱尾）；为 `Transformer` 设置 `neighbor_cache_bytes` 还可在紧凑 exact 邻居间复用公共前缀历史。

## 接入自定义自回归或循环解码器

使用 `Autoregressive(space, amplitude_model, phase_model=None)` 即可封装任意因果网络：

- `amplitude_model` 接收右移 `int64[B, T]` 序列（首元 BOS token ID 为最大局域维数 `D`），输出实数 `[B, T, D]` logits；可选 `phase_model` 接收完整组态 `int64[B, L]` 并返回实数相位 `[B]`。
- 若自定义模型直接输出归一化条件对数概率，只需实现 `conditional_log_probs(prefix, *, site) -> float64[B, d_site]`（非法后继填 `-inf`），并可按 [src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py) 实现 `prepare_autoregressive` 支持增量缓存。
- 循环解码器可实现 `prepare_recurrent(self)`（或注册 `@prepare_recurrent.register(MyDecoder)`），返回包含每活跃行字节上界的 `RecurrentKernel(step, state_bytes, workspace_bytes)`：其中 `step(token, state, *, site)` 接收 `int64[B]` 与以 batch 为首维的隐状态 tuple（首格点为空 tuple），返回 `([B, D]` logits, 新隐状态 tuple`)，树分支、对称掩码与生命周期均由 sampler 自动接管。接入后请开启 `validate=True` 并与 `cache="none"` 对拍验证。

---

[自回归 VMC](../../examples/autoregressive_vmc.py) · [开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样) · [Variational Monte Carlo](vmc.md) · [显存预算](memory.md)

## 归一化密度的混合

从 `nqs_torch.models` 导入 `AutoregressiveMixture`。调用 `AutoregressiveMixture(space, [a, b], weights=(3, 1))` 得到正振幅波函数，Born 概率为两个分布按 0.75 和 0.25 加权之和。默认等权。采样器根据前缀重算各分量的后验权重，每个分量都应能在所有可达前缀提供归一化条件概率。该构造丢弃分量相位，支持独立采样和树采样。
