# Autoregressive 波函数

[English](../autoregressive.md) · [技术文档](README.md)

`Transformer` 将 Born 概率分布分解为因果条件概率之积：

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

其中 $\phi(x)$ 为可选的可训练相位网络。`AutoregressiveSampler` 直接按 $|\psi(x)|^2$ 抽取严格独立的样本，完全消除马尔可夫链的自相关；而 local energy 和参数梯度则基于完整的复波函数计算。

```bash
python examples/autoregressive_vmc.py
```

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
state = MCState(model, sampler, n_samples=2048, seed=42)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
VMC(H, state=state, optimizer=optimizer).run(n_steps=10)
```

## 抽样模式、对称性掩码与显存控制

| 选项 | 作用说明 |
| --- | --- |
| `method="iid"` | 独立抽取 `n_samples` 个样本，按抽样顺序逐行返回。 |
| `method="tree"` | 沿前缀树用条件多项分布（multinomial）向下分配样本计数，每个不同叶子组态仅返回一次并附带整数出现次数。其样本分布与 IID 严格一致，但在波函数权重集中（如分子体系）时可大幅减少重复前向求值。 |
| `chunk_size`、`memory_budget_bytes` | 限制同批并发前缀数，并约束解码缓存、输出与 sampler 工作区大小。模型参数与 PyTorch 显存分配器的开销另计。 |
| `validate=True` | 校验对称性掩码、条件概率归一化以及抽样返回的对数振幅是否与完整 `forward` 一致。首次接入自定义模型时建议开启。 |

在归一化每个条件概率之前，`H.space` 会先屏蔽无法到达目标对称扇区的非法后继。由于可达性通过守恒量子数的动态规划表实时追踪，无需对全扇区编号，因此可直接处理异构局域维数以及大到无法枚举的希尔伯特空间。每个被访问的前缀都须至少存在一个 logit 有限的合法后继。

## 前缀复用与编译

- **KV 缓存。** 在符合条件的 V100 `float64` 形状上，counted-tree 抽样采用跨兄弟分支共享的分页 KV cache：每个前缀只需写入一次注意力历史，所有后代直接读取祖先页。其余形状默认使用连续 KV cache。设 `cache="none"` 可关闭缓存重算历史；在模型和 sampler 上同时设 `execution="torch"` 可运行可移植参考路径（注意：改变缓存或执行路径可能改变随机数的消费顺序）。
- **编译二态 IID 循环。** 对于固定形状、二态局域基且条件计算为纯张量操作的模型，可通过 `AutoregressiveSampler(space, cache="none").compile()` 使用 `torch.compile` 编译 IID 抽样循环，测速时请将首次编译耗时单独计出。
- **从抽样到 local energy 的复用。** `MCState` 可直接把抽样阶段得到的中心组态 $\log\psi$ 传递给本步 `local_energy`。配合 `method="tree"` 与精确 local energy 时，每个唯一中心只求值一次；配合随机 local energy 时，重复出现的中心仍各自保留独立的弱尾抽样。对于紧凑 exact 矩阵行，在 `Transformer(..., neighbor_cache_bytes=...)` 中设置预算还可在邻居组态间复用公共前缀历史。

## 接入自定义 autoregressive 网络

可用 `Autoregressive(space, amplitude_model, phase_model=None)` 封装任意因果网络：

- `amplitude_model` 接收右移后的 `int64[B, T]` token 序列（起始 BOS token ID 等于最大局域维数 `D`），输出实数 `[B, T, D]` logits。
- 可选的 `phase_model` 接收完整组态 `int64[B, L]`，为每行返回一个实数相位。

如果你的模型本身直接输出归一化条件概率，只需实现 `conditional_log_probs(prefix, *, site)`，返回同设备的 `float64[B, d_site]`（非法后继填 `-inf`）。若希望进一步支持增量缓存解码，可参照 [src/nqs_torch/wavefunction.py](../../src/nqs_torch/wavefunction.py) 实现 `prepare_autoregressive`。

---

相关示例与文档：[自定义条件模型](../../examples/custom_autoregressive.py) · [分子 autoregressive VMC 与续算](../../examples/molecular_autoregressive_vmc.py) · [开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样) · [分布式 VMC](vmc.md)

在采样 VMC 中，[每个 rank 的显存预算](memory.md)还可约束内置 sampler 的解码工作区。
