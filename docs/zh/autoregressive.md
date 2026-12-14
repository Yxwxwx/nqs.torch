# Autoregressive 波函数

[English](../autoregressive.md) · [技术文档](README.md)

`Transformer`、`RNN` 和 `MPSRNN` 将 Born 概率分布分解为因果条件概率之积：

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

其中 $\phi(x)$ 为可选的可训练相位网络。`AutoregressiveSampler` 直接按 $|\psi(x)|^2$ 抽取严格独立的样本，完全消除马尔可夫链的自相关；而 local energy 和参数梯度则基于完整的复波函数计算。

```bash
python examples/autoregressive_vmc.py --model transformer
python examples/autoregressive_vmc.py --model rnn
python examples/autoregressive_vmc.py --model mps-rnn  # requires the tensor-network extra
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

## 选择 decoder

替换上例中的模型即可复用 sampler 和 VMC driver。

- **Transformer** 对于分子符号结构，可从 `nqs_torch.models` 导入并使用 `Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))`。沿用 [QiankunNet](https://www.nature.com/articles/s41467-025-63219-2) 的分工，因果网络决定概率，独立相位网络读取完整组态。分子示例采用这一设置。恢复旧 checkpoint 时须重建原相位网络。符合条件的 RTX 4090 D FP64 增量推理使用连续 KV 存储和融合归一化。
- **GRU** 用 `RNN(H.space, hidden_size=64)` 共享 GRU 隐状态，联合学习 Born 条件概率和局域相位。对每个选中态的相位输出计算 π × Softsign，再沿格点求和。可用 `phase_model=module` 接入独立相位网络。正波函数可设 `complex_phase=False`。整段前向使用 PyTorch GRU，函数变换时显式计算门控。参见 [Hibat-Allah 等](https://arxiv.org/abs/2002.02973)。
- **MPS 初始化** 用 `MPSRNN(H.space, mps, edges=[(0, 3)])` 实现 [Wu 等](https://arxiv.org/abs/2507.19276) 的矩阵递推。输入按格点排序的稠密开边界 quimb MPS。模型对副本做右规范化，额外前向边从零开始，隐藏向量只保留到最后一次使用。初态完全位于目标扇区时，可重现归一化 MPS 及其相位。初态跨扇区时，掩码会逐前缀重新归一化。需要全局投影时请用 [MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样)。

## 稳定初期训练

当相位符号错误时，降低对应组态的振幅也可能暂时降低能量。几个偏小的条件概率连乘后，后续 Born 抽样很难再看到它。建议记录关键前缀的条件概率和相对相位，参考 [Ou 等](https://arxiv.org/abs/2510.02051) 和 [Jreissaty 等](https://arxiv.org/abs/2509.12365)。

- **分速 SR**。在单态 VMC 中，`SR`、`MinSR`、`MatrixFreeSR` 都接受 `phase_scale`，默认 1。令中心化 local energy 为 $u+iv$，求解目标改为 $2(u+i\,s v)$，保留完整 QGT。独立振幅和相位网络可以分速更新，共享网络仍求一个联合方向。$s$ 控制目标相位速度，实际位移还取决于投影、正则化和 optimizer。标准 MCState 的融合路径报告加权后驱动力的范数。显式 TDVP 目标保持原样，多态求解不接受非默认值。
- **物理初始化**。`MPSRNN(space, mps)` 保留扇区内的规范化种子。截断 MPS 的严格零点可能阻断探索，`init_noise=0.01` 可一次性扰动规范化张量，每行扰动的均方根范数为 0.01。默认 0，保留原始支撑。对其他模型，`nqs_torch.objective.autoregressive_loss(model, x, c)` 接受同一基下互异组态和未归一化实数或复数 CI 系数。损失为 Born KL 加权重归一化的相对相位平方误差，以最大系数为相位基准。忽略零系数，要求模型在其余行有非零振幅。传入完整稀疏表，每次调用会重新归一化教师权重。
- **短时预热**。[可运行示例](../../examples/autoregressive_sr.py) 用 quimb DMRG 初始化，加 `--distill` 时先向 GRU 传递采样到的系数。示例用 SGD 逐渐放开振幅步长，同时保持相位目标步长不变。恢复时按保存时的 `phase_scale` 创建求解器，随后按恢复的迭代数继续调度。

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

### 有限抽样下的相位梯度

[直接相位导数](https://arxiv.org/abs/2606.13912)对固定 Born 样本计算每条连接的相位差导数，振幅仍用协方差。适用于确定性模型、固定支撑和提供精确 `connections` 的 Hermitian Hamiltonian。它需要邻居反向传播，在接近本征态时未必降低方差。以下为独立的普通 optimizer 更新，不接入 MinSR，也与 local energy 的 `method="direct"` 无关。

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

递归 amplitude decoder 可实现 `prepare_recurrent(self)`，或从 `nqs_torch.wavefunction` 导入并注册 `@prepare_recurrent.register(MyDecoder)`。返回 `RecurrentKernel(step, state_bytes, workspace_bytes)`，两个字节数均按每个活跃行计。`step(token, state, *, site)` 接收 `int64[B]`（首次为 BOS，之后为上一格点的 ID）和初始为空的 tuple，返回实 logits `[B,D]` 和同设备上以 batch 为首维的张量 tuple。sampler 管理分支、掩码及状态生命周期。接入时打开 `validate=True` 并用 `cache="none"` 对拍。

---

相关示例与文档：[自定义条件模型](../../examples/custom_autoregressive.py) · [分子 autoregressive VMC 与续算](../../examples/molecular_autoregressive_vmc.py) · [开边界 MPS 精确抽样](tensor_network.md#开边界-mps-精确抽样) · [分布式 VMC](vmc.md) · [显存预算](memory.md)
