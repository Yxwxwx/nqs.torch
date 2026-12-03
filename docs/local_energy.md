# 批量精确与半随机局域能

`local_energy(H, model, x)` 返回每个输入中心的局域能 `(Hψ)(x)/ψ(x)`。输入 `x[B,L]` 是整数站点组态，`model(x)` 是同设备的 `logψ[B]`。返回实数时代表正振幅。负实振幅或复数振幅通过复相位表示。所有归约使用 FP64 或 complex128。中心振幅为零时报原始输入行号，邻居振幅为零时贡献为零。调用在 `no_grad` 下工作，并保留模型当前的训练或推理模式。

同一估计器可直接接受[自定义算符串](hamiltonian.md)和[分子积分](molecular_local_energy.md)构造的 H。

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x)
rng = torch.Generator(device=x.device).manual_seed(20261128)
sampled = local_energy(
    H,
    model,
    x,
    method="semistochastic",
    threshold=0.01,
    n_draws=100,
    generator=rng,
)
direct = local_energy(
    H,
    model,
    x,
    method="direct",
    threshold=0.01,
    n_draws=100,
    generator=rng,
)
```

[氢开链单文件示例](../examples/semistochastic_local_energy.py)使用可选 PySCF 生成积分，并打印逐行估计值与统计误差。

## 提案与阈值

| 模式 | 确定性贡献 | 弱项抽样 |
| --- | --- | --- |
| `exact`（默认） | 所有矩阵元 | 无 |
| `semistochastic` | 对角与合并消零后满足 `abs(Hxy) >= threshold` 的非对角项 | 由完整行按弱矩阵元绝对值抽样 |
| 自定义 H 的 `direct` | 对角与单路径上界不小于阈值的算符槽 | 按小槽的静态上界抽取编号，再求该槽的实际复系数 |
| 分子的 `direct` | 对角与满足模阈值的单、双激发 | 合并弱单激发、已筛占据的高权重弱双激发及各已占源对的静态尾部分布 |

三种模式都只在对角加入一次常数，`H.connections` 和 ED 始终计算精确矩阵元。非零阈值决定如何分配工作。阈值单位与 H 相同，分子通常用 Hartree。阈值为零时走精确路径。弱项有放回抽 `n_draws` 次，每次有效事件贡献 `h * exp(logψ_y - logψ_x)/(n_draws * p)`。重复命中可以合并计数。无效目标占用一次尝试且贡献为零，概率和分母由原始提案定义。按权重构建整数累积分布，为每个非零事件预留一个随机数刻度。重要性权重使用实际刻度概率，极小权重仍可抽到。空尾直接返回确定性部分。有弱分布时 `n_draws=0` 报错。

自定义 direct 支持现有 Q 直积和显式宇称，费米符号沿用原算符计划。一条路径的矩阵元与提案概率对应同一条路径，多条路径共享目标时只复用振幅。需要跨路径相消才能守恒的 H 用 `semistochastic`。分子 direct 支持固定电子数的 RHF、UHF、GHF 和 DHF，包含兼容的阿贝尔点群和部分点群扇区。实数与复数矩阵元都按模分强弱，计算贡献时使用带符号或复相位的原始 bra 系数。未固定电子数的分子 H 可用 `semistochastic`。

分子提案预先按双激发积分的模排序。每个已占源对检查最多 16 个权重最大的弱目标，并在抽样前剔除其中的占据冲突。余下目标用静态尾分布抽取，命中占据冲突时计一次空投。这个有限筛选降低空投带来的方差，完整的弱尾仍有概率被选中。

在支持的 NVIDIA 设备上，固定自旋扇区的实系数分子行可用 Triton 计算和抽样。半随机路径先计算矩阵元，在筛选后才生成邻居。直接路径从已占源对访问强项和有界的弱项前缀。两者可用一个或两个 64 位字表示占据。累积约 100 万个压缩连接事件或到达输入末尾时，对当前窗口去重，再按前向批次解码。重复事件仍使用各自的权重与行归约。最终仍以标准整数站点张量调用用户模型。

用户通过 `method` 选择估计器。默认执行根据设备、数据类型、组态布局和已加载的算子自动派发，每个估计器都沿用同一个用户模型合约。常规调用无需设置内核参数。`execution="torch"` 是便携的张量对照路径。

每个模型前向最多处理 `chunk_size` 个组态，估计器另按连接预算分块。连接提案可以重用。H 缓存最近使用的设备和阈值的只读表，模型振幅仅在一次调用内重用。重复输入中心独立抽样，输出保持输入顺序。固定设备、版本、输入布局、分块和生成器状态可重放。分布式调用由调用端分片中心，并给每个 rank 分配独立的生成器。exact 不消耗随机数。

## 接入自定义行提供者

独立类型只需提供 `dtype` 与 `connections(x)`。支持后端选择的行提供者可声明关键字参数 `execution`，估计器会传入调用者的选择。行提供者负责验证自己的物理空间，合并同一目标并消零，返回 `nqs_torch.hamiltonian.Connections`。该接口适用于 `exact` 与 `semistochastic`。覆盖内置 H 的矩阵行后，若要使用 `direct`，还需提供与新矩阵行相符的提案。

对于未公开 Python 签名的原生绑定，局域能沿用 `connections(x, execution=...)`，全空间期望值和 ED 调用 `connections(x)`。一个签名为 `connections(x, *, execution="auto")` 的 Python 方法可同时用于这三条路径。

自带直接提案的对象可再提供 `prepare_connections(*, threshold, device)`，返回具有下列方法的只读计划。

- `deterministic(x)` 返回 `(diagonal, events)`，其中 `diagonal[B]` 含精确对角与常数。
- `draw(x, *, n_draws, generator)` 对每个有尾部的中心产生指定次数的尝试，返回有效事件。完全没有弱分布时可返回 `None`。有弱分布而次数为零时应报错。

`nqs_torch.hamiltonian.ConnectionEvents` 按顺序接收 `rows[N]`、`states[N,L]`、`values[N]`、可选的 `log_probability[N]` 和 `count[N]`。前两项是同设备 int64 张量。`values` 是实际 bra 系数。`draw` 提供一次尝试的无条件对数概率，归一化包括无效尝试。`count` 默认每条记录为一次命中。准备计划时无需接收模型或生成器。

## 实测适用范围

在 H₈ 开链的自定义算符串、128 个相位模型中心、阈值 0.01 Eh 和每行 100 次尝试下，CPU 的 direct 用时中位数为 8.6 ms，整行后抽样为 32.8 ms。对带相同模型的 32 个独立 Born 块，用时乘块均值方差降低约 4 倍。

在 V100 上，H₃₂ 开链、2048 个中心、冻结的 FP64 NNBF、阈值 0.01 Eh 时，`semistochastic` 用时约 113 ms。`direct` 的每行尝试数从 100 调到 108 后，精确探针的理论条件误差相近，用时约 101 ms。

在相同全局批量、每行 100 次尝试下，NNBF 的 `direct` 从单卡 102 ms 降到四卡 26.5 ms，包含能量汇总通信。H₅₀ 相位模型的 8192 个中心在四卡上用时约 768 ms（`semistochastic`）和 459 ms（`direct`）。分片和随机流由调用端管理。

低连接数或一次性的调用仍适合从默认 exact 开始。direct 有一次性的提案建表开销。比较随机模式时，应同时测总耗时和目标误差。阈值提高或尝试数减少会改变估计方差，尤其是在接近波函数结点时。

### 一次估计中的振幅复用

`amplitude_cache_bytes` 给同一调用的跨窗口振幅表设置字节上限，默认 0。`cache_info={}` 可以接收命中数、实际求值行数和驻留字节。重复随机事件仍独立生成，其矩阵元、概率与行索引随事件保留。压缩抽样的组内方差与估计器扩展见[自回归观测统计](autoregressive.md)。
