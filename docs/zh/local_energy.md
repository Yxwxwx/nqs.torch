# 批量 local energy

[English](../local_energy.md) · [技术文档](README.md)

`local_energy(H, model, x)` 对一批组态 `x`（`int64[batch, sites]`）计算局域能量：

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)}，$$

其中 `model` 可为任意返回同设备 `logψ[batch]` 的确定性 PyTorch `nn.Module` 或可调用对象（正波函数返回实数 $\log\psi$，复波函数返回 $\log|\psi| + i\phi$）。面向[激发态与多态 VMC](excited_states.md) 的多列算符作用 `apply_operator` 与 `apply_operator_pair` 共享完全相同的三种估计模式。

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x, chunk_size=1024)
rng = torch.Generator(device=x.device).manual_seed(42)
sampled = local_energy(H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng)
```

输出严格保持输入 `x` 的行序与重复中心，在 `float64` 或 `complex128` 精度下采用 log-sum-exp 缩放归约（对角元仅计入一次）；落在波函数节点（$\log|\psi(y)| = -\infty$）上的邻居贡献为零，中心组态落在节点上则抛出指明行号的 `ValueError`。整套求值在 `torch.no_grad()` 下运行，不改变模型当前的 train/eval 状态。

## 估计器选型（`exact`、`semistochastic`、`direct`）

| `method` | 计算策略与适用场景 |
| --- | --- |
| `exact` | 精确累加全部非零矩阵元 $H_{xy}$。适合稀疏格点、小活性空间、TDVP 与数值对拍（`threshold=0` 时一律走 `exact` 且不消耗 `generator`）。 |
| `semistochastic` | 生成并合并矩阵行后，对角项与强连接（$\lvert H_{xy}\rvert \ge \tau$）精确求和，弱尾（$\lvert H_{xy}\rvert < \tau$）做重要性抽样。当耗时主要在邻居波函数前向时，建议大分子体系首选此模式。 |
| `direct` | 保留确定性强核心，弱项直接从预编译 proposal 抽取而无需生成完整矩阵行。当完整矩阵行枚举本身成为瓶颈时更具优势。 |

当 $\tau > 0$ 时，每个含非空弱尾的中心组态独立有放回抽取 `n_draws` 次（`x` 中重复行各自独立抽取）。单次有效事件（真实 bra 矩阵元 $h$、无条件提议概率 $p$）贡献为

$$\frac{h}{n_{\mathrm{draws}}\,p}\,\exp\!\bigl(\log\psi(y) - \log\psi(x)\bigr)；$$

被泡利不相容阻挡的空尝试同样计入 `n_draws` 且贡献为零，使估计器无需逐组态重算合法跃迁归一化常数即可严格无偏。在新体系调参时，请用一小批 `method="exact"` 结果为基准比较不同方案在**相等运行时间下**的均方误差。

### 分子与多列作用的提案优化

- **Heat-bath 分子 `direct` 提案。** 支持固定电子数的 RHF、UHF、GHF 与 DHF Hamiltonian（含兼容对称扇区）：单激发按当前占据态直接生成，双激发沿用 [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576) 的有序轨道对表。符合条件的 GPU 计划会压缩强项列表并在高权重弱项前缀中预先剔除泡利冲突，同时将完整弱尾保留在抽样概率律中（若自定义算符串需靠多路径相消才守恒对称荷，请使用 `semistochastic`）。
- **占据频率加权 `semistochastic` 与多列分段扫描。** 位压缩分子 `semistochastic` 按守恒轨道对荷组织双电子项，可在精确整数 CDF 下分段扫描超大候选行。对于紧凑 NVIDIA 批次，`local_energy` 与多列 `apply_operator` 还可将模长权重 $|H_{xy}|$ 与当前批次格点占据频率加权项 $|H_{xy}|\prod_j\sqrt{c_j(y_j) + 1/2}$ 等比混合，并按精确整数 CDF 区间宽度还原带符号或复矩阵元。

## 有界窗口去重、振幅缓存与 GPU 位运算下沉

- **解码前筛选与流式去重。** 在默认 `execution="auto"` 下，位压缩分子路径直接在压缩占据字上筛选与抽样弱项，符合 1–2 比特翻转与奇偶符号规则的实数局域算符串也会在 NVIDIA GPU 上直接编译为位掩码操作（`execution="torch"` 切换至可移植张量参考实现）。目标组态按 [`MemoryPolicy`](memory.md) 约束的有界窗口流式去重，同一窗口内的重复邻居仅送入 `model` 前向一次。
- **前向分块与调用内缓存。** `chunk_size` 限制模型单次前向批量；设 `amplitude_cache_bytes > 0` 可在单次 `local_energy` 调用内跨窗口缓存精确振幅（传入 `cache_info={}` 可读取命中率与规划分块参数）。

## 接入自定义矩阵行

- **完整矩阵行提供者（`exact` 与 `semistochastic`）。** 任何具备 `H.dtype` 与返回 [`Connections`](hamiltonian.md#查询矩阵行) 的 `H.connections(x)`（及可选 `H.space`）的对象均可直接接入。如需按设备挂载高性能行生成器，可实现 `prepare_rows(*, device, execution)` 或注册 `@nqs_torch.hamiltonian.prepare_rows.register(YourType)`，返回 `PreparedRows(evaluate, capacity=...)`（`capacity` 声明每行非零非对角元上界以启用 GPU 融合分段归约；`evaluate(x)` 可返回标准 `Connections` 或 1–2 比特位压缩 `PackedRows(centers, PackedConnections(...), bits)`）。
- **直接抽样提案（`direct`）。** 实现 `prepare_connections(*, threshold, device)` 或注册 `@nqs_torch.hamiltonian.prepare_connections.register(YourType)`，返回同时具备 `deterministic(x) -> (diagonal, strong_events)` 与 `draw(x, *, n_draws, generator) -> ConnectionEvents | None`（及可选单遍 `sample_events(x, *, n_draws, generator)`）的 proposal 对象。

压缩构型从最低位存放格点 0。单字使用一维有符号整数张量（能容纳时可用 int32，或用 int64）。更长的构型用 int64 张量，中心与目标分别为 `[字数, 批量]` 和 `[字数, 边数]`，第一个字存放低编号格点。对于二态或四态格点，`pack_configurations(space, x).mT.squeeze(0)` 可生成两种布局。保持 bra 行偏移与系数顺序。半随机估计先抽样再去重，重复抽到的 ket 保留各自权重，仅共用解码后的构型。

定宽矩阵行可以返回 `PackedRows(centers, PaddedConnections(diagonal, targets, values), bits)`。`values` 形状为 `[batch, slots]`，填充槽的权重为零，`capacity` 需包含填充槽。压缩目标与权重同形，多字时在最前面增加字轴，也可展平最后两轴。模型前向前会屏蔽零权重槽。符合条件的 GPU 精确归约可直接使用此布局，采样与精确对角化按行顺序压缩。

在 NVIDIA GPU 上计算 `semistochastic` 局域能量时，声明行容量允许估计器按工作区和 `chunk_size` 合并多个小批次的矩阵行查询。各窗口沿用原来的随机抽样。重复抽取较多时，估计器可以在解码目标前把实际命中次数计入事件权重。冻结波函数时，`apply_operator` 对独立抽样和系统抽样也能合并重复事件。浮点求和次序会随之改变，可用 `execution="torch"` 核对未合并事件的结果。

[自定义自旋链矩阵行](../../examples/custom_rows.py) 展示如何把含复数项的泡利哈密顿量与普通 PyTorch 模块组合。它用单自旋翻转的解析式核对位压缩与通用路径，检查 SR 和 MinSR 方向，再执行一次采样 VMC 更新。可直接用 Python 运行，也可用 `torchrun --standalone --nproc-per-node=2 examples/custom_rows.py`。
