# 批量 local energy

[English](../local_energy.md) · [技术文档](README.md)

`local_energy(H, model, x)` 对一批组态 `x`（`int64[batch, sites]`）计算局域能量：

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)}$$

其中 `model` 可以是任意确定性的 PyTorch `nn.Module` 或可调用对象，返回位于 `x` 同一设备上的 `logψ[batch]`：实数输出表示严格正振幅（$\log\psi$），复数输出表示 $\log|\psi| + i\phi$。

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x, chunk_size=1024)
rng = torch.Generator(device=x.device).manual_seed(42)
sampled = local_energy(H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng)
```

返回值严格保持输入 `x` 的顺序与重复行，在 `float64` 或 `complex128` 精度下以 log-sum-exp 缩放累加，且对角项只计入一次。邻居处于波函数节点（$\log|\psi(y)| = -\infty$）时贡献为零；中心组态落在节点上时会抛出 `ValueError` 并指出具体行号。计算在 `torch.no_grad()` 下执行，不改变模型当前的 train/eval 状态。

## 选择估计器

| `method` | 计算策略 |
| --- | --- |
| `exact` | 精确累加所有非零矩阵元 $H_{xy}$。适合稀疏格点模型、小分子以及参考基准核对。 |
| `semistochastic` | 先生成并合并整行矩阵元，将对角项与强非对角项（$\lvert H_{xy}\rvert \ge \tau$）精确求和，再按模长对弱尾项（$\lvert H_{xy}\rvert < \tau$）做重要性抽样。 |
| `direct` | 无需枚举弱非对角行：保留确定性核心部分，其余弱项直接由预编译 proposal 抽取（分子使用激发表，自定义算符串使用路径系数上界）。 |

当 `threshold=0` 时一律走精确求值，不消耗 `generator`。当阈值 $\tau > 0$ 时，对每个存在弱尾的中心组态有放回地尝试 `n_draws` 次。每次有效抽样采用实际 bra 矩阵元 $h$ 与无条件 proposal 概率 $p$，其贡献为

$$\frac{h}{n_{\mathrm{draws}}\,p}\,\exp\!\bigl(\log\psi(y) - \log\psi(x)\bigr)。$$

空抽样（null attempt，例如 `direct` 模式中被泡利不相容阻挡的激发）同样计入 `n_draws` 且贡献为零；将其纳入无条件概率分布 $p$ 可保证估计器严格无偏，而无需为每个组态计算合法跃迁的归一化常数。`x` 中重复出现的中心组态各自使用独立的随机抽样序列。在新体系上选取 `threshold` 和 `n_draws` 时，建议先用一小批样本对比 `method="exact"`，权衡耗时与估计误差。

大体系建议先用 `semistochastic` 和正阈值。若完整矩阵行生成占用大部分时间，再尝试 `direct`。若耗时主要来自不同邻居的波函数前向，只加速矩阵行生成的收益就会有限。两种 proposal 在相同抽样次数下方差可能不同，建议用一小批 `exact` 结果比较**等耗时的误差**。

分子 `direct` 按当前占据计算单激发，双激发借鉴 [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576) 的有序轨道对列表。这里的阈值作用于矩阵元模长，只划分工作，弱尾全部保留在抽样分布中。支持的 GPU 路径压缩各占据轨道对的强项列表，利用空出的槽位提前过滤较大弱积分中的 Pauli 冲突。更远的尾部仍可能抽到无效激发。更换 proposal 布局或后端后，同一种子下的单次结果可能改变。

固定电子数的 RHF、UHF、GHF 与 DHF Hamiltonian 均支持分子 direct proposal（含兼容的对称扇区）。若自定义算符串依赖不同路径相消后才满足对称性守恒，请改用 `semistochastic`。[examples/semistochastic_local_energy.py](../../examples/semistochastic_local_energy.py)（需安装 `pyscf` 可选依赖）展示了逐行估计值与误差的直接对比。

`apply_operator` 和 `MultiState.action_method` 的多列作用支持同样三种模式。Packed 分子 semistochastic 按守恒的轨道对电荷存储双电子矩阵元，可分段扫描大候选行，沿用原整数 CDF 和抽取概率。Direct 在各列共享 Hamiltonian 的提议。

`local_energy` 和多列 `apply_operator` 的 `semistochastic` 路径在适合紧凑存储的 NVIDIA 批次上，可以利用当前中心组态的占据频率。记 $c_j(a)$ 为格点 $j$ 上标签 $a$ 的次数，将弱项权重 $|H_{xy}|$ 与 $|H_{xy}| \prod_j \sqrt{c_j(y_j)+1/2}$ 分别归一化后等比例混合。抽样前固定分布，按实际整数 CDF 区间校正原有带符号或复数矩阵元。改变批次或可用工作区可能改变具体抽样结果。大表和多字组态沿用按矩阵元绝对值抽样的路径。建议用精确作用核对自己模型的方差。

## 性能控制与去重机制

- **执行后端分发。** 保持默认的 `execution="auto"`，系统会依据设备、dtype、内存布局与行宽自动选用压缩核函数与融合归约；传入 `execution="torch"` 可运行可移植的 PyTorch 张量路径作数值对照。
- **解码前筛选。** 在受支持的位压缩分子路径中，弱项的筛选与抽样直接在压缩占据字上完成，随后才解码目标组态。分子 direct proposal 会按积分模长排序候选激发，并在有界的高权重前缀中预先过滤占据冲突，同时保持完整弱尾被 proposal 覆盖。
- **分窗流式去重。** 压缩事件在有界显存窗口内流式处理；同一窗口内重复出现的目标组态只送入 `model` 求值一次，同时每条事件保留各自的矩阵元、抽样概率与所属行号用于最终归约。
- **前向分块与缓存。** `chunk_size` 限制每次模型前向的批大小。设置 `amplitude_cache_bytes > 0` 可在单次 `local_energy` 调用内跨窗口复用精确组态振幅，传入 `cache_info={}` 可查看命中与求值统计。Hamiltonian 的静态查找表会跨调用复用，而振幅缓存严格限定在当前调用生命周期内。

多 GPU 场景下，将中心组态切分到各 rank 并各自传入独立的 `torch.Generator` 即可；[VMC 驱动](vmc.md)会自动完成样本划分与带权归约。显存受限时，可传入 [`MemoryPolicy`](memory.md) 分别约束行去重窗口与前向分块上限。

在兼容的 NVIDIA 设备上，三条路径都可以将实数局域算符串编译为占据条件、位翻转与符号掩码。每个局域跃迁必须能用固定翻转和线性奇偶符号表示，且局域态编码为每站点一位或两位。无法表示时自动使用原有行生成器。

## 接入自定义矩阵行

`exact` 和 `semistochastic` 接受提供 `dtype` 和 `connections(x)` 的自定义 Hamiltonian。行查询返回 [`Connections`](hamiltonian.md#查询矩阵行)，也可接收 `execution` 参数。估计器会自动对组态去重，并在符合条件的 compact exact rows 上使用共享归约。若提供兼容的 `H.space`，去重可利用各站点的局域维数。

自定义高性能行算子时，实现 `prepare_rows(*, device, execution)`，或通过 `nqs_torch.hamiltonian.prepare_rows.register(YourType)` 注册 adapter。每次调用按设备选择一次求值器。返回的 `PreparedRows(evaluate, capacity=...)` 中，`evaluate(x)` 生成同一批精确 bra rows，`capacity` 可声明任意一行的非零非对角项数上界，用于限制工作区和选择兼容 NVIDIA 布局的融合分段归约。返回 `None` 时使用 `connections`。用 `execution="torch"` 做 portable 对照。

求值器可返回 `Connections` 或 `PackedRows(centers, PackedConnections(diagonal, row_offsets, states, values), bits)`。Packed rows 对每个中心和目标组态各用一个有符号 `int32` 或 `int64` 字，第一站点位于最低位，每站点占一位或两位。所有张量位于输入设备，CSR offsets 从零开始、以非对角项总数结束。解码、波函数求值和归约由估计器完成。 [可运行的 packed row adapter 示例](../../examples/custom_hamiltonian_rows.py)。

使用 `direct` 时，实现 `prepare_connections(*, threshold, device)` 或通过 `nqs_torch.hamiltonian.prepare_connections.register(YourType)` 注册 adapter。返回的 proposal 提供两个方法。

- `deterministic(x)` 返回对角项和包含所有确定性非对角事件的 `ConnectionEvents`。
- `draw(x, *, n_draws, generator)` 在没有弱项时返回 `None`，否则返回带实际 bra 系数及无条件对数概率的 `ConnectionEvents`。合并同一事件的重复抽样时填入 `count`。`local_energy` 和 `apply_operator` 均接受任意事件顺序，重复次数只计入一次。

若要共用中间量，可以额外实现 `sample_events(x, *, n_draws, generator)`，一次返回 `(diagonal, strong, weak)`。只提供完整矩阵行时可用 `exact` 和 `semistochastic`，选择 `direct` 需要 proposal。
