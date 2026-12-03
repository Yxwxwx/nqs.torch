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
sampled = local_energy(
    H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng
)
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

固定电子数的 RHF、UHF、GHF 与 DHF Hamiltonian 均支持分子 direct proposal（含兼容的对称扇区）。若自定义算符串依赖不同路径相消后才满足对称性守恒，请改用 `semistochastic`。[examples/semistochastic_local_energy.py](../../examples/semistochastic_local_energy.py)（需安装 `pyscf` 可选依赖）展示了逐行估计值与误差的直接对比。

## 性能控制与去重机制

- **执行后端分发。** 保持默认的 `execution="auto"`，系统会依据设备、dtype、内存布局与行宽自动选用压缩核函数与融合归约；传入 `execution="torch"` 可运行可移植的 PyTorch 张量路径作数值对照。
- **解码前筛选。** 在受支持的位压缩分子路径中，弱项的筛选与抽样直接在压缩占据字上完成，随后才解码目标组态。分子 direct proposal 会按积分模长排序候选激发，并在有界的高权重前缀中预先过滤占据冲突，同时保持完整弱尾被 proposal 覆盖。
- **分窗流式去重。** 压缩事件在有界显存窗口内流式处理；同一窗口内重复出现的目标组态只送入 `model` 求值一次，同时每条事件保留各自的矩阵元、抽样概率与所属行号用于最终归约。
- **前向分块与缓存。** `chunk_size` 限制每次模型前向的批大小。设置 `amplitude_cache_bytes > 0` 可在单次 `local_energy` 调用内跨窗口复用精确组态振幅，传入 `cache_info={}` 可查看命中与求值统计。Hamiltonian 的静态查找表会跨调用复用，而振幅缓存严格限定在当前调用生命周期内。

多 GPU 场景下，将中心组态切分到各 rank 并各自传入独立的 `torch.Generator` 即可；[VMC 驱动](vmc.md)会自动完成样本划分与带权归约。

## 接入自定义矩阵行

任意自定义对象都可以直接作为 `H` 传入 `local_energy`：

- 若使用 `exact` 或 `semistochastic`，只需提供 `dtype` 属性与 `connections(x, *, execution="auto")`，返回已合并且不含零元的 [`Connections`](hamiltonian.md#查询矩阵行)。
- 若还需支持 `direct`，则额外实现 `prepare_connections(*, threshold, device)`，返回包含 `deterministic(x)` 和 `draw(x, *, n_draws, generator)` 的计划对象；`draw` 返回 `ConnectionEvents`，其中提供实际 bra 系数以及单次尝试的无条件对数概率（计入空抽样）。

`Connections` 与 `ConnectionEvents` 的完整定义见 [src/nqs_torch/hamiltonian/__init__.py](../../src/nqs_torch/hamiltonian/__init__.py)。
