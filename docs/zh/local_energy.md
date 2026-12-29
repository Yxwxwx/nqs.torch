# 批量 local energy

[English](../local_energy.md) · [技术文档](README.md)

`local_energy(H, model, x)` 在批量组态 `x`（`int64[batch, sites]`）上计算局域能量

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)},$$

适用于任何在 `x.device` 上返回 `logψ[batch]` 的确定性 PyTorch `nn.Module` 或可调用对象（正态返回实数 $\log\psi$，带符号或复态返回 $\log|\psi| + i\phi$）。面向 [多态激发态 VMC](excited_states.md) 与后处理读出的多列原始算符作用 $e^{-s}(\hat{H}\psi_a)(x)$ 通过 `apply_operator` 与 `apply_operator_pair` 共享相同的估计模式（`exact`、`semistochastic`、`systematic`、`direct`）。

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x, chunk_size=1024)
rng = torch.Generator(device=x.device).manual_seed(42)
sampled = local_energy(H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng)
```

输出严格保持 `x` 的行顺序与重复中心组态；内部通过 log-sum-exp 缩放以 `float64` 或 `complex128` 累加，对角项仅计一次；位于波函数节点（$\log|\psi(y)| = -\infty$）上的邻居贡献为零，而中心组态位于节点上则抛出带具体下标的 `ValueError`。求值全程在 `torch.no_grad()` 下执行，不改变模型的 `train`/`eval` 状态。

## 选择估计模式（`exact`、`semistochastic`、`direct`）

| `method` | 策略与适用场景 |
| --- | --- |
| `exact` | 精确累加全部非零矩阵元 $H_{xy}$。稀疏格点模型、中小型活性空间、TDVP 及基准核对的默认选项（`threshold=0` 始终走 `exact` 且不消耗 `generator`）。 |
| `semistochastic` | 生成合并后的矩阵行，对角元与强耦合项（$\lvert H_{xy}\rvert \ge \tau$）精确求和，弱尾项（$\lvert H_{xy}\rvert < \tau$）做重要性抽样。波函数前向开销占主导的大分子体系推荐首选。 |
| `systematic` | 用于 `apply_operator` / `apply_operator_pair`（及 `MultiState(action_method="systematic")`）：在精确整数 CDF 网格上以随机平移等距分位数抽样弱尾项，降低逐行采样方差。 |
| `direct` | 保留确定性强核心，直接从预编译提案分布抽取弱跃迁而不枚举整行。当完整 bra 行构造本身成为耗时瓶颈时最具优势。 |

当 $\tau > 0$ 时，每个含非空弱尾的中心独立有放回抽取 `n_draws` 次（`x` 中的重复行各自独立抽样）。矩阵元为 $h$、无条件提案概率为 $p$ 的合法事件贡献 $\frac{h}{n_{\mathrm{draws}}\,p}\exp(\log\psi(y) - \log\psi(x))$；Pauli 阻塞或空事件计入 `n_draws` 且贡献为零，无需逐构型重算归一化常数即可严格保持无偏。在生产体系上请先以**相同墙钟时间**在试算 batch 上对比 `semistochastic`、`direct` 与 `exact` 的统计方差。

### 分子提案优化与流式去重窗口

- **Heat-bath 分子 `direct` 与占据加权 `semistochastic`。** 固定电子数的 RHF、UHF、GHF 与 DHF `direct` 计划由当前占据直接计算单激发，并按参考 [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576) 的有序对表抽样双激发。位压缩分子 `semistochastic` 按守恒对电荷组织双电子项、在有界整数 CDF 分段内扫描超长候选行，并在紧凑 GPU 批次上将 $|H_{xy}|$ 与批次轨道占据权重 $|H_{xy}|\prod_j\sqrt{c_j(y_j) + 1/2}$ 等权混合。
- **位压缩去重与缓存。** 在 `execution="auto"` 下，位压缩分子与 1–2 bit 算符路径在 [`MemoryPolicy`](memory.md) 限定窗口内先完成过滤、抽样与去重再解码，使 `model` 在单窗口内对每个唯一构型仅求值一次（`execution="torch"` 强制走未压缩参考路径）。`chunk_size` 限制单次模型前向批大小，`amplitude_cache_bytes > 0` 则在单次调用的跨窗口间缓存精确振幅（传入 `cache_info={}` 可查看命中率与窗口上限）。

## 接入自定义矩阵行

任何暴露 `H.dtype` 且 `H.connections(x)` 返回 [`Connections`](hamiltonian.md#查询矩阵行) 的对象均可直接用于 `exact` 与 `semistochastic`。若需在不改动 `local_energy` 的前提下派发设备端位压缩行生成器，可注册 `@prepare_rows.register(YourHamiltonian)`（完整示例见 [examples/custom_rows.py](../../examples/custom_rows.py)）：

```python
import torch
from nqs_torch.hamiltonian import PackedRows, PaddedConnections, PreparedRows, prepare_rows


@prepare_rows.register(Chain)
def packed(h, *, device, execution):
    n = len(h.space.dims)
    if n > 64:
        return None  # 回退至 h.connections(x)
    mask = 1 << torch.arange(n, device=device)

    def evaluate(x):
        keys = (x * mask).sum(1)
        diag, values = h.elements(x)  # diag: [B], values: [B, n]
        return PackedRows(keys, PaddedConnections(diag, keys[:, None] ^ mask, values), 1)

    return PreparedRows(evaluate, capacity=n)
```

在 `execution="auto"` 下，局域能量、`FullSumState` 与精确对角化共用 `prepare_rows(*, device)` 接口。该方法也可接收 `execution`。若某设备不支持加速路径，可返回 `None` 以调用 `connections(x)`。`execution="torch"` 始终直接调用 `connections`。外部行的偏移量必须单调不减，从零开始，终值等于非对角元素数量。

- **位压缩布局约定。** `bits`（二态站点取 `1`，标准四态 `SZ` 站点取 `2`）将第 `0` 站放在最低位（`nqs_torch.hilbert.pack_configurations(space, x)` 返回 `int64[B, words]`，单字取 `words[:, 0]`，多字取 `words.mT`）。`evaluate(x)` 可返回变长 `PackedConnections` 或定宽 `PaddedConnections(diagonal, targets, values)`（零权重填充位在送入模型前自动屏蔽，声明 `capacity` 上界可启用融合 GPU 归约与多批次 `semistochastic` 重复事件计数）。
- **自定义 `direct` 提案。** 实现 `prepare_connections(*, threshold, device)` 或注册 `@nqs_torch.hamiltonian.prepare_connections.register(YourType)`，返回支持 `deterministic(x) -> (diagonal, strong_events)` 与 `draw(x, *, n_draws, generator) -> ConnectionEvents | None` 的提案对象。

在 CPU 或多进程 `torchrun` 下运行复数 Pauli 自旋链完整校验：

```bash
python examples/custom_rows.py
torchrun --standalone --nproc-per-node=2 examples/custom_rows.py
```

---

相关文档：[自定义 Hamiltonian](hamiltonian.md) · [分子 Hamiltonian](molecular_local_energy.md) · [显存预算](memory.md)
