# Sampler（波函数抽样）

[English](../sampler.md) · [Variational Monte Carlo](vmc.md) · [自定义采样规则示例](../../examples/custom_sampler.py)

Sampler 负责定义马尔可夫转移核或直接分布抽样，`MCState` 与 `MultiState` 则统一管理游走链群体、批次缓存与隔离的随机数流。对于可识别的固定电子数扇区，`MetropolisSampler(H.space)` 会自动配置守恒量子数的激发提案与冷启动热化步数，无需预先枚举基矢或手写连接图：

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = NNBF(H.space, (16,))
sampler = MetropolisSampler(H.space, n_chains=64)
state = MCState(sampler, model, n_samples=512, seed=42)
vmc = VMC(
    H,
    state=state,
    optimizer=torch.optim.SGD(model.parameters(), lr=0.025),
    preconditioner=MinSR(1e-2),
)
vmc.run(10)
```

## 游走链初始化与默认热化

- **免枚举全扇区随机起点。** 默认情况下，每条链通过 `H.space.constrained_proposal` 逐格点从可达目标扇区的合法局域态中随机抽取起点，无需全局基矢编号即可覆盖整个对称扇区。
- **固定电子数默认混合提案。** 在标准固定电子数基下，默认每个 sweep 依次执行 3 次单激发提案（含原地自环）与 1 次全扇区跳转，每次独立进行 Hastings 接受检验（当显式指定 `sweep_size != 4` 时按 3∶1 随机选择两类提案）；首次冷启动默认至少丢弃 16 个 sweep 且每链不少于 `20 * L` 次尝试。非电子空间默认每 sweep 执行 1 次 `ConstrainedRule` 全扇区提案（显式传入 `rule=ConstrainedRule()` 可在任意空间恢复旧版单一提案）。
- **显式 HF 或 CI 初态注入。** 调用 `state.initialize_chains(hf)` 可将单个组态 `[L]`（空间轨道以 `0, 1, 2, 3` 编码 `[0, α, β, αβ]`）复制到所有本地链，传入 `[C, L]` 为各链分别赋值，或调用 `state.initialize_chains(ci_dets, weights=ci_coeffs.abs().square())` 按 CI 权重在所有 rank 上有放回抽取初态（从 checkpoint 恢复后请勿再次覆盖链状态；参见 [tools/molecular_vmc.py](../../tools/molecular_vmc.py)）。

## 内置抽样器一览

| Sampler | 目标分布与转移机制 |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | 在全部单激发、双激发（`include_doubles=True`）及一个空步上均匀提议，严格守恒 $(N_\alpha, N_\beta)$ 并校验附加对称荷。 |
| `MetropolisFermionHop(space, bonds=...)` | 单激发加自环提案；传入无向边集 `bonds` 时限定跳跃键并施加精确度比 Hastings 校正 $\log[(1+d(x))/(1+d(y))]$。 |
| `MetropolisHamiltonian(H)` | 按非对角矩阵元模长 $|H_{xy}|$ 比例提议连通邻居（基于[矩阵行接口](hamiltonian.md)）。 |
| `MetropolisSampler(space, rule=...)` | 通用 Metropolis–Hastings（默认 `sampling_power=2.0` 采 $|\psi|^2$；设 `< 2.0` 启用回火抽样并自动附加 Born 重要性权重）。 |
| `AutoregressiveSampler(space, method="tree" \| "iid")` | 面向[自回归解码器](autoregressive.md)与[开边界 MPS](tensor_network.md#开边界-mps-精确抽样) 的严格独立 Born 抽样。 |
| `ExactSampler(space)` | 在可显式枚举的小扇区内按精确分类分布独立抽样。 |
| `GuidedMixture` / `NESMetropolis` | 面向[激发态与多态 VMC](excited_states.md) 的公共混合测度与 $K$ 元组抽样器。 |

## 集中参考态混合与格点自定义提案

- **参考组态邻域独立跳转表（`from_reference`）。** 对权重高度集中的分子态，`MetropolisSampler.from_reference(H, model, reference, n_chains=64)` 在构造时冻结 HF 组态 `[L]` 或 CI 组态表 `[N, L]` 及其 Hamiltonian 邻居的 Born 权重（默认上限 `max_rows=65536`），随后每 sweep 依次尝试 `(单激发, 双激发, 单激发, 独立混合跳转)`——其中独立跳转等概率混合冻结表与全扇区提案并做精确混合 Hastings 校正（续算时请将 `sampler.rule[-1].fingerprint()` 纳入指纹；无 `H` 时可用 `IndependentRule.from_reference(space, reference, model)` 构建单激发表）：

```python
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(sampler, model, n_samples=4096)
print(probe.sampling_statistics(lambda x: (x == reference).all(dim=1)))
```

- **格点键提案与规则组合。** 可用 `nqs_torch.lattice.grid_bonds`（或任意两列边表）配合 `MetropolisFermionHop` 或 `FermionHopRule(pairs=bonds, active=...)`：

```python
from nqs_torch.lattice import grid_bonds
from nqs_torch.sampler import MetropolisFermionHop

bonds = grid_bonds((6,), periodic=True)
ring_sampler = MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)
```

从 `nqs_torch.sampler.rules` 导入或自定义的 `rule(space, x, *, generator) -> (proposed_x, log_q_rev_over_fwd | None)` 支持两种组合：`CompositeRule((rule_a, rule_b), probabilities=(0.9, 0.1))` 每次随机抽取一条子规则，而直接传入元组 `(rule_a, rule_b)` 则按固定顺序逐条执行独立 Hastings 检验。

## 抽样收敛质量诊断（`sampling_statistics`）

在采信统计误差棒前，务必冻结参数并从独立初态出发核查链混合指标：

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
occupation = lambda x: (x[:, 0] & 1) + (x[:, 0] >> 1)
print(evaluation.sampling_statistics(occupation))
```

- **链移动与样本集中度。** `acceptance_rate` 统计热化后实际改变组态的接受率，`static_chains` 统计多次保留观测中从未移动过的停滞链数。`weight_ess` 衡量逐次抽样的重要性权重有效样本数，`effective_configurations` 跨 rank 合并相同组态后计算 $1 / \sum_u p_u^2$（两者仅刻画已访问样本，不能排除未访问的概率峰）。
- **Split $\hat{R}$ 与积分自相关时间。** `split_r_hat` 对比每条链前后等长半段的链内与链间方差；`autocorrelation_time` 在加权中心化观测量上默认积分至多 32 个滞后步，给出 `effective_samples = max(1, weight_ess / autocorrelation_time)`。当序列处于 `frozen`、`insufficient_history`（最短链不足 4 个点）或 `constant` 时，系统明确抑制时间 ESS 而不输出虚假精度。多卡运行时请在所有 rank 按相同顺序调用 `state.sampling_statistics()`。

## GPU 自动加速与轨迹增量求值钩子

在符合条件的 NVIDIA GPU 批次上，`UniformExcitationRule` 通过 Triton 前缀扫描从 PyTorch 随机数直接定位占据与空轨道，活跃键跳跃在 Triton 内融合可选边筛选与反向度计数，受支持的 `(model, rule, device)` 组合还会自动将 Metropolis 轨迹捕获为 CUDA Graph 重放（可通过 `sampler.graph_report()` 查看状态）。模型或[类外 `nqs_torch.wavefunction` 适配器](models.md#无侵入注册自定义-ansatz-加速钩子)还可实现 `prepare_metropolis(x)` 以在单段轨迹内增量计算候选组态的对数振幅（例如大批量 `float64` `Jastrow` 会在整段轨迹内复用三角耦合矩阵）。

在 V100 或 RTX 4090 D 上直接使用采样器或设置 `MCState(memory=None)` 时，模型可声明 `cuda_graph_safe = True`，为 64–2048 条链重放候选组态的对数振幅。整个前向过程必须确定、无副作用且支持图捕获。变化的输入需保存在注册参数或缓冲区中。提议规则和随机数抽取照常执行。已准备的增量求值器优先。启用内存管理或强制确定性算法时跳过这项缓存。

## 单态并行回火

从 `nqs_torch.sampler` 导入 `ParallelTempering`，用 `ParallelTempering(space, betas=(1, 0.5, 0), n_chains=64)` 创建采样器。规则及扫掠设置与 `MetropolisSampler` 相同。逆温度从一严格递减，Hastings 修正不缩放，零端点允许波函数节点。每轮交替交换相邻副本，只保留第一个副本的样本。状态按温度顺序存储全部副本。接受率统计所有局域提议，不计交换。恢复训练时保持相同温度序列、规则及链布局。

### 固定节点投影

`sampler.fixed_node_step(H, guide, x, weights, shift=shift, generator=g, branch=True)`
用合并后的实矩阵行和对数形式的带符号实引导波函数推进本地行走者。
返回新组态、未归一化权重和旧组态的局域能。步间须归一化权重。
保存组态、权重和生成器状态即可续算。分支在各进程内重采样。
选取使对角质量非负且各行总质量为正的移位。
