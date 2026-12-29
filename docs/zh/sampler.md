# Sampler

[English](../sampler.md) · [Variational Monte Carlo](vmc.md) · [自定义抽样规则](../../examples/custom_sampler.py)

Sampler 定义马尔可夫转移律或直接 Born 概率抽样，而 `MCState` 与 `MultiState` 负责管理链群体、批次缓存与隔离的随机数流。在已识别的固定电子数空间中，`MetropolisSampler(H.space)` 会自动配置保持对称扇区的跃迁提案与冷启动预烧（burn-in），无需手写键图或枚举基矢：

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

# 给定任意固定电子数 Hamiltonian H（例如来自 examples/spin_adapted_vmc.py）：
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

## 链初始化与默认预烧策略

- **免枚举扇区初态。** 默认情况下，每条链通过 `H.space.constrained_proposal` 逐站点抽取合法构型起步，无需全局编号即可覆盖整个对称扇区。
- **固定电子数自动提案。** 在标准固定电子数基下，默认每个 sweep 依次执行三次单激发提案（含自环）与一次全扇区跳变，每次均带精确 Hastings 校正（自定义 `sweep_size != 4` 时按 3:1 比例组合）。冷启动默认至少丢弃 16 个 sweep 且每链不少于 `20 * L` 次提案（传 `rule=ConstrainedRule()` 可恢复纯全扇区均匀跳变）。
- **显式 HF 或 CI 初态。** 调用 `state.initialize_chains(hf)` 用单个行列式 `[L]`（空间占据 `0, 1, 2, 3` 对应 `[0, α, β, αβ]`）或 `[C, L]` 初始化本地链，或调用 `state.initialize_chains(ci_dets, weights=ci_coeffs.abs().square())` 跨 rank 按 CI 权重抽样初态（调用 `load_checkpoint` 恢复续算后切勿再次重置链）。

## 内置 Sampler 一览

对单个波函数，`Sampler[State]` 中的类型参数表示两次抽样之间保留的状态。
`sample(model, n_samples=n, generator=rng, state=previous)` 返回 `SampleBatch` 和下一次抽样需要的状态。
恢复轨迹时要同时恢复随机数生成器与采样状态。
`ExactSampler` 和 `AutoregressiveSampler` 对应 `Sampler[None]`，
`MetropolisSampler` 和 `ParallelTempering` 对应 `Sampler[SamplerState]`。
请求零次抽样时，传入的状态保持不变。在压缩的前缀树批次中，`counts.sum()` 表示抽样次数，
`len(configurations)` 表示不同叶节点的数量。

| Sampler | 目标分布与转移规则 |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | 在单激发、双激发（`include_doubles=True`）与一次空移动上均匀提案，严格保持 $(N_\alpha, N_\beta)$ 及附加扇区量子数（`sampling_power=2.0` 抽 $|\psi|^2$，`< 2.0` 温化抽样并自动附带 Born 重要性权重）。 |
| `MetropolisFermionHop(space, bonds=...)` | 限定在无向格点键 `bonds` 上的单激发加空自环，自动计入精确度数比 Hastings 校正。 |
| `MetropolisHamiltonian(H)` | 基于 [bra 行合同](hamiltonian.md) 按 $|H_{xy}|$ 权重向非对角连通邻居提案。 |
| `ParallelTempering(space, betas=(1.0, 0.5, 0.0))` | 单态并行回火（副本交换）Metropolis：逆温度表严格从 `1` 递减（`0` 端点允许跨越节点），每个 sweep 后交替尝试相邻副本交换并仅从 $\beta = 1$ 副本收集物理样本。 |
| `AutoregressiveSampler(space, method="tree" \| "iid")` | 面向 [自回归解码器](autoregressive.md) 与 [开边界 MPS](tensor_network.md#开边界-mps-精确抽样) 的无自相关独立 Born 抽样。 |
| `ExactSampler(space)` | 在可枚举小扇区上的独立分类 Born 抽样。 |
| `GuidedMixture` / `NESMetropolis` | 面向 [激发态与多态 VMC](excited_states.md) 的公共测度混合抽样与 $K$-元组抽样。 |

## 集中参考态邻域混合、格点键规则与固定节点投影

- **参考态邻域跳变表（`from_reference`）。** 对集中于少数行列式的分子波函数，`MetropolisSampler.from_reference(H, model, reference, n_chains=64)` 在 HF 行 `[L]` 或 CI 表 `[N, L]` 及其 Hamiltonian 连通邻居（上限 `max_rows=65536`）上冻结 Born 权重表，并以精确混合 Hastings 比将查表跳变与全扇区跳变等权结合（checkpoint 指纹中请纳入 `sampler.rule[-1].fingerprint()`）：

```python
reference = torch.tensor([3, 0], dtype=torch.int64)  # [0, alpha, beta, alpha-beta] 下的双占 HOMO
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(sampler, model, n_samples=4096, seed=7)
```

- **格点键规则与自定义提案组合。** 可将 `nqs_torch.lattice.grid_bonds` 传给 `MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)`，或通过 `CompositeRule((rule_a, rule_b), probabilities=(0.9, 0.1))`（每次按概率随机二选一）及有序元组 `(rule_a, rule_b)`（顺序逐次执行 Hastings 检验）组合任意满足 `rule(space, x, *, generator) -> (proposed_x, log_q_rev_over_fwd | None)` 的规则（见 [examples/custom_sampler.py](../../examples/custom_sampler.py)）。
- **固定节点群体投影（`fixed_node_step`）。** 在合并后的实 Hamiltonian 行与带符号实对数引导波函数下推进单步 rank 本地 walker 群体：

```python
from nqs_torch.sampler import fixed_node_step

new_rows, weights, eloc = fixed_node_step(
    H, guide, x, weights, shift=shift, generator=rng, branch=True
)
weights = weights / weights.sum()
```

所选能量移位 `shift` 需保证对角质量非负且行和为正；续算时需同时保存 `(rows, weights, rng)`。

## 链混合与收敛诊断（`sampling_statistics`）

在信赖小统计误差棒前，务必在冻结参数下从独立初态核查链混合指标：

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
occupation = lambda x: (x[:, 0] & 1) + (x[:, 0] >> 1)
stats = evaluation.sampling_statistics(occupation)
print(stats.acceptance_rate, stats.split_r_hat, stats.autocorrelation_time, stats.effective_samples)
```

`sampling_statistics` 报告状态改变接受率 `acceptance_rate`、静止链数 `static_chains`、权重效率 `weight_ess`、跨 rank 去重有效构型数 `effective_configurations`（$1/\sum_u p_u^2$）、两半链 `split_r_hat` 及 32 步截断积分自相关时间 `autocorrelation_time`（对 `frozen`、`<4` 步 `insufficient_history` 或常数序列显式抑制时间 ESS，避免虚报精度）。多卡运行时所有 rank 需按一致顺序调用。

## GPU 加速路径与增量提案钩子

在符合条件的 NVIDIA 批次上，`UniformExcitationRule` 与键跃迁由 Triton 内核执行；捕获安全的模型（设置 `model.cuda_graph_safe = True` 或内置 ansatz）可在 `MemoryPolicy` 预算内将定形 Metropolis sweep 捕获为 CUDA Graph 重放（通过 `sampler.graph_report()` 或 `state.memory_report()["sampler_graph"]` 查看）。自定义模型或 [`nqs_torch.wavefunction` 适配器](models.md#无侵入注册自定义-ansatz-加速钩子) 亦可实现 `prepare_metropolis(x)` 以增量更新提案对数振幅。

---

相关文档：[Variational Monte Carlo](vmc.md) · [激发态与多态 VMC](excited_states.md) · [自定义抽样规则](../../examples/custom_sampler.py)
