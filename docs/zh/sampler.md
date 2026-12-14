# 波函数抽样

[English](../sampler.md) · [VMC](vmc.md) · [可直接运行的六站点 Hubbard 示例](../../examples/fermion_sampling.py) · [Slater 抽样示例](../../examples/slater_sampling.py)

Sampler 负责提案和接受判定，`MCState` 管理链、样本和随机数流。普通 PyTorch 模型接收整数局域组态 `[B,L]`，返回实数或复数 log 振幅 `[B]`。固定电子数时可以直接开始，无需指定规则或构造 graph。

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = NNBF(H.space, (16,))
sampler = MetropolisSampler(H.space, n_chains=64)
optimizer = torch.optim.SGD(model.parameters(), lr=0.025)
state = MCState(model, sampler, n_samples=512, seed=42)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(1e-2))
vmc.run(10)
```

### 初猜与热化

- 默认从整个目标扇区随机启动。每个站点在仍可到达目标量子数的局域态中均匀选择，完整组态的概率可能不同。无需枚举全空间。模型参数由 Ansatz 单独初始化。
- 对可识别的固定电子数基，每个 sweep 依次做三次单激发提案（含空步）和一次全扇区跳转。每次独立做 Hastings 判定。显式指定非 4 的 `sweep_size` 时，每次按 3∶1 随机选择两类提案。首批默认丢弃至少 16 个 sweep，且总尝试数至少为 `20 * L`。这是热化起点，须用冻结模型验证。其他空间默认每个 sweep 做一次全扇区提案。
- `state.initialize_chains(hf)` 复制一个 `[L]` 初态，`[C,L]` 则为每条本地链分别赋值。空间轨道用 `0,1,2,3` 表示空、α、β、双占据。用 `state.initialize_chains(det, weights=ci.abs().square())` 从 CI 表有放回抽取起点。权重只影响初始化。各 rank 一起调用，校验失败保留原状态。恢复 checkpoint 后无需再次初始化。参见 [N₂ 示例](../../examples/molecular_vmc.py)。
- 要按旧默认值重放，显式传入 `rule=ConstrainedRule()` 及原 sweep、热化参数。显式规则默认丢弃 16 个 sweep。不要用全链相同的初态和短时间内恒定的能量证明收敛。

## 选择抽样方式

| Sampler | 适用条件 |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | 从全部单激发、双激发和一个空步中均匀选取。固定自旋投影时分别守恒 α、β 电子数。额外量子数由扇区检查。 |
| `MetropolisFermionHop(space)` | 仅单激发和一个空步。指定 `bonds` 时限定可跳跃的站点对，无向重复边只算一次。 |
| `MetropolisHamiltonian(H)` | 按非对角矩阵元绝对值抽取邻居。要求 `H.space` 和[矩阵行接口](hamiltonian.md)。孤立组态保持原位。 |
| `MetropolisSampler(space, rule=rule)` | 自定义 Metropolis–Hastings。`ConstrainedRule` 无需枚举即可在整个扇区提案。 |
| `AutoregressiveSampler(space, method="tree")` | 独立 Born 抽样，合并重复叶节点并保留次数。`method="iid"` 逐次返回。详见[自回归模型](autoregressive.md)。 |
| `ExactSampler(space)` | 显式枚举小扇区后独立抽样。 |

## 参考组态附近的混合

若波函数集中在少数组态，给出同设备上的 HF 组态 `[L]` 或 CI 组态 `[N,L]`。下例在构造时计算参考组态及其 Hamiltonian 邻居的 Born 权重并冻结，随后每个 sweep 尝试单、双、单激发和一次独立跳转。

```python
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(model, sampler, n_samples=4096)
print(probe.sampling_statistics(lambda x: (x == reference).all(dim=1)))
```

示例统计单个参考组态的占比。独立提案以相同概率从表或整个扇区抽取，用完整混合密度做 Hastings 修正。`max_rows` 默认 65,536，建表前检查声明的容量，去重前检查实际邻居总数。自定义 H 未声明容量时仍需先容纳其返回行。恢复 checkpoint 时用相同模型快照重建提案表，并将 `sampler.rule[-1].fingerprint()` 纳入指纹。只有 Hilbert 时可用 `IndependentRule.from_reference(space, reference, model)` 构造单激发表。

## 可选的格点工具

`nqs_torch.lattice.grid_bonds` 返回普通的两列整数数组。Hamiltonian 和 sampler 可复用同一份边表，也可独立选择。外部图只需提供站点对，例如 `bonds=g.edges()`。以下写法用于六站点环。

```python
from nqs_torch.lattice import grid_bonds
from nqs_torch.sampler import MetropolisFermionHop

bonds = grid_bonds((6,), periodic=True)
ring_sampler = MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)
```

令 $d(x)$ 表示检查额外扇区约束前的可跳跃数。局域跳跃提案的 log Hastings 修正为 $\log[(1+d(x))/(1+d(y))]$。越出扇区时拒绝，保留原地停留以避免周期二的振荡。旧接口 `FermionHopRule(pairs=bonds)` 从所有边抽取，包含无法移动的边，提案对称。四态站点的两种规则都分别守恒各自旋粒子数。即使图连通，额外量子数或波函数节点仍可能使非零支撑不连通。

提案规则从 `nqs_torch.sampler.rules` 导入。自定义 `rule(space, x, *, generator)` 返回 int64 候选组态和实数 `log(q_reverse/q_forward)[B]`，对称提案的第二项可返回 `None`。使用传入的随机数生成器，保持输入不变。反向概率为零时返回负无穷。`CompositeRule((FermionHopRule(bonds, active=True), ConstrainedRule()), (9, 1))` 为每条链随机选一个规则，并使用该规则的修正。直接传入规则元组则按序执行，每项分别接受或拒绝。各项都保持目标分布，按序组合后未必可逆。

## 检查抽样质量

每个 sweep 中每条链尝试 `sweep_size` 次。初次丢弃 `n_discard` 个 sweep，此后每次调用都按当前参数更新 log 振幅，再丢弃 `n_rethermalize` 个 sweep，默认值为零。`state.reset(chains=True)` 可重新初始化。保存 checkpoint 时，将边表、规则、执行顺序及热化配置写入 fingerprint。

固定参数，用单独的种子启动新链。下面观测站点零的电子数，局域编码为 up + 2 × down。

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
print(evaluation.samples.shape)  # (64, 64, 6) on one rank
print(evaluation.samples[0, 0])


def occupation(x):
    return (x[:, 0] & 1) + (x[:, 0] >> 1)


print(evaluation.sampling_statistics(occupation))
```

- `acceptance_rate` 统计热化结束后实际改变组态的尝试比例。`static_chains` 统计有多次观测且保留样本完全不变的链数。链也可能在一个 sweep 内移动后返回原位。
- `weight_ess` 将每次重复观测单独计入。`effective_configurations` 则跨 rank 合并相同组态，再对归一化组态权重的平方和取倒数。两者均无法判断尚未访问的概率质量。
- `split_r_hat` 比较抽样分布下实数观测量的链内和链间方差，每条链首尾各取同样长度。自相关时间根据加权中心化观测量估算，默认最多检查 32 个滞后。`effective_samples` 为权重 ESS 除以自相关时间，最小为 1。
- `frozen`、`insufficient_history`（最短链少于四次观测）和 `constant` 时不报告时间 ESS。链内恒定但链间均值不同，R-hat 为无穷大。`observed` 不能证明收敛。应比较独立起点并检查多种观测量。无链标识时按独立抽样处理。

诊断按需调用。`state.sampling_statistics()` 使用当前批次和所在进程组。分布式计算时所有 rank 必须以相同顺序读取样本和调用诊断。样本数为全局总数，链数按 rank 设置。精确去重需要各卡汇集局部去重后的组态，请控制诊断批量。使用 `sampling_power < 2` 时，MCState 在各 rank 共享权重平移量。直接调用 sampler 时应将同一进程组传给 sampler。

## 自动加速

对于合适的 NVIDIA 批次，`UniformExcitationRule` 通过 Triton 前缀和直接定位占据轨道与空轨道，复用 PyTorch 的随机抽取结果。其他布局保留 PyTorch 路径。满足条件的 NVIDIA 批次用 Triton 融合可跳跃边选择和反向计数。CUDA Graph 回放仅用于支持的模型、规则、设备和随机数生成器组合。可用时，`sampler.graph_report()` 提供捕获和回退信息。其余情况回退到 PyTorch。

模型或[外部适配器](models.md) 可实现 `prepare_metropolis(x)`，返回 `evaluate(current, log_psi, proposed)` 函数，给出包含相位的候选组态绝对 log 振幅。任一层返回 `None` 都回退到普通前向。每次抽样调用重新准备数据，不能假定上次提案已被接受。安装 hook 或使用降精度路径时保留普通前向。大批量 FP64 Jastrow 在一段轨迹内复用三角矩阵，避免逐链展开所有轨道对。
