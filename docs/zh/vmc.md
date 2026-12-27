# Variational Monte Carlo

[English](../vmc.md) · [技术文档](README.md)

`VMC` 通过自由组合 `Hamiltonian`、变分态（`MCState` 或 `FullSumState`）、`LocalEnergyEstimator`、可选自然梯度预条件器（`SR`、`MinSR`、`MatrixFreeSR`）与标准 PyTorch 优化器，统一训练[回流波函数](models.md)、[自回归模型](autoregressive.md)、[张量网络 / 混合模型](tensor_network.md)以及任意自定义 PyTorch 波函数。

## MinSR 与 AdamW 组合训练

沿用 [examples/spin_adapted_vmc.py](../../examples/spin_adapted_vmc.py) 中的 `H` 与 `model`：

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

sampler = MetropolisSampler(H.space, n_chains=32)
state = MCState(sampler, model, n_samples=512, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(n_steps=20)
```

每步迭代先由 `MinSR` 在样本空间解出自然梯度方向并写入各参数的 `.grad`，再由 `AdamW`（或 `SGD` / `BoundedSGD`）无缝执行动量平滑、自适应步长或位移限幅。省略 `preconditioner` 即退化为一阶变分梯度；多态激发态对应写法见 [Born NES](excited_states.md#born-nes-与-minsradamw)。

`LocalEnergyEstimator()` 默认采用[精确局域能量](local_energy.md)；当 Hamiltonian 含长弱尾矩阵元时，可传入 `LocalEnergyEstimator(method="direct", threshold=0.01, n_draws=100)`。在驱动循环外，`state.expect(H)` 直接估计能量期望 $\langle H\rangle$，`state.expect_and_grad(H)` 计算实可训练参数下兼容实/复波函数的变分梯度：

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right]。$$

在小维数对称扇区中，可用 `FullSumState(H.space, model)` 对全空间精确求和（基态 `VMC` 搭配 `FullSumState` 时仅需传入 `optimizer`，省略 `estimator` 与 `preconditioner`）。

## 样本批次视图与状态生命周期

以 `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16)` 为例（参见 [examples/custom_sampler.py](../../examples/custom_sampler.py)；兼容旧版 `(model, sampler)` 位置参数顺序，若自定义 sampler 自身可调用请使用关键字传参）：

- **惰性零拷贝视图。** 首次读取 `state.samples` 时触发抽样。单卡 16 条链、4,096 次观测下返回按 `(链, 时间, 格点)` 排列的零拷贝视图 `[16, 256, L]`；非整除尾步或独立抽样直接返回二维 `[B, L]`。`state.sample_batch` 暴露完整 `SampleBatch`（含 `configurations`、`weights`、`counts`、`chain_ids`、`time_ids` 及缓存的 `log_psi`；自回归前缀树抽样仅存唯一组态与整数重数 `counts`）。
- **批次复用与自动失效。** `estimate`、`expect`、`expect_and_grad` 与[抽样质量诊断](sampler.md)共享当前批次（随机局域能量弱尾仍独立求值）；调用 `state.sample()` 或每步 `VMC` 更新均会抽取新批次。`state.reset()` 仅清空临时批次并保留持续链，`state.reset(chains=True)` 同时重置链。通过常规 PyTorch 操作更新参数/buffer 或修改 `n_samples` 会自动使缓存批次失效；仅在改动 Python 闭包、hook 或无版本计数器的外部状态后才需手动 `reset()`（自定义 sampler 可通过 `sampling_key` 属性暴露不可变配置标识）。
- **多卡访问顺序一致。** `state.n_samples_per_rank` 给出本 rank 压缩前的本地抽样数；多进程运行时各 rank 须按相同顺序访问样本，以保证跨 rank 同步重抽样。

## 抽样策略与自然梯度预条件器

### 抽样策略选型

初态布置、分子激发规则、格点跳跃与链收敛诊断详见 [Sampler](sampler.md)：

- **持续马尔可夫链（`MetropolisSampler`）。** 游走链跨步延续，每次提议前先按最新参数刷新链上 $\log\psi$（`n_discard` 控制冷启动热化，`n_rethermalize` 控制后续每步丢弃的再热化 sweep 数，默认 `0`；`MCState` 的 `n_discard_per_chain` 可在不改动原 sampler 的前提下覆盖每次抽样的丢弃数）。传入有序元组 `rule=(local, local, jump)` 可按序执行独立 Hastings 判定（自动推断 `sweep_size=3`），传入 `CompositeRule` 则每次随机抽取子规则。
- **重复组态（`counts` 与 `weights`）。** `SampleBatch(x, counts=c)` 将重数视为独立观测（随机局域能量为每次出现独立抽取弱尾），而 `SampleBatch(unique_x, weights=c.double())` 对每个唯一组态共享一次局域能量抽样；分析链自相关时须保留原始未合并链序。
- **无自相关独立抽样（`AutoregressiveSampler`）。** 因果解码器与按链序排列的稠密开边界 MPS 直接按 $|\psi(x)|^2$ 独立抽样，通过全局归一化的重数权重在重复中心态间共享对数导数计算。

### 自然梯度预条件器（`SR`、`MinSR`、`MatrixFreeSR`）

单态 MC 显式循环可以在相对阻尼的 `MatrixFreeSR` 上调用 `fixed, pending = solver.propose_damping(model, estimate, step=committed, state=cache, parallel=parallel)`。初始 `cache=None`，用同批样本执行 `fixed.direction`，仅在更新成功后保存 `pending` 作为缓存。默认每十次已提交更新刷新八个 Rademacher 探针，按几何均值平滑。换模型或测度时重置缓存。直接调用相对阻尼求解仍计算精确迹。

| 预条件器 | 求解的线性系统 | 适用规模 |
| --- | --- | --- |
| `SR` | 参数空间稠密 $P \times P$ 量子几何张量（QGT） | 参数量适中（$P \lesssim N_s$） |
| `MinSR` | 样本空间 $N_s \times N_s$ Gram 方程（复制式 Cholesky、多卡行分片 CG 或免 Gram 隐式对偶 CG） | 过参数化网络（$P \gg N_s$） |
| `MatrixFreeSR` | 基于分块 JVP/VJP 算子乘法的参数空间共轭梯度（CG） | $P$ 与 $N_s$ 均较大、避免物化 $B \times P$ 或 $P \times P$ 矩阵 |

三类求解器默认使用原有绝对阻尼 `damping_mode="absolute"`。指定 `damping_mode="relative"` 后，加权设计矩阵 $X$ 的有效阻尼为 $\lambda=\text{diag_shift}\,\mathrm{tr}(X^T X)/N$。$N$ 是全局输入样本数，按可能的去重合并后、复数实化与多态残差展开前的样本行计数。矩阵自由求解通过逐坐标计算精确迹，每个参数额外执行一次度量乘积，大模型成本较高。

例如 `SR(layer_groups=((0, 2), (1,)), damping_mode="relative")` 分块独立求解。按模型顺序从零开始给可训练张量编号，跳过冻结张量，每个编号必须恰好出现一次。各块单独算迹，参数数目不超过 $N$ 时使用参数空间，否则使用样本空间并要求提供欧氏目标。报告各块残差最大值。分块近似忽略块间关联，一般会改变更新方向。

三类求解器均支持[振幅/相位分速率 `phase_scale`](autoregressive.md#稳定早期相位与振幅训练) 与显存预算上限（`memory_budget_bytes`，`MatrixFreeSR` 为 `linearization_budget_bytes`），并在每步记录原方程残差 `step.solver_residual`（CG `MinSR` 同时报告 `solver_dual_residual`）。符合条件的 `NNBF` 与 `SpinAdaptedNNBF` 会将对数导数自动分解为层激活与反传敏感度因子，使分布式 `MinSR` 无需物化逐样本完整梯度即可直接构建含跨 rank 项的全局样本 Gram 矩阵；`MatrixFreeSR` 则在 CG 迭代间复用 Slater 伴随。`VMC` 在 `optimizer.step()` 前后均核验方向与参数有限性，若更新后出现非有限参数则立即报错并停止步进（请从最近一次有效 checkpoint 恢复）。

选择 `SR(solver="lsmr", tolerance=1e-8, max_steps=100)` 后，直接对加权设计矩阵迭代，分组时各块均使用 LSMR。该路径物化设计矩阵，迭代工作区为线性规模，省去 Gram 矩阵。须提供满足 $X^T y=g$ 的目标。收敛时复核真实正规方程残差。底层 `nqs_torch.optimizer.solver.lsmr` 可接收算子和可选的 `initial_guess`，热启动时惩罚项仍以零为中心。未收敛则在更新前抛错。

在 RTX 4090 D 上，实数复制式 MinSR 使用绝对阻尼时，若中心化导数 Gram 矩阵有足够多的重复行，求解器可缩小 Cholesky 分解的维数。它先求每组的系数和，再通过对角阻尼还原每个样本独有的右端项贡献。残差用完整方程计算，任一进程拒绝结果时所有进程统一按原路径重算。确定性模式保留完整分解。

如需迭代改进，可设置 `MinSR(solver="refine32")`，并保留默认的 `gram_storage="replicated"` 和 `preconditioner="auto"`。在 Ada SM89 上，若各进程都持有完整的 3,072 至 22,528 维实数方程组，可用临时 FP32 Cholesky 因子求校正量。累加校正和计算带阻尼方程的相对残差均用 FP64。校正次数上限为 `min(max_steps, 8)`，残差须不超过 `min(2e-13, 0.01 * tolerance)`。任一进程的分解失败、残差不再下降或未达标，所有进程统一回到 FP64 求解。仍保留原有参数空间校验和完整 FP64 后备预算。其他尺寸、仅根进程求解、确定性执行和受保护的初次更新沿用 FP64。默认求解器仍为 `"cholesky"`。

### 单态 AdamSR

在采样态中将同一个实例传给优化器和预条件器。要求对数导数及局域能量为实数，全部可训练参数按模型顺序放入一个参数组。

```python
from nqs_torch.optimizer import AdamSR, MinSR

adam = AdamSR(
    state.model.parameters(),
    lr=0.02,
    vanilla=MinSR(1e-3),
    correction=MinSR(0.1, damping_mode="relative"),
    rhs_scale=2.0,
    max_norm=1.0,
)
vmc = VMC(H, state=state, optimizer=adam, preconditioner=adam)
vmc.step()
```

第一阶段用加权中心化设计矩阵 $X$ 拟合 $y=\text{rhs_scale}\sqrt{w}(E_L-\bar E)$。协方差目标取 `rhs_scale=1.0`，能量梯度默认取 `2.0`。对第一阶段未裁剪方向更新一阶和二阶矩并作偏差修正，取 $D_{ii}=1/(\hat v_i^{1/4}+\epsilon)$。第二阶段用 $XD$ 拟合 $y-X\hat m$。仅对最终方向 $\hat m+Dz$ 按 `max_norm` 限制范数，再乘学习率 `lr`。可选的上限衰减从 $t=1$ 开始计数，将上限除以 $1+\max(t-\mathrm{norm\_delay},0)/\mathrm{norm\_decay\_steps}$。

两个阶段均可用有明确字节预算的 `SR` 或 `MinSR`。分块时两阶段均使用 `SR` 并指定相同的 `layer_groups`。当前实现会物化设计矩阵。断点保留已提交的矩和步数，`zero_grad()` 和断点恢复清除待提交提议。每次 `step()` 前均要求新的成功求解。

## 多 GPU 并行与原子 HDF5 Checkpoint

采用每张 GPU 一个进程的并行模式：初始化 `torch.distributed` 进程组后，将同一 `SampleParallel(group)` 实例传给 `MCState` 与 `MetropolisSampler`，并确保各 rank 模型初值严格一致：

- `MCState.n_samples` 为跨所有 rank 汇总的**全局**样本数；`MetropolisSampler.n_chains` 为**每个 rank 本地**的链数。
- 各 rank 持有独立的 sampler 与 estimator 随机流，能量均值、误差统计、中心化残差与梯度统一按全局归一化权重归约。

在所有 rank 上以相同路径调用 `save_checkpoint(vmc, path, fingerprint=key)`：Rank 0 汇总模型权重、优化器状态、步数及各 rank 的游走链与 RNG 状态，校验无误后通过原子重命名发布单个 HDF5 `.chk` 文件。恢复时重建一致的 `H`、模型、sampler、optimizer 与 `VMC` 并调用 `load_checkpoint(vmc, path, fingerprint=key)`（仅需导入模型权重做推理或迁移时调用 `load_model_state(path)`）：

```bash
pip install 'nqs-torch[pyscf]'
python tools/molecular_vmc.py --prepare-input n2-rhf.npz
python tools/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5
python tools/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5 --resume
```

结构化终端 / JSONL 输出与恢复细节详见[训练日志与恢复](logging.md)。

---

相关示例与指南：[SA-NNBF 基态](../../examples/spin_adapted_vmc.py) · [自定义 VMC](../../examples/custom_vmc.py) · [Autoregressive VMC](../../examples/autoregressive_vmc.py) · [显存预算](memory.md) · [波函数计算精度](precision.md) · [含时变分原理（TDVP / tVMC）](tdvp.md)

### 选定行列式与 CI 监督

有限行列式列表可用 `state = FullSumState(space, model, configurations=rows, max_row_entries=bound)`。每个进程提供相同顺序的无重复行。上限覆盖投影前每个 bra 的全部非对角项，行生成器须在生成时遵守上限。每次重新计算振幅，汇集 ket 系数并丢弃列表外的边。能量与方差均对应投影后的算符。省略两个参数可枚举整个扇区。

给定同顺序的 CI 向量，调用 `loss, grads = state.infidelity_and_grad(coefficients)` 最小化一减归一化重叠模方，保留相位和可移动节点贡献。将梯度按可训练参数顺序传给 PyTorch 优化器。后续无限制 VMC 应另建全扇区或采样状态。检查点指纹应包含带顺序的支持集。

### MARCH

实数单态 MC 将同一个 `nqs_torch.optimizer.MARCH(model.parameters())` 实例同时作为优化器与预条件器。默认目标为中心化能量。用先前动量和二阶矩的负四分之一次方缩放列，求正则化修正。二阶矩跟踪相邻方向的差平方。实际更新率取学习率和 `norm_constraint / direction.norm()**2` 中较小者。阻尼在传入的 SR 求解器上配置。更新成功时同时提交两个矩。

### DIIS

用 `optimizer.DIIS(flat_parameters, history=5, beta=0.01)` 创建混合器。
每次优化器提交后、清空梯度前调用
`mixed = mixer(updated_flat_parameters, -lr * flat_gradient)`，
再在 `torch.no_grad()` 下按原顺序写回参数。各进程传入相同的完整实向量。
将混合器的 `state_dict()` 与优化器一起保存。预热期间、求解奇异或系数绝对值超过 100 时保留当前参数。

### Rayleigh 方向

对实数 FP64 态构造列矩阵 `B = [psi, dpsi]` 和逐列作用结果 `HB`，
把本地行传入 `p = optimizer.RayleighMatrices.from_actions(B, HB, parallel=parallel)`。
Born 样本在作用后对两矩阵逐行乘 `sqrt(weight) / psi`。全求和保留节点导数。
将参数减去学习率乘以 `p.rgn()` 或 `p.linear_method()`。
稠密求解适合小模型。输入和求解器的二次方工作区需在投影预算之外另计。

### CI 混合与微扰估计

`estimator.ci_vmc_gradient(H, model, samples, ci, parallel=parallel)`
返回 Ritz 结果及最低根的参数梯度。CI 列使用 `SparseBasis`，神经网络列应有全支撑，
按该列的 Born 分布采样。分块查询精确矩阵行。若未采到 CI 支撑或列相关，
经验 Gram 矩阵可能奇异。有限抽样的残差用于估计总体梯度。

`estimator.stochastic_pt2(local_energy, diagonal, weights, replica=second,
reference=e0, project=True, parallel=parallel)` 返回实数二阶修正、
固定样本的导数及投影修正。随机作用须在相同组态上独立重抽。
使用独立参考能量可避免同批估计参考产生的偏差。
