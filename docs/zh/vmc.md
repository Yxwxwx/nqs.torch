# Variational Monte Carlo

[English](../vmc.md) · [技术文档](README.md)

`VMC` 将 Hamiltonian、变分态（`MCState` 或 `FullSumState`）、local energy 估计器、标准 PyTorch optimizer 以及可选的自然梯度 preconditioner 组合在一起。[NNBF](models.md)、[Autoregressive Transformer](autoregressive.md)、[混合 TN + NN](tensor_network.md) 与自定义 PyTorch ansatz 均使用完全相同的训练流程。

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.estimator import LocalEnergyEstimator
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

sampler = MetropolisSampler(H.space, n_chains=32)
state = MCState(model, sampler, n_samples=512, seed=42)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
vmc = VMC(
    H,
    state=state,
    estimator=LocalEnergyEstimator(),
    optimizer=optimizer,
    preconditioner=MinSR(),
)
vmc.run(n_steps=20)
```

`LocalEnergyEstimator()` 默认计算[精确 local energy](local_energy.md)。若 Hamiltonian 含有大量弱矩阵元，可改为 `LocalEnergyEstimator(method="direct", threshold=0.01, n_draws=100)`。直接调用 `state.expect(H)` 返回能量期望估计，调用 `state.expect_and_grad(H)` 则计算实可训练参数下适用于实/复波函数的变分能量梯度：

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right]。$$

在小维数扇区中，可用 `FullSumState(H.space, model)` 对整个扇区做无统计噪声的精确 Rayleigh 商与梯度计算，用于独立数值核对。

## 查看同一批样本

[Slater 示例](../../examples/slater_sampling.py) 在 16 个站点放置 5 个费米子。给定 `sampler` 和 `model`，可写成 `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16)`。原来的 `MCState(model, sampler, ...)` 继续可用。若自定义 sampler 自身也可调用，请用关键字传参。显式设置 `n_discard_per_chain` 时，Metropolis 每批在各链上丢弃指定数量的 sweep，原 sampler 保持不变。省略该参数则沿用 sampler 的首次热化和再热化设置。

- `state.samples` 首次访问时抽样。单进程、16 条链、4,096 次观测得到零拷贝视图 `[16, 256, 16]`，依次是链、时间和站点。`state.samples[0, 0]` 是首条链保留的第一个组态。
- `state.sample_batch` 保留原始的二维 `configurations`、权重和可选的链号、时间、重复次数。若最后一个 sweep 不完整，`samples` 直接返回二维组态。独立抽样也返回二维组态。AR tree 只存唯一组态，计算均值时须计入 `counts`，可直接使用 `state.expect(H)`。
- `estimate`、`expect`、`expect_and_grad` 和 [采样诊断](sampler.md) 共用当前批次，随机 local energy 仍单独求值。需要新批次时调用 `state.sample()`。每次 VMC 更新都会重新抽样。checkpoint 恢复链和随机数流，临时批次不写盘。
- `state.reset()` 清空批次并保留链，`state.reset(chains=True)` 同时清空链。修改样本数或正常更新参数、buffer 后批次自动失效。请将样本视为只读。修改 Python 闭包、hook、自定义抽样规则或没有版本计数器的 inference tensor 后手动 reset。自定义 sampler 可以用 `sampling_key` 属性返回随配置变化的不可变标识。
- `state.n_samples_per_rank` 给出本 rank 合并前的抽样数。多卡时所有 rank 按相同顺序访问批次，任一 rank 的缓存失效都会使全组重新抽样。只想在 rank 0 打印时，先在所有 rank 获取视图。

## 抽样与自然梯度优化

### 抽样策略

分子单、双激发、初始组态、格点跳跃及抽样诊断见 [Sampler](sampler.md)。

- **马尔可夫链抽样（`MetropolisSampler`）。** 马尔可夫链在各步更新之间保持连续，每步提议前先按当前参数刷新链上组态的对数振幅。提议规则须能遍历目标对称扇区及波函数支撑集。固定电子数空间可使用 `UniformExcitationRule`，从单激发、双激发与一个空步中均匀提议。设置 `include_doubles=False` 可只保留单激发与空步。
- **按序提案。** 给 `MetropolisSampler` 传入 `rule=(local, local, jump)`，每条链先做两次局部提案，再做一次跳转。每次提案单独进行 Hastings 判定，三次结束后保留一个样本。此时自动推断 `sweep_size=3`。若希望每次随机选择提案规则，使用 `CompositeRule`。请将规则顺序和冻结提案表的哈希写入 checkpoint 指纹。
- **持续链。** 首次调用用 `n_discard` 热化，后续每次调用用 `n_rethermalize` 再热化。例如 `sweep_size=2, n_rethermalize=2` 时，每条持续链先做四次不计入样本的提议，再做两次提议并保留第一个样本。默认 `n_rethermalize=0` 保留原有随机序列。冻结参数后应比较不同起点的结果，样本总数无法证明链已经平衡。
- **重复组态。** `SampleBatch(x, counts=c)` 为每次出现独立抽取随机 local energy。若需每个不同组态只抽一次，可将去重后的组态传给 `SampleBatch(x, weights=c.double())`。两种做法方差不同。分析自相关时须保留原始链的顺序。
- **独立抽样（`AutoregressiveSampler`）。** Autoregressive 网络与稠密开边界 MPS 可直接按 $|\psi(x)|^2$ 独立抽样。`MCState` 将样本出现次数与权重合并做一次性全局归一化：重复出现的中心组态共享对数导数计算，而随机 local energy 估计仍为每次出现保留独立的弱尾抽样。对于 Metropolis 样本，误差统计会保留链内时序以正确反映自相关。

### 自然梯度 Preconditioner（SR、MinSR 与 MatrixFreeSR）

省略 `preconditioner` 即直接将能量梯度交给任意 PyTorch optimizer（如 `Adam`、`SGD`）。需要自然梯度（stochastic reconfiguration）时，可按模型与样本规模选择：

| Preconditioner | 求解线性方程 | 适用规模 |
| --- | --- | --- |
| `SR` | 参数空间稠密 $P \times P$ quantum geometric tensor | 参数量适中（$P \lesssim N_s$） |
| `MinSR` | 样本空间 $N_s \times N_s$ Gram 矩阵（支持复制式、行分片 CG 与紧预算隐式对偶 CG） | 过参数化网络（$P \gg N_s$） |
| `MatrixFreeSR` | 通过分块 JVP/VJP 进行共轭梯度求解 | $P$ 与 $N_s$ 均较大，避免构造稠密 $B \times P$ 或 $P \times P$ 缓冲 |

可通过 `memory_budget_bytes`（`MatrixFreeSR` 为 `linearization_budget_bytes`）控制工作区显存，并在每步诊断信息中检查 `step.solver_residual`。

对于符合条件的 `NNBF` 网络层，对数导数会自动分解为层激活与反传敏感度因子。分布式 `MinSR` 直接基于这些因子构造包含跨 rank 项的全局样本空间 Gram 矩阵，无需物化完整雅可比矩阵，并将同一批因子复用于能量力向量与参数更新方向。`MatrixFreeSR` 可在 CG 迭代间复用 Slater adjoint，`FullSumState` 则在小扇区中复用有界 CSR 行与 LU 分解信息。

所有精度下，VMC 会在调用 optimizer 之前检查方向及其转换后的值。更新后发现非有限参数时抛出异常，并停止计步。普通 VMC 的 optimizer 已经执行，此时应从上一个有效 checkpoint 恢复。

## 多 GPU 并行与 HDF5 续算

多卡扩展时采用每卡一个进程：初始化 PyTorch process group 后，将同一个 `SampleParallel` 实例传给 `MCState` 和 `MetropolisSampler`，并确保所有 rank 从相同的模型初值出发。

- `MCState.n_samples` 表示所有 rank 合计的**全局**样本数；
- `MetropolisSampler.n_chains` 表示**每个 rank** 本地的链数；
- 各 rank 拥有独立的 sampler 与 estimator 随机数流，能量统计、中心化残差与梯度均按全局归一化权重归约。

### 原子写入的 HDF5 Checkpoint

所有 rank 以相同的共享文件路径调用 `save_checkpoint(vmc, path, fingerprint=key)`。Rank 0 汇总模型权重、optimizer 状态、迭代步数以及每个 rank 的马尔可夫链与 RNG 状态，写入完成后以原子替换方式发布单个 HDF5 `.chk` 文件。

续算时先重建完全一致的 Hamiltonian、模型、sampler、optimizer 与 `VMC` 对象，再调用 `load_checkpoint(vmc, path, fingerprint=key)`。请使用稳定的 `fingerprint` 标识 Hamiltonian 与训练配置；精确续算要求进程数（world size）和设备类型与保存时一致。如果仅需读取模型权重用于推理或迁移初始化，可调用 `load_model_state(path)`。

```bash
pip install 'nqs-torch[pyscf]'
python examples/molecular_vmc.py --prepare-input n2-rhf.npz
python examples/molecular_vmc.py --input n2-rhf.npz \
  --steps 20 --checkpoint n2.chk --checkpoint-every 5
python examples/molecular_vmc.py --input n2-rhf.npz \
  --steps 20 --checkpoint n2.chk --checkpoint-every 5 --resume
```

[训练日志和 HDF5 恢复](logging.md)介绍了 `vmc.run(..., log=..., log_every=k)` 的输出、并行写盘与恢复语义。

---

相关示例与文档：[多 GPU 分子 VMC](../../examples/hydrogen_chain_vmc.py) · [自定义 VMC](../../examples/custom_vmc.py) · [Autoregressive VMC](../../examples/autoregressive_vmc.py) · [显存预算与行分片 MinSR](memory.md) · [波函数计算精度](precision.md) · [含时变分原理（TDVP / tVMC）](tdvp.md)
