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

## 抽样与自然梯度优化

### 抽样策略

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

如需结构化记录训练日志，可将 `JSONLLogger` 作为回调传入 `vmc.run(..., callback=logger, log_every=k)`；分布式场景下各阶段耗时记录最慢 rank 的时间。

---

相关示例与文档：[多 GPU 分子 VMC](../../examples/hydrogen_chain_vmc.py) · [自定义 VMC](../../examples/custom_vmc.py) · [Autoregressive VMC](../../examples/autoregressive_vmc.py) · [显存预算与行分片 MinSR](memory.md) · [波函数计算精度](precision.md) · [含时变分原理（TDVP / tVMC）](tdvp.md)
