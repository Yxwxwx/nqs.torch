# Variational Monte Carlo

[English](../vmc.md) · [技术文档](README.md)

`VMC` 通过自由组合 `Hamiltonian`、变分态（`MCState` 或 `FullSumState`）、`LocalEnergyEstimator`、可选自然梯度预条件器（`SR`、`MinSR`、`MatrixFreeSR` 或耦合 `AdamSR` / `MARCH`）与任意标准 PyTorch 优化器，统一优化 [神经回流](models.md)、[有限群投影](symmetry_projected.md)、[自回归](autoregressive.md)、[张量网络 / 混合](tensor_network.md) 及自定义 PyTorch 波函数。

## 快速上手（`MinSR` + `AdamW`）

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver
from nqs_torch.driver import VMC
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

# 由数值数组构建两轨道 H2 STO-3G (0.74 Å) 活性空间（亦可从 PySCF 提取）
h1e = np.diag([-1.2533097866459775, -0.4750688487721778])
g2e = np.array(
    [0.6747559268144483, 0.0, 0.181210462015197, 0.6637114013508135, 0.0, 0.6976515044904626]
)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
driver.initialize_system(2, target=driver.Q(2, 0))
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=0.7151043390810812)

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(32,))
state = MCState(MetropolisSampler(H.space, n_chains=32), model, n_samples=512, seed=42)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(diag_shift=1e-2))
vmc.run(n_steps=20)
```

每一步中，`MinSR` 求解样本空间自然梯度方向并写入参数 `.grad`，随后由 `AdamW`（或 `SGD` / `BoundedSGD`）无缝施加动量、自适应缩放或步长裁剪。省略 `preconditioner` 则使用一阶变分梯度；多态激发态对应写法见 [Born NES 与 MinSR/AdamW](excited_states.md#born-nes-与-minsradamw)。

`LocalEnergyEstimator()` 默认采用 [精确局域能量](local_energy.md)；对长弱尾分子体系可传 `LocalEnergyEstimator(method="semistochastic", threshold=1e-3, n_draws=256)` 或 `method="direct"`。在驱动循环外，`state.expect(H)` 估计能量期望，`state.expect_and_grad(H)` 计算实参数变分力：

$$\nabla_\theta E = 2\,\mathrm{Re}\,\mathbb{E}\!\left[\bigl(E_{\mathrm{loc}}(x) - \langle E_{\mathrm{loc}}\rangle\bigr)^*\,\nabla_\theta \log\psi_\theta(x)\right].$$

## 变分态生命周期与选定行列式子空间

### `MCState` 批次缓存与视图

对 `state = MCState(sampler, model, n_samples=4096, n_discard_per_chain=16, seed=42)`：

- **惰性零拷贝视图。** 首次访问 `state.samples` 按需触发抽样：完整 Metropolis sweep 返回 `(chain, time, site)` 顺序的 `[n_chains, steps_per_chain, L]` 视图，独立抽样器返回扁平 `[B, L]` 行。`state.sample_batch` 暴露底层 `SampleBatch`（`configurations`、`weights`、`counts`、`chain_ids`、`time_ids` 与缓存的 `log_psi`）。
- **自动缓存失效。** `estimate`、`expect`、`expect_and_grad` 与 [`sampling_statistics`](sampler.md) 共享当前缓存批次；参数或缓冲区更新、`n_samples` 变更、`state.sample()` 以及每步 `VMC` 均自动抽取新批次，`state.reset(chains=True)` 则同时重置马尔可夫链。
- **重复观测（`counts` vs `weights`）。** `SampleBatch(x, counts=c)` 将重数视为独立观测（在随机 `local_energy` 中各自独立抽取弱尾），而 `SampleBatch(unique_x, weights=c.double())` 对每个唯一构型仅求值一次。

### `FullSumState` 与选定行列式 CI 监督热启动

小扇区可由 `FullSumState(H.space, model)` 做确定性全空间求和。对于已知选定 CI 行列式支撑 `rows`（`int64[D, L]`，各 rank 完全一致）的大体系，可通过 `FullSumState(H.space, model, configurations=rows, max_row_entries=bound)` 将求和与投影算符限制在该子空间内（`bound` 为截断前每个 bra 的非对角连接数上界）。

若需用 `rows` 上的实/复 CI 系数 `coeffs`（含相位与可动节点）监督预训练波函数，可通过 `loss, grads = state.infidelity_and_grad(coeffs)` 最小化归一化重叠失真度 $1 - |\langle\psi_{\mathrm{CI}}|\psi_\theta\rangle|^2 / (\|\psi_{\mathrm{CI}}\|^2\|\psi_\theta\|^2)$，随后再切换至无约束 `MCState` 进行 VMC 优化。

## 自然梯度预条件器与耦合优化器

| 求解器 / 优化器 | 求解方程 | 适用区间 |
| --- | --- | --- |
| `SR` | $P \times P$ 参数空间 QGT（稠密 Cholesky 或免 Gram 矩阵的 `solver="lsmr"`，支持 `layer_groups` 分块） | 中小参数规模（$P \lesssim N_s$） |
| `MinSR` | $N_s \times N_s$ 样本空间 Gram（`"replicated"` Cholesky、`"refine32"`、多卡 `"sharded"` CG 或零 Gram 隐式对偶 CG） | 过参数化神经网络（$P \gg N_s$） |
| `MatrixFreeSR` | 基于分块 JVP/VJP 算子积的参数空间共轭梯度（支持 `.propose_damping(...)` Rademacher 迹探针） | $P$ 与 $N_s$ 均较大、避免显式 $B \times P$ 或 $P \times P$ 矩阵 |
| `AdamSR` / `MARCH` | 耦合双次求解的动量 + 预条件残差自然梯度优化器 | 单态实数 MC 训练，同一实例同时传入 `optimizer=` 与 `preconditioner=` |
| `BoundedSGD` / `DIIS` / `RayleighMatrices` | 全局 L2 步长上限；步后参数子空间外推；小模型稠密 RGN / 线性方法（`[ψ, ∂ψ]`） | 步长限幅、后期平台期加速或紧凑变分流形 |

- **阻尼、`phase_scale` 与残差校验。** `SR`、`MinSR` 与 `MatrixFreeSR` 支持 `damping_mode="absolute"`（默认 $\lambda = \text{diag\_shift}$）与 `"relative"`（$\lambda = \text{diag\_shift}\,\mathrm{tr}(X^\top X)/N$）、[分离振幅/相位目标速率 `phase_scale`](autoregressive.md#稳定早期相位与振幅训练) 及 `memory_budget_bytes` 显存上限。符合条件的 `NNBF` / `SpinAdaptedNNBF` 直接由层激活值与反向敏感度组装跨卡 `MinSR` Gram 矩阵而无需展开逐样本参数梯度；可选 `MinSR(solver="refine32")` 在大型复制实方程上以 FP32 Cholesky 迭代精化加速并严格校验 FP64 残差（任一 rank 未达标即集体回退 FP64）。
- **耦合 `AdamSR` 与 `MARCH`（单态实数 MC）。** 将**同一个实例**同时传给 `optimizer=` 与 `preconditioner=`：

```python
from nqs_torch.optimizer import MARCH, AdamSR, MinSR

adam_sr = AdamSR(
    model.parameters(),
    lr=0.02,
    vanilla=MinSR(1e-3),
    correction=MinSR(0.1, damping_mode="relative"),
    max_norm=1.0,
)
vmc = VMC(H, state=state, optimizer=adam_sr, preconditioner=adam_sr)

# 或使用带信赖域步长 min(lr, norm_constraint / ||d||^2) 的单态 MARCH：
march = MARCH(model.parameters(), lr=0.05, solver=MinSR(1e-2), norm_constraint=0.1)
vmc_march = VMC(H, state=state, optimizer=march, preconditioner=march)
```

- **步后 `DIIS` 外推与小模型 `RayleighMatrices`。** 使用 `nqs_torch.optimizer.DIIS(flat_params, history=5, beta=0.01)` 在每步提交后外推复制实参数向量；或对小规模实模型构造 `B = [psi, dpsi]` 及其算符作用 `HB`，通过 `p = RayleighMatrices.from_actions(B, HB, parallel=parallel)` 计算稠密 `p.rgn()` 或 `p.linear_method()` 更新方向。

## 混合 CI–VMC 与随机二阶微扰（PT2）诊断

- **联合 CI + 神经列 Ritz 梯度（`ci_vmc_gradient`）。** 给定参考 CI 列的 [`SparseBasis`](model_space_refinement.md) 与全支撑神经列的 Born 样本，`nqs_torch.estimator.ci_vmc_gradient(H, model, samples, ci, parallel=parallel)` 返回联合子空间 `[CI, ψ_θ]` 最低 Ritz 根的能量与模型参数梯度。
- **无偏随机二阶微扰估计（`stochastic_pt2`）。** `nqs_torch.estimator.stochastic_pt2(local_energy, diagonal, weights, replica=second_eloc, reference=e0, project=True, parallel=parallel)` 利用同构型上的条件独立局域能量副本与独立参考能量 `e0` 估计实数二阶能量修正。

## 多 GPU 并行与原子 HDF5 续算

按每张 GPU 一进程启动并初始化 `torch.distributed`，将共享的 `SampleParallel(group)` 传入 `MCState`（`MCState.n_samples` 为跨卡**全局**样本数，`MetropolisSampler.n_chains` 为**单卡**链数）。

在所有 rank 上同步调用 `nqs_torch.checkpoint` 的 `save_checkpoint(vmc, "state.chk", fingerprint=key)` 与 `load_checkpoint(vmc, "state.chk", fingerprint=key)` 即可原子保存并恢复模型权重、优化器动量、迭代计数、各卡链构型与随机数流（仅导入权重可用 `load_model_state(path)`）。另见 [训练日志与恢复](logging.md) 以及按需开启的冻结态后处理 [`OneStepLanczos`](one_step_lanczos.md) 与 [`ModelSpaceRefinement`](model_space_refinement.md)。

---

相关文档：[SA-NNBF 基态示例](../../examples/spin_adapted_vmc.py) · [自定义 VMC](../../examples/custom_vmc.py) · [Autoregressive VMC](../../examples/autoregressive_vmc.py) · [显存预算](memory.md) · [波函数计算精度](precision.md) · [单基态一步 Lanczos 后处理](one_step_lanczos.md) · [模型空间后处理读出](model_space_refinement.md)
