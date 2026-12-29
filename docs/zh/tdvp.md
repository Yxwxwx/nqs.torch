# 含时变分原理（TDVP / tVMC）

[English](../tdvp.md) · [技术文档](README.md)

`TDVP` 基于实参数投影 McLachlan 变分原理（$\hbar = 1$），在静态、平滑含时 $H(t)$ 或分段淬火 `Hamiltonian` 下演化任意 PyTorch `nn.Module` 波函数。同一驱动统一调度两种求值后端，并共享时间积分器、切空间求解器、事务级回滚与原子 HDF5 续算：

- **FullSum TDVP（`FullSumState`）** — 在有界对称扇区内确定性遍历全部基矢，将变分流形投影误差与抽样噪声彻底分离。
- **Monte Carlo tVMC（`MCState`）** — 利用现有 sampler 与精确局域能量对同一变分方程做随机采样演化。

## 对比 FullSum TDVP 与 Monte Carlo tVMC

基础安装即可直接在 CPU 上运行 [examples/tdvp.py](../../examples/tdvp.py) 与 [examples/tvmc.py](../../examples/tvmc.py)：

```bash
python examples/tdvp.py
python examples/tvmc.py
```

两个脚本均将 6 自旋周期环从初态 $|+\rangle^{\otimes 6}$ 在 $H = -\sum_i Z_i Z_{i+1}$ 下实时演化，最近邻 Jastrow 波函数精确重现解析磁化曲线 $\langle M_x(t)\rangle = \cos^2(2t)$。`tdvp.py` 使用自适应 RK45 对全部 64 个构型精确求和；`tvmc.py` 在定步长 RK4 的每个子阶段抽取 4,096 个 Metropolis 样本，并在独立隔离的 RNG 流上测量观测量。

## 变分演化方程与节点安全切空间

设 bra 行矩阵元为 $H_{xy} = \langle x|H|y\rangle$，全局归一化非负权重 $\sum_s w_s = 1$，实可训练参数 $\theta \in \mathbb{R}^P$，对数导数 $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$，中心化导数 $D = O - \langle O\rangle_w$，$\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$，记 $S = D^\dagger W D$、$F = D^\dagger W \delta E$、$G = \operatorname{Re} S$。投影 McLachlan 动力学通过实化最小二乘核 $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^\top R v$（实时取 $y = -i\delta E$，虚时取 $y = -\delta E$）求解：

$$G\dot{\theta} = +\operatorname{Im} F \quad (\text{实时演化}), \qquad G\dot{\theta} = -\operatorname{Re} F \quad (\text{虚时演化}).$$

- **`FullSumState` 精确节点切空间。** 当构型触及波函数节点（$\psi(x) = 0$ 且 $\partial_\theta\psi(x) \ne 0$）时，`TDVP` 通过 `model.amplitude(x, log_scale=s)` 直接对缩放振幅 $a = e^{-s}\psi$ 求导；未实现 `amplitude` 的模型在遇到节点时立即抛出 `ValueError`，绝不截断或静默丢弃零振幅行。
- **无正则化投影残差。** 每步均基于原始样本统计量报告流形投影残差 $r = \sqrt{\operatorname{Var}(H) + v^\top G v - 2 v^\top b}$。一般实参数流形仅在切空间对乘 $i$ 封闭（如成对实/虚部全纯参数化）时才严格守恒静态能量期望。

## 快速上手

给定已编译的 Hamiltonian `H`、观测量算符 `Mx` 以及支持复相位的波函数模块 `model_fs` 与 `model_mc`（完整 6 自旋环构造见 [examples/tdvp.py](../../examples/tdvp.py) 与 [examples/tvmc.py](../../examples/tvmc.py)）：

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import FullSumState, MCState

# 1. 确定性 FullSum TDVP：自适应 RK45 + 谱伪逆求解器
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# 2. 随机采样 tVMC：定步长 RK4 + 逐阶段重抽样
sampler = MetropolisSampler(H.space, n_chains=64, n_discard=8)
mc = MCState(sampler, model_mc, n_samples=4096, seed=123)
mc_driver = TDVP(
    state=mc,
    operator=H,
    propagation="real",
    solver=solvers.MinSR(diag_shift=1e-4, gram_storage="auto", solver="auto"),
    integrator=integrators.RK4(dt=1e-3),
    sampling=sampling.ResampleEachStage(),
)
mc_history = mc_driver.run(t_end=1.0, observe={"Mx": Mx})
```

步数计数跨多次 `run` 与断点恢复连续累加。可用 `log_every` 按步数间隔测量观测量，或传 `times=[0.25, 0.5, 0.75]` 指定精确物理观测时刻（步记录的 `energy` 对应第 0 子阶段起点；若需终点能量可传 `observe={"E": H}`）。

## 支持组件组合与显式合同校验

不兼容的组合在启动前即抛出 `TDVPContractError`，不会静默篡改算法语义：

| 组件 / 组合 | 支持状态 | 合同细则 |
| --- | --- | --- |
| `FullSumState` + `Euler`、`Heun`、`RK4`、自适应 `RK23` / `RK45` | 支持 | 误差范数支持 `"state"`（射线距离）、`"qgt"`（原始 $G_0$）、`"parameter"` 或自定义函数；`RK23`/`RK45` 默认启用 `fsal=True` 并在跨淬火、算符更新或恢复时自动失效缓存。 |
| `MCState` + 定步长 `Euler`、`Heun`、`RK4` | 支持 | 要求精确局域能量（`method="exact"`，`threshold=0.0`）；显式拒绝 `adaptive=True` 与随机局域能量估计器。 |
| `solvers.Spectral`（$\lambda, \rho \ge 0$；硬截断与 6 阶平滑截断） | 支持 | 秩感知 `eigh`（`cutoff_mode="eigenvalue"` 或 `"singular_value"`），并在等权独立阶段 MC Born 样本上支持实力信噪比过滤 `snr_tol > 0`。 |
| `solvers.SVD`（$\lambda, \rho \ge 0$；$R = 0$ 或严格 $R > 0$） | 支持 | 在 $X$（$R=0$）或白化 $X R^{-1/2}$（$R>0$）上做受预算约束的薄 SVD，并始终在原参数方程上复核残差。 |
| `solvers.Dense`、`solvers.MinSR`、`solvers.MatrixFree`（$R > 0$） | 支持 | `MinSR` 支持 `replicated`/`sharded`/`auto` 存储、`cholesky`/`cg`/`auto` 求解、`jacobi`/`nystrom` 预条件与隐式对偶 CG；`MatrixFree` 支持流式对角预条件与校验 `warm_start=True`。可用 `solvers.recommend_solver(...)` 自动推荐。 |
| `sampling.ResampleEachStage` / `ReweightWithinStep` | 支持（`MCState`） | `ReweightWithinStep(min_ess_fraction=...)` 相对第 0 阶段做重要性重加权，并在 ESS 跌破阈值时中止或重抽整步（`on_low_ess="resample_step"`）。 |

## 含时 Hamiltonian、量子淬火与冻结参数子空间

- **平滑含时 $H(t)$ 与分段淬火。** 传入纯函数 `operator(t) -> Hamiltonian`（或 `operators.TimeDependentOperator`）；瞬时淬火使用 `operators.PiecewiseOperator([QuenchSegment(t0, tq, H_pre), QuenchSegment(tq, t1, H_post)])`——积分步自动精确截断至 $t_q$，以 $H(t_q^-)$ 闭合前段并以 $H(t_q^+)$ 开启后段。
- **算符版本。** 含时函数可以在每个时刻返回新的 Hamiltonian。复用可变算符时，时间变化后要更新其 `.revision`，自定义算符也可通过 `TimeDependentOperator(fn, revision_fn=...)` 提供版本。只有各进程的缓存都有效，且算符仍为同一对象、版本也未变时，RK23 和 RK45 才会复用上一步的末端导数。
- **冻结参数子空间。** 在实例化 `TDVP` 前对任意参数子集设置 `p.requires_grad_(False)`，冻结参数在演化全程保持逐位不变并记入 checkpoint 布局。

## 事务级执行、RNG 流隔离与原子续算

每步 `step()` 均以事务方式执行：子阶段失败、低 ESS 中止、自适应拒步或任一 rank 异常都会跨所有卡一致回滚参数、缓冲区、物理时间、步计数、RNG 流与链构型。生产抽样、已接受端点测量（`TDVP.measurement_rng`）与可选影子验证（`shadow_validation=True`）严格使用各自独立的 RNG 流，开启或关闭观测绝不扰动物理演化轨迹。

`save_checkpoint(tdvp, path, fingerprint=...)` 与 `load_checkpoint(tdvp, path, fingerprint=...)` 提供原子 HDF5 动力学断点续算（`format="nqs-torch-tdvp"`）。

## 已验证的执行加速与硬件支持范围

- **FP64 Metropolis 短块 CUDA Graph（Ada SM89，PyTorch 2.12–2.14 + Triton）。** 通过受预算约束的多流 LRU 缓存在预分配缓冲区内重放定形提案块，在紧显存、不支持规则、CPU 或 Volta（SM70）上自动回退。
- **FullSum 缓存与 Ada CUDA Graph 子阶段。** 自动规划 `chunk_size`、缓存基矢态与 4 槽位 CSR LRU 缓存，并在符合条件的单卡 Ada SM89 `Dense` FullSum 子阶段上启用 CUDA Graph 重放。
- **多 GPU 行分片 `MinSR` 与 CG（SM70 & SM89 NCCL）。** 结合上三角对称 GEMM、`reduce_scatter_tensor` 与设备端分块收敛检测，详见 [显存预算](memory.md)。

## 自定义动力学扩展协议

无需修改 `TDVP` 主驱动，即可直接从 `nqs_torch.dynamics` 注入自定义的 `EvolutionRHS`（`rhs=`）、`TangentSolver`（`solver=`）、`ExplicitRK(tableau=RKTableau(...))`（`integrator=`）或 MC 阶段抽样策略（`sampling=`）。

---

相关文档：[Variational Monte Carlo](vmc.md) · [显存预算](memory.md) · [技术文档](README.md)
