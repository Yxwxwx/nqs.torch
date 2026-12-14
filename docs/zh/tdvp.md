# 含时变分原理（TDVP / tVMC）

[English](../tdvp.md) · [技术文档](README.md)

`TDVP` 在实参数坐标下基于射影 McLachlan 变分原理（$\hbar = 1$）演化任意 PyTorch `nn.Module` 波函数，统一支持静态、平滑含时 $H(t)$ 与分段淬火（quench）`Hamiltonian`。同一驱动根据状态对象自动派发两条演化后端，共享时间积分器、切空间求解器、事务级回滚与断点续算：

- **FullSum TDVP（`FullSumState`）** — 在有界对称扇区内精确求和构造变分方程，彻底消除蒙特卡洛抽样噪声，仅保留流形的变分投影误差。
- **Monte Carlo tVMC（`MCState`）** — 利用现有抽样器与精确局域能量（`method="exact"`）随机估计同一变分方程。

## 对比全求和 TDVP 与随机抽样 tVMC

仅需基础安装包即可在 CPU 上直接运行 [examples/tdvp.py](../../examples/tdvp.py) 与 [examples/tvmc.py](../../examples/tvmc.py)：

```bash
python examples/tdvp.py
python examples/tvmc.py
```

两份脚本均从 $|+\rangle^{\otimes 6}$ 出发，在 6 自旋周期环上按 $H = -\sum_i Z_i Z_{i+1}$ 演化：取耦合参数 $it$ 的最近邻 Jastrow 波函数恰好给出精确演化态，可逐时刻与解析磁化曲线 $\langle M_x(t)\rangle = \cos^2(2t)$ 对照。`tdvp.py` 对全部 64 个基矢求和并采用自适应 RK45；`tvmc.py` 在固定步长 RK4 的每个子阶段抽取 4,096 个 Metropolis 样本，并使用独立随机流测量观测量。

## 变分方程与节点安全切空间

记 bra 行矩阵元 $H_{xy} = \langle x|H|y\rangle$、全局归一化权重 $w_s \ge 0$（$\sum_s w_s = 1$）、实可训练参数 $\theta \in \mathbb{R}^P$、对数导数 $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$、中心化导数 $D = O - \langle O\rangle_w$ 及 $\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$，令 $S = D^\dagger W D$、$F = D^\dagger W \delta E$、$G = \operatorname{Re} S$。射影 McLachlan 方程求解

$$G\dot{\theta} = +\operatorname{Im} F \quad (\text{实时间}), \qquad G\dot{\theta} = -\operatorname{Re} F \quad (\text{虚时间}),$$

内部统一归约为实化正则最小二乘 $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^\top R v$（实时间取 $y = -i\delta E$，虚时间取 $y = -\delta E$）。

- **`FullSumState` 节点安全幅值切空间。** 当波函数出现节点（$\psi(x) = 0$ 且 $\partial_\theta\psi(x) \ne 0$）时，`TDVP` 通过带固定缩放 $s$ 的 `model.amplitude(x, log_scale=s)` 直接对 $a = e^{-s}\psi$ 求导，构造 $z = a/\sqrt{a^\dagger a}$、$B = (\partial_\theta a)/\sqrt{a^\dagger a}$ 与水平切向量 $A = B - z(z^\dagger B)$，求解 $[\operatorname{Re}(A^\dagger A) + R]v = \operatorname{Re}(A^\dagger u)$（$u = -i(Hz - Ez)$ 或 $-(Hz - Ez)$）。若存在节点但模型未提供 `amplitude(x, log_scale=...)`，驱动直接抛出 `ValueError`，绝不截断或丢弃零行。
- **未正则化投影残差。** 每步报告 $r = \sqrt{\operatorname{Var}(H) + v^\top G v - 2 v^\top b}$（$\operatorname{Var}(H)$ 取自未合并重复中心的原始样本统计）。一般实参数变分流形不自动具备辛结构；仅当切空间对乘以 $i$ 封闭（如成对 Re/Im 全纯参数化）时，实时间演化才严格守恒静态能量。

## 快速上手

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.vqs import FullSumState, MCState

# 确定性 FullSum TDVP：自适应 RK45 + 谱伪逆求解器
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# 随机抽样 tVMC：固定步长 RK4 + 逐 stage 重新抽样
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

步号按已接受演化步跨调用与续算连续累计。设 `log_every` 可在间隔整倍数与终点 `t_end` 测量观测量，或通过 `times=[0.25, 0.5, 0.75]` 指定精确物理观测时刻（步记录中的 `energy` 对应步首 stage 0；如需步末能量可传入 `observe={"E": H}`）。

## 支持矩阵与显式合同校验

`TDVP` 在入口严格核验数学与统计前提，不支持的组合直接抛出 `TDVPContractError` 而非静默降级：

| 组件 / 组合 | 状态 | 合同与行为说明 |
| --- | --- | --- |
| `FullSumState` + `Euler`、`Heun`、`RK4`、自适应 `RK23` / `RK45` | 支持 | 自适应误差范数支持 `"state"`（射线距离）、`"qgt"`（原始未正则 $G_0$）、`"parameter"` 或自定义函数。`RK23`/`RK45` 默认启用 `fsal=True`（稳态 RHS 评估次数分别由 $4\to 3$ 与 $7\to 6$）并在拒步后复用 stage 0；跨越 quench 断点、算符 revision 更新、外部参数修改或续算时自动失效缓存。 |
| `MCState` + 固定步长 `Euler`、`Heun`、`RK4` | 支持 | 要求精确局域能量（`method="exact"`, `threshold=0.0`）；`MCState` 上显式拒绝 `adaptive=True` 与随机局域能量估计器。 |
| `solvers.Spectral`（$\lambda, \rho \ge 0$；硬截断与六阶平滑截断） | 支持 | 基于 `eigh` 的秩感知求解，支持 `cutoff_mode="eigenvalue"` 或 `"singular_value"`。实坐标信噪比滤波（`snr_tol > 0`）支持稠密等权逐 stage 新抽样的 MC Born 批次（IID `counts` 采用全局 $N = \sum c_u$，MCMC 采用有序链/时间分块标准误；拒绝 `FullSumState`、`ReweightWithinStep`、`MinSR`/`MatrixFree` 及回火批次）。 |
| `solvers.SVD`（$\lambda, \rho \ge 0$；$R = 0$ 或严格 $R > 0$） | 支持 | 显存受控的直接薄 SVD，作用于 $X$（$R=0$）或白化矩阵 $X R^{-1/2}$（全 $r_i > 0$；拒绝零与正混合的 $R$），始终在原参数方程上复核线性残差。 |
| `solvers.Dense`、`solvers.MinSR`、`solvers.MatrixFree`（$R > 0$） | 支持 | `MinSR` 支持 `gram_storage`（`replicated`/`sharded`/`auto`）、`solver`（`cholesky`/`cg`/`auto`）、`preconditioner`（`auto`/`none`/`jacobi`/`nystrom`）、白化 Woodbury 对偶求解、多卡自动分片（$M \ge 8192$）及紧预算隐式对偶 CG。`MatrixFree` 支持流式 `preconditioner="diagonal"`、GPU 分块检查 CG 与经原残差核验的 `warm_start=True`。可用 `solvers.recommend_solver(...)` 自动推荐求解器。 |
| `sampling.ResampleEachStage` / `ReweightWithinStep` | 支持（`MCState`） | `ReweightWithinStep(min_ess_fraction=...)` 相对步首锚点做全局稳定对数重加权（保留基础 `weights` 与 `counts`），重要性 ESS 低于阈值时报错回滚或整步重抽样重试（`on_low_ess="resample_step"`）。 |

## 含时算符、分段淬火与冻结参数子空间

- **平滑 $H(t)$ 与分段 quench。** 平滑含时体系传入纯函数 `operator(t) -> Hamiltonian`（或 `operators.TimeDependentOperator`；原地修改可变算符而不递增 `.revision` 会被拒绝）。瞬时淬火使用 `operators.PiecewiseOperator([QuenchSegment(t0, tq, H_pre), QuenchSegment(tq, t1, H_post)])`：步长自动截断至断点 $t_q$，左段末 stage 用 $H(t_q^-)$，跨断点刷新算符缓存，右段首 stage 用 $H(t_q^+)$。
- **冻结参数子空间。** 构造 `TDVP` 前对需冻结的参数设 `p.requires_grad_(False)`：冻结参数继续参与前向且逐位保持不变，stage 快照对其共享底层存储并做 `_version` 变更守护，完整活跃参数布局随 checkpoint 一并持久化。

## 事务级步进、随机流隔离与断点续算

每个 `step()` 均作为原子事务执行（`torch.no_grad()` `copy_`）：任何子阶段异常、低 ESS 中止、自适应拒步或单卡故障均在所有 rank 上一致回滚参数、buffer、物理时间、步计数、全部随机流与游走链。生产抽样（`MCState.sampler_rng`、`estimator_rng`）、步末观测（`TDVP.measurement_rng`）与可选 `shadow_validation=True`（`TDVP.validation_rng` 及独立采样链）严格隔离，开启任何观测或诊断绝不扰动主物理演化轨迹。

`save_checkpoint(tdvp, path, fingerprint=...)` 与 `load_checkpoint(tdvp, path, fingerprint=...)` 原子读写 `format="nqs-torch-tdvp"` HDF5 文件，完整保存模型权重、活跃参数布局、积分器/时间/分段状态以及各 rank 的全部随机流与链状态。

## 已验证的执行加速与硬件支持范围

- **FP64 稳态 Metropolis 短块 CUDA Graph（Ada SM89，PyTorch 2.12–2.14 + Triton）。** 将固定形状的短提案块捕获重放至预分配缓冲，并以有界多流 LRU 缓存隔离生产、观测与验证三条随机流；紧预算、不支持的规则、CPU 及 Volta（SM70）自动回退至可移植 eager/Triton 路径。
- **FullSum 缓存与 Ada CUDA Graph 阶段。** 全平台启用预算感知自动 `chunk_size`、不可变基矢缓存、跨 Hamiltonian 与观测算符的 4 槽 CSR LRU 缓存及预算内原始 $G_0$ 复用；Ada SM89 单卡纯张量 `Dense` FullSum 阶段进一步支持有界 CUDA Graph 重放（遇节点或 hook 自动回退）。
- **多卡分布式行分片 `MinSR` 与 CG（SM70 与 SM89 NCCL）。** 采用上三角对称 GEMM 配合 `reduce_scatter_tensor`（SM89 启用异步归约重叠与独立控制流失败协调；SM70 采用同步归约）及 GPU 驻留分块收敛检查 CG，详见[显存预算](memory.md)。

## 社区基准验证脚本与自定义动力学扩展

`tools/validation/` 下提供四套单文件基准驱动：[tdvp_netket_ising.py](../../tools/validation/tdvp_netket_ising.py)（10 自旋一维 Ising 淬火）、[tdvp_jvmc_ising.py](../../tools/validation/tdvp_jvmc_ising.py)（6 自旋幺正演化）、[tdvp_quantax_ising2d.py](../../tools/validation/tdvp_quantax_ising2d.py)（$4\times 4$ 二维 Ising 淬火）与 [tvmc_laqx_hofstadter.py](../../tools/validation/tvmc_laqx_hofstadter.py)（$8\times 6$ 四费米子 Hofstadter 淬火，冻结主干 `NNBF`）。

研究新型动力学算法时，无需修改 `TDVP` 驱动本身，只需按 `nqs_torch.dynamics` 协议替换单一组件：自定义右端项 `EvolutionRHS`（`rhs=`）、切空间求解器 `TangentSolver`（`solver=`）、任意显式龙格–库塔表 `ExplicitRK(tableau=RKTableau(...))`（`integrator=`）或 MC 阶段抽样策略（`sampling=`）。

---

[Variational Monte Carlo](vmc.md) · [显存预算](memory.md) · [技术文档](README.md)
