# 含时变分原理（TDVP / tVMC）

[English](../tdvp.md) · [技术文档](README.md)

`TDVP` 在实参数坐标下，使用射影 McLachlan 变分原理（$\hbar = 1$）演化任意 PyTorch `nn.Module` 波函数，兼容静态、含时 $H(t)$ 及分段 quench `Hamiltonian`。同一个 driver 根据状态对象自动分派两条标准路线，共用时间积分与事务生命周期：

- **FullSum TDVP**（`FullSumState`）：在有界 Hilbert 扇区内精确求和构造变分方程，消除抽样噪声，仅保留 ansatz 的变分投影误差。
- **Monte Carlo tVMC**（`MCState`）：基于采样器与 exact local energy 估计同一个变分方程。

## 对比两种演化方式

安装基础包后即可在 CPU 上运行 [tdvp.py](../../examples/tdvp.py) 和 [tvmc.py](../../examples/tvmc.py)。

```bash
python examples/tdvp.py
python examples/tvmc.py
```

两个脚本都从 $|+\rangle^{\otimes 6}$ 出发，在六站点环上按 $H=-\sum_i Z_i Z_{i+1}$ 演化。最近邻 Jastrow 波函数的耦合参数取 $it$ 时恰好表示精确演化态。脚本逐时刻打印每站点横向磁化强度和解析值 $\langle M_x(t)\rangle=\cos^2(2t)$。对照两份脚本的 B 段即可看到区别。TDVP 对全部 64 个组态求和，使用自适应 RK45。tVMC 在固定步长 RK4 的每个阶段用 Metropolis 抽取 4,096 个样本，观测使用独立随机流。

## 数学约定与节点处理

沿用 bra 行约定 $H_{xy} = \langle x|H|y\rangle$、全局归一化权重 $w_s \ge 0$（$\sum_s w_s = 1$）、实可训练参数 $\theta \in \mathbb{R}^P$、对数导数 $O_{s\mu} = \partial_{\theta_\mu}\log\psi(x_s)$、中心化导数 $D = O - \langle O\rangle_w$ 以及 $\delta E = E_{\mathrm{loc}} - \langle E_{\mathrm{loc}}\rangle_w$，令

$$
S = D^\dagger W D, \qquad F = D^\dagger W \delta E, \qquad G = \operatorname{Re} S.
$$

射影 McLachlan 方程在实坐标下为

$$
G\dot{\theta} = +\operatorname{Im} F \quad (\text{实时间}), \qquad
G\dot{\theta} = -\operatorname{Re} F \quad (\text{虚时间}),
$$

由共享的实化最小二乘内核 $\min_v \|\sqrt{W}(Dv - y)\|^2 + v^T R v$ 求解：实时间传入 $y = -i\delta E$，虚时间传入 $y = -\delta E$；既有 `VMC` 则通过旧 wrapper 保持 $y = 2\delta E$ 的行为。

在 `FullSumState` 上，若态存在节点（$\psi(x) = 0$ 且 $\partial_\theta \psi(x) \ne 0$），框架通过带固定缩放 $s$ 的 `model.amplitude(x, log_scale=s)` 构造节点安全的水平振幅切空间：

$$
a = e^{-s}\psi, \qquad z = \frac{a}{\sqrt{a^\dagger a}}, \qquad
B = \frac{\partial_\theta a}{\sqrt{a^\dagger a}}, \qquad A = B - z(z^\dagger B),
$$

求解 $[\operatorname{Re}(A^\dagger A) + R]v = \operatorname{Re}(A^\dagger u)$，其中 $u = -i(Hz - Ez)$ 或 $u = -(Hz - Ez)$。检测到节点但模型未提供 `amplitude(x, log_scale=...)` 时直接抛出 `ValueError`，不会以截断、加 $\epsilon$ 或删零行掩盖节点导数。

正则化后报告的投影残差始终使用完整未正则化公式

$$
r = \sqrt{\operatorname{Var}(H) + v^T G v - 2 v^T b},
$$

其中 $\operatorname{Var}(H)$ 来自未合并重复中心的原始样本统计。一般实参数复波函数流形不自动保持辛结构，静态能量并不普遍守恒；仅当切空间对乘以 $i$ 封闭（例如完整复态或按 Re/Im 成对参数化的全纯模型）时，实时间演化才具备相应的守恒性质。

## 快速上手

```python
from nqs_torch.driver import TDVP
from nqs_torch.dynamics import integrators, sampling, solvers
from nqs_torch.vqs import FullSumState, MCState

# FullSum TDVP：自适应 RK45 + 谱伪逆
full = FullSumState(H.space, model_fs, max_states=4096)
exact_driver = TDVP(
    state=full,
    operator=H,
    propagation="real",
    solver=solvers.Spectral(hard_cutoff=1e-8, smooth_cutoff=0.0),
    integrator=integrators.RK45(dt=1e-3, atol=1e-6, rtol=0.0, norm="qgt"),
)
history = exact_driver.run(t_end=2.0, observe={"Mx": Mx})

# Monte Carlo tVMC：固定步长 RK4 + 每 stage 重新抽样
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

步号按已接受的演化步累计，多次调用或续算时延续计数。设置 `log_every` 后，在间隔的整数倍和最终端点观测。如需按物理时间观测，可以用 `run(t_end=1.0, times=[0.25, 0.5, 0.75], observe={"Mx": Mx})`。driver 自动包含最终时刻，返回的历史记录保留每个已接受的演化步。内置求解器的 `energy` 对应步首。对于静态 Hamiltonian，用 `observe={"E": H}` 测量步末能量。

## 组合支持矩阵与明确边界

`TDVP` 在入口显式校验数学与统计合同，对不支持的组合直接抛出 `TDVPContractError`，不做静默回退：

| 组合 | 状态 | 说明 |
| --- | --- | --- |
| `FullSumState` + `Euler` / `Heun` / `RK4` / 自适应 `RK23` / `RK45` | 支持 | 自适应误差范数支持 `"state"`（抗抵消相位对齐射线距离）、`"qgt"`（未正则化原始度规，预算内保留原始 $G_0$ 并立即释放 $A$/$X$）、`"parameter"` 或自定义函数。确定性 `FullSumState` + `McLachlanRHS` 支持 FSAL（`RK23`/`RK45` 默认 `fsal=True`，稳态 RHS 次数分别由 $4\to 3$ 与 $7\to 6$）及拒步 stage-0 复用，并在 quench 断点、算符 revision 变化、外部参数/buffer 修改及 checkpoint 恢复时自动失效。 |
| `MCState` + 固定步长 `Euler` / `Heun` / `RK4` | 支持 | 需使用 exact local energy（`method="exact"`, `threshold=0.0`） |
| `MCState` + `adaptive=True` | 拒绝 | 普通嵌入式 RK 差分混入采样噪声，当前版本不对 MC 开放自适应步长 |
| `solvers.Spectral`（$\lambda \ge 0$、$\rho \ge 0$、硬截断与六次平滑截断） | 支持 | 基于 `eigh` 的秩感知求解；支持 `cutoff_mode="eigenvalue"` 与 `"singular_value"` |
| `solvers.SVD`（$\lambda \ge 0$、$\rho \ge 0$、硬截断与六次平滑截断） | 支持（$R=0$ 或全 $r_i > 0$；混合零与正对角项显式拒绝） | 受显存预算约束的直接薄 SVD：当 $R=0$ 时作用于 $X=[\operatorname{Re}(A);\operatorname{Im}(A)]$，当全 $r_i>0$ 时作用于白化设计矩阵 $X_w=X R^{-1/2}$。截断、`effective_rank` 与 `condition_number`（$\sigma_{\max}/\sigma_{\min,\text{retained}}$）均针对该设计矩阵；启用滤波时，带正则的 `SVD` 与作用于 $G+R$ 的 `Spectral` 不因截断数值相同而自动等价。线性残差始终按原参数方程如实计算。 |
| `solvers.Dense` / `solvers.MinSR` / `solvers.MatrixFree` | 支持 | 要求严格正定正则化；`MinSR` 在 `MCState` 与 `FullSumState` 上均实际执行 `gram_storage`（`replicated`/`sharded`/`auto`）、`solver`（`cholesky`/`cg`/`auto`）、`preconditioner`（`auto`/`none`/`jacobi`/`nystrom`）、`tolerance`、非均匀对角 $R$ 的精确白化 Woodbury 对偶求解、多卡 CUDA 自动分片（$M \ge 8192$）及紧预算隐式对偶 CG 回退。`MatrixFree` 支持可选的 O(chunk × P) 流式 `preconditioner="diagonal"`、GPU 分块收敛检查 CG 与事务级参数空间 `warm_start=True`（始终以原方程真实残差为停机判据）；可使用 `solvers.recommend_solver(...)` 获取结合语义、卡数、因子路径与预算的选型建议。 |
| Real-force SNR（`Spectral(snr_tol > 0)`） | 支持（MC + dense + 每 stage 等权 Born 抽样） | 针对真实实坐标逐样本力 `Im(D* δE)` / `-Re(D* δE)`；IID `counts` 使用全局总抽样数 $N = \sum c_u$，MCMC 使用有序 chain/time 分块标准误 |
| SNR + `FullSumState`、`ReweightWithinStep`、`MinSR`/`MatrixFree`、tempered/非等权批次、缺少 `chain_ids`/`time_ids` 的 MCMC | 拒绝 | 不静默退回 dense 或错误的 IID 标准误公式 |
| `sampling.ReweightWithinStep(min_ess_fraction=...)` | 支持（`MCState`） | 全局稳定对数重加权，保留基础 `weights` 与 `counts`，按 $(\sum c a)^2 / \sum c a^2$ 计算重要性 ESS；低 ESS 默认回滚报错，可选整步重抽样重试。需注意重要性 ESS 仅衡量相对步首 anchor 的重加权权重退化，使用 Metropolis 链时仍应对慢观测量独立监测链自相关时间（$\tau_{\mathrm{int}}$）与接受率。 |
| `TDVP` 中使用 direct / semistochastic local energy | 拒绝 | `VMC` 既有功能不变；当前版本 tVMC 仅支持 exact local energy |

## 含时 Hamiltonian、Quench 与冻结参数子空间

- **平滑 $H(t)$**：传入纯函数 `operator(t) -> Hamiltonian`（或 `operators.TimeDependentOperator`）。若在不同时刻返回同一可变对象且未递增 `.revision`，入口会拒绝，避免 `FullSumState` 误用过期 CSR 缓存。
- **分段 quench**：使用 `operators.PiecewiseOperator([operators.QuenchSegment(t0, tq, H_pre), operators.QuenchSegment(tq, t1, H_post)])`。步长自动截断到断点：左段末 stage 使用 $H(t_q^-)$，跨断点清空算符缓存并保持波函数连续，右段首 stage 使用 $H(t_q^+)$。
- **冻结参数传播**：构造 `TDVP` 前对需要冻结的参数设置 `p.requires_grad_(False)`。冻结参数继续参与前向传播且在演化中逐位不变，其完整 active 布局记录在 dynamics checkpoint 中。Stage 切空间快照活动参数与注册 buffer，并对不可变冻结主干采用共享权重加 identity/`_version` 校验（构造 stage 后修改冻结参数，或在导数前向中原地修改注册 buffer，均抛出 `TDVPContractError`）；`NNBF` 的 factored 路径在子集冻结时自动切回通用 autograd。

## 事务回滚、随机流隔离、显存预算与断点续算

每个 `step()` 都是原子事务：参数通过 `torch.no_grad()` `copy_` 绑定（禁用 `.data`），任意 stage 报错、低 ESS 中止、自适应拒步或单 rank 异常都会在全部 rank 上一致回滚参数、buffer、物理时间、步数、随机流与采样链状态。独立调用 `measure()` 同样在观测流上具备事务隔离：观测失败时在所有 rank 上一致回滚 `measurement_rng`、`measurement_estimator_rng` 与测量链，不撤销此前已接受的动力学步骤。观测采样与 shadow 采样复用 `MCState` 统一的 rank-local/collective 协调入口。

生产采样（`MCState.sampler_rng`、`estimator_rng`）、accepted endpoint 观测（`TDVP.measurement_rng`）和独立 shadow 验证（`shadow_validation=True`、`TDVP.validation_rng` 及独立采样链）严格隔离，开启观测或 shadow 诊断不会扰动主轨迹与生产随机流。步骤记录中的 `projection_residual` 在每步首 stage（步首）计算，而 `observables` 在提交后的步末（endpoint）计算；评估精度时应区分变分投影误差、时间积分误差、MC 统计误差与正则化/滤波误差。

当 `MCState` 配置 `MemoryPolicy` 时，`TDVP` 会额外计入 accepted/trial 参数向量、RK slopes、事务快照与 anchor 样本占用，再分配估计器与求解器工作区。

## 已验证的执行加速与硬件支持范围

- **FP64 稳态 Metropolis 短块 CUDA Graph**（`MetropolisSampler`，已在 NVIDIA Ada SM89 + PyTorch 2.12–2.14 + Triton + `CUDAGraph.register_generator_state` 上实测验证）：将固定大小的短 proposal block 捕获后重放到预分配输出缓冲区，并以有界多流 LRU 缓存隔离生产、观测和 shadow 三条随机流，避免相互驱逐。完整保持原地参数更新可见性、RNG 回滚一致性、hook/存储变更失效与 `MemoryPolicy` 记账；不满足资格的模型、规则、紧预算、CPU 及 Volta（SM70）自动使用可移植的 eager/Triton 路径。
- **FullSum 执行优化与 Ada CUDA Graph 阶段**（`FullSumState` + `McLachlanRHS`）：全平台受益于预算内自动 `chunk_size`、不可变基组配置缓存（`sample()` 返回可变拷贝）、跨 Hamiltonian 与观测算符的有界 4 槽 CSR LRU 缓存、单阶段打包同步诊断及预算内原始 $G_0$ 保留。在已验证的 Ada SM89 CUDA 运行时（PyTorch 2.12–2.14）上，单卡纯 tensor `Dense` FullSum 阶段进一步启用有界 CUDA Graph 重放，遇到节点、hook、buffer 原地修改或预算不足时自动回退至 eager/amplitude 路径；Volta（SM70）与 CPU 保持可移植参考路径，不做未实测的图捕获扩展。
- **多卡分布式 MinSR 与 CG**（`MinSR` / `MatrixFree`）：在使用 NCCL 的 NVIDIA SM70 与 SM89 上，行分片 Gram 构造使用上三角对称 GEMM 与 `reduce_scatter_tensor`，CUDA CG 启用 GPU 驻留分块收敛检查与零额外分配缓冲区复用；异步 Gram 归约重叠（配独立控制流失败协调检查）在 Ada（SM89）上启用，Volta（SM70）使用已验证的同步归约路径。详见[显存预算](memory.md)。

`save_checkpoint(tdvp, path, fingerprint=...)` 与 `load_checkpoint(tdvp, path, fingerprint=...)` 原子发布独立的 HDF5 dynamics checkpoint（`format="nqs-torch-tdvp"`），保存完整模型权重、精确 active 参数布局、积分器/时间/分段状态及各 rank 的 CPU/CUDA/采样/观测/验证随机流与链状态，同时完全兼容既有 `VMC` v2 checkpoint。续算要求相同的 world size、设备类型、fingerprint 与 active 参数布局。

## 四套参考手册脚本与扩展方式

以下四个单文件脚本实现四套参考库手册的物理协议，并输出机器可读的 manifest 与轨迹数据：

- [tools/validation/tdvp_netket_ising.py](../../tools/validation/tdvp_netket_ising.py) — 10 自旋 1D PBC Ising quench（NetKet 协议：FullSum RK23、固定步 MC RK4、独立 1024 维 ED 及 2 自旋进动回归）
- [tools/validation/tdvp_jvmc_ising.py](../../tools/validation/tdvp_jvmc_ising.py) — 6 自旋 1D PBC Ising 幺正演化（jVMC 2.0 协议：FullSum RK45 + `Spectral`、独立 64 维 ED 与 MC 扩展）
- [tools/validation/tdvp_quantax_ising2d.py](../../tools/validation/tdvp_quantax_ising2d.py) — $4 \times 4$ 2D PBC Ising quench（Quantax 协议：理想 $|+\rangle^{\otimes 16}$ 与制备 NQS 起态的稀疏 Krylov ED、FullSum 与定期重置链的 MC Heun）
- [tools/validation/tvmc_laqx_hofstadter.py](../../tools/validation/tvmc_laqx_hofstadter.py) — $8 \times 6$ OBC 4 费米子 Hofstadter quench（LaQX 协议：冻结主干 NNBF + 复输出头、RK4 + 六次平滑谱伪逆、endpoint 与 RK4 stage 平均密度及可选稀疏 Krylov ED）

开发新动力学变体时只需替换 `nqs_torch.dynamics` 中的单一层次，不必重写 `TDVP`、Hamiltonian 或波函数：

- 自定义变分方程 / target：传入实现 `EvolutionRHS.evaluate(time, parameters, context) -> RHSResult` 的 `rhs=`（允许返回空 `diagnostics={}`，未提供的物理诊断字段在 `TDVPStep` 中置为 `None`）。
- 自定义线性求解器或谱滤波：传入实现 `TangentSolver.solve(problem) -> (SolveResult, rhs_raw)` 的 `solver=`；`FullSumState` 与 `MCState` 下的 `problem.tangent.jvp`、`adjoint` 与 `problem.target` 统一在欧氏残差空间中定义。
- 自定义 RK 格式：构造 `integrators.ExplicitRK(tableau=integrators.RKTableau(...), ...)`。
- 自定义 MC stage 采样策略：传入实现 `stage_samples(state, *, context, estimator)` 的 `sampling=`。

---

[Variational Monte Carlo](vmc.md) · [显存预算](memory.md) · [技术文档](README.md)
