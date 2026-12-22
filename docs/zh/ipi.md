# Block 逆幂迭代

[English](../ipi.md) · [激发态](excited_states.md) · [Ising 环](../../examples/ipi_tfim.py) · [分子单重态](../../examples/ipi_molecular.py)

**实验接口。** 当你已知起始本征态或目标簇，可以让波函数随 Hamiltonian 连续变化，用 IPI 跟踪目标。只给 shift 无法确定根序。遇到能级交叉时尤其要独立核验物理态的身份。

## 单态电子–声子输运

[30 位点 PPP–Peierls 示例](../../examples/ipi_peierls.py) 使用 FP64 尝试一段输运。初态由开链 Hückel 单重态和声子真空组成。光学态将两个自旋激发相干相加，提案使用两者的非相干混合并加入均匀分量，使波函数节点也能贡献残差。

`PeierlsChain` 的 int64 输入每行依次为上自旋占据、下自旋占据和声子数。`TwoSurface` 每行只需振动占据数，电子面由联合宇称决定。两种算符均按需生成邻居。

`VibronicPath.driver(model, samples)` 构造单态 `ExcitedVMC`。初态决定要跟踪的分支，`target=(0,)` 中的编号用于标记分支和核对续算配置，单靠编号无法选根。`ProductPolicy(backend="pools", tolerance=0.004)` 独立抽取电子和声子样本，直接收缩因子，无需展开所有配对。每个 rank 对重复的声子组态只求值一次，合并各次抽样的权重，仍用全局原始样本数归一化。独立验收保留每次观测。默认的 `"joint"` 对联合组态独立抽样。两者都用新的联合样本检查回拟后的波函数。容差指物理残差范数，单位与 Hamiltonian 的能量单位一致。

若某个振动模式引起的统计波动较大，可用 `ProductPolicy(tolerance=0.004, sum_mode=0)`。模式从 0 编号，不计电子位点。联合抽样后端在投影方程中对第一个振动模式的全部能级求和。其余坐标每抽一次，最多需要计算该模式每个能级对应的一行。回拟与验收仍分别使用独立的联合样本。此选项要求使用按模式截断的乘积提案，不支持总占据数截断。

实验性 driver 目前使用单进程，样本量需为 8 的倍数。首次调用 `transport` 时传入 `checkpoint="path.pt"`，之后重建相同的 driver 和策略，续算时再传入 `resume=True`。拒绝会回滚模型并保留已消耗的随机序号。请查看 `result.coordinate`、`reason` 和 `estimates`。只有 τ = 1 才到达真实 Hamiltonian，候选态还需独立验根和精度复核。

## 用 Monte Carlo 跟踪分子激发态

[H₆](../../examples/ipi_h6.py) 用一个自旋适配输出跟踪第九个三重态，根号从 0 开始。[O₂](../../examples/ipi_o2.py) 用三个输出联合跟踪三个三重激发态。两例从 ROHF 轨道能出发。`ne` 是活性空间的 α、β 电子数，`c0` 是参考能量减去活性占据轨道能之和，`ecore` 是相互作用 Hamiltonian 的常数项。沿途保持同一轨道顺序。

```python
from nqs_torch.driver import IPIBranch, IPIPolicy, MolecularPath

path = MolecularPath(eps=eps, ne=(4, 2), c0=c0, h1e=h1e, g2e=g2e, ecore=ecore)
target = IPIBranch(anchor=(1, 3, 3, 0, 1, 0), root=8)
support = path.prepare(target)
rows = support.sampling(128, first=32, capacity=64)
vmc = support.driver(rows, seed=32001, floor=0.02, rcond=1e-6, lift="ket", guard_ridge_rel=0.003)
result = vmc.transport(
    path=path,
    target=target,
    policy=IPIPolicy(segments=16, acceptance="paired"),
    max_seconds=600,
    checkpoint="h6.chk",
)
print(result.status, result.coordinate, result.estimates)
```

局域码 0、1、2、3 依次表示空、α、β、双占据。O₂ 使用 `IPICluster(path.first_shell(), (1, 2, 3))`，由完整初始等能壳的一阶斜率分开三个目标态和保护态。构造器要求偶电子、最高权重扇区和由自旋纯组态构成的起始壳。边界不清时抛出 `anchor_unresolved`。

冻结副本抵消初始网络振幅，使初态恰好等于锚，当前网络的所有参数都能训练。每次拟合保留锚，从高残差组态和均匀尾部无放回抽样，全局抽样后再分给各 rank。Hamiltonian 作用和导数均计入一跳邻居与节点贡献。即使中心很少，邻居仍可能覆盖整个扇区。

```sh
python examples/ipi_h6.py --attempts 3
python examples/ipi_h6.py --resume
NQS_DEVICE=cuda python examples/ipi_o2.py
```

可安装 `pyscf` extra，或用 `--integrals file.npz` 传入 `eps, ne, c0, h, g, ecore`。一并保存轨道文件和 HDF5 checkpoint。按相同配方、rank 数和总预算重建 driver，设 `resume=True` 续算。暂停保留已用时间，拒绝的试步也消耗抽样。

`paused` 表示可继续。`unresolved` 时查看 `reason`、最后提交的 `coordinate` 和测量位置（如有，见 `estimates["evaluated_at"]`）。`candidate` 表示通过独立样本的经验筛查。报告激发态前仍需独立核验自旋、分支和物理残差。簇内允许列旋转，应比较整体子空间。

### 如何选择参数更新

在采样中心产生同一切向位移的参数更新可能有很多个。`lift="ket"` 对中心和一跳邻居去重，在满足中心约束的前提下，最小化这些组态上的水平位移平方和及参数岭惩罚，再用新映射重建有符号逆迭代方程。岭尺度是 `guard_ridge_rel` 乘拟合切向矩阵行范数的均方根。小规模用直接分解，大规模用投影共轭梯度。保护范围大时，求导仍可能覆盖几乎整个扇区。

`lift="sampled_ket", guard_rows=b` 保留全部不同中心，从已访问的其余组态中最多再抽 `b` 行，按纳入概率的倒数加权。这样可以降低保护成本，也可能遗漏重要方向。默认 `"euclidean"` 保留最小参数范数解。

`acceptance="paired"` 用一批新样本选步长，另一批独立样本可否决该步。推进前另抽四批，用同一个试验 Hamiltonian 比较段首和段尾。失败时恢复段首参数，必要时二分区间。暂停的 checkpoint 可能保存了超出最后提交位置的试验态。续算须保持策略一致，恢复旧版文件时请省略这些新选项。

在配对策略中指定 `start="predictor"`，可用临时一阶振幅表引导首段回拟。后续输运只用带原始锚的网络。回拟会增加开销，也可能无法保留解析预测的改善。

## 如何选择

三种方法都用 `ExcitedVMC`。根据物理任务搭配采样、目标和求解器。

| 任务 | 波函数与采样 | Objective | Preconditioner |
|---|---|---|---|
| 联合优化最低几态 | 多态，`NESMetropolis` 元组或 `ExactSum` | `NES()` | `MinSR(diag_shift=1e-3)` |
| 已知谱窗中优化单态 | 单态，物理组态 | `ShiftedTarget(omega)` | `MinSR(diag_shift=1e-3)` |
| 跟踪已初始化的分支或簇 | 单态或多态，物理组态与精确邻居 | `BlockIPI(shift="ritz")` 或固定实数 shift | `IPISolver()` |

给定 Hamiltonian 和已有初猜的模型，执行一步后重新评价。

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import BlockIPI
from nqs_torch.optimizer import IPISolver
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

state = MultiState(H.space, model=model, sampling=ExactSum())
objective = BlockIPI(shift="ritz")
vmc = ExcitedVMC(
    H,
    state=state,
    objective=objective,
    preconditioner=IPISolver(),
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0),
)
step = vmc.step()
current = objective.evaluate(H, state)
print(current.diagnostics["ritz_energies"], current.loss.sqrt())
```

`step` 记录更新前的物理量。第二次评价使用新参数，采样时可能产生新批次。若模型存在节点，请实现 `amplitude(x, *, log_scale=0.0)`，直接计算可微原始振幅乘 `exp(-log_scale)`。对奇异的 log 导数取指数会丢失节点处的导数。

## 一步在解什么

在物理内积下把模型输出正交化为 $Q$，令 $L=Q^\dagger HQ$，$R=HQ-QL$。水平切空间 $T$ 去除列旋转和归一化的变化。求解器在实参数坐标下求解

$$
\operatorname{Re} T^\dagger [H(Td)-(Td)\Omega]
= -\operatorname{Re} T^\dagger R.
$$

实数 shift 对应 $\Omega=\omega I$。Ritz 模式每步用 $L$ 的 Hermitian 部分。求解器先用薄 SVD 压缩切空间，全求和时保留曲率正负号，随机采样时对投影算子做一般 SVD。普通 SGD 将位移应用一次。`transport()` 在独立样本上筛选有限步长。单独调用 `vmc.step()` 有数值失败回滚，不能保证残差下降或身份正确。

`physical_energy` 是各 Ritz 能量之和，`loss` 是各列残差平方的均值，force 为能量迹梯度的一半。线性方程解得很准或物理残差很小，都不能排除错根。

## 全求和示例与内存

```sh
python examples/ipi_tfim.py
python examples/ipi_molecular.py
NQS_DEVICE=cuda python examples/ipi_molecular.py
```

分子示例需要安装 `pyscf` extra。两例都用 FP64，对 16 个组态全求和。全局 $B$ 行、$m$ 列、$p$ 个实参数时，两张实设计矩阵至少占 $16 Bmp$ 字节，复振幅再翻倍。120 行、3 个实输出、7,352 个参数的下限约 40.4 MiB。还要计入邻居导数、SVD、试步映射和事务备份。每个 rank 都保留全局设计矩阵。可从 `nqs_torch.memory` 导入 `MemoryPolicy`，用 `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` 限制工作区，预算不足会报错。

[单态延拓论文](https://arxiv.org/abs/2510.15030v2) 提供了基本思路。分子块方程、Ritz shift 和试步控制属于实验性扩展。作者复现适配器保留其独立的 log 导数约定。
