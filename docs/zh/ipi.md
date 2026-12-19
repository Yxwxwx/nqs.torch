# Block 逆幂迭代

[English](../ipi.md) · [激发态](excited_states.md) · [Ising 环](../../examples/ipi_tfim.py) · [分子单重态](../../examples/ipi_molecular.py)

**实验接口。** 当你已知起始本征态或目标簇，可以让波函数随 Hamiltonian 连续变化，用 IPI 跟踪目标。只给 shift 无法确定根序。遇到能级交叉时尤其要独立核验物理态的身份。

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

实数 shift 对应 $\Omega=\omega I$。Ritz 模式每步用 $L$ 的 Hermitian 部分。求解器先用薄 SVD 压缩切空间，全求和时保留曲率正负号，随机采样时对投影算子做一般 SVD。普通 SGD 将位移应用一次。验证工具另有独立试步和可选的有限步校正。单独调用 `vmc.step()` 有数值失败回滚，不能保证残差下降或身份正确。

`physical_energy` 是各 Ritz 能量之和，`loss` 是各列残差平方的均值，force 为能量迹梯度的一半。线性方程解得很准或物理残差很小，都不能排除错根。

## 运行与内存

```sh
python examples/ipi_tfim.py
python examples/ipi_molecular.py
NQS_DEVICE=cuda python examples/ipi_molecular.py
```

分子示例需要安装 `pyscf` extra。两例都用 FP64，对 16 个组态全求和。全局 $B$ 行、$m$ 列、$p$ 个实参数时，两张实设计矩阵至少占 $16 Bmp$ 字节，复振幅再翻倍。120 行、3 个实输出、7,352 个参数的下限约 40.4 MiB。还要计入邻居导数、SVD、试步映射和事务备份。每个 rank 都保留全局设计矩阵。可从 `nqs_torch.memory` 导入 `MemoryPolicy`，用 `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` 限制工作区，预算不足会报错。

[单态延拓论文](https://arxiv.org/abs/2510.15030v2) 提供了基本思路。分子块方程、Ritz shift 和试步控制属于实验性扩展。作者复现适配器保留其独立的 log 导数约定。
