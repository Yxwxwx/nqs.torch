# 自定义 Hamiltonian

## 快速开始

在支持 Slurm 的集群上安装锁定环境并执行四站点 Heisenberg 开链示例。

```bash
uv sync --locked --group dev
mkdir -p logs
sbatch --partition=cpu --cpus-per-task=2 --mem=4G --time=00:05:00 \
  slurm/cpu.sbatch .venv/bin/python tools/examples/heisenberg.py
```

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver, Q, exact

driver = HamiltonianDriver()
driver.initialize_system(n_sites=4, target=Q(0, 0, 0))
plus = np.array([[0.0, 0.0], [1.0, 0.0]])
basis = [[(Q(0, -1, 0), 1), (Q(0, 1, 0), 1)]] * 4
ops = [{"": np.eye(2), "Z": np.diag([-0.5, 0.5]), "P": plus, "M": plus.T}] * 4
driver.ghamil = driver.get_custom_hamiltonian(basis, ops)
bonds = [0, 1, 1, 2, 2, 3]
b = driver.expr_builder().add_term("ZZ", bonds, 1.0)
b.add_term("PM", bonds, 0.5).add_term("MP", bonds, 0.5)
H = driver.get_hamiltonian(b.finalize(fermionic_ops=""))

row = H.connections(torch.tensor([[1, 0, 1, 0]]))
A = H.to_scipy_csr()
sol = exact.diagonalize(H, k=1, representation="csr")
print(row.diagonal, row.states, row.values)
print(A.shape, sol.eigenvalues, sol.residuals)
```

矩阵形状为 `(6, 6)`，基态能约为 −1.616025403784439。以下示例均可用上面的 Slurm 命令执行。自旋例子还验证同一个 H 对任意非零复波函数的局域能。

- [四站点 Heisenberg 开链](../tools/examples/heisenberg.py)
- [四站点 Hubbard 周期链](../tools/examples/hubbard.py)
- [二维 2×3 Hubbard 周期格点与低能谱](../tools/examples/hubbard_2d.py)
- [电子与截断声子耦合](../tools/examples/electron_boson.py)

## 模型构造与矩阵行

构造流程与 block2 的阿贝尔接口对应。通过 `initialize_system` 选空间，再定义 `site_basis`、`site_ops`，用 `expr_builder` 录入有序乘积，最后将 `finalize` 的结果编译成独立的 H。局域矩阵使用 `[bra, ket]` 和声明的基序。空名矩阵必须是单位矩阵。输入也接受 `(Q(delta_n, delta_two_sz, delta_pg), matrix)`，编译时核对非零块。

- `Q(n, two_sz, pg)` 的前两项相加，`pg` 使用 XOR。可用 `sector={"n": N}` 选总粒子数扇区，或用 `target=Q(...)` 同时指定三项。电子 SZ 用固定 `n`、`two_sz`，SGF 或含自旋翻转的模型可只固定 `n`。有限玻色局域空间可复用 `n` 表示守恒玻色数。
- 电子局域基依次为真空、α、β、αβ。模式按站点升序交错，站点内 α 在 β 之前。显式 `fermionic_ops="cdCD"` 声明奇算符，模型可用 `site_parity` 指定各局域态的费米宇称。含奇算符的站点默认用电子数模 2，其他站点默认全偶。只有偶算符的电子旁观站点需显式给出宇称。
- `add_term` 支持广播及展平站点表，`add_terms` 支持系数向量和二维站点表，`add_sum_term` 支持系数张量、轴置换和筛选。筛选在乘 `factor` 之前。需要保留输入的全部有限系数时传 `cutoff=0`。带下标的名字在重排时需显式声明奇算符。常数偏移通过 `add_const` 进入对角。
- 非阿贝尔耦合与 DRT 语法会报错。物理 SU(2) 对称模型可在显式磁量子数基中计算。不能静态证明守恒的小模型会逐行检查最终扇区，大模型需使用确定荷转移的分解。

`H.connections(x)` 接受形状 `[B,L]` 的整数张量，返回同设备的 `diagonal, row_offsets, states, values`，表示 `H[x,y] = ⟨x|H|y⟩`。非零非对角项对应 `[row_offsets[i], row_offsets[i+1])`。状态与偏移为 int64，数值为 FP64 或 complex128。非对角输出顺序随执行器而定，结果在下一次调用后依然有效。查询无需全局编号。独立的 CPU `H.reference_connections(x)` 按原算符顺序遍历，用于核对通用和优化路径。支持的实数 Hubbard 模型还有 `H.padded_fermion_connections`，以交错 uint8 占据读写固定容量行，默认检查输入。

## PySCF 分子适配器

分子示例使用 `nqs_torch.chemistry.from_pyscf_rhf(mf)` 返回电子 H、核排斥偏移和总 H。当前适配器使用收敛实 RHF 的全轨道及闭壳层空间，以 Hartree 为单位。

求低能谱和理解设备选择见[稀疏精确对角化](exact.md)。
