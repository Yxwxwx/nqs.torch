# 自定义 Hamiltonian

## 快速开始

在支持 Slurm 的集群上安装锁定环境并执行四站点 Heisenberg 开链示例。

```bash
uv sync --locked --group dev
mkdir -p logs
sbatch --partition=cpu --cpus-per-task=2 --mem=4G --time=00:05:00 \
  tools/cpu.sbatch .venv/bin/python examples/heisenberg.py
```

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver, exact

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1")
Q = driver.Q
driver.initialize_system(n_sites=4, target=Q(0))
plus = np.array([[0.0, 0.0], [1.0, 0.0]])
basis = [[(Q(-1), 1), (Q(1), 1)]] * 4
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

- [四站点 Heisenberg 开链](../examples/heisenberg.py)
- [四站点 Hubbard 周期链](../examples/hubbard.py)
- [二维 2×3 Hubbard 周期格点与低能谱](../examples/hubbard_2d.py)
- [四站点 Hubbard–Holstein 链与截断声子](../examples/electron_boson.py)

## 模型构造与矩阵行

通过 `initialize_system` 选空间，再定义 `site_basis`、`site_ops`，用 `expr_builder` 录入有序乘积，最后将 `finalize` 的结果编译成独立的 H。局域矩阵使用 `[bra, ket]` 和声明的基序。空名矩阵必须是单位矩阵。算符也可写成 `(Q(*delta), matrix)` 以核对每个非零矩阵元的荷转移。

- `driver.set_symmetry_groups(*groups)` 在初始化前按位置声明有序的阿贝尔直积，分量数没有固定上限，同一群可以出现多次。`U1`、`U1Fermi`、`LZ`、`JZ` 按整数加法组合，`Zk` 和 `ZkFermi` 按模 `k` 加法组合，`AbelianPG` 使用 XOR。[Block2 SAny 群定义](https://block2.readthedocs.io/en/latest/tutorial/custom-hamiltonians.html)
- 用 `Q = driver.Q` 创建标签，按群顺序传入各分量。`Q()` 是单位元，`q.values[i]` 读取第 `i` 个分量。Hubbard 例子声明 `driver.set_symmetry_groups("U1Fermi", "U1")`，依次传入电子数和两倍自旋投影。
- `target=Q(...)` 固定全部分量，`sector={0: N}` 仅固定第一个分量，省略两者取完整直积空间。沿用默认 driver 时，原有的 `Q(n, two_sz, pg)` 和 `sector={"n": N}` 仍可用。
- 电子局域基依次为真空、α、β、αβ。模式按站点升序交错，站点内 α 在 β 之前。用 `fermionic_ops="cdCD"` 声明奇算符。显式声明群时，各站点的费米宇称由所有 `*Fermi` 分量的低位 XOR 得到，也适用于只有偶算符的电子旁观站点。可用 `site_parity` 覆盖每个局域态的宇称。沿用默认 driver 时，含奇算符的站点用 `n` 的低位，其他站点默认全偶。
- 对能装进一个 32 位字的四态格点，实数、自旋守恒且正反向系数相同的跃迁可以使用打包矩阵行。编译时按局域矩阵和宇称识别算符，名称由用户决定。每条边、每种自旋可使用不同系数。均匀双占据项可用一个投影矩阵或同站点的等价算符乘积表示。
- `add_term` 支持广播及展平站点表，`add_terms` 支持系数向量和二维站点表，`add_sum_term` 支持系数张量、轴置换和筛选。筛选在乘 `factor` 之前。需要保留输入的全部有限系数时传 `cutoff=0`。带下标的名字在重排时需显式声明奇算符。常数偏移通过 `add_const` 进入对角。
- 非阿贝尔耦合与 DRT 语法会报错。物理 SU(2) 对称模型可在显式磁量子数基中计算。不能静态证明守恒的小模型会逐行检查最终扇区，大模型需使用确定荷转移的分解。

`H.connections(x)` 接受形状 `[B,L]` 的整数张量，返回同设备的 `diagonal, row_offsets, states, values`，表示 `H[x,y] = ⟨x|H|y⟩`。非零非对角项对应 `[row_offsets[i], row_offsets[i+1])`。状态与偏移为 int64，数值为 FP64 或 complex128。非对角输出顺序随执行器而定，结果在下一次调用后依然有效。查询无需全局编号。自定义 H 的 CPU `H.reference_connections(x)` 按原算符顺序遍历。实数 Hubbard 模型支持 `H.padded_fermion_connections`，以交错 uint8 占据读写固定容量行，默认检查输入。

## 分子 Hamiltonian

分子轨道具有已知的轴向角动量或双群标签时，可以给每个电子模式传一个完整的 `driver.Q`。用 `orbital_layout="spatial"` 表示四态空间轨道，用 `"spinor"` 表示二态旋量。驱动在构造阶段核对积分选择律，矩阵行、局域能和 ED 共用这份 H。[角动量、双群和积分约定](symmetry.md)

`HamiltonianDriver.get_qc_hamiltonian` 从数值积分构造分子 H。可使用外部积分文件，或在可选环境中用 PySCF 提取冻结芯和活性空间数据。[分子 Hamiltonian 与局域能](molecular_local_energy.md)

求低能谱和理解设备选择见[稀疏精确对角化](exact.md)。

构造的 H 可以交给同一个[精确或半随机局域能估计器](local_energy.md)。自定义算符串的 direct 模式直接抽取编译槽编号。
