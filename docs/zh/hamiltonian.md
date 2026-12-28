# 自定义 Hamiltonian

[English](../hamiltonian.md) · [技术文档](README.md)

`nqs.torch` 采用与 `block2` 一致的四步工作流构建自定义 Hamiltonian：声明守恒 Abelian 对称轴、初始化目标对称扇区、注册每个站点的局域基矢与算符矩阵，再通过 `expr_builder()` 将有序算符串编译为 `Hamiltonian` 对象。生成的 `H` 为 [稀疏精确对角化](exact.md)、[批量局域能量](local_energy.md)、[基态 VMC](vmc.md)、[多态激发态 VMC](excited_states.md) 与 [TDVP / tVMC](tdvp.md) 提供统一的 bra 行接口。

```bash
python examples/hubbard_2d.py
```

## 定义空间、对称性与算符表达式

以下完整示例编译半满 $2 \times 3$ 周期性 Fermi–Hubbard 模型（$t = 1$，$U = 4$，$N = 6$，$2S_z = 0$，扇区维数 400）：

```python
import numpy as np
from nqs_torch import HamiltonianDriver
from nqs_torch.lattice import grid_bonds

shape = (2, 3)
n_sites = 6
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(n_sites=n_sites, target=Q(6, 0))

# 标准 Fock 顺序局域基：[0, alpha, beta, alpha-beta]
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
up, down = np.zeros((4, 4)), np.zeros((4, 4))
up[1, 0] = up[3, 2] = down[2, 0] = 1.0
down[3, 1] = -1.0  # 越过已占据 alpha 模式的 Jordan-Wigner 反交换负号
ops = {"": np.eye(4), "c": up, "d": up.T, "C": down, "D": down.T, "N": np.diag([0, 0, 0, 1])}
driver.ghamil = driver.get_custom_hamiltonian([basis] * n_sites, [ops] * n_sites)

bonds = grid_bonds(shape, periodic=True)
directed = np.concatenate((bonds, bonds[:, ::-1]))
terms = driver.expr_builder()
terms.add_term("cd", directed, -1.0).add_term("CD", directed, -1.0).add_term(
    "N", range(n_sites), 4.0
)
H = driver.get_hamiltonian(terms.finalize(fermionic_ops="cdCD"))
```

1. **声明 Abelian 对称轴。** 调用 `driver.set_symmetry_groups(*groups)` 并绑定 `Q = driver.Q`。各轴按有序直积组合（同一群类型可重复）：
   - `U1`、`U1Fermi`、`LZ` 与 `JZ` 按整数加法合成；
   - `Zk` 与 `ZkFermi` 按模 `k` 加法合成；
   - `AbelianPG` 按按位异或（XOR）合成。
2. **初始化体系与目标扇区。** 传入 `target=Q(...)` 固定全部对称轴，传入 `sector={0: N}` 按零基下标约束部分轴，或二者皆省以保留完整直积空间。
3. **注册局域基矢与站点算符。** 以 `[(Q(...), multiplicity), ...]` 指定站点局域基，并提供局域 `[bra, ket]` 矩阵字典（`""` 表示单位阵；可显式附带电荷转移 `(Q(...), matrix)`），再赋值 `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`。
4. **构建并编译算符表达式。** 通过 `driver.expr_builder()`（`add_term`、`add_terms`、`add_sum_term`、`add_const`）组装各项，在 `finalize(fermionic_ops="...")` 中声明奇费米宇称标签，再调用 `driver.get_hamiltonian(...)` 完成编译。

### 费米宇称与格点键图

在标准四态电子基 `[0, α, β, αβ]` 中，自旋轨道按站点交错排列（`0α, 0β, 1α, 1β, ...`）。局域费米宇称默认取所有 `*Fermi` 轴最低位的异或；若自定义基矢偏离该约定，可向 `get_custom_hamiltonian` 显式传入 `site_parity`。

`nqs_torch.lattice.grid_bonds(shape, periodic=...)` 按行主序编号站点，每条无向最近邻键只输出一次（`periodic` 支持单个布尔值或逐轴标志，自动跳过长度为 1 的自环与周期长度为 2 的重复边）。任意自定义图结构亦可直接传入两列 `int64` 站点对数组。

## 查询矩阵行

`H.connections(x)` 直接在输入 `x` 所在设备上生成连通构型及 bra 行矩阵元 $H_{xy} = \langle x | H | y \rangle$，无需枚举全局扇区索引：

```python
import torch

x = H.index.unrank(torch.tensor([0, 1], dtype=torch.int64))  # int64[batch, sites]
rows = H.connections(x)
start, end = rows.row_offsets[0:2].tolist()
diagonal = rows.diagonal[0]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

非对角元会按唯一非零邻居合并。外部自定义 Hamiltonian 可实现相同接口或注册位压缩设备端生成器——详见 [接入自定义矩阵行](local_energy.md#接入自定义矩阵行) 与 [examples/custom_rows.py](../../examples/custom_rows.py)。

## 编译期加速路径与参考校验

编译时，`Hamiltonian` 会提取共享局域算符乘积、预校验电荷守恒，并将符合条件的实数自旋守恒跃迁模型及 1–2 bit 自旋/费米算符串下降到位压缩占据字上执行，同时保持公开 `Connections` 结构不变。传入 `H.connections(x, execution="torch")` 可强制使用可移植 PyTorch 路径，调用 `H.reference_connections(x)` 可在 CPU 上逐项做独立参考核对。

---

下一步：[分子 Hamiltonian](molecular_local_energy.md) · [轴向角动量与 Abelian double groups](symmetry.md)
