# 自定义 Hamiltonian

[English](../hamiltonian.md) · [技术文档](README.md)

在 `nqs.torch` 中构造自定义 Hamiltonian 分为两步：先为每个格点定义局域基矢与算符矩阵，再将有序算符串编译为 `Hamiltonian` 对象。编译出的 `H` 通过同一套 bra 行矩阵元接口，同时服务于[稀疏 ED](exact.md) 与[批量 local energy](local_energy.md)。

可以先运行 4 格点开边界 Heisenberg 链示例来熟悉整体流程：

```bash
python examples/heisenberg.py
```

在零磁化扇区（$S_z = 0$，维数为 6）中，单位耦合下的基态能量约为 $-1.616025403784439$。更多完整模板可参考 [Heisenberg 链](../../examples/heisenberg.py)、[二维 Hubbard 模型](../../examples/hubbard_2d.py) 与电声耦合的 [Hubbard–Holstein 模型](../../examples/electron_boson.py)。

## 定义空间与算符项

构建自定义模型遵循以下四个步骤：

1. **声明对称群。** 调用 `driver.set_symmetry_groups(*groups)` 并取得 `Q = driver.Q`。各轴组成有序 Abelian 直积，同一群类型可以重复：
   - `U1`、`U1Fermi`、`LZ`、`JZ` 按整数加法合并；
   - `Zk`、`ZkFermi` 按模 `k` 加法合并；
   - `AbelianPG` 按位异或（XOR）合并。
2. **初始化系统与对称扇区。** 用 `driver.initialize_system(n_sites, target=Q(...))` 固定全部守恒量子数，用 `sector={0: N}` 仅固定指定下标的轴，或省略两者以使用完整直积空间。对于 Hubbard 模型，通常以 `("U1Fermi", "U1")` 分别表示粒子数 $N$ 与两倍自旋投影 $2S_z$。可通过 `q.values` 读取量子数元组。
3. **注册局域基矢与局域算符。** 为每个格点提供 `(Q(...), multiplicity)` 列表作为局域基，以及按 `[bra, ket]` 排列的算符矩阵字典（`""` 固定表示单位算符）。如需显式校验算符的量子数变化，可将条目写为 `(Q(...), matrix)`。随后赋值给 `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`。
4. **录入并编译表达式。** 通过 `driver.expr_builder()`、`add_term` 与 `add_const` 组装算符项。若存在费米子（奇宇称）算符，在 `builder.finalize(fermionic_ops="cdCD")` 中按实际命名列出，再调用 `driver.get_hamiltonian(...)` 完成编译。

### 费米子序、宇称与辅助接口

在标准电子局域基 `[0, α, β, αβ]` 中，自旋轨道按格点交错排列（`0α, 0β, 1α, 1β, ...`）。显式群模式下，格点的局域费米宇称默认由所有 `*Fermi` 量子数最低位的异或决定；自定义基矢若不符合该规则，可通过 `get_custom_hamiltonian(..., site_parity=...)` 显式指定。默认 driver 同样兼容旧版三元 `Q` 与命名 sector。对于物理上具有 $\mathrm{SU}(2)$ 对称性的格点模型，本 Abelian 接口通过显式磁量子数 $2S_z$ 划分扇区。

除 `add_term`（接收展平的下标或每行一组格点的二维数组）外，还可用 `add_terms` 传入系数向量，或用 `add_sum_term` 传入带轴置换的系数张量。传入 `cutoff=0` 会保留所有有限系数。通过 `add_const` 添加的常数偏移只在对角项计入一次。

## 晶格与边界条件

```python
from nqs_torch.lattice import grid_bonds

bonds = grid_bonds((3, 4), periodic=(False, True))
terms.add_term("ZZ", bonds, -1.0)
```

`grid_bonds` 按行优先编号，每对无向最近邻只出现一次。`periodic=False` 表示开边界，`True` 表示所有方向周期，也可以像上面这样逐轴指定。长度为 1 的方向没有自环，长度为 2 的周期方向不重复计键。hopping 需要同时添加两个方向。任意图也可以直接传入两列的边表。

参见[横场 Ising](../../examples/ising.py) 和 [Hubbard](../../examples/hubbard_2d.py)。将 Hubbard 示例的 `shape` 改成 `(2, 2, 2)` 即可计算三维立方晶格。

## 查询矩阵行

编译完成后，`H.connections(x)` 可以直接查询任意一批组态的连通邻居与矩阵元，无需构建全局扇区编号：

```python
rows = H.connections(x)  # x: 位于 CPU 或 GPU 上的 int64[batch, sites]
i = 0
start, end = rows.row_offsets[i : i + 2].tolist()
diagonal = rows.diagonal[i]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

返回的系数均为 bra 行矩阵元 $H_{xy} = \langle x | H | y \rangle$。非对角项已经合并去重并剔除零元，但其排列顺序可能随执行后端不同而变化。所有输出张量保持在 `x` 所在的设备上。

外部 Hamiltonian 可以向估计器提供同一行格式，也可以注册设备专用的行生成算子。 [自定义矩阵行接口](local_energy.md#接入自定义矩阵行)。

## 自动优化与数值对照

编译阶段会自动合并局域算符乘积并利用量子数守恒信息。若系统根据局域矩阵和宇称识别出模型为实系数、自旋守恒的 Hubbard 型跃迁模型，会自动切换至位压缩占据态（packed occupations）与定宽行生成路径，同时保持完全一致的 `Connections` 输出接口。

如需核对自定义模型或进行可移植基准对照，可调用 `H.connections(x, execution="torch")` 运行通用 PyTorch 张量路径，或调用 `H.reference_connections(x)` 在 CPU 上逐项计算参考值。

---

延伸阅读：[分子 Hamiltonian](molecular_local_energy.md) · [轴向角动量与 Abelian double groups](symmetry.md)
