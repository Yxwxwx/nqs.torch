# 自定义 Hamiltonian

[English](../hamiltonian.md) · [技术文档](README.md)

在 `nqs.torch` 中构建自定义 Hamiltonian 分为两步：先在各格点声明局域基矢与算符矩阵，再将有序算符串编译为 `Hamiltonian` 对象。编译所得的 `H` 以统一的 bra 行矩阵元接口同时服务[稀疏 ED](exact.md)、[批量 local energy](local_energy.md)、基态 [VMC](vmc.md)、[激发态多态 VMC](excited_states.md) 与 [TDVP / tVMC](tdvp.md)。

运行半填充 $2 \times 3$ 周期 Hubbard 基准示例（$t=1$、$U=4$，自旋向上与向下电子各 3 个，扇区维数 400，基态能量 $\approx -3.789823071668$）：

```bash
python examples/hubbard_2d.py
```

## 定义对称空间与算符串

1. **声明 Abelian 对称群轴。** 调用 `driver.set_symmetry_groups(*groups)` 并获取 `Q = driver.Q`。各轴组成有序 Abelian 直积（同一群类型可重复声明）：
   - `U1`、`U1Fermi`、`LZ`、`JZ` 按整数加法合并；
   - `Zk`、`ZkFermi` 按模 `k` 加法合并；
   - `AbelianPG` 按位异或（XOR）合并。
2. **初始化系统与目标扇区。** 调用 `driver.initialize_system(n_sites, target=Q(...))` 固定全部守恒荷，传入 `sector={0: N}` 仅约束指定下标的对称轴，或两者均省略以使用完整直积空间。Hubbard 模型通常以 `("U1Fermi", "U1")` 编码粒子数 $N$ 与两倍自旋投影 $2S_z$（可通过 `q.values` 查看量子数元组）。
3. **注册局域基与局域算符。** 为每个格点提供 `[(Q(...), multiplicity), ...]` 局域基列表及按 `[bra, ket]` 索引的算符矩阵字典（`""` 固定为单位算符；也可写作 `(Q(...), matrix)` 显式校验算符荷转移），随后赋值给 `driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)`。
4. **组装并编译表达式。** 使用 `driver.expr_builder()` 的 `add_term`、`add_terms`、`add_sum_term` 与 `add_const` 录入相互作用项，在 `builder.finalize(fermionic_ops="cdCD")` 中标出奇宇称费米子算符名，最后调用 `driver.get_hamiltonian(...)` 完成编译。

### 费米子宇称与多体项录入

标准四态电子基 `[0, α, β, αβ]` 按格点交错排列自旋轨道（`0α, 0β, 1α, 1β, ...`）。显式群模式下，局域费米宇称默认取所有 `*Fermi` 轴最低位的异或；若自定义基不符合该规则，可通过 `get_custom_hamiltonian(..., site_parity=...)` 显式传入。`add_term` 支持一维格点列表或每行一项的二维下标数组，`add_terms` 接收系数向量，`add_sum_term` 支持带轴置换的高阶系数张量（`cutoff=0` 保留所有有限非零项；`add_const` 仅在对角项计入一次）。

## 晶格图与边界条件

```python
from nqs_torch.lattice import grid_bonds

bonds = grid_bonds((3, 4), periodic=(False, True))
terms.add_term("ZZ", bonds, -1.0)
```

`grid_bonds` 按行主序为格点编号，每对无向最近邻仅输出一次（`periodic` 支持单个布尔值或逐轴指定；长度 1 的轴不产生自环，长度 2 的周期轴不重复计键；有向跃迁需同时加入正反两个方向）。任意自定义连接图均可直接传入两列整数边表。参见[横场 Ising](../../examples/autoregressive_vmc.py) 与 [二维/三维 Hubbard](../../examples/hubbard_2d.py)。

## 查询矩阵行

编译后，`H.connections(x)` 可直接在 `x` 所在设备上生成连通邻居与 bra 行矩阵元 $H_{xy} = \langle x | H | y \rangle$，无需构造全局扇区编号表：

```python
rows = H.connections(x)  # x: 位于 CPU 或 GPU 上的 int64[batch, sites]
i = 0
start, end = rows.row_offsets[i : i + 2].tolist()
diagonal = rows.diagonal[i]
neighbors, coefficients = rows.states[start:end], rows.values[start:end]
```

非对角元已合并去重并剔除零元（不同执行后端的邻居排列顺序可能不同）。外部自定义 Hamiltonian 既可直接实现该接口，也可注册设备专用行生成器——详见[接入自定义矩阵行](local_energy.md#接入自定义矩阵行)。

## 编译期自动加速与参考对拍

编译阶段会自动提公因式合并局域算符乘积并追踪守恒荷转移；当识别出实系数自旋守恒的 Hubbard 型跃迁或符合位翻转/奇偶符号规则的局域串时，后端会自动下沉至位压缩占据字（packed occupations）定宽核函数，同时保持一致的 `Connections` 输出合同。验证模型时可调用 `H.connections(x, execution="torch")` 运行可移植 PyTorch 张量路径，或调用 `H.reference_connections(x)` 在 CPU 上逐项独立核算。

---

延伸阅读：[分子 Hamiltonian](molecular_local_energy.md) · [轴向角动量与 Abelian double groups](symmetry.md)
