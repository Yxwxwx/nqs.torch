# 轴向角动量与 Abelian double groups

[English](../symmetry.md) · [技术文档](README.md)

线性分子和相对论旋量（spinor）体系通常守恒轴向角动量（$L_z$ 或 $J_z$）或 Abelian 双群（double group）不可约表示，而非普通实点群标签。在 `nqs.torch` 中，可以显式声明这些对称群，并按群顺序为每个电子轨道模式指定完整的量子数元组（前提是输入轨道本身已将相应的酉对称算符对角化）。无论使用完整 `target` 还是部分 `sector`，编译出的 Hamiltonian 都会严格保持所有声明轴的守恒性。

```bash
python examples/scalar_lz_ed.py
python examples/spinor_jz_ed.py
```

## 轨道模式量子数

配合 `integral_layout="general_s1"` 指定显式轨道量子数时，需注意以下约定：

- **`LZ`** 存储整数轨道角动量投影 $m_l$（以 $\hbar$ 为单位）。同一空间轨道的 $\alpha$、$\beta$ 自旋可取相同 $m_l$，双占据时贡献 $2m_l$。
- **`JZ`** 存储 `two_mj = 2 * m_j`。单个电子 spinor 的 `two_mj` 必为奇数，总 `two_MJ` 的奇偶性自动与电子数一致。存在自旋–轨道耦合（SOC）时，Hamiltonian 可以混合 $m_l$ 与 $m_s$，同时严格保持 `JZ` 守恒。
- **粒子数与排列顺序。** 分子布局要求声明恰好一个 `U1Fermi` 轴，且每个电子模式在该轴上的量子数为 `1`。当 `orbital_layout="spatial"` 时，按 `0α, 0β, 1α, 1β, ...` 的交错顺序传入；当 `orbital_layout="spinor"` 时，每个旋量轨道传入一个量子数。目标扇区使用活性空间量子数——若从全分子量子数换算，需扣除被冻结芯轨道的贡献。
- **自旋投影。** 自旋限制模型若同时声明了自旋投影轴（`U1`），标准空间轨道的四态 `[0, α, β, αβ]` 在该轴上的局域量子数须为 `(0, +1, -1, 0)`。请只声明输入积分实际满足的对称性。

```python
driver.set_symmetry_groups("U1Fermi", "U1", "LZ")
Q = driver.Q
driver.initialize_system(len(m_l), target=Q(n_elec, ms2, 0))
H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=g2,
    orbital_layout="spatial",
    orbital_charges=[Q(1, s, m) for m in m_l for s in (1, -1)],
    integral_layout="general_s1",
)
```

按上述轴顺序，若改传 `sector={0: n_elec, 1: ms2}`，即可在固定电子数和自旋投影的前提下保留全部可达的 $L_z$ 分量。

## Abelian double groups

半整数旋量在旋转 $2\pi$ 后会引入 $-1$ 相位，因此二重旋转 $C_2$ 与镜面反射 $\sigma_{xy}$ 作用在费米子态上的阶为 4（特征标为 $i^k$，$k \in \mathbb{Z}_4$）。`nqs_torch.hilbert` 中的 `AbelianDoubleGroup` 负责将这些双群不可约表示映射到 driver 的 Abelian 轴上。

构造 `group` 后，将 `*group.groups` 传给 `driver.set_symmetry_groups`，对单个模式在 `Q` 末尾拼接 `*group.encode(raw, spinor=True)`；总态目标 irrep 使用 `group.encode(raw)` 编码，用 `group.decode(charges)` 还原为外部编号。

| 双群 | 内部对称轴 | 按 AutoQC 原始 irrep 顺序对应的编码量子数 |
| --- | --- | --- |
| `C1*` | $Z_2$ center | `0, 1` |
| `Ci*` | $Z_2$ center $\times Z_2$ inversion | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$（绕 $z$ 轴 $C_2$ 旋转） | `0, 2, 3, 1` |
| `Cs*` | $Z_4$（$\sigma_{xy}$ 镜面反射） | `0, 2, 3, 1` |
| `C2h*` | $Z_4$（绕 $z$ 轴 $C_2$ 旋转）$\times Z_2$ inversion | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

上表采用 [examples/spinor_jz_ed.py](../../examples/spinor_jz_ed.py) 中的 AutoQC 编号约定；使用其他软件导出的双群标签时请先转换。具体来说，$Z_4$ 量子数 $k$ 的特征标为 $i^k$：
- 对绕 $z$ 轴的二重旋转 $C_2(z)$，$k \equiv -2m_j \pmod 4$；
- 对镜面反射 $\sigma_{xy} = \hat{\imath} C_2(z)$，因包含空间反演，有 $k \equiv -2m_j + 2p \pmod 4$，其中 $p \in \{0, 1\}$ 为反演宇称量子数。

双群中心（$2\pi$ 旋转）的本征值已由电子数奇偶性唯一确定，因此不自洽的目标量子数组合会导致空扇区。

## 通用积分（`general_s1`）校验与矩阵行编译

`integral_layout="general_s1"` 接受完整的 `float64` 或 `complex128` 化学家积分，并在构造时自动校验厄米性（$h = h^\dagger$）、复共轭对称性（$g_{pqrs}^* = g_{qpsr}$）以及电子对交换对称性（在 UHF 中对应 $\alpha\beta$ 块与 $\beta\alpha$ 块的映射）。所有非零单体项须守恒轨道模式量子数，非零双体项须守恒两模式量子数之和；不超过 $10^{-12}\ E_\mathrm{h}$ 的微小偏差视为浮点舍入误差。传入 `iprint=1` 可查看完整审计摘要。

校验过程分块执行，构造阶段会将相同的单模式与模式对量子数映射为紧凑的整数 ID。后续生成矩阵行时直接基于整数 ID 筛选合法激发，无需为每个采样组态重复执行群运算。保存计算输入或比对续算结果时，请一并记录轨道顺序、模式量子数、双群编号约定以及积分布局。
