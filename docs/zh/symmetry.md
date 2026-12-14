# 轴向角动量与 Abelian double groups

[English](../symmetry.md) · [技术文档](README.md)

线性分子与相对论旋量（spinor）体系通常守恒轴向角动量（$L_z$ 或 $J_z$）或 Abelian 双群（double group）不可约表示，而非普通实点群 XOR 标签。当输入轨道已将相应酉对称算符对角化时，`nqs.torch` 支持显式声明这些对称轴并为每个电子模式绑定完整量子数元组；无论指定完整 `target` 还是部分 `sector`，矩阵行编译、ED、抽样与 VMC 均严格保持全部声明轴守恒。

## 显式轨道模式量子数（`LZ`、`JZ`）

配合 `integral_layout="general_s1"` 为每条电子轨道指定 `Q` 元组时：

- **`LZ`** 记录整数轨道角动量投影 $m_l$（单位 $\hbar$）；双占据空间轨道总荷为 $2m_l$。
- **`JZ`** 记录奇数整数 `two_mj = 2 * m_j`（总 `two_MJ` 的奇偶性自动与电子数一致）；自旋–轨道耦合（SOC）可混合 $m_l$ 与 $m_s$ 而严格守恒 `JZ`。
- **模式顺序与活性空间荷。** 分子布局须声明恰好一个 `U1Fermi` 轴且每条电子模式荷为 `1`。`orbital_layout="spatial"` 按 `0α, 0β, 1α, 1β, ...` 交错顺序传入，`orbital_layout="spinor"` 按每个旋量格点传入一个 `Q`。目标量子数仅计活性空间（需先扣除冻芯轨道贡献）；自旋限制空间轨道若同时包含自旋投影轴 `U1`，四态 `[0, α, β, αβ]` 在该轴上的局域荷须为 `(0, +1, -1, 0)`。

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

改传 `sector={0: n_elec, 1: ms2}` 即可在固定 $(N_e, 2S_z)$ 下同时保留所有可达的 $L_z$ 分量。

## Abelian 双群（`AbelianDoubleGroup`）

半整数旋量旋转 $2\pi$ 会获得 $-1$ 相位，使二重旋转 $C_2$ 与镜面反射 $\sigma_{xy}$ 在费米子态上的阶变为 4（特征标 $i^k$，$k \in \mathbb{Z}_4$）。`nqs_torch.hilbert.AbelianDoubleGroup` 将双群不可约表示映射到标准 Abelian 轴：将 `*group.groups` 传给 `set_symmetry_groups`，单模式 `Q` 末尾拼接 `*group.encode(raw, spinor=True)`，多电子总态目标使用 `group.encode(raw)` 编码，并可用 `group.decode(charges)` 还原外部标签。

| 双群 | 内部对称轴 | 按 AutoQC 原始 irrep 顺序编码的量子数 |
| --- | --- | --- |
| `C1*` | $Z_2$ center | `0, 1` |
| `Ci*` | $Z_2$ center $\times Z_2$ inversion | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$（绕 $z$ 轴 $C_2$ 旋转） | `0, 2, 3, 1` |
| `Cs*` | $Z_4$（$\sigma_{xy}$ 镜面反射） | `0, 2, 3, 1` |
| `C2h*` | $Z_4$（绕 $z$ 轴 $C_2$ 旋转）$\times Z_2$ inversion | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

上表遵循 AutoQC 约定（其他程序的双群编号请先转换）：$Z_4$ 荷 $k$ 对应特征标 $i^k$，对 $C_2(z)$ 有 $k \equiv -2m_j \pmod 4$，对 $\sigma_{xy} = \hat{\imath}C_2(z)$ 有 $k \equiv -2m_j + 2p \pmod 4$（$p \in \{0, 1\}$ 为空间反演宇称）。由于 $2\pi$ 中心本征值已由电子数奇偶性固定，不相容的目标荷组合会得到空扇区。

## `general_s1` 积分审计与整数 ID 编译

`integral_layout="general_s1"` 接收完整的 `float64` 或 `complex128` 化学家积分，在分块构造时自动审计厄米性（$h = h^\dagger$）、复共轭对称性（$g_{pqrs}^* = g_{qpsr}$）、电子对交换对称性以及单/双体矩阵元的荷守恒（$10^{-12}\ E_\mathrm{h}$ 以内视为浮点舍入；设 `iprint=1` 查看审计报告）。相同单模式与模式对量子数在构造期即编译为紧凑整数 ID，运行时直接通过整数匹配筛选合法激发，无需对每个采样组态重复做群运算。
