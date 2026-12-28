# 轴向角动量与 Abelian double groups

[English](../symmetry.md) · [技术文档](README.md)

线性分子与相对论旋量 Hamiltonian 守恒轴向角动量（$L_z$ 或 $J_z$）或 Abelian 双群不可约表示，而非实轨道点群的 XOR 标签。当输入轨道已将相应酉对称算符对角化时，`nqs.torch` 允许显式声明这些对称轴并为每个电子模式绑定完整电荷元组；无论完整 `target` 还是部分 `sector` 约束，都会在矩阵行编译、ED、抽样与 VMC 全流程中严格执行。

## 显式模式电荷（`LZ`、`JZ`）

配合 `integral_layout="general_s1"`，声明守恒轴并为每个电子模式指定一个 `Q` 元组：

- **`LZ`** 记录整数轨道角动量 $m_l$（单位 $\hbar$）；双占空间轨道携带 $2m_l$。
- **`JZ`** 记录两倍总角动量投影 `two_mj = 2 * m_j`（单电子旋量为奇数，总 `two_MJ` 与电子数同奇偶）。自旋—轨道耦合可混合 $m_l$ 与 $m_s$ 但严格守恒 `JZ`。
- **模式顺序与活性空间电荷。** 必须且只能声明一个每模式电荷为 `1` 的 `U1Fermi` 轴。`orbital_layout="spatial"` 按交错顺序 `0α, 0β, 1α, 1β, ...` 传入 `orbital_charges`；`orbital_layout="spinor"` 每站传入一项。目标电荷仅针对活性空间（需先扣除冻芯贡献）。

```python
import numpy as np
from nqs_torch import HamiltonianDriver

m_l = [0, 1, -1]  # 例如 sigma, pi_+, pi_- 空间轨道
h1 = np.diag([-1.0, -0.5, -0.5]).astype(np.complex128)
g2 = np.zeros((3, 3, 3, 3), dtype=np.complex128)

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "LZ")
Q = driver.Q
driver.initialize_system(len(m_l), target=Q(2, 0, 0))
H = driver.get_qc_hamiltonian(
    h1e=h1,
    g2e=g2,
    orbital_layout="spatial",
    orbital_charges=[Q(1, s, m) for m in m_l for s in (1, -1)],
    integral_layout="general_s1",
)
```

用 `sector={0: 2, 1: 0}` 替代 `target` 可在固定 $(N_e, 2S_z)$ 下保留全部可达的 $L_z$ 扇区。

## Abelian 双群（`AbelianDoubleGroup`）

半整数自旋旋量在 $2\pi$ 旋转下获得 $-1$ 相位，因此二重旋转 $C_2$ 与镜面反射 $\sigma_{xy}$ 在费米态上为 4 阶操作（特征标 $i^k$，$k \in \mathbb{Z}_4$）。`nqs_torch.hilbert.AbelianDoubleGroup` 将双群不可约表示映射到驱动的 Abelian 轴上：

```python
import numpy as np
from nqs_torch import HamiltonianDriver
from nqs_torch.hilbert import AbelianDoubleGroup

group = AbelianDoubleGroup("C2h*")
raw_spinor_irreps = [4, 5, 6, 7]  # AutoQC 费米不可约表示编号

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", *group.groups)
Q = driver.Q
driver.initialize_system(4, target=Q(2, *group.encode(0)))
H = driver.get_qc_hamiltonian(
    h1e=np.diag([-1.0, -1.0, -0.4, -0.4]).astype(np.complex128),
    g2e=np.zeros((4, 4, 4, 4), dtype=np.complex128),
    orbital_layout="spinor",
    orbital_charges=[Q(1, *group.encode(r, spinor=True)) for r in raw_spinor_irreps],
    integral_layout="general_s1",
)
```

| 双群 | 内部对称轴 | 编码电荷（AutoQC 原始表示顺序） |
| --- | --- | --- |
| `C1*` | $Z_2$ 中心 | `0, 1` |
| `Ci*` | $Z_2$ 中心 $\times Z_2$ 反演 | `(0,0), (0,1), (1,0), (1,1)` |
| `C2*` | $Z_4$（绕 $z$ 轴 $C_2$） | `0, 2, 3, 1` |
| `Cs*` | $Z_4$（$\sigma_{xy}$ 反射） | `0, 2, 3, 1` |
| `C2h*` | $Z_4$（绕 $z$ 轴 $C_2$）$\times Z_2$ 反演 | `(0,0), (2,1), (0,1), (2,0), (3,0), (1,0), (3,1), (1,1)` |

可通过 `group.decode(charges)` 将内部轴电荷还原为外部标签。由于 $2\pi$ 旋转中心由电子数奇偶唯一决定，不相容的目标组合将产生空扇区。

## `general_s1` 对称性审计与整数 ID 编译

`integral_layout="general_s1"` 接收完整的 `float64` 或 `complex128` 化学家记号积分，在 $10^{-12}\ E_\mathrm{h}$ 舍入容差内自动审计厄米性（$h = h^\dagger$）、复共轭对称（$g_{pqrs}^* = g_{qpsr}$）、电子对交换对称及单/双电子电荷守恒（传 `iprint=1` 打印审计摘要）。单模式与模式对电荷在编译期一次性压缩为紧凑整数 ID，运行时直接通过整数查表过滤合法激发。

对于离散站点/轨道置换、局域化轨道非对角点群操作以及波函数层的 $S_z = 0$ 自旋反转投影，请参阅 [有限群对称性投影（`SymmetryProjected`）](symmetry_projected.md)。

---

相关文档：[分子 Hamiltonian](molecular_local_energy.md) · [有限群对称性投影](symmetry_projected.md) · [技术文档](README.md)
