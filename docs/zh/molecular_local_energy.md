# 分子 Hamiltonian

[English](../molecular_local_energy.md) · [技术文档](README.md)

分子 Hamiltonian 后端直接从以 Hartree（$E_\mathrm{h}$）为单位的单、双电子积分数组编译 Slater–Condon bra 行。核心模块接收任意电子结构程序生成的 NumPy 或 PyTorch 数组，仅在活性空间积分提取边界将 PySCF 作为可选依赖。

```bash
# 直接由数值数组与 D2h 点群不可约表示做 H2 精确对角化（无需 PySCF）
python examples/molecular_ed.py

# 从 PySCF 提取 RHF、UHF、GHF 与无对近似 DHF 积分并校验参考行列式能量
pip install 'nqs-torch[pyscf]'
python examples/qc_hamiltonian.py
```

## 由数值积分数组构建活性空间 Hamiltonian

给定单双电子积分 `h1e`、`g2e`、可选点群轨道不可约表示 `orb_sym` 以及核排斥与冻芯能量常数 `ecore`：

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver, local_energy
from nqs_torch.models import Slater

# H2 STO-3G (0.74 Å) D2h 正则分子轨道积分：Ag (0) 与 B1u (5)
h1e = np.diag([-1.2533097866459775, -0.4750688487721778])
g2e = np.array(
    [0.6747559268144483, 0.0, 0.181210462015197, 0.6637114013508135, 0.0, 0.6976515044904626]
)
ecore = 0.7151043390810812

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
Q = driver.Q
driver.initialize_system(2, target=Q(2, 0, 0), orb_sym=[0, 5])
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

ed = H.diagonalize(k=1, representation="dense")
model = Slater(H.space)
x = H.index.unrank(torch.arange(H.index.dimension, dtype=torch.int64))
eloc = local_energy(H, model, x)
```

三条守恒轴依次记录活性电子数 $N_e$、自旋投影 $2S_z = N_\alpha - N_\beta$ 与 `AbelianPG` 异或不可约表示（`0` 对应全对称表示；传 `sector={0: n_elec, 1: ms2}` 可在固定 $(N_e, 2S_z)$ 下保留全部点群表示；不使用点群时省略 `"AbelianPG"` 与 `orb_sym`）。向 `get_qc_hamiltonian` 传入 `iprint=1` 可查看积分筛选阈值与编译后的激发模板。

### 轨道排序与 Fock 符号约定

空间轨道计算采用四态局域基 `[0, α, β, αβ]`（编码 `0, 1, 2, 3`），自旋轨道按站点交错排序 `0α, 0β, 1α, 1β, ...`。与按自旋分块（`0α, 1α, ..., 0β, 1β, ...`）的外部程序比对振幅或矩阵元时，需对 Hamiltonian 与波函数同步施加 Jordan–Wigner 变换相位 $(-1)^{\sum_{i < j} n_{i\beta} n_{j\alpha}}$。旋量计算（GHF 与 DHF）将每个自旋轨道表示为二态站点 `[0, 1]`。常数 `ecore` 在每个对角元、本征值与局域能量中均只计入一次。

## 积分格式约定与 PySCF 提取

安装 `nqs-torch[pyscf]` 后，可使用 `nqs_torch._pyscf.ao2mo.integrals`（与 `pyblock2._pyscf.ao2mo.integrals` 接口对齐）从任意收敛的 PySCF 平均场对象 `mf` 提取活性空间积分：

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

冻芯库仑—交换势自动折入 `h1e`，冻芯电子能量与核排斥能累加进 `ecore`（`ncas=None` 保留全部剩余轨道；实轨道推荐传 `g2e_symm=8` 以保持 $O(n^4/8)$ 压缩存储，默认 `g2e_symm=1` 返回完整四指标张量）。四个提取函数（`get_rhf_integrals`、`get_uhf_integrals`、`get_ghf_integrals`、`get_dhf_integrals`）返回相同的七元组；对于 GHF 与 DHF，输入 `ncas` 按空间轨道对计数，返回的第一个整数则是传给 `initialize_system` 的自旋轨道总站点数。

| 参考态 | 局域基 | 积分格式 |
| --- | --- | --- |
| RHF | 空间轨道，4 态 | 共享实数 `h1e` 与 `g2e`（支持 `s1`、`s4`、`s8` 压缩）。 |
| UHF | 空间轨道，4 态 | 元组 `(hα, hβ)` 与 `(gαα, gαβ, gββ)`（`gαβ` 前两指标为 $\alpha$、后两指标为 $\beta$；`g2e_symm=8` 将同自旋块存为 `s8`、`gαβ` 存为 `s4`）。 |
| GHF | 自旋轨道，2 态 | 单组实数自旋轨道 `h1e` 与 `g2e`，守恒 `U1Fermi`。 |
| DHF | 四分量旋量，2 态 | 无对近似正能电子分支上的 `complex128` `s1` 积分（含 `mf` 配置的 Gaunt/Breit 项）；需设 `pg_symm=False`。 |

双电子积分遵循化学家记号 $\frac{1}{2}\sum_{pqrs}(pq|rs)\,a_p^\dagger a_r^\dagger a_s a_q$。对 $n$ 个实轨道与 $p = n(n+1)/2$，`s1`、`s4`、`s8` 形状分别为 `(n, n, n, n)`、`(p, p)` 与 `(p * (p + 1) // 2,)`（行主序下三角）。自定义复空间轨道（如轴向角动量 $L_z$ 本征轨道）请配合显式模式电荷使用 [`integral_layout="general_s1"`](symmetry.md)。

## 位压缩激发与设备端去重加速

压缩的 `s4` 与 `s8` 积分直接按三角下标寻址，不展开为 $O(n^4)$ 数组。构建期预编译经对称性筛选的 Slater–Condon 查找表，直接在位压缩占据字上枚举合法激发；在批量 `local_energy` 与多列 `apply_operator` 求值时，位压缩邻居先在设备端去重再解码，使波函数对每个唯一目标构型仅求值一次，并严格保持费米反交换符号与复相位。

---

相关文档：[PySCF 积分示例](../../examples/qc_hamiltonian.py) · [批量 local energy](local_energy.md) · [有限群对称性投影](symmetry_projected.md) · [可选 CUDA 算子](native_development.md)
