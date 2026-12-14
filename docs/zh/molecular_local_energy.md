# 分子 Hamiltonian

[English](../molecular_local_energy.md) · [技术文档](README.md)

分子 Hamiltonian 后端直接从 Hartree 单位的数值单、双电子积分编译 Slater–Condon bra 矩阵行。核心接口仅接收标准 NumPy 或 PyTorch 数组，不绑定特定量子化学程序；同时在积分提取边界提供可选的 PySCF 活性空间转换适配器。

```bash
# 直接基于数值积分按点群扇区对 H₂ 精确对角化
python examples/molecular_ed.py

# 从 PySCF 提取 RHF、UHF、GHF 与无对 DHF 积分并核验参考态能量
pip install 'nqs-torch[pyscf]'
python examples/qc_hamiltonian.py
```

## 构造活性空间分子 Hamiltonian

给定单、双电子积分 `h1e`、`g2e`、点群 XOR 轨道不可约表示 `orb_sym` 以及标量核能量偏移 `ecore`：

```python
from nqs_torch import HamiltonianDriver, local_energy

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
Q = driver.Q
driver.initialize_system(ncas, target=Q(n_elec, ms2, 0), orb_sym=orb_sym)
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore)

result = H.diagonalize(k=1, representation="auto")
values = local_energy(H, model, x)
```

三个守恒轴依次为活性电子数 $N_e$、自旋投影 $2S_z = N_\alpha - N_\beta$（`ms2`）以及 Abelian 点群 XOR 不可约表示（目标值 `0` 对应全对称扇区；传入 `sector={0: n_elec, 1: ms2}` 可保留固定 $(N_e, 2S_z)$ 下的全部不可约表示；不使用点群时省略 `"AbelianPG"` 与 `orb_sym`）。向 `get_qc_hamiltonian` 传入 `iprint=1` 可输出积分筛选阈值与预编译激发模板统计。

### 轨道顺序与 Fock 相位约定

空间轨道体系采用四态局域基 `[0, α, β, αβ]`，自旋轨道按 `0α, 0β, 1α, 1β, ...` 交错排列。若与按自旋分块（`0α, 1α, ..., 0β, 1β, ...`）的外部程序核对波函数幅值或矩阵元，须对 Hamiltonian 与波函数一致施加 Jordan–Wigner 基变换符号 $(-1)^{\sum_{i < j} n_{i\beta} n_{j\alpha}}$。旋量体系（GHF、DHF）的每个格点对应二态自旋轨道 `[0, 1]`。常数项 `ecore` 仅在对角元、本征值与局域能量中计入一次。

## 积分布局约定与 PySCF 提取

安装 `nqs-torch[pyscf]` 后，可直接从任意已收敛的 PySCF 平均场对象 `mf` 提取活性空间积分：

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

冻结占据芯轨道的有效库仑–交换势自动折入 `h1e`，冻芯电子能与核排斥能归入 `ecore`（`ncas=None` 保留冻芯外的全部轨道）。四类提取器（`get_rhf_integrals`、`get_uhf_integrals`、`get_ghf_integrals`、`get_dhf_integrals`）统一返回相同的七元组；注意 GHF 与 DHF 的输入参数 `ncas` 按空间轨道对计数，而返回首项为单个自旋轨道总数（应将该返回值作为 `n_sites` 传给 `initialize_system`）。

| 参考态 | 格点局域基 | 积分输入格式 |
| --- | --- | --- |
| RHF | 空间轨道（4 态） | 共享实数 `h1e` 与 `g2e`（支持 `s1`、`s4`、`s8` 对称压缩）。 |
| UHF | 空间轨道（4 态） | 元组 `(hα, hβ)` 与 `(gαα, gαβ, gββ)`（`gαβ` 前一对指标为 $\alpha$、后一对为 $\beta$；`g2e_symm=8` 时同自旋块为 `s8`、混合块为 `s4`）。 |
| GHF | 自旋轨道（2 态） | 单组实数自旋轨道 `h1e` 与 `g2e`，守恒粒子数轴 `U1Fermi`。 |
| DHF | 旋量轨道（2 态） | 无对近似电子分支的 `complex128` `s1` 积分（按 `mf` 配置自动包含 Gaunt / Breit 项）；须设 `pg_symm=False`。 |

双电子积分遵循化学家记号 $(pq|rs)$，进入算符 $\frac{1}{2}\sum_{pqrs}(pq|rs)\,a_p^\dagger a_r^\dagger a_s a_q$。对 $n$ 条实轨道（令 $p = n(n+1)/2$），`s1`、`s4`、`s8` 形状分别为 `(n, n, n, n)`、`(p, p)` 与 `(p * (p + 1) // 2,)`，对称指标对按下三角行主序排列。自定义复空间轨道（如轴向 $L_z$ 本征轨道）请配合 [`integral_layout="general_s1"` 与显式模式量子数](symmetry.md) 构造。

## 位压缩激发枚举与设备端去重

后端直接索引压缩态的 `s4` / `s8` 积分而无需展开为四阶张量；构造期一次性预编译带对称筛选的 Slater–Condon 查找表，并在固定电子数位压缩占据字上直接生成合法激发。在批量 `local_energy` 与多列 `apply_operator` 求值时，位压缩邻居先在设备端去重，仅将唯一组态解码送入波函数前向，同时严格保持费米子反对称符号与复相位。

---

相关内容：[PySCF Hamiltonian 示例](../../examples/qc_hamiltonian.py) · [批量 local energy](local_energy.md) · [可选 CUDA 算子](native_development.md)
