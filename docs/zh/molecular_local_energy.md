# 分子 Hamiltonian

[English](../molecular_local_energy.md) · [技术文档](README.md)

分子 Hamiltonian 后端直接根据 Hartree 单位的数值单电子、双电子积分构建 Slater–Condon 矩阵行。核心接口接受来自任意量子化学软件的普通 NumPy/PyTorch 数组；库中亦附带可选的 PySCF 适配器，用于轨道积分变换与活性空间提取。

```bash
# 使用基础安装，直接传入数值积分与自定义 NNBF
python examples/molecular_local_energy.py

# 使用 PySCF 提取冻芯积分并做稀疏 ED
pip install 'nqs-torch[pyscf]'
python examples/molecular_ed.py --scf rhf --ncore 2 --ncas 6
```

## 构造分子 Hamiltonian

准备好活性空间积分 `h1e`、`g2e`、轨道点群不可约表示 `orb_sym` 以及核心能量常数 `ecore` 后，即可构造 `H`：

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

三个守恒轴依次为活性电子数 $N_e$、自旋投影 $2S_z = N_\alpha - N_\beta$（`ms2`）和 Abelian 点群 XOR irrep。将目标 irrep 设为 `0` 即选取全对称扇区；若改传 `sector={0: n_elec, 1: ms2}`，则保留该 $(N_e, 2S_z)$ 下的所有不可约表示。无需点群对称性时，可省略 `"AbelianPG"` 与 `orb_sym`。外部软件导出的 irrep 标签请先转换为 XOR 编码。传入 `iprint=1` 可打印积分筛选统计与编译后的激发模板数。

### 轨道排序与 Fock 相位约定

对于空间轨道体系，每个格点取四态局域基 `[0, α, β, αβ]`，自旋轨道按 `0α, 0β, 1α, 1β, ...` 交错排列。若需与按自旋分块排列（`0α, 1α, ..., 0β, 1β, ...`）的程序对比波函数或矩阵元，需对 Hamiltonian 与波函数同时施加 Jordan–Wigner 基变换相位：

$$(-1)^{\sum_{i < j} n_{i\beta} n_{j\alpha}}$$

在旋量（spinor）体系（GHF、DHF）中，每个自旋轨道为二态 `[0, 1]`。常数偏移 `ecore` 只加到每个对角矩阵元、本征值和 local energy 中一次。

## 提取或直接提供积分

安装 `pyscf` 可选依赖后，可直接从收敛的 PySCF 平均场对象 `mf` 提取积分：

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, ms2, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

设 `ncas=None` 会按输入顺序保留冻芯之外的全部轨道。被冻结的占据轨道对的有效库仑-交换势已吸收进 `h1e`，冻芯电子能量与核排斥能统一计入 `ecore`。四类参考态的提取函数（RHF、UHF、GHF、DHF）返回相同的七元组。注意：对于 GHF 和 DHF，输入的 `ncas` 按轨道对计数，而返回的首项为单个自旋轨道数——传入 `initialize_system` 的 `n_sites` 应使用该返回值。

| 参考态 | 局域基 | 积分输入约定 |
| --- | --- | --- |
| RHF | 空间轨道（4 态） | 共享 `h1e` 与 `g2e`；实双电子积分可打包为 `s1`、`s4` 或 `s8`。 |
| UHF | 空间轨道（4 态） | 传入 `(hα, hβ)` 与 `(gαα, gαβ, gββ)`。混合块 `gαβ` 中第一对指标为 $\alpha$、第二对为 $\beta$。`g2e_symm=8` 时，同自旋块为 `s8`，混合块为 `s4`。 |
| GHF | 自旋轨道（2 态） | 单组实数 `h1e` 与 `g2e`，使用粒子数轴 `U1Fermi`。 |
| DHF | Spinor（2 态） | `complex128` 的 `s1` 积分，提取 no-pair 电子分支，并按 `mf` 配置包含 Gaunt 或 Breit 项；需设 `pg_symm=False`。 |

### 双电子积分约定与打包格式

双电子积分采用化学家记号 $(pq|rs)$，在 Hamiltonian 中对应

$$\frac{1}{2} \sum_{pqrs} (pq|rs)\, a_p^\dagger a_r^\dagger a_s a_q$$

并依参考态附带相应自旋指标。对于包含 $n$ 条轨道的单个实积分块，令 $p = n(n+1)/2$，则 `s1`、`s4` 和 `s8` 的数组形状分别为 `(n, n, n, n)`、`(p, p)` 和 `(p * (p + 1) // 2,)`，每个对称轨道对均按下三角行主序打包。PySCF 提取接口默认返回 `s1`。若使用自定义复空间轨道（例如轴向 $L_z$ 本征轨道），请以 `g2e_symm=1, pg_symm=False` 提取，并通过 [`general_s1` 与显式轨道量子数](symmetry.md) 构造。

## 自动优化

后端可直接索引打包的 `s4`/`s8` 积分，无需展开为完整四指标张量。构造时一次性预编译 Slater–Condon 激发与对称性查找表；对于符合条件的固定电子数输入，直接利用位压缩占据字（occupation words）枚举合法激发。在批量 local energy 计算中，可先在设备上对压缩后的邻居组态去重，仅对唯一组态解码并送入波函数求值，同时严格保留费米子符号与复相位。

---

相关内容：[相对论 local energy 示例](../../examples/relativistic_local_energy.py) · [批量 local energy](local_energy.md) · [可选 CUDA 算子](native_development.md)
