# 分子角动量与阿贝尔双群

轨道必须已经是所声明酉对称操作的本征轨道。为每一个电子模式指定有序整数荷后，同一个 Hamiltonian 可以求矩阵行、精确或随机局域能、单设备或多设备 ED。下面的示例使用纯数值积分，基础包即可运行。[标量 Lz](../examples/scalar_lz_ed.py) · [旋量 Jz 与 C2h*](../examples/spinor_jz_ed.py)

## 选择物理空间

`LZ` 存储以 ℏ 为单位的整数轨道投影，`JZ` 存储以 ℏ/2 为单位的整数 `two_mj = 2 m_j`。它们按带符号整数相加。电子的单个旋量具有奇数 `two_mj`，N 电子的 `two_MJ` 与 N 同奇偶。自旋轨道耦合可以破坏 Lz、Sz 而保持 Jz。

```python
driver.set_symmetry_groups("LZ", "U1Fermi", "U1")
Q = driver.Q
driver.initialize_system(len(m_l), target=Q(0, n_elec, ms2))
modes = [Q(m, 1, spin) for m in m_l for spin in (+1, -1)]
H = driver.get_qc_hamiltonian(
    h1e=h,
    g2e=g,
    ecore=ecore,
    orbital_layout="spatial",
    orbital_charges=modes,
    integral_layout="general_s1",
)
```

在这个轴序下，`sector={1: n_elec, 2: ms2}` 保留所有可达的 Lz。只选部分轴仍须给每个模式提供完整 Q，H 在全部声明轴上守恒。双占据的 Lz 是两个单电子荷之和，同一空间轨道给出 `2*m_l`。冻结轨道后传活性空间的目标荷；从外部总荷换算时，按实际占据减去芯的 Q，即 `Q_active = Q_total - Q_core`。

分子布局以唯一的 `U1Fermi` 标记电子数，每个单电子模式在该轴取 1。模式可以重复使用其他同类轴。四态站点按 `0, α, β, αβ` 排列，输入模式依次为 `0α, 0β, 1α, 1β, ...`，两个自旋可取不同的荷。二态 `spinor` 的每一站点只给一个模式，局域占据为 0 或 1。需要固定 N 的模型由固定的 `U1Fermi` 轴识别 N。只有在每个四态站点均为 `(0,+1,−1,0)` 的固定普通 `U1` 轴才表示两倍 Sz。多个等价 Sz 轴须同值。自旋受限 NNBF 和自旋适配 NNBF 要求 α/β 交换产生的荷差在全部站点的已选轴上一致。

## 从 AutoQC irrep 转成 Q

`AbelianDoubleGroup(group, convention=...)` 将外部标签映射为循环群荷。`encode(raw, spinor=True)` 核实 2π 转动对单个旋量的字符为 −1。`encode(raw)` 可表示任意总态，`decode(tuple)` 将规范荷转回原始编号。下表每一行按 AutoQC 原始标签 0、1、2…… 排列。convention 的基值为 `0x4151434447000100`。

| 群 | 有序轴 | 各外部标签对应的荷 | convention 偏移 |
| --- | --- | --- | --- |
| C1* | Z2，中心 | 0，1 | 0 |
| Ci* | Z2 × Z2，中心与反演 | (0,0)，(0,1)，(1,0)，(1,1) | 1 |
| C2* | Z4，绕 z 轴转 π | 0，2，3，1 | 2 |
| Cs* | Z4，xy 镜面 | 0，2，3，1 | 3 |
| C2h* | Z4 × Z2，绕 z 轴转 π 与反演 | (0,0)，(2,1)，(0,1)，(2,0)，(3,0)，(1,0)，(3,1)，(1,1) | 4 |

轴约定采用 AutoQC 的 Cartesian lift，π 转动在自旋上的作用为 −iσ。Z4 的字符是 iᵏ，共轭将 k 变为 −k mod 4；反演字符是 (−1)ᵖ。群的中心由 N 的奇偶确定，因此固定 N 后 C1* 不进一步降低维数。同一轴上的 Jz 与 C2*、C2h* 满足 `k = −two_mj mod 4`；Cs* 的镜面还包含反演，`k = −two_mj + 2p mod 4`。有这些物理关系时，某些目标冗余或不可达。原始 irrep 标号的加法不代表融合，不同 convention 的输入需要显式转换。

## 有向积分与矩阵行

`general_s1` 接受 FP64 或 complex128 的完整 chemist 积分。空间 RHF 使用一组 h、g；空间 UHF 使用 `(hα,hβ)`、`(gαα,gαβ,gββ)`；旋量使用一组自旋轨道 h、g。实数张量也可具有一般 s1 对称性。每项 g[p,q,r,s] 对应 ½ a†ₚ a†ᵣ aₛ a_q。构造时核对 h = h†、g[p,q,r,s]* = g[q,p,s,r] 及同类粒子对交换 g[p,q,r,s] = g[r,s,p,q]。对于 UHF 的 αβ 输入，交换给出 βα，保留 αβ 本身的有向性。传统实轨道的 s4/s8 与普通 XOR 点群继续使用省略三个新参数的入口。

一体非零项要求 qₚ = q_q，二体要求 qₚ + qᵣ = q_q + qₛ。原始积分先分块校验，再对舍入误差作修整。大于 10⁻¹² Eh 的禁阻元素或排列误差会报错。`iprint=1` 输出禁阻项数、最大幅值以及排列修整的数量和幅度。构造需要存储给定布局的 s1 输出；审计工作区按轨道平面切块。后端分别编译模式与模式对的等价类，局部查询无需逐行执行 Q 算术或枚举完整空间。

`H.connections(x)` 返回 bra 行；`local_energy(H, model, x)` 使用同一行和用户的 logψ，包含一次 ecore。direct 和 semistochastic 的抽样概率包含空尝试。额外对称性会使只含单激发的链不连通，可以使用已有双激发规则或用具有全支撑的受约束前缀采样。输入、checkpoint 指纹和其他软件的对照都应记录有序轴、模式顺序、轨道荷、积分约定及双群 convention。

这里处理已知且在轨道基上对角的酉阿贝尔对称性。轨道适配、非阿贝尔简并表示与反酉时间反演需要各自的表示方法；本接口不会从几何推断它们。
