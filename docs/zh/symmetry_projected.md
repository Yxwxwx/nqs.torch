# 有限群对称性投影（`SymmetryProjected`）

`SymmetryProjected` 是**推荐在对称扇区默认使用**的独立 PyTorch 波函数包装器，同时支持**格点模型与量子化学体系**。它可将任意单态神经波函数相干投影到闭合有限对称群 $G$ 的一维酉不可约表示 $\chi$ 上，支持站点/轨道置换、可选每轨道酉相位以及自旋反转（`layout="sz"`）：

$$
(P_\chi f)(x) = \frac{1}{|G|} \sum_{g \in G} \chi(g)^*\, s_g(y)\, \Bigl(\prod_i \eta_g(i)^{n_i(y)}\Bigr)\, f(y),
$$

其中 `permutations[g, i]` 表示旧站点/轨道 $i$ 映射到的新位置 $p_g(i)$，`orbital_phases[g, i]` 表示轨道局部相位 $\eta_g(i)$（$|\eta_g(i)|=1$），`spin_flips[g]` 在 `layout="sz"` 下对所有轨道执行 $\alpha \leftrightarrow \beta$（`1 <-> 2`）并附带双占轨道精确符号 $(-1)^{N_d}$，$y = g^{-1}x$。

## 支持的布局与校验

- `layout="unsigned"`：普通无符号站点置换与局部相位（自旋或玻色子，$s_g = +1$）。
- `layout="sgf"`：无自旋费米子（每站 1 模式，局域基 $\{0, 1\}$），精确外幂费米反号。
- `layout="sz"`：带自旋费米子（局域基 `0=空, 1=上, 2=下, 3=双占`，模式顺序 $(0\alpha, 0\beta, 1\alpha, 1\beta, \dots)$），同时支持格点置换、分子轨道置换、Abelian 点群轨道相位及 $S_z = 0$ 自旋反转宇称投影。

构造时严格校验双射、恒等元、逆元、单项式群闭合 $(p_a, \eta_a, f_a)\circ(p_b, \eta_b, f_b) = (p_a\circ p_b, \eta_a(p_b(\cdot))\eta_b(\cdot), f_a \oplus f_b)$、单位模长相位与字符、一维同态（$\chi(gh)=\chi(g)\chi(h)$）以及 Hilbert 空间布局一致性。

## 最小用法

```python
import torch
from nqs_torch.models import SymmetryProjected

# 1. 格点平移 / 站点置换投影
n = 6
shift = torch.arange(n)
perms = (shift[:, None] + shift[None, :]) % n
chi = torch.exp((2j * torch.pi / n) * shift.double())
projected = SymmetryProjected(
    model, permutations=perms, characters=chi, layout="sz", group_chunk_size=3
)

# 2. 量子化学 AbelianPG（如 C2v / D2h XOR 不可约表示）与 Sz=0 自旋反转投影
pg_proj = SymmetryProjected.from_abelian_irreps(
    model, orbital_irreps=[0, 1, 2, 3], target_irrep=0, layout="sz"
)
sf_proj = SymmetryProjected.from_spin_flip(model, parity=-1)  # (-1)^(N_e/2 - S)

logpsi = projected(x)
amp = projected.amplitude(x, log_scale=0.0)
projected.save("projected.pt")
```

## 不同对称性层次的分工

- **Hilbert `Space`（`Q` / `AbelianPG`）**：对于已经在轨道基下对角化的阿贝尔量子数（$N_e$、$2S_z$、$L_z$、$J_z$、正则分子轨道点群不可约表示），优先在 Hilbert 空间和采样层直接约束。
- **`SymmetryProjected`**：适用于离散站点/轨道置换、带符号或复相位的轨道置换、纯对角轨道相位投影（无论群阶 $|G|$ 多大仅执行一次基础模型前向）以及 $S_z=0$ 扇区的离散自旋反转宇称投影。
- **`SpinAdaptedNNBF`**：适用于严格的连续 $SU(2)$ 总自旋适配。离散自旋反转（$S_z=0$ 下本征值为 $(-1)^{N_e/2 - S}$）只能区分偶/奇自旋宇称，**不能**替代总自旋适配。

## 边界与注意事项

- `layout="unsigned"` 仅支持纯站点置换，拒绝费米子 `orbital_phases` 与 `spin_flips`。
- `spin_flips` 仅支持 `layout="sz"`，并显式拒绝固定非零 $M_s$（`two_sz != 0`）扇区。
- 默认保持通用 PyTorch 自动微分与 `train()/eval()` 语义，不修改原模型；支持群与 batch 双重分块，并向后兼容 `v1`/`v2` 序列化文件。
- 不暴露自回归 `conditional_log_probs` 或多态 `n_states`。
- 可选能量与扇区权重诊断见 `nqs_torch.estimator.projected_energy_diagnostic(H, projected, commuting=...)`（当 $\|Pf\|^2 = 0$ 时明确返回 `status="zero_sector_weight"`）。
- 适用范围：有限单项式表示（站点/轨道置换、每轨道酉相位、自旋反转及直积群）的一维酉表示；不支持高维非阿贝尔表示、一般稠密轨道酉混合或连续 $SU(2)$ 积分。
- 完整独立 CPU 示例：[examples/symmetry_projected.py](../../examples/symmetry_projected.py)（格点）与 [examples/symmetry_projected_qc.py](../../examples/symmetry_projected_qc.py)（量子化学）。
