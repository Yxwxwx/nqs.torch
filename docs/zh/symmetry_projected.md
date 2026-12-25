# 有限群对称性投影（`SymmetryProjected`）

`SymmetryProjected` 是**推荐在格点对称扇区默认使用**的独立 PyTorch 波函数包装器，可将任意单态神经波函数相干投影到闭合有限站点置换群 $G$ 的一维酉不可约表示 $\chi$ 上：

$$
(P_\chi f)(x) = \frac{1}{|G|} \sum_{g \in G} \chi(g)^*\, s_g(g^{-1}x)\, f(g^{-1}x),
$$

其中 `permutations[g, i]` 表示旧站点 $i$ 映射到的新位置 $p_g(i)$，因而 $y = g^{-1}x$ 满足 $y_i = x_{p_g(i)}$。

## 支持的布局与校验

- `layout="unsigned"`：普通无符号站点置换（自旋或玻色子，$s_g = +1$）。
- `layout="sgf"`：无自旋费米子（每站 1 模式，局域基 $\{0, 1\}$），精确外幂费米反号。
- `layout="sz"`：带自旋费米子（局域基 `0=空, 1=上, 2=下, 3=双占`，模式顺序 $(0\alpha, 0\beta, 1\alpha, 1\beta, \dots)$）；交换两单占站符号为负，交换双占与单占站符号为正。

构造时严格校验双射、恒等元、逆元、群闭合、单位模长字符（$|\chi(g)|=1$）、一维同态（$\chi(gh)=\chi(g)\chi(h)$）以及 Hilbert 空间布局一致性。

## 最小用法

```python
import torch
from nqs_torch.models import SymmetryProjected

n = 6
shift = torch.arange(n)
perms = (shift[:, None] + shift[None, :]) % n
chi = torch.exp((2j * torch.pi / n) * shift.double())

projected = SymmetryProjected(
    model, permutations=perms, characters=chi, layout="sz", group_chunk_size=3
)
logpsi = projected(x)
amp = projected.amplitude(x, log_scale=0.0)
projected.save("projected.pt")
```

## 边界与注意事项

- 默认保持通用 PyTorch 自动微分与 `train()/eval()` 语义，不修改原模型；支持群与 batch 双重分块。
- 不暴露自回归 `conditional_log_probs` 或多态 `n_states`。
- 可选能量与扇区权重诊断见 `nqs_torch.estimator.projected_energy_diagnostic(H, projected, commuting=...)`（当 $\|Pf\|^2 = 0$ 时明确返回 `status="zero_sector_weight"`）。
- 首版仅支持有限站点置换群的一维酉表示，不含高维非阿贝尔表示或连续 $SU(2)$ 积分。
- 完整独立 CPU 示例见 [examples/symmetry_projected.py](../../examples/symmetry_projected.py)。
