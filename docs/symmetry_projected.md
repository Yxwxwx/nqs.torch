# Finite-Group Symmetry Projection (`SymmetryProjected`)

`SymmetryProjected` is a **recommended, ready-to-use** PyTorch wavefunction wrapper that coherently projects any single-state neural wavefunction onto a 1D unitary irreducible representation $\chi$ of a closed finite site-permutation group $G$:

$$
(P_\chi f)(x) = \frac{1}{|G|} \sum_{g \in G} \chi(g)^*\, s_g(g^{-1}x)\, f(g^{-1}x),
$$

where `permutations[g, i]` gives the new site $p_g(i)$ to which old site $i$ is mapped, so $y = g^{-1}x$ satisfies $y_i = x_{p_g(i)}$.

## Supported Layouts and Validation

- `layout="unsigned"`: ordinary site permutations ($s_g = +1$, spins or bosons).
- `layout="sgf"`: spinless fermions (1 mode/site, local basis $\{0, 1\}$), exact exterior-power fermionic sign.
- `layout="sz"`: spinful fermions (local basis `0=empty, 1=up, 2=down, 3=up-down` in mode order $(0\alpha, 0\beta, 1\alpha, 1\beta, \dots)$), swapping two singly occupied sites gives $-1$ and swapping a doubly occupied site with a singly occupied site gives $+1$.

At construction time, `SymmetryProjected` validates bijectivity, identity, inverses, group closure, unit-modulus characters ($|\chi(g)| = 1$), homomorphism ($\chi(gh) = \chi(g)\chi(h)$), and Hilbert space layout compatibility.

## Minimal Usage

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

## Notes and Scope

- Preserves standard PyTorch autograd and `train()/eval()` semantics without mutating the wrapped model; supports group and batch chunking.
- Does not expose autoregressive `conditional_log_probs` or multi-state `n_states`.
- Optional energy and sector-weight diagnostic: `nqs_torch.estimator.projected_energy_diagnostic(H, projected, commuting=...)` (returns `status="zero_sector_weight"` when $\|Pf\|^2 = 0$).
- Scope: closed finite site-permutation groups with 1D unitary characters only (no non-Abelian higher-dimensional irreps or continuous $SU(2)$ integration).
- Standalone CPU example: [examples/symmetry_projected.py](../examples/symmetry_projected.py).
