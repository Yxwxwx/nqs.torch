# Finite-Group Symmetry Projection (`SymmetryProjected`)

[简体中文](zh/symmetry_projected.md) · [Documentation](README.md)

`SymmetryProjected` is a **recommended, ready-to-use** PyTorch wavefunction wrapper for both **lattice and quantum chemistry** systems. It coherently projects any single-state neural wavefunction onto a 1D unitary irreducible representation $\chi$ of a closed finite symmetry group $G$ acting via site/orbital permutations, optional per-orbital unitary phases, and optional spin-flip (`layout="sz"`):

$$
(P_\chi f)(x) = \frac{1}{|G|} \sum_{g \in G} \chi(g)^*\, s_g(y)\, \Bigl(\prod_i \eta_g(i)^{n_i(y)}\Bigr)\, f(y),
$$

where `permutations[g, i]` gives the new site/orbital $p_g(i)$, `orbital_phases[g, i]` gives $\eta_g(i)$ ($|\eta_g(i)|=1$), `spin_flips[g]` swaps $\alpha \leftrightarrow \beta$ (`1 <-> 2`) with exact doubly-occupied sign $(-1)^{N_d}$ for `layout="sz"`, and $y = g^{-1}x$.

```bash
python examples/symmetry_projected.py
python examples/symmetry_projected_qc.py
```

## Supported Layouts and Validation

- `layout="unsigned"`: ordinary site permutations ($s_g = +1$, spins or bosons; rejects fermionic `orbital_phases` and `spin_flips`).
- `layout="sgf"`: spinless fermions (1 mode/site, local basis $\{0, 1\}$), exact exterior-power fermionic sign and per-orbital phases.
- `layout="sz"`: spinful fermions (local basis `0=empty, 1=up, 2=down, 3=up-down` in mode order $(0\alpha, 0\beta, 1\alpha, 1\beta, \dots)$) — supports lattice permutations, molecular orbital permutations, Abelian point-group orbital phases, and $S_z = 0$ spin-flip parity.

At construction time, `SymmetryProjected` validates bijectivity, identity, inverses, monomial group closure $(p_a, \eta_a, f_a)\circ(p_b, \eta_b, f_b) = (p_a\circ p_b, \eta_a(p_b(\cdot))\eta_b(\cdot), f_a \oplus f_b)$, unit-modulus phases/characters, 1D homomorphism ($\chi(gh) = \chi(g)\chi(h)$), and Hilbert `Space` sector closure (rejecting non-zero fixed $M_s$ sectors when `spin_flips` is active).

## Minimal Usage

```python
import numpy as np
import torch
from nqs_torch import HamiltonianDriver
from nqs_torch.models import NNBF, SymmetryProjected

n = 4
drv = HamiltonianDriver()
drv.set_symmetry_groups("U1Fermi", "U1")
Q = drv.Q
drv.initialize_system(n, target=Q(4, 0))
basis = [(Q(0, 0), 1), (Q(1, 1), 1), (Q(1, -1), 1), (Q(2, 0), 1)]
drv.ghamil = drv.get_custom_hamiltonian([basis] * n, [{"": np.eye(4)}] * n)
space = drv.get_hamiltonian(drv.expr_builder().finalize()).space
model = NNBF(space, hidden_sizes=(16,))
x = space.index.unrank(torch.tensor([0, 1, 2], dtype=torch.int64))

# 1. Lattice C4 translation projection (non-zero complex momentum k = pi/2)
shift = torch.arange(n)
perms = (shift[:, None] + shift[None, :]) % n
chi = torch.exp((2j * torch.pi / n) * shift.double())
projected = SymmetryProjected(model, permutations=perms, characters=chi, layout="sz")

# 2. Quantum chemistry AbelianPG (single-forward pure-diagonal path) & Sz=0 spin-flip
pg_proj = SymmetryProjected.from_abelian_irreps(
    model, orbital_irreps=[0, 1, 2, 3], target_irrep=0, layout="sz"
)
sf_proj = SymmetryProjected.from_spin_flip(model, parity=1)  # (-1)^(N_e/2 - S)

logpsi = projected(x)
amp = projected.amplitude(x, log_scale=0.0)
```

## When to Use Which Symmetry Layer

- **Hilbert `Space` (`Q` / `AbelianPG`)**: prefer for already-diagonalized Abelian quantum numbers ($N_e$, $2S_z$, $L_z$, $J_z$, canonical-MO point-group irreps) enforced directly in row compilation and sampling.
- **`SymmetryProjected`**: use for discrete site/orbital permutations, signed/complex orbital-phase permutations, pure-diagonal orbital-phase masks (evaluating the base model only once regardless of $|G|$), and discrete $S_z=0$ spin-flip parity.
- **`SpinAdaptedNNBF`**: use for exact continuous $SU(2)$ total-spin adaptation. Discrete spin-flip (`F = (-1)^{N_e/2 - S}` at $S_z=0$) only separates even/odd $S$ parities and does **not** replace full $SU(2)$ spin adaptation.

## Notes and Scope

- Preserves standard PyTorch autograd and `train()/eval()` semantics without mutating the wrapped model; supports group and batch chunking, and backward-compatible `v1`/`v2` SHA-256 verified `save`/`load`.
- Does not expose autoregressive `conditional_log_probs` or multi-state `n_states`.
- Optional energy and sector-weight diagnostic: `nqs_torch.estimator.projected_energy_diagnostic(H, projected, commuting=...)` (returns `status="zero_sector_weight"` when $\|Pf\|^2 = 0$).
- Scope: closed finite monomial representations with 1D unitary characters; excludes non-Abelian higher-dimensional irreps, general dense orbital rotations, and continuous $SU(2)$ integration.

---

Related: [Lattice example](../examples/symmetry_projected.py) · [Quantum chemistry example](../examples/symmetry_projected_qc.py) · [Wavefunction models](models.md) · [Axial angular momentum & double groups](symmetry.md)
