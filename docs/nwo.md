# Neural Wave Operator (NWO)

[简体中文](zh/nwo.md) · [Documentation](README.md) · [Excited states](excited_states.md)

The **Neural Wave Operator (NWO)** method computes multiple low-lying eigenstates within a fixed symmetry and total-spin sector by combining a spin-complete Löwdin reference space $T$ with independent neural exterior responses $z_i = a_i Q \psi_{\theta_i}$ ($Q = I - T T^\dagger$).

## Formulation

Given a spin-complete orthonormal reference matrix $T$ ($T^\dagger T = I_p$) spanning full spatial occupation patterns in the target $(N, S, M_S = S)$ sector, NWO constructs exact sparse tables for $A = T^\dagger H T$, $HT$, and $B = QHT = HT - TA$.

For target roots $i = 0, \dots, m - 1$ with reference coefficients $u_i$, shift $\sigma_i = \vartheta_i - s$, and source $r_i = B u_i$, each head minimizes the half-Hylleraas functional

$$
\mathcal{L}_i(z_i) = \frac{1}{2}\langle z_i | (Q H Q - \sigma_i I_Q) | z_i \rangle + \operatorname{Re}\langle z_i | r_i \rangle.
$$

- **Strict convexity boundary**: the free-amplitude functional has a unique global minimum iff $\sigma_i < \lambda_{\min}(Q H Q|_Q)$. When the exterior spectral bottom is unknown, runs are tagged `empirical_only` and guarded by deterministic negative-curvature probes on strong external spin-complete patterns.
- **Uncentered amplitude MinSR**: NWO builds the weighted, uncentered center-configuration design matrix $X = \mathcal{R}(\sqrt{w}\,J_Q)$ and residual $y = \mathcal{R}(\sqrt{w}\,d^{\mathrm{raw}})$ with $d^{\mathrm{raw}} = (H - \sigma_i) z_i + r_i$ masked to zero on reference rows, preserving polynomial derivatives at amplitude nodes without differentiating neighbor kets.
- **Physical readout & refresh**: physical energies and normalized eigen-residuals $\|(H - E_i) X_i\| / \|X_i\|$ are evaluated in the extended space $V = [T, Z]$ over all rows (including reference rows and amplitude nodes). Optional periodic source refreshes update $U' = D_P$, $\sigma'_i = \lambda_i - s$, and $R' = B U'$ while keeping $T$ fixed.

## Quick start

See [nwo_sa_nnbf.py](../examples/nwo_sa_nnbf.py) for a complete standalone example using `NWOReference`, `NWO`, `ExcitedVMC`, `MinSR`, and `estimate_nwo`:

```python
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import NWOReference, estimate_nwo
from nqs_torch.objective import NWO
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

ref = NWOReference.from_patterns(H, patterns, two_s=0)
block = ref.initial(n_roots=2, downshift=0.0)
state = MultiState(H.space, model=family, sampling=ExactSum(), action_method="exact")
vmc = ExcitedVMC(
    H,
    state=state,
    objective=NWO(block=block, log_scales=ell, columns=(0, 1)),
    optimizer=torch.optim.SGD(family.parameters(), lr=0.2),
    preconditioner=MinSR(diag_shift=1e-3),
)
vmc.run(20)
result = estimate_nwo(H, reference=ref, states=family, log_scales=ell, n_roots=2)
```

## Current scope and guarantees

- Single-rank, single-device `float64`/`complex128` with `action_method="exact"` and `action_threshold=0.0`.
- Supports `ExactSum`, `StratifiedMeasure`, and explicitly tagged fixed panels (`weights=None`, `counts=None`).
- Per-head independent training requires disjoint trainable parameters (shared-backbone heads are rejected on the per-head path).
- Independent A/B panel readout (`readout_nwo_ab_panels`) separates coefficient selection (A) from physical evaluation (B) with leave-one-panel-out jackknife intervals and raw non-Hermitian `K` diagnostics.
