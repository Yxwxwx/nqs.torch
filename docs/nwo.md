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

## Phase 1 Double-Stochastic Extension

For larger active spaces where sector enumeration and exact neighbor contraction are prohibitive, Phase 1 adds non-enumerative building blocks while preserving all Phase 0 exact and A/B paths:

- **Frozen pattern-mean analytic anchor (`NWOAnalyticAnchor`, `pattern_mean_diagonal`)**: builds $Z_i^0(x) = -R_{0i}(x) / (\bar D_{\omega(x)} - \sigma_{0i})$ on the nonzero $Q$ support of the initial $v=0$ source using the closed-form spin-restricted spatial pattern-mean diagonal $\bar D_\omega$. Unsafe denominators ($\le \text{tol}$) raise explicitly rather than taking `abs()`. The total exterior response is $Z = Z^0 + F$, while parameter derivatives differentiate only $F$.
- **Q-projected wrapper (`QProjectedFamily`)**: masks core rows to exact zero in `amplitude(...)` and $-\infty$ real part (zero phase) in `forward(...)` so `apply_operator` and `apply_operator_pair` operate strictly inside $Q$ without copying parameters.
- **Non-enumerative excitation-rank MC (`ExcitationRankMeasure`)**: Hansen–Hurwitz with-replacement stratification by excitation rank $d \ge 2$ with an optional mixture anchor proposal $q_d(x) = \alpha / N_d + (1-\alpha) a(x)/\sum a$ on $d \in \{2, 3\}$, computing the exact total mixture probability on every drawn row without constructing $O(D)$ tables.
- **Sparse anchor action (`anchor_action_on_rows`) & semistochastic edges**: contracts $\sum_y H_{xy} Z^0(y)$ on selected bra rows via binary search over `anchor_keys`, while contracting $H F$ through `apply_operator(..., method="semistochastic", threshold=..., n_draws=...)`.
- **A1/A2 real-Schur selection & unbiased A/B/C audit (`select_nwo_a1_a2`, `audit_nwo_abc`)**: solves the one-sided whitened eigenproblem $F = U^\dagger K_{A1} U$, extracts each contiguous cluster as a leading real-Schur invariant subspace (rejecting cross-boundary conjugate pairs or rank loss), fixes within-cluster gauge on independent A2 panels, evaluates ratio energies on B, and estimates signed unbiased squared residuals on C via two conditionally independent weak-edge replicas (`apply_operator_pair`).

See [nwo_h2o_phase1.py](../examples/nwo_h2o_phase1.py) for a complete standalone H₂O demonstration (`W9`, `W12`, `W23`).
