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

## Phase 2 Preconditioning, Multi-Reference Sampling, and Caching

Phase 2 extends the double-stochastic pipeline while keeping all Phase 0 and Phase 1 APIs backward compatible:

- **Block-Jacobi preconditioned MinSR (`nwo_block_jacobi_metric_and_pullback`, `build_nwo_preconditioned_design_and_target`, `unpreconditioned_tangent_change`)**: forms the per-head diagonal metric $M_a(x) = \sum_i |V_{ai}|^2 (\bar D_{\omega(x)} - \sigma_i)$ and pullback residual $G = R V^\dagger$ for $Y = Z V$, collapses repeated exterior centers algebraically (`deduplicate_centers=True`) to identical normal equations, and recovers exact unpreconditioned tangent norms $\|\sqrt{w}(Jd)V\|_F$ for physical step clipping without extra autograd.
- **Self-consistent `UV` refresh (`match_refreshed_uv`, `NWOBlock.V`)**: aligns refreshed $[C_P, C_Z]$ Ritz columns to the previous block by Hungarian overlap matching and phase alignment, rejecting ill-conditioned mixing matrices $V$ without mutating network weights.
- **Multi-reference full-support 4-component mixture (`ExcitationRankMeasure`, `LaggedResidualTable`)**: supports `rank_start=0` with `zero_core_in_random_ranks=True` (zeroing random core hits without rejection/resampling while adding deterministic core rows once), combining uniform floor, frozen anchor, current source, and a bounded versioned lagged-residual table updated strictly after committed steps.
- **Deterministic anchor caching & fused dual-replica action (`AnchorActionCache`, `apply_operator_pair(..., generator2=...)`)**: caches exact $(H Z^0)(x)$ with rank-distance pruning ($|d(x)-d(y)| > 2 \Rightarrow 0$), supports batched panel inference in `audit_nwo_abc`, and exposes `compute_c_screen` ($U_C$) and unmasked physical-residual auditing (`audit_unmasked_states_abc`) for standalone multi-state baselines such as native NES.
- **Streaming reference construction**: `NWOReference.from_patterns` incrementally merges `OneHop` tiles to bound peak host memory on larger multi-reference cores (e.g., open-shell Fe₂S₂ with 252 core rows and 42 CSFs).

See [nwo_phase2.py](../examples/nwo_phase2.py) for a standalone Phase 2 demonstration.

## Phase 3 Split-Column Readout and SDS Contraction

Phase 3 decouples physical readout from the training parametrization while adding an SDS-inspired one-shot internal contraction (`src/nqs_torch/estimator/_nwo_sds.py`):

- **Separated exterior columns (`eval_split_panel_vy`, `collect_split_panel_moments`, `build_protected_external_transform`)**: evaluates raw $V = [T, Z^0, F]$ and $H V = [HT, HZ^0, HF]$ once per panel without prematurely forming $Z^0 + F$. External orthonormalization strictly protects $Z^0$ before Schur-selecting independent directions of $F$ so noisy neural updates cannot degrade the analytic anchor.
- **SDS-inspired one-shot back-substitution (`build_sds_basis_map`, `decompose_p_residual`)**: constructs the secondary static relaxation block $\Theta = T U_s Q_\theta$ from an independent $M$-panel preliminary Ritz solution on $[\Phi, Z^0, F]$ with explicit secondary-gap safety checks (`sds_unresolved` on intruder states), maps reduced coefficients back to raw $(p + 2m)$ coordinates, and decomposes exact $P$-space residuals into primary ($\Phi$), secondary ($\Theta$), and omitted ($P_s \setminus \Theta$) components.
- **Anchor Galerkin training target (`solve_anchor_galerkin`, `anchor_exact_gram_and_b_overlap`)**: trains $Y_{\mathrm{tr}} = Z^0 a + F$ (with $a = I_m$ or per-root anchor Galerkin $a_i$) without differentiating physical readout coefficients $(A_z, W)$, guarded by split-half projected curvature checks (`check_projected_curvature`) and $U$-based Hungarian root tracking (`track_roots_by_u`).
- **Unified split-column audit (`audit_nwo_split_abc`, `subspace_overlap_cos2`)**: separates independent $M / M'$, $A_1 / A_1'$, $A_2$ (gauge + holdout metric $S_v$), $B$ (ratio energies + jackknife SE), and dual-replica $C$ (signed cross-moment residuals + group-dominance / leave-one-group-out stability) while comparing `anchor`, `rigid`, `full`, `preliminary`, and `sds` modes on the same frozen panels.

See [nwo_phase3.py](../examples/nwo_phase3.py) for a standalone Phase 3 demonstration.
