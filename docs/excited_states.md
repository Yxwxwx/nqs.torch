# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Example](../examples/nes_sa_nnbf.py)

Lattice and electronic-structure Hamiltonians share a variational interface through `MultiState` and `ExcitedVMC`.

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)** — sequential state-by-state deflation against immutable, storage-disjoint frozen lower states (`FrozenState`).
- **Route B (`NES`)** — joint Natural Excited States optimization minimizing $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$ (or mean-reduced $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$ with matched force and metric scaling).
- **Route C (`ShiftedTarget`)** optimizes one state in a known spectral window without storing lower states.
- **Experimental [Block IPI](ipi.md)** tracks an initialized branch or cluster along a Hamiltonian path.

## Quick start

With the `pyscf` extra installed, run the self-contained H₂ singlet example (jointly optimizing two `SpinAdaptedNNBF` states and comparing Ritz eigenvalues against singlet FCI):

```bash
python examples/nes_sa_nnbf.py
```

### Born NES with MinSR and AdamW

To switch from `ExactSum` to stochastic determinant Born sampling with `MinSR` + `AdamW`, replace the `MultiState` / `ExcitedVMC` block in [nes_sa_nnbf.py](../examples/nes_sa_nnbf.py) while keeping the final independent evaluation:

```python
from nqs_torch.logging import ConsoleLogger
from nqs_torch.sampler import NESMetropolis

sampler = NESMetropolis(mode="born", n_chains=64, n_discard=16, n_rethermalize=2)
state = MultiState(H.space, model=family, sampling=sampler, n_samples=512, seed=7)
vmc = ExcitedVMC(
    H,
    state=state,
    objective=NES(),
    preconditioner=MinSR(diag_shift=1e-2),
    optimizer=torch.optim.AdamW(family.parameters(), lr=2e-3, weight_decay=1e-2),
)
vmc.run(100, log=ConsoleLogger(), log_every=20)
```

Each step draws 512 $K$-tuples, solves one joint `MinSR` natural-gradient direction, assigns it to `.grad`, and steps `AdamW`. Training logs report the joint NES trace; resolve individual eigenvalues and $\langle S^2\rangle$ on frozen parameters via `estimate_subspace`.

## Supported wavefunction families

`ExcitedVMC` preserves the single-state contract (`int64[B, L] -> logψ[B]`) across independent state lists (`StateCollection`) and multi-head shared trunks (`SharedBackboneStates`):

| Capability | Ordinary `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| Routes A, B and C | Yes | Yes | Yes | Yes |
| Real & complex (`float64` / `complex128`) | Yes | Yes | Yes | Yes |
| Node-safe `amplitude(x, log_scale=...)` | Optional (required at nodes) | Yes | Finite log-softmax | Yes (when nodal factors implement `amplitude`) |
| Exact AR mixture proposal (`ar_mixture` / `ar_mh`) | No | No | Yes (with full-support guide) | Open-boundary MPS only (not `ProductWavefunction`) |
| Exact total spin $S^2$ conservation | Fixed $M_S$ only | `SpinAdaptedNNBF` | Fixed $M_S$ only | Only with spin-invariant correlator on spin-adapted base |
| Shared trunk (`SharedBackboneStates`), multi-GPU `MinSR`, & HDF5 checkpoints | Yes | Yes | Yes | Yes |

### Spin-adapted multi-orbital-set backflow (`n_orbital_sets`)

`SpinAdaptedNNBF` accepts `n_orbital_sets=D` (default `1`), combining $D$ spatial orbital sets with a shared Clebsch–Gordan spin expansion (`R_spin` terms) across an independent number of target roots $K$. All $(d, r)$ terms sum with log-stabilized signs, complex phases, and exact polynomial cofactor derivatives at nodes. Use `spin_tree=Couple(Spin(left), Spin(right), two_s)` to select a specific coupling tree: `decomposition="fourier"` (default) is exact on general trees, `"projected_cp"` fits a tolerance-controlled CP expansion, and `"real_interpolation"` constructs verified real product factors on one or two symmetric leaves ([SA-NNBF interpolation](https://arxiv.org/abs/2611.22735v1)). On V100 and RTX 4090 D, real `float64` inference automatically batches multiple orbital sets within the active memory budget.

## Objectives and mathematical contracts

### Multi-column raw operator action and node safety

Cross-state matrix elements and NES objectives evaluate $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$ directly via `nqs_torch.local_energy.apply_operator` (`exact`, `semistochastic`, or `direct`). Bra-row connections are generated once per distinct physical configuration $x_i$ and shared across all $K$ columns without ever dividing by $\psi_a(x_i)$:

- **Single-entry and global determinant nodes.** Individual zeros $\Phi_{ia} = 0$ require no special handling when $\Phi(X)$ is invertible. At global determinant nodes $\Omega(X) = \det\Phi(X) = 0$, guided `NES` evaluates exact cofactor actions $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ and polynomial derivatives (`node_safe_det`) with no diagonal jitter, sample dropping, or undefined pseudoinverses.
- **Extreme dynamic-range recovery.** `log_scale` accepts a scalar, `[B, 1]`, `[1, M]`, or `[B, M]` (single-state `amplitude` methods may set `amplitude_supports_row_scale = True`; signed-real models may set `real_amplitudes = True`). If a shared column shift causes a tuple row or pivot to underflow, `NES` performs log-domain pivot matching to recover finite entries while preserving complex phases, raising `NumericalValueError` if values exceed `float64` exponent range.

### Route A: Sequential deflation (`OverlapPenalty`, `SubspaceProjectorPenalty`)

Given frozen lower states $\phi_0, \ldots, \phi_{k-1}$ and energy-unit penalties $\beta_j > 0$ (each chosen larger than $E_{\text{target}} - E_j$), `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure $q(x) = u(x)/Z_u$. Writing $f = \psi/\sqrt{u}$, $f_j = \phi_j/\sqrt{u}$, $h = (\hat{H}\psi)/\sqrt{u}$, $s_j = \langle f_j^* f\rangle_q$, $p_j = |s_j|^2/(N_j N)$, and complex $E_c = \langle f^* h\rangle_q/N$, the gradient is $g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q$ with $v = (h - E_c f)/N + \sum_j \beta_j [s_j f_j/(N_j N) - p_j f/N]$.

- **Immutable freezing.** `state.freeze(index=0)` deep-copies parameters and buffers into a storage-disjoint `FrozenState` (`eval()`, `requires_grad=False`); unfrozen or storage-sharing references are rejected.
- **Projector penalty and $\beta$ scheduling.** `SubspaceProjectorPenalty` replaces the state sum with the basis-invariant projector $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$ after verifying reference Gram rank. `AdaptiveBetaSchedule` provides a checkpointable sliding-window $\beta$ rule.
- **Sign-frustrated autoregressive states (`MLPPhase`).** Pair `Transformer` with `MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi)` and `GuidedMixture(mode="auto")`. Inspect initial phase dispersion $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$ on a probe batch via `phase_spread_diagnostics(phase_model, probe_x)`.

### Route B: Joint subspace optimization (`NES`)

- **FullSum (`ExactSum`).** Evaluates $\mathcal{D}\times K$ physical amplitudes (never $\mathcal{D}^K$ tuples), forms $S = \Psi^\dagger\Psi$ and $H_{\mathrm{sub}} = \Psi^\dagger(H\Psi)$, and applies the orthogonal subspace projector $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ via $P_{\mathrm{sub}}v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ without constructing a $\mathcal{D}\times\mathcal{D}$ matrix.
- **Monte Carlo (`NESMetropolis`).** Samples `[B, K, L]` `TupleBatch` objects ($N$ global tuples = $NK$ physical rows before deduplication). Pass `NES(coalesce_tuples=True)` to evaluate repeated unweighted Born tuples once via integer multiplicities while preserving chain ordering.
- **`energy_reduction="sum"` vs `"mean"`.** `"mean"` scales loss, force $g$, and metric $G$ by $1/K$; matching the exact regularized natural-gradient direction $(G + \lambda I)^{-1}g$ requires $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$.

### Route C. One level above a shift (`ShiftedTarget`)

Use one deterministic model and a shift in the gap immediately below the target. The [three-site Hubbard example](../examples/shifted_target.py) uses ED to choose the gap and check the final result. The objective itself never diagonalizes the Hamiltonian.

```python
import torch

from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_shifted_target
from nqs_torch.objective import ShiftedTarget
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState

state = MultiState(H.space, model=model, sampling=ExactSum())
vmc = ExcitedVMC(
    H,
    state=state,
    objective=ShiftedTarget(omega),
    preconditioner=MinSR(diag_shift=1e-3),
    optimizer=torch.optim.SGD(model.parameters(), lr=0.046),
)
vmc.run(70)
result = estimate_shifted_target(H, state, omega=omega)
print(result.physical_energy, result.variance_phys, result.root_status)
```

With $A=\omega I-H$, training minimizes $\Omega=\operatorname{Re}\langle\psi|A|\psi\rangle/(\|A\psi\|^2+\eta^2\|\psi\|^2)$. A step reports the **pre-update** quotient as `loss`. Evaluate the final parameters separately. The metric projects derivatives of $(A\psi,\eta\psi)$ orthogonally to this complex vector before realification. Exact bra rows and their adjoints require only one hop. Use `MatrixFreeSR` for products without a dense design, or `MinSR` for a small sample space.

- **Shift and units.** Include the energy constant in both $H$ and $\omega$. Avoid poles and shifts above the spectrum. Positive `eta` adds a second channel. For distances $d_1<d_2$ to the nearest distinct levels above the shift, $\eta^2<d_1 d_2$ preserves the first. Equality ties them and larger values change the target. Keep the solver's `diag_shift` separate. Resume with the same shift, regularization, solver settings and Hamiltonian fingerprint.
- **Support.** Use `action_method="exact"` and physical samples. For MC, set `sampling=GuidedMixture(mode="auto", guide_strength=0.1)` and supply `n_samples`. The guide must cover the sector even where $\psi=0$, since $A\psi$ can be nonzero there. Provide a differentiable `amplitude` at nodes. A fixed `MeasureBatch` replays its own weights and counts. Supply the same batch on each respective rank before resuming. The complex-centered zero-variance force can differ from the derivative of a finite-batch quotient.
- **Poor coverage.** Check small sectors with `ExactSum`. If chains visit few configurations, try independent draws from the full-support guide with `GuidedMixture(mode="importance")`. Compare `n_distinct_physical_rows_global`, variance and root identity. Watch for concentrated weights when the guide poorly represents a larger sector.
- **Validation.** The estimator uses a private sampler stream unless the batch is fixed. Check `statistical_status`, `standard_errors`, and physical/action ESS in `diagnostics`. Jackknife replicates remove IID blocks or whole chains and recompute the ratios. Missing chain order or frozen chains can make errors unavailable. A valid error estimate alone cannot establish mixing.
- **Identity.** A wrong eigenstate can also have zero variance. Without a spectrum the root is `unverified`. Pass a complete sorted `spectrum` in the same sector and optionally a zero-based `target_index`. MC can only check the window. For exact sums, `consistent` requires $(\sigma_H^2+(E-E_t)^2)/\Delta^2\le10^{-3}$ using the gap to the nearest level outside the target eigenspace. This bound depends on the supplied spectrum. Degenerate roots identify a subspace. An approximate spectator fragment can change the objective even after translating its mean energy.

### Experimental multi-state Block ST

Supply $m$ models in `MultiState`, full-support physical samples and exact one-hop action. Pass the following target to `ExcitedVMC(objective=target, ...)`. A fixed window targets the nearest $m$ states above $\omega$. Avoid poles and boundaries that split a degenerate cluster.

```python
from nqs_torch.objective._block_shifted import BlockShiftedTarget

target = BlockShiftedTarget(omega, metric="shifted", force_estimator="horizontal_zv")
```

The default `frozen_two_channel` differentiates the fixed-batch trace. The optional `horizontal_zv` uses self-adjointness before sampling. The forces agree under exact summation. Finite samples generally introduce bias and the same-batch loss can give a misleading step test. Bound steps and check changes on independent rows. Shifted SR shares one whitening frame between the tangent and the MinSR target. Physical SR uses a general right-hand side.

The horizontal force vanishes for every invariant block on full-rank batches, including wrong roots. Random batches with at most $m$ distinct positive-weight configurations raise `support_saturated`. Inspect `positive_support`, `leverage_ess`, `column_ess` and independent physical Ritz estimates. Resume with the same force estimator. Old Block ST checkpoints without this field use the default.

## Samplers, proposal mixtures, and chain diagnostics

- **Physical mixture (`GuidedMixture`).** Samples single configurations `[B, L]` for Routes A and C and for `estimate_subspace`. With a normalized full-support guide $r(x)$ (default `H.space.constrained_proposal`) and finite component witnesses, guide mass satisfies $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$ independent of Hilbert dimension. Pass `component_weights` (e.g. inverse pilot masses) and `fixed_component_log_scales` to balance multi-root evaluation measures; `mode="auto"` selects exact `ar_mixture` when all components are normalized autoregressive decoders.
- **Tuple Metropolis (`NESMetropolis`).**
  - `mode="guided"` (default) samples $u(X) = e^{-2s_\Omega}|\det\Phi(X)|^2 + \varepsilon\prod_{i=1}^K r(x_i)$, guaranteeing $\pi_g \le \varepsilon/(K! + \varepsilon)$ whenever a nonzero determinant witness exists. If initial chains are all nodal across ranks, bounded full-support probes (`anchor_probe_batches`, `anchor_probe_size`) refresh column scales and freeze one consistent $u$, raising a coordinated `NumericalValueError("anchor_not_found: ...")` if exhausted (normal finite-witness steps incur zero extra RNG draws or collectives).
  - `mode="born"` is an explicit fast path for non-nodal determinant support (singular $\Phi$ raises a coordinated `NumericalFailure`). In fixed-electron spaces without an explicit rule, `"born"` mixes uniform singles/doubles and single hops equally alongside `guide_jump_prob`.
  - `mode="ar_mh"` (requires `guide_strength > 0`) proposes replica rows from the AR + guide mixture with exact Hastings corrections.
  - Set `n_rethermalize` for per-step persistent-chain sweeps, `replica_order="random"` (or `"cyclic"`), `state.initialize_chains(tuples, weights=...)` for warm starts, `state.warmup_chains(n_sweeps, seed=...)` for one-time stage-boundary mixing, and `family.cuda_graph_safe = True` on capture-safe `StateCollection` models to replay fixed-shape Born forward passes via CUDA Graphs.
- **Proposal rules (`nqs_torch.sampler.rules`).** Combine `UniformExcitationRule(include_doubles=...)`, `SpinExchangeRule()`, `HamiltonianRule(H)`, and `ConstrainedRule()` via `CompositeRule(rules, probabilities)` (random per-attempt mixture) or an ordered tuple `(local_rule, jump_rule)` with `guide_jump_prob=0`. For concentrated states, `IndependentRule(space, rows, weights, table_probability=0.5)` or `IndependentRule.from_model(space, rows, model)` builds a $2^{52}$-level integer-CDF table mixed with full-sector jumps (`retry_occupied=True` retries up to four table draws to avoid within-tuple collisions; `rule.expected_distinct_rows(n_tuples)` estimates in-table coverage).
- **Step and Born support diagnostics.** `engine.step(diagnostics=True)` reports `n_distinct_physical_rows_local`, `n_distinct_unordered_tuples_local`, and `record.sampling` motion counters (`row_changes_local`, `chains_moved_local`, `chains_changed_local`, `n_static_replica_slots_local`). On frozen pure-Born batches, `born_log_marginal_bound(model, batch.configurations)` upper-bounds single-row marginal probabilities to flag transient walkers stuck in tiny-probability tails.

## Natural-gradient solvers, workspace planning, and atomic steps

- **Solvers and step monitoring.** `ExcitedVMC` supports `SR` (dense $P\times P$), `MinSR` (replicated Cholesky, disjoint-state parameter-blocked Cholesky with `verify_blocked_residual`, multi-GPU `gram_storage="sharded"` CG, or zero-Gram implicit dual CG), and `MatrixFreeSR` (pure JVP/VJP CG without materializing a design matrix). Pair with standard PyTorch optimizers (`SGD`, `AdamW`) or `nqs_torch.optimizer.BoundedSGD(params, lr=..., max_displacement=...)` to cap global step L2 norm while preserving direction. Pass `engine.step(monitor_update=True)` to record both pre-optimizer `direction_norm` and actual parameter `displacement_norm`.
- **Collective-free memory preflight.** `MultiState` separates rank-local peak accounting (resident weights, frozen references, transaction snapshot, objective buffers, design-matrix construction, neighbor tiles, and optimizer state) from collective reduction, preventing single-rank OOM deadlocks. Inspect `state.memory_report()` for `neighbor_chunk_size` and `neighbor_workspace_bytes`.
- **Transactional steps (`atomic_step=True`, default).** Every `step()` snapshots parameters, buffers, gradients, optimizer state, chains, RNG streams, and schedules. Only `NumericalFailure` enters bounded `max_retries` (deterministically advancing sampler and estimator RNGs and restoring pre-step RNGs on exhaustion); OOM and ordinary exceptions roll back all ranks immediately without retrying. Post-commit `run()` callbacks never replay committed updates.

## Independent subspace and Born matrix evaluation

Evaluate trained states on frozen parameters and fresh RNG streams:

- **Physical Ritz and transition observables (`estimate_subspace`).** Forms globally normalized $\widetilde{S}_{ab}$, $\widetilde{H}_{ab}$, and $\widetilde{O}_{ab}$ under one common measure ($Z_u$ cancels identically), solves the whitened generalized Hermitian eigenproblem ($C^\dagger\widetilde{S}C = I$), and optionally measures $\langle S^2\rangle$ (`measure_spin=True`) and transition matrix elements (`observables={...}`).
- **Strict block-jackknife error bars.** Leave-one-block-out jackknife reduces composable global block matrices $(S_b, H_b)$ in $O(n_{\mathrm{blocks}}K^2)$ communication across arbitrary rank layouts. Every replica must retain the target rank; if any replica drops rank or metadata is coalesced/unequal, `energy_errors` and `gap_errors` return `None` with explicit `sampling_diagnostics["statistical_status"]` (`"valid"`, `"rank_unstable"`, `"invalid_blocks"`, `"insufficient_samples"`, `"unavailable_metadata"`, `"disabled"`). Valid runs expose `energy_errors`, correlated `energy_sum_error`, `gap_errors`, `jackknife_energies[block, root]`, and `ritz_max_jackknife_variance_share`. Nearby checkpoints can also be compared with reduced variance by differencing `jackknife_energies` on a shared `MeasureBatch`.
- **ESS, mixing, and degeneracy diagnostics.** `sampling_diagnostics` reports `quadrature_weight_ess`, `state_importance_ess`, `state_chain_importance_ess`, `mcmc_tau_int`, `n_static_chains_local`, and shift-invariant physical `degenerate_clusters` (`degeneracy_gap_tol`, unaffected by `ecore`) alongside `mc_unresolved_adjacent_pairs` (statistical overlap; unresolved degenerate clusters require matrix-level simultaneous confidence bounds on $(S_b, H_b - E_c S_b)$).
- **Determinant Born spectrum (`estimate_nes_matrix`).** Streams block means of $\Phi^{-1}(H\Phi)$ under `NESMetropolis(mode="born")` on frozen weights, retaining complex eigenvalues and block matrices as a companion diagnostic to `estimate_subspace`.

## Staged schedules, HDF5 checkpoints, and driver tools

- **Versioned checkpoints (`nqs-torch-excited` v2).** `save_checkpoint` and `load_checkpoint` persist model weights, submodule semantic identities (`MLPPhase`), parameter sharing, frozen reference hashes, optimizer state, stage/sampler settings (`n_samples`, `anchor_probe_batches`, `anchor_probe_size`, `coalesce_tuples`), transaction flags, `AdaptiveBetaSchedule`, chains, and all per-rank RNG streams (v1 checkpoints remain readable via `load_model_state` for weight import; `load_tuple_configurations` extracts saved walkers).
- **Atomic staged resume.** Use `load_checkpoint_metadata(path)` to inspect saved `n_samples` and `diag_shift` before constructing `MinSR`; `load_checkpoint` preflights the restored `n_samples` against `MemoryPolicy` before mutating any state. Across stage boundaries `(n_samples, lr, diag_shift)`, update `MinSR` with `dataclasses.replace` and mix persistent chains via `state.warmup_chains(n_sweeps)`.
- **Validation and multi-stage molecular CLI drivers.** Beyond [examples/nes_sa_nnbf.py](../examples/nes_sa_nnbf.py), see [tools/validation/molecular_excited_states.py](../tools/validation/molecular_excited_states.py) (H₄ $S=0/S=1$ staged `--stop-at` / `--resume` validation against PySCF FCI) and [tools/nes_sa_nnbf.py](../tools/nes_sa_nnbf.py) (JSON-configured multi-stage molecular NES with pilot-balanced `GuidedMixture` evaluation, optional `independent_proposal` tables, `spatial_mlp` backbones, `--monitor-updates`, and single- or multi-GPU `torchrun` execution):

```bash
python tools/validation/molecular_excited_states.py --two-s 0 --n-roots 2
python tools/nes_sa_nnbf.py --config run.json --output results --device cuda
```

Hardware paths for excited-state VMC are verified on CPU and 1–2× NVIDIA RTX 4090 D (`float64` / `complex128`, CUDA 12.6); portable Volta (SM70) paths are preserved.
