# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Examples](../examples/nes_sa_nnbf.py)

`nqs.torch` provides a composable excited-state layer for static electronic-structure and lattice Hamiltonians with two independent variational routes sharing one infrastructure:

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)**: sequential deflation against immutable, storage-disjoint frozen lower states.
- **Route B (`NES`)**: Natural Excited States joint subspace optimization minimizing $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$ (or mean-reduced $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$ with matching force and metric scaling).

## Quick Start

Run the [H₂ example](../examples/nes_sa_nnbf.py) with the `pyscf` extra. It optimizes two SA-NNBF singlets over all 16 configurations, then compares the Ritz energies with singlet FCI.

```bash
python examples/nes_sa_nnbf.py
```

### Born NES with MinSR and AdamW

Replace the lines from `state = MultiState(...)` through `vmc.run(...)` in the example. Keep the final `ExactSum()` check.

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

Each update draws 512 tuples, computes one joint MinSR direction and passes it to AdamW as `.grad`. The logged NES energy is the sum over states. Use the final Ritz values for individual roots. The short run illustrates the API. Check convergence independently.

## Supported Wavefunction Families and Capabilities

The excited-state layer preserves the ordinary single-state `nn.Module` contract (`int64[B, L] -> logψ[B]`) and does not bind any solver to a specific ansatz class.

| Capability | Ordinary `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `Autoregressive` | `TensorNetworkWavefunction` + `ProductWavefunction` |
| --- | --- | --- | --- | --- |
| Route A (`OverlapPenalty`) & Route B (`NES`) | Yes | Yes | Yes | Yes |
| Real and complex (`float64` / `complex128`) | Yes | Yes | Yes | Yes |
| Node-safe `amplitude(x, log_scale=...)` | Optional (error on nodal AD if absent) | Yes | Finite log-softmax | Yes (when nodal factors expose `amplitude`) |
| Exact AR mixture proposal (`GuidedMixture` / `NESMetropolis(mode="ar_mh")`) | No | No | Yes (with full-support guide) | No (`ProductWavefunction` does not inherit AR normalization) |
| Exact total spin $S^2$ conservation | No (fixed $M_S$ only) | `SpinAdaptedNNBF` (Fourier exact; CP controlled approximation) | No (fixed $M_S$ only) | No unless correlator is spin-invariant on a spin-adapted base |
| Shared trunk / multi-head (`SharedBackboneStates`) | Yes | Yes | Yes | Yes |
| Multi-GPU sample/tuple parallelism & sharded `MinSR` | Yes | Yes | Yes | Yes |
| Versioned HDF5 checkpoints (`save_checkpoint`) | Yes | Yes | Yes | Yes |

## Mathematical Contracts

### Common-Measure Raw Action and Node Safety

Cross-state matrix elements and NES actions evaluate $B_{ia} = e^{-s_{ia}} (\hat{H}\psi_a)(x_i)$ directly via `nqs_torch.local_energy.apply_operator`. Hamiltonian bra-row connections are generated once per unique physical configuration $x_i$ and reused across all $K$ candidate columns without ever dividing by $\psi_a(x_i)$.

- Single-entry zeros $\Phi_{ia} = 0$ remain exact even when $\Phi(X)$ is invertible.
- Global determinant nodes $\Omega(X) = \det\Phi(X) = 0$ cannot be dropped in discrete Hilbert spaces. The default `NESMetropolis(mode="guided")` targets $u(X) = e^{-2 s_\Omega}|\Omega(X)|^2 + \varepsilon \prod_{i=1}^K r(x_i)$ using the normalized full-support guide $r(x)$ directly (`guide_anchor_mode="normalized_guide"`, default `H.space.constrained_proposal`), where $s_\Omega$ is the globally synchronized determinant log-anchor from a real nonzero witness tuple. On discrete ordered tuples with a valid finite nonzero witness ($A = |\Omega(X_*)|^2 \le \det S$), this keeps the exact guide mixture mass bounded dimension-freely by $\pi_g \le \varepsilon / (K! + \varepsilon)$ (and $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$ in `GuidedMixture` when every component has a finite nonzero witness), while preserving full support at global nodes. If the initial probe tuples (or component probes) are all nodal/singular across ranks, bounded independent probes (`anchor_probe_batches`, `anchor_probe_size`) drawn from the normalized full-support guide safely update unified column scales before evaluating determinants and freeze one consistent $u$ for both initial and proposed chain probabilities; exhausting the probe budget raises a coordinated `NumericalValueError` (`anchor_not_found`, which does not claim global subspace rank deficiency). Normal finite-witness calls skip probing with zero extra RNG draws or collectives. Gradients and metric use exact cofactor action $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia} \operatorname{cof}_{ia}(\Phi) B_{ia}$ without jitter or pseudoinverse and polynomial derivatives (`node_safe_det`).
- Pure determinant Born mode (`mode="born"`) is an explicit fast path valid only when the non-nodal support condition holds; singular $\Phi$ raises a coordinated `NumericalFailure` across all ranks rather than silently altering the objective.

If common scaling rounds a tuple row or column to zero, NES checks its log amplitudes and recovers finite entries in a new scale shared with the Hamiltonian action. The sampler restores the scale in the determinant probability and uses the original proposal draw. Training and frozen estimation use the same action convention, including the original semistochastic draws.

When an apparently singular tuple contains a finite pivot that underflowed, a pivot matching selects row and column scales in log space. The recovery preserves complex phases and raises `NumericalValueError` if the matched scales cannot retain the entries in FP64.

On an exceptional recovered tuple, guided NES can apply the measure normalization before forming an otherwise unrepresentable determinant product. The fallback preserves complex phases and differentiates signed minors at nodes.

Pass `log_scale` as a scalar, `[B, 1]` (physical rows), `[1, M]` (states), or `[B, M]` (both). Unambiguous one-dimensional inputs remain valid. Use an explicit axis when `B == M > 1`. A single-state amplitude method can declare `amplitude_supports_row_scale = True` to receive a vector directly. A signed-real model whose log phase encodes its sign can declare `real_amplitudes = True`; arbitrary complex phases are preserved.

### Route A: Sequential Overlap Penalty and Freezing

Given frozen lower states $\phi_0, \ldots, \phi_{k-1}$ and energy-unit penalty multipliers $\beta_j > 0$, `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k} \beta_j \frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure $q(x) = u(x)/Z_u$. With $f = \psi/\sqrt{u}$, $f_j = \phi_j/\sqrt{u}$, $h = (\hat{H}\psi)/\sqrt{u}$, $s_j = \langle f_j^* f \rangle_q$, $p_j = |s_j|^2/(N_j N)$, and complex $E_c = \langle f^* h \rangle_q / N$, the complex amplitude source is

$$v(x) = \frac{h(x) - E_c f(x)}{N} + \sum_j \beta_j \left[\frac{s_j f_j(x)}{N_j N} - \frac{p_j f(x)}{N}\right], \qquad g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q.$$

- `state.freeze(index=0)` creates an immutable `FrozenState` (`eval()` mode, `requires_grad=False`) with deep-copied, storage-disjoint parameters and buffers (including shared trunks, spin plans, and tensor-network leaves). Plain unfrozen or storage-sharing `nn.Module` references are rejected.
- `SubspaceProjectorPenalty` is an explicit, basis-invariant alternative using $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1} \Phi_{\mathrm{low}}^\dagger$; it validates the Gram rank of the reference set and is never silently swapped with `OverlapPenalty(mode="state_sum")`.
- `AdaptiveBetaSchedule` is an opt-in, checkpointable window schedule that never mutates $\beta$ on single-batch noise.
- **Autoregressive `Transformer` phase expressivity (`MLPPhase`)**: on sign-frustrated electronic Hamiltonians, the default 1-body additive `Transformer` phase cannot represent multi-site sign correlations and small phase initialization sits near a real-Hamiltonian stationary saddle. Pass the public full-configuration `MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi)` via `Transformer(..., phase_model=...)` together with `GuidedMixture(mode="auto")` (which selects exact `ar_mixture` sampling automatically). `init_output_weight_scale` sets the output linear layer weight std (`scale / sqrt(last_hidden)`), not the exact output phase std; inspect actual spread and circular dispersion $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$ with `phase_spread_diagnostics(phase_model, probe_x)` on an ED-independent probe batch. `MLPPhase` supports heterogeneous `local_dims`, empty batches, `vmap`/JVP/VJP, `Transformer` device consistency checks, `MemoryPolicy` forward workspace accounting, and semantic checkpoint identity (distinguishing activation, encoding, and initialization metadata beyond parameter shapes); attaching an arbitrary phase does not preserve total spin $S^2$.

### Route B: Natural Excited States (NES) and `sum` vs `mean` Ridge Scaling

- **FullSum (`ExactSum`)** enumerates only the physical basis $\mathcal{D}$ ($\mathcal{D}\times K$ amplitudes, never $\mathcal{D}^K$ tuples), forms $S = \Psi^\dagger \Psi$ and $H_{\mathrm{sub}} = \Psi^\dagger (H\Psi)$, and computes the exact joint subspace tangent $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ with $P_{\mathrm{sub}} v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ (never materializing a $\mathcal{D}\times\mathcal{D}$ projector).
- **Monte Carlo (`NESMetropolis`)** operates on explicit `[B, K, L]` `TupleBatch` objects (global sample unit is **tuples** $N$; each tuple evaluates $K$ physical configurations, for $NK$ total physical rows before deduplication). Per-head independent autoregressive sampling $\prod_i |\psi_i(x_i)|^2$ is *not* NES Born sampling and can miss support where $\det\Phi(X) \ne 0$. For autoregressive models, `NESMetropolis(mode="ar_mh")` requires `guide_strength > 0` and proposes replica rows from $r_{\mathrm{mix}}(x) = \sum_a \alpha_a p_a(x) + \alpha_g r(x)$ with exact Metropolis–Hastings correction. For molecular active-space Hamiltonians, combining `UniformExcitationRule` with a global `ConstrainedRule` component via `CompositeRule` improves proposal mixing over global uniform jumps alone.
- **`energy_reduction="sum"` vs `"mean"`**: `mean` scales loss, force $g$, and joint metric $G$ consistently by $1/K$. With an absolute ridge $\lambda I$, obtaining the exact same natural-gradient direction $(G + \lambda I)^{-1} g$ requires scaling the ridge as $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}} / K$; keeping the same absolute $\lambda$ produces a different regularized step.

### Natural-Gradient Solvers and Memory Lifecycle (`SR`, `MinSR`, `MatrixFreeSR`)

`ExcitedVMC` passes explicit `(force, tangent, target)` payloads to `solve_natural_gradient`, reusing `QGT.from_design(X, parallel=parallel, complex_rows=False)` and `MinSR.solve_target(qgt, y, euclidean=True)` with $X^\top X = G$ and $X^\top y = g$:

- **Dense `SR`**: materializes local realified $X$ (`[R_local, P]`) and a dense $P \times P$ Gram matrix ($\sim 24 P^2$ bytes plus $X$ construction peak).
- **`MinSR`** normally constructs the local realified design. Under a tighter budget, replicated Cholesky can build the Born NES Gram one parameter block at a time when the states have disjoint parameters. Smaller budgets split those blocks across parameter tensors. If a CG-capable solver needs less workspace, it can apply the dual system through tangent products with no full design or Gram. `gram_storage="sharded"` distributes an explicit Gram across ranks when that layout fits.
- **`MatrixFreeSR`**: computes $G v$ purely through `tangent.matvec(v)` (JVP/VJP) and **never calls `tangent.design_matrix()`**.
- **`MultiState.prepare_memory_plan` / `plan_memory`**: splits rank-local collective-free stage-peak budgeting (resident storage, frozen references, transaction snapshot, objective buffers, design-matrix construction peak, and optimizer state) from cross-rank collective budget reduction, preventing single-rank budget mismatches from deadlocking other ranks. `MemoryPolicy` budgets plannable live backing storage; CUDA allocator reservation is reported separately (`peak_gpu_bytes` vs `peak_gpu_reserved_bytes`).
- A numeric `chunk_size` caps each forward batch. With `chunk_size="auto"` and `MemoryPolicy()`, the planner sizes CUDA neighbor batches independently of the sampler and derivatives. For frozen molecular `action_method="semistochastic"`, the GPU draws weak connections using an integer CDF, applies the probability of each draw in the row sum, and evaluates each distinct packed target once per budgeted window. Every occurrence of a sampled row still receives its own draws. Inspect `neighbor_chunk_size` and `neighbor_workspace_bytes` in `memory_report()`.
- For eligible packed multi-state rows, the weak proposal combines coefficient magnitudes with an estimate from site occupations. The estimate uses the whole input batch. If the candidate buffer is too small for that batch, the sampler slices the candidates and reuses the same random draws. If even one weighted row cannot fit, it falls back to coefficient magnitudes. Both paths correct for the actual proposal probability.
- For reproducible packed semistochastic action, keep the software version, device, input order, chunk size and generator state fixed. The GPU draws integer levels before splitting an event window. Each level pair occupies 16 bytes per row and weak draw. If the draw buffer would exceed one eighth of the event workspace, the sampler can shorten the draw batch. Changing that batch or switching proposal distributions can change the trajectory.

For deterministic GPU models, set `family.cuda_graph_safe = True` on a `StateCollection` before constructing the state. This allows the Born Metropolis sampler to replay the fixed-size amplitude forward on NVIDIA GPUs when memory permits. The contract covers all heads. Use only capture-safe tensor operations and registered parameters or buffers, with no random draws, side effects or changing Python state. In-place updates and new scales are read on every step. Sampling, acceptance and optimizer updates stay outside the graph. Leave the flag off for other models. The memory plan includes `sampler_graph_bytes`.

Explicit MinSR checks the returned direction in the parameter equation. Blocked Cholesky estimates the residual first. An anomalous direction, poor resolution of the shift or an unreliable estimate triggers an extra tangent product. Set `MinSR(verify_blocked_residual=True)` to check every blocked solve. Inspect `estimated_primal_residual`, `independently_recomputed_residual`, `residual_check_reason` and `diag_shift` in `step.diagnostics`. The second field is `None` when no extra product ran. A nonfinite residual or one above `min(tolerance, 1e-6)` fails the solve without increasing the shift.

### Atomic Steps, Retries, and Failure Coordination

- **`atomic_step=True` (default, including when `max_retries=0`)**: every `ExcitedVMC.step()` takes a coordinated transaction snapshot of parameters, buffers, gradients, optimizer state, sampler state, sampler/estimator/CPU/CUDA RNGs, beta schedule, and driver history. Any failure during objective evaluation, natural-gradient solve, `optimizer.step()`, or post-update finite validation rolls back **all ranks** to the committed pre-step state before retrying or raising.
- **Failure classification & peak-forward coordination**: only `NumericalFailure` (non-finite objective/force/direction/post-update state, non-finite peak forward probe, singular pure-Born $\Phi$, solver failure) enters bounded retries up to `max_retries` (advancing both `sampler_rng` and `estimator_rng` deterministically per attempt, and restoring original pre-step RNGs if all retries exhaust). All cross-rank peak-scale reductions (`_global_col_peaks`, `_global_peak_log_abs`, `_column_log_scales`, sampler peak probes) execute rank-local forward/finiteness checks inside `before_collective` before entering `parallel.max_`, ensuring single-rank failures or empty/uneven ranks exit cleanly without collective deadlock. `MemoryError`, `torch.OutOfMemoryError`, and ordinary Python/optimizer exceptions roll back immediately without retrying.
- **Rollback failure & callbacks**: if rollback itself fails, the driver is marked `uncontinuable=True` and refuses further `step()` or `save_checkpoint()` calls (restart from the last valid persisted checkpoint). Callbacks in `run()` execute strictly post-commit so a callback exception never replays a committed step. `atomic_step=False` is an explicit non-transactional opt-in (forbidden with `max_retries > 0` and never auto-enabled on OOM).
- **Optimizer contract**: `atomic_step=True` requires standard `state_dict()` / `load_state_dict()` support (validated before any update; custom optimizers with unserialized external side effects are out of scope).

### Independent Subspace Evaluation, Statistical Error Bars, and Distributed Blocking

Final energies, gaps, overlaps, residuals, spin diagnostics, and transition matrix elements are evaluated on frozen states via `estimate_subspace(H, states=..., sampling=...)`:

- Computes globally reduced $\widetilde{S}_{ab}$, $\widetilde{H}_{ab}$, and $\widetilde{O}_{ab}$ under one common measure and column balancing so the unknown scale $Z_u$ cancels identically.
- Solves the generalized Hermitian eigenproblem by whitening. The rank test uses unit-norm column coordinates, and the returned coefficients satisfy $C^\dagger \widetilde{S} C = I$ in the supplied coordinates. The result retains the original Gram spectrum and anti-Hermitian norms, effective rank, and sampling diagnostics. The block jackknife sums the retained blocks directly so weak directions survive when a dominant block is omitted.
- Retains non-Hermitian NES direct matrix eigenvalues of $\widetilde{S}^{-1}\widetilde{H}$ as complex diagnostics without silent `.real` truncation.
- **Strict jackknife error-bar contract**:
  - Leave-one-block-out jackknife uses composable global block sufficient statistics $S_b, H_b$ ($O(n_{\mathrm{blocks}} K^2)$ communication, supporting multi-rank and empty/uneven ranks identically to single-rank evaluation).
  - Every replica must preserve the reported target rank; if **any** replica drops rank or fails, `energy_errors` and `gap_errors` return `None` with explicit `sampling_diagnostics["statistical_status"]` (`"rank_unstable"` / `"invalid_blocks"` / `"insufficient_samples"` / `"unavailable_metadata"` / `"disabled"`) along with `requested_rank`, `full_rank`, `min_replica_rank`, `n_blocks_used`, `invalid_blocks`, and `invalid_reasons`. Failed replicas are never silently dropped or truncated to `min_len`.
  - Equal-length chains use chain-group blocking; a single chain requires contiguous `time_ids`; coalesced batches (`counts is not None`) or unequal chains report `energy_errors=None` rather than fabricating correlated SEs.
  - Reports quadrature-weight ESS, per-state importance ESS, and the autocorrelation time of the local trace separately. With chain-group jackknife, `state_chain_importance_ess` measures how many chains effectively carry each input state’s norm, including when a replica loses rank. Use `statistical_status="valid"` as a block-structure check and compare the error bars with the chosen accuracy target.
  - **Shift-invariant degeneracy clustering & degenerate certification**: `degenerate_clusters` uses an absolute energy-gap threshold `degeneracy_gap_tol` (default `1e-5` in Hamiltonian energy units, invariant to constant energy shifts such as nuclear repulsion / `ecore`), recorded as `degeneracy_clustering_basis="point_estimate_absolute_gap"`. Statistical interval overlap between adjacent roots is reported separately in `mc_unresolved_adjacent_pairs` rather than merged into physical degeneracy labels. While per-root Bonferroni jackknife intervals apply to well-separated non-degenerate roots, exact or unresolved degenerate clusters require matrix-level simultaneous confidence bounds propagated from common-measure chain-block sufficient statistics $(S_b, H_b - E_c S_b)$ without adding ridge to physical $S$ or dropping roots.

Use `state.initialize_chains(tuples)` for one complete tuple `[K,L]` or local starts `[C,K,L]`. For a bank `[N,K,L]`, pass `weights=probabilities` to draw whole tuples. The first draw still runs cold warmup. Independent importance sampling has no persistent chains. With fixed electron count, `mode="born"` without an explicit rule mixes the uniform singles/doubles pool (including a null) and a single hop equally, in addition to global jumps at `guide_jump_prob`. Other spaces retain sector proposals. Specify `ConstrainedRule()` to replay the previous default.

`NESMetropolis(n_rethermalize=2)` discards two sweeps on a persistent chain after evaluating the current model. Each sweep attempts `K * sweep_size` single-row moves per chain. Cold chains use `n_discard`, and the default `n_rethermalize=0` preserves the existing sampling sequence. `ExcitedVMC` includes the discarded and retained sweeps in the same step transaction. Restart with the same sampler settings, or import model weights and start fresh chains when the protocol changes.

For a one-time warmup at a stage boundary, set `warmup_sweeps` in that stage. Add `warmup_seed` to run it on a separate random stream, or call `state.warmup_chains(n_sweeps, seed=seed)` directly. This advances the walkers while preserving both training RNG states. Omit the seed to consume the normal sampler stream. Use a distinct seed per intervention and avoid reusing training seeds. Repeated calls with the same seed restart the same stream on each rank. A warmup changes the initial positions for the next draw and cannot establish equilibrium by itself.

`UniformExcitationRule(include_doubles=False)` draws uniformly over every single excitation and one null move. The SA-NNBF example calls this proposal `"uniform_single"`. The `"single"` rule chooses a spin channel first, so channels with different numbers of available moves give different per-move probabilities. The default `UniformExcitationRule()` also includes doubles. Include the proposal in your checkpoint fingerprint.

For spatial orbitals in the `[empty, up, down, double]` order, `SpinExchangeRule()` swaps a uniformly chosen up-only site with a uniformly chosen down-only site. It stays put if either is absent. This can reduce spin autocorrelation while slowing charge mixing. Combine it with charge-changing moves, for example `"proposal_rules": ["uniform", "single", "spin_exchange"]` in the SA-NNBF example. Check spin and charge observables separately.

`NESMetropolis(replica_order="random")` randomly selects one row per walker at each attempt. The default `"cyclic"` visits rows in order. `NES(coalesce_tuples=True)` evaluates identical unweighted Born tuples once using their occurrence counts and retains the original chain observations. For semistochastic action, repeated occurrences share one estimate. Both settings are recorded in checkpoints.

Check `engine.step(diagnostics=True).diagnostics` for `n_distinct_physical_rows_local` and `n_distinct_unordered_tuples_local`. The latter counts permutations of the same rows once, since they give the same determinant score. Both counts exclude observations with zero weight or count. They show how much of a batch repeats on this rank. Ranks can overlap, so their counts cannot be added to estimate global coverage or effective sample size. Use `batch.local_support_counts()` on saved tuples, or `diagnostics=False` to skip the extra sorting during training.

For the same step, inspect `record.sampling`. An accepted null proposal leaves the configuration unchanged. `row_changes_local` counts accepted moves that changed a row, and `chains_moved_local` counts chains that moved at least once. Both cover discarded and retained sweeps. A chain that returns to its start still counts. For MCMC, `chains_changed_local` counts chains whose final ordered tuple differs from the start, and `replica_slots_changed_local` counts individual rows that differ at the same positions. The comparison starts after initialization and any node retries and ends after the last sweep, including chains omitted from a partial final batch. Compare these numbers with `row_proposals_local` and `active_chains_local`. Check independent initial conditions too. A large number of distinct rows alone gives no guarantee of equilibrium.

For a discrete Hamiltonian, `HamiltonianRule(H)` proposes an off-diagonal neighbor with probability proportional to the magnitude of its matrix element. It supplies the reverse-proposal correction to Metropolis. A disconnected Hamiltonian graph needs another proposal to move between components. For example, a fermionic space can use `CompositeRule((UniformExcitationRule(), HamiltonianRule(H)))`. Both rules are available from `nqs_torch.sampler.rules`. In the SA-NNBF example, `"hamiltonian"` selects this rule in `proposal_rules`.

If chains repeatedly visit a few configurations, a fixed table can propose a replacement row. Use distinct legal `int64[N, L]` configurations on the sampling device as `rows` and a nonnegative vector `weights` of length N with positive sum.

```python
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler.rules import IndependentRule

rule = IndependentRule(H.space, rows, weights, table_probability=0.5)
sampler = NESMetropolis(mode="born", rule=rule, guide_jump_prob=0)
```

Each attempt draws from the table with probability `p` and from `H.space.constrained_proposal` otherwise. Keeping `0 < p < 1` gives full sector support. The Hastings ratio uses both terms of the mixture in each direction. The target remains the joint Born law. Preserve all observations and their multiplicities. Independent proposals can be rejected, so retained samples can still be correlated.

With `local` and `jump` defined as proposal rules, `NESMetropolis(mode="born", rule=(local, jump), guide_jump_prob=0)` makes K local attempts followed by K jump attempts per tuple in each sweep. Each attempt has its own Hastings correction. The sampler keeps one tuple per chain at the end. Set `guide_jump_prob=0` for this exact sequence, since a positive value can substitute a guide proposal at any attempt. Include the rule order and frozen table hashes in the restart fingerprint.

Use `IndependentRule.from_model(H.space, rows, model, chunk_size=4096)` to freeze the proposal from log amplitudes. A single column gives weights proportional to $|\psi|^2$. For multiple columns, the diagonal of the projector onto their span gives the one-row Born marginal after normalization on the table. The columns must be independent there. Later model updates leave the table unchanged.

The sampler assigns each positive entry at least one of $2^{52}$ integer levels. Both the draw and the Hastings correction use the resulting interval widths. This keeps rare rows reachable even when a single FP32 uniform would skip their intervals. `rule.fingerprint()` includes the rows, integer intervals, mixture probability and retry policy. For exact replay of an earlier floating-point table checkpoint, use its original software version. Changing the sampler changes the RNG sequence.

For independent physical Ritz evaluation, [the molecular example](../tools/nes_sa_nnbf.py) estimates component masses in an amplitude-only pilot and uses inverse masses as the `component_weights` of a fresh `GuidedMixture`. When training walkers are available, the example uses their configurations to initialize separate pilot and production chains. Each chain is reheated with an independent RNG under its own frozen measure before contributing draws. Supply `fixed_component_log_scales` to keep the scales fixed through Metropolis burn-in and production for the same frozen states. `ritz_importance_ess` and `ritz_max_importance_weight` measure draw-level weight concentration for each Ritz root. `ritz_time_halves` compares roots and projected matrices across chronological halves using the same operator action. Coverage and drift are separate from the jackknife standard errors.

Check motion as well as weight concentration. In `result.sampling_diagnostics`, `n_distinct_physical_rows_local` counts distinct configurations with positive weight on this rank. With chain IDs, `n_static_chains_local` counts chains that retained only one distinct configuration among `n_chains_with_multiple_draws_local` chains with at least two positive-weight draws. Importance ESS can be high even when many walkers never move. Compare time halves and independent starts before trusting the errors.

The molecular example keeps every failed check in `evaluation_issues`. It reports `underresolved_mixing` when all chains with repeated positive-weight draws are static. Chain counts are global and distinct configuration counts stay local. Invalid jackknife blocks or missing or nonfinite errors give `underresolved_statistics` with details in `ritz_statistics_issues`. Exact enumeration has its own `exact_sum` status. A `resolved` estimate passed these checks, rank, coverage and drift checks. Compare each energy to its reference separately.

In the molecular example set `"proposal_rules": ["uniform_single"]` inside `"evaluation"` to try single excitations for evaluation alone. By default evaluation uses the top-level rules without the optional recovery table. Changing the proposal preserves the target density. Check that the combined moves can reach the entire required sector.

If physical chains rarely move, add this field inside `evaluation` alongside `pilot_rows`. Keep `guide_jump_prob` below one.

```json
{"independent_proposal": {"max_rows": 200000, "max_centers": 16, "rule_probability": 0.5, "table_probability": 0.5}}
```

Each rank keeps its pilot and final training rows and adds Hamiltonian neighbors of the most frequent `max_centers` rows. Zero skips expansion and omitting the limit expands every row. Exceeding `max_rows` stops construction. The table uses `sampler.fixed_log_measure(space, model, rows)`, the same unnormalized log density as the production Metropolis chain, including the guide. After any guide jump decision, `rule_probability` selects the independent transition. Within that transition `table_probability` selects the table over a full-sector proposal. The Hastings ratio accounts for both sources.

Keep the same frozen model, component scales, weights and guide instance between table construction and the end of evaluation. Rebuild the sampler if the target changes. Custom guides must keep their probability law fixed throughout.

`missing_mass_lower_bound_local` bounds the probability of rows absent from this rank's production draws. It compares the total mass of distinct observed rows with that of the frozen table. A positive value quantifies missed weight. A zero value leaves mixing and energy accuracy open. Check time-half drift and root errors separately.

The example shares one optional `supplement_rows` budget between pilot and production. If any pilot component falls below `min_pilot_ess`, a positive first fit can guide a fresh pilot when the budget can meet the threshold. Only the fresh pilot determines the final weights. If the fit is unavailable or the budget is too small, the example extends the original pilot under its unchanged measure. Compare `pilot_rows` (total draws) with `pilot_fit_rows` (draws used in the final fit). Insufficient coverage stops the evaluation before any Hamiltonian action.

Inspect each root’s uncertainty in `result.energy_errors` and the uncertainty of the sum in `result.energy_sum_error`. The latter includes the correlations between roots. The example logs it as `ritz_sum_se_eh`. A valid jackknife retains `result.jackknife_energies[block, root]`. Exact enumeration, missing block information and failed jackknives return `None` for these jackknife quantities.

With `execution="auto"`, exact evaluation can reuse wavefunction and operator values for repeated physical configurations with the same frozen measure. Each observation keeps its own weight, chain and time in the statistics. Full-rank jackknife replicas share a batched eigensolve. A failed rank check triggers individual solves so that losing a root remains visible.

Check `result.sampling_diagnostics["ritz_max_jackknife_variance_share"]` for each root. A value of 0.8 means one block accounts for 80% of the sum of squared deviations of the leave-one-block-out energies from their mean. Inspect the corresponding chain or time segment even if importance ESS is high. Keep all observations. The share is undefined (`None`) for a constant root. Without valid replicas the whole field is `None`.

To compare nearby frozen models on a common physical sample, keep the original `MeasureBatch.log_measure`, chain IDs, time IDs and block partition fixed. Check the coverage and drift of **each** model. For models with full rank and matching blocks, subtract the two arrays of leave-one-block-out energies before computing an error bar.

```python
a = estimate_subspace(H, states=before, sampling=batch)
b = estimate_subspace(H, states=after, sampling=batch)
if a.jackknife_energies is not None and b.jackknife_energies is not None:
    delta = (b.jackknife_energies - a.jackknife_energies).sum(dim=1)
    se = delta.std(unbiased=False) * (len(delta) - 1) ** 0.5
    print((b.energies - a.energies).sum().item(), se.item())
```

This error bar describes the shared measurement. Compare separate training seeds to assess variability across runs.

For the determinant Born measurement, call `estimate_nes_matrix(H, states=..., sampling=NESMetropolis(mode="born"))` on a frozen parameter snapshot and a fresh seed. It streams the mean of `solve(Phi, H_Phi)` over blocks and retains the complex eigenvalues and block matrices. The final eigensolve uses a bounded binary scale for extreme block values and reports a numerical error if that scale cannot preserve the matrix range. Per-root block errors describe real-part ordering and can exchange labels near degeneracy. `estimate_subspace` supplies the separate physical Gram, Ritz, and spin check. Born training requires the determinant support to contain all nonzero first-order contributions. A moving node can contribute to the force and metric even when the Born energy is well defined. Use guided sampling in this case.

To check Born chain initialization, freeze the model and compare chains started from the previous walkers with chains started independently in the same sector. On a raw determinant Born batch of $B$ draws, let $d$ be the range of `batch.log_measure`, $K$ the number of states and $D$ the physical sector dimension. Under stationary marginal sampling, the probability of a range at least this large is at most $\min(1,B\binom{D}{K}e^{-d})$. Row permutations have equal determinant magnitude, so there are at most $\binom{D}{K}$ unordered tuples with nonzero probability. This bound also holds for correlated walkers. A small bound flags a transient batch. A bound of one leaves the question open. Use a single frozen model, its exact determinant Born target and the raw draw count, including repetitions.

### Checking individual Born rows

Freeze the model that produced the observations. A moving walker can spend many steps in a region with very little Born probability. Count visits to such rows before using the batch for a convergence assessment.

```python
import math
from nqs_torch.sampler import born_log_marginal_bound

log_upper = born_log_marginal_bound(model, batch.configurations)
rare = log_upper <= math.log(1e-3) - math.log(H.space.index.dimension)
print(rare.sum().item(), rare.numel())
```

Use raw ground-state configurations `[B,L]` or ordered determinant tuples `[B,K,L]`. The callable returns log amplitudes `[B]` or `[B,K]`. The result keeps every visit and has shape `[B]` or `[B,K]`. The function evaluates distinct rows in chunks of 4096 by default. It uses only the supplied rows on this rank and requires full column rank there.

With $K$ columns, the probability of one tuple slot is the corresponding diagonal of the projector onto the column space divided by $K$. Restricting the Gram sum to distinct observed rows gives an upper bound. For a fixed stationary Born law on $D$ rows, the expected fraction with probability at most $10^{-3}/D$ is at most $10^{-3}$, even for correlated observations. Use the actual sector dimension or a known upper bound. This check can miss slow mixing. Never discard flagged rows or use the criterion on guided draws. Recompute with the original weights when inspecting an earlier batch.

## Spin-Adapted Multi-Orbital-Set Models (`n_orbital_sets`)

`SpinAdaptedNNBF` accepts `n_orbital_sets=D` (default `1`, preserving API, parameter/checkpoint layout, and forward behavior; commit `197a218` fixed pre-existing 2×2 cofactor transpose and negative-exponent `ldexp` backward bugs). All $D$ spatial orbital sets share the fixed spin expansion (`R_spin` terms) and sum over $(d, r)$ with log-stabilized signs, complex phases, cancellations, and exact determinant polynomial derivatives at nodes. $D_{\mathrm{orb}}$, $R_{\mathrm{spin}}$, and $K$ are independent parameters.

Real FP64 inference can batch orbital sets on NVIDIA V100 and RTX 4090 D when the determinant workspace fits the configured budget. The row planner accounts for live gathered orbitals and core-column expansion, and selects a smaller row tile when it cuts determinant calls while keeping the number of backbone evaluations. The same Ansatz and sampler receive this optimization through automatic dispatch.

Fixed $M_S$ does not imply pure total spin $S$: ordinary `Transformer` or spin-dependent neural correlators mix spin sectors, while exact Fourier `SpinAdaptedNNBF` constructs exact $S^2$ eigenstates ($r_S = \|(\hat{S}^2 - S(S+1))\psi\|/\|\psi\| \approx 0$).

Use `spin_tree=Couple(Spin(left), Spin(right), two_s)` to select the fixed spin function explicitly. For one or two symmetric leaves, `decomposition="real_interpolation"` constructs real product factors with bounded interpolation nodes and verifies their weighted FP64 reconstruction. Pure-spin results also support complex spatial orbitals. Fourier remains the default and supports general trees. The real representation is an independent implementation of the interpolation described in the [SA-NNBF paper](https://arxiv.org/abs/2611.22735v1).

## Molecular validation and staged training

Run the frozen-integral molecular H₄ example (`SpinAdaptedNNBF`, $D=2$, PySCF FCI reference, $\langle S^2\rangle$, transition dipole, and staged checkpoint save/resume across stage boundaries):

```bash
python tools/validation/molecular_excited_states.py --two-s 0 --n-roots 2
python tools/validation/molecular_excited_states.py --two-s 2 --n-roots 2
python tools/validation/molecular_excited_states.py --mc --n-steps 40 --stop-at 20 --output h4_stage.chk
python tools/validation/molecular_excited_states.py --mc --n-steps 40 --resume h4_stage.chk --output h4_final.chk
```

The [frozen-integral NES example](../tools/nes_sa_nnbf.py) trains either sampler from a JSON config and evaluates Born matrix and physical Ritz energies with independent random streams. Supply an NPZ with `h1e`, `g2e`, and scalar `ecore` in the electron convention. The input manifest records its SHA-256, the electron sector, spin tree, and model dimensions. The run config fixes the seeds, stages, action, sampler, solver and evaluation counts. Tuple and physical-row counts are separate. Select the proposal mixture with `proposal_rules` (`single`, `uniform_single`, `spin_exchange`, `uniform`, `global`, `hamiltonian`) and `proposal_probabilities`. The log records the initial trainable parameter hash for paired runs.

For the PyNQS SA-NNBF comparison, set `"backbone": "spatial_mlp"` in the manifest's `ansatz` object. Each head maps electron or hole occupations through `2 * (n - 1)`, a real SiLU MLP and a linear output for all spatial orbital sets. The example initializes the FP64 linear layers on CPU using `seed + root` before moving each head to its device. Match the representation, spin tree, hidden widths, orbital sets and initial weights when comparing codes. Each fixed spin function can differ by an overall phase. Existing manifests without `backbone` select the embedding model.

Use `--monitor-updates` to compare parameter hashes at checkpoint boundaries and record two L2 norms per step. You can also call `engine.step(monitor_update=True)` with the default atomic updates. In the returned `diagnostics`, `direction_norm` measures the direction before optimizer hooks and `displacement_norm` measures the actual change in trainable parameters. For example, AdamW momentum can keep moving the parameters after a large MinSR direction subsides. Monitoring reuses the rollback snapshot and adds reductions only when enabled.

A `no_parameter_progress` event means the parameters match bit for bit at both ends of the recorded interval. Training continues, and independent Ritz evaluation can distinguish stagnation from convergence.

Set `max_sgd_displacement` in the example configuration to opt into `nqs_torch.optimizer.BoundedSGD`. It limits the global L2 norm of the learning-rate-weighted SGD proposal after the natural-gradient solve, retaining the direction. The SGD group state checkpoints the bound and clip counter. The logged norms describe the proposal before and after scaling, prior to parameter rounding.

For a longer run, merge these fields into the JSON config for `tools/nes_sa_nnbf.py`. The example uses 256 tuples per update and decays the learning rate geometrically after step 3,000. Checkpoints include both AdamW moments.

```json
{
  "adamw": {"betas": [0.9, 0.999], "eps": 2e-8, "weight_decay": 0.01},
  "coalesce_tuples": true,
  "stages": [
    {"until": 3000, "n_tuples": 256, "diag_shift": 0.001, "learning_rate": 0.001},
    {"until": 4000, "n_tuples": 256, "diag_shift": 0.001, "learning_rate": 0.001, "final_learning_rate": 0.0001}
  ]
}
```

The `eps=2e-8` setting is specific to a comparison where every MinSR direction is twice the reference direction. Starting from zero moments, scaling `eps` by the same factor preserves the AdamW update if all other settings match.

To increase the number of trajectories at a fixed number of retained sweeps, increase the per-rank `sampler.n_chains` and the global `n_tuples` together. On one GPU, 64 chains with 256 tuples and 256 chains with 1,024 tuples each retain four observations per chain. Increasing only `n_tuples` lengthens the same trajectories. If the chains are stuck, check mixing first.

Each stage may override `n_chains`, `sweep_size`, `n_rethermalize` and `action_method`. Omitted fields use the top-level sampler and action settings, even after a restart. When changing `n_chains`, the example cycles through each rank's current tuples to fill a larger population or keeps the first tuples when shrinking it. Copies share an initial state. Use `warmup_sweeps` for a one-time burn at the stage boundary and check subsequent mixing. On resume within a stage the saved population is restored directly.

In Born training, add the same `independent_proposal` field to a stage after the first to freeze a row proposal from the preceding walkers on all ranks. Training uses the determinant row marginal from `IndependentRule.from_model`. The optimizer, RNG and walkers continue through the boundary. Keep `proposal-<step>.chk` beside `state.chk` for restarts within that stage. Resume rebuilds the table from the boundary and checks its hash. Stages without this field return to the run's original rule. Training and physical evaluation opt in separately.

Repeat the field on successive stages to rebuild the table at each boundary. A table fixed through a long stage can gradually lose overlap with the evolving wavefunction. Check the number of distinct unordered tuples and the independent evaluation alongside chain motion.

The stage log compares `source_distinct_rows` in the archived walkers with `table_iid_expected_rows` at the same `source_tuples` count. You can also call `rule.expected_distinct_rows(n_tuples)` on a rule built by `from_model`. With row inclusion probabilities $l_i$ on the table, the expectation for $n$ independent tuples is $\sum_i[1-(1-l_i)^n]$. A concentrated wavefunction can yield few distinct rows even in independent draws. The table excludes unknown tails, so agreement alone cannot certify equilibrium or energy accuracy.

When table draws often repeat a row already in the tuple, set `"retry_occupied": true` inside the training stage's `independent_proposal`. Born NES takes the first available row from up to four independent table draws. If all four collide, the row stays put. The sampler evaluates one candidate. The full-sector branch remains available. If the occupied table mass is $c$, each available table row gets a factor $1+c+c^2+c^3$. The Hastings ratio uses the occupied mass of each tuple in its own direction. The default is off. Retries cost extra lookups and can increase fluctuations even when more chains move. Check independent energy estimates before adopting them.

For example, to check noise from random weak terms, set `"action_method": "exact"` on the last stage and keep the sampling settings fixed. This sums all Hamiltonian connections for each sampled row. It removes weak-term noise but leaves Monte Carlo uncertainty in the tuples. For a separate check of chain mixing, use `"proposal_rules": ["uniform_single"]`, `"proposal_probabilities": [1.0]`, and set `guide_jump_prob` to zero in the Born sampler. Keep the action fixed for that comparison.

Use the same input manifest and run config when resuming a checkpoint from this example.

```bash
python tools/nes_sa_nnbf.py --config run.json --output results --device cpu
torchrun --standalone --nproc-per-node=2 tools/nes_sa_nnbf.py --config run.json --output multi --device cuda
```

Use `MinSR(memory_budget_bytes="auto")` with an explicit `MemoryPolicy` when MinSR's standalone cap cannot hold the design. The example saves after committed steps. Use `--stop-at` for a partial run and `--resume` with the same config, output directory and rank count.

For a new run, `initialize_from` loads weights by default. Born NES can also import trusted tuple coordinates. The current model recomputes their probabilities and the chains undergo burn-in. Optimizer and RNG state start fresh. Use `--resume` for a full restart.

```json
{
  "proposal_rules": ["uniform_single"],
  "initialize_from": {
    "path": "previous/state.chk",
    "sha256": "<SHA-256 of previous/state.chk>",
    "use_checkpoint_walkers": true,
    "independent_proposal": {
      "max_rows": 2000000,
      "table_probability": 0.5,
      "rule_probability": 0.5
    }
  }
}
```

Omit `independent_proposal` to import coordinates alone. When enabled, the table uses the source rows and their Hamiltonian neighbors. Construction stops above `max_rows` distinct rows. `rule_probability` selects the independent MH transition (default 1), with the remaining probability assigned to the top-level rules. Within that transition, `table_probability` controls the draw from the table. Keep the source checkpoint for reconstruction and hash verification on resume. Low proposal mass outside the table can trap walkers. Compare coverage from different starts at the same frozen weights.

To supply a fixed pilot set, add `"support": {"path": "rows.npy", "sha256": "<file digest>"}` inside `independent_proposal`. The path is relative to the configuration file. Save one NumPy array of distinct legal `int64[N,L]` rows without weights. With `use_checkpoint_walkers` off, the source checkpoint need only provide the model state. The example verifies both files and builds proposal probabilities from the source model. The sampler recomputes the target with the current model and retains access to the full sector. Keep both files unchanged for restart.

With `step(diagnostics=True)`, inspect `n_static_replica_slots_local` alongside `n_replica_slots_with_multiple_draws_local`. Each slot is one fixed position in a chain's ordered tuple. A chain can move while one position stays fixed. The counts use positive-weight observations and exclude chains observed only once. They describe motion on each rank and do not establish equilibrium.

## Checkpoints, Staged Schedules, Hardware Qualification, and Benchmark Scope

A v1 checkpoint containing NES chains remains readable through `load_model_state` for weight initialization. Initialize fresh chains and warm them up for v2 sampling; the two versions use different amplitude scaling contracts.

- `save_checkpoint` / `load_checkpoint` write atomic, versioned HDF5 payloads (`nqs-torch-excited` v2) containing model weights, semantic submodule identities (such as `MLPPhase`), parameter-sharing metadata, frozen reference fingerprints, optimizer state, solver/sampling/guide settings (`n_samples`, `anchor_probe_batches`, `anchor_probe_size`), transaction mode (`atomic_step`, `max_retries`), `AdaptiveBetaSchedule` state, `MeasureSamplerState` / `TupleSamplerState`, `iteration` / `next_iteration`, and per-rank CPU/CUDA/sampler/estimator RNG streams.
- **Staged `N / lr / diag_shift` resume & explicit chain warmup**: checkpoints save the actual applied configuration after `iteration` committed steps (`next_iteration == iteration`). Use `load_checkpoint_metadata(path)` to inspect the saved stage (`diag_shift`, `n_samples`) and construct a matching `MinSR` before calling strict `load_checkpoint(engine, path, fingerprint=...)`, which atomically validates memory budget for the restored `n_samples` before mutating any live state (leaving model, optimizer, RNG, and chains untouched on `MemoryError`). Update `MinSR` across stages with `dataclasses.replace`, and use `state.warmup_chains(n_sweeps)` (or explicit `state.reset(chains=True)`) when additional mixing is needed on persistent chains at stage transitions (mutating `n_discard` alone affects only cold-start chains).
- **Verified hardware**: CPU (local Slurm) and 1–2× owned NVIDIA RTX 4090 D (`float64`/`complex128`, CUDA 12.6, PyTorch 2.12.1+cu126). Portable SM70 (Volta V100) code paths are preserved, but Volta hardware qualification has not been executed in this release cycle.
- **Training vs evaluation provenance**: from-scratch MC training initializes weights independently without loading FullSum-trained checkpoints; any FullSum-pretrained frozen snapshot or warm-start experiment is labeled separately (`fullsum_pretrain_frozen_snapshot`).
- **Benchmark tags**: `unit_oracle` (exact small-space verification), `same_hamiltonian` (matched electronic Hamiltonian), `adapted_protocol` (reproducible local geometry/orbitals/hyperparameters where paper SI is missing), `short_prefix` (bounded qualification prefix), and `paper_protocol_pending` (missing arXiv:2611.22735v1 SI items are never guessed or labeled `paper_reproduction`). For Fe₂S₂ (`CAS(30e,20o)`, $2M_S=0$, `ECORE=0.0`), the public Li–Chan FCIDUMP provides a singlet DMRG ground-state reference (`-116.6056091 Eh`, excluding core offset) while multi-state $S_0$–$S_2$ paper reproduction remains `paper_protocol_pending`.
