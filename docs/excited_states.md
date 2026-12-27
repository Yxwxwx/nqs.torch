# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Example](../examples/nes_sa_nnbf.py)

`nqs.torch` provides an ansatz-agnostic excited-state layer for lattice and electronic-structure Hamiltonians, supporting three variational routes on one shared infrastructure.

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)** — sequential state-by-state deflation against immutable, storage-disjoint frozen lower states (`FrozenState`).
- **Route B (`NES`)** — joint Natural Excited States optimization minimizing $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$ (or mean-reduced $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$ with matched force and metric scaling).
- **Route C (`JointPenalty`)** trains all heads with normalized overlap penalties and optional spin control.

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

With automatic execution on Ada (SM89), `ExcitedVMC` keeps the original spatial value path outside sampling graphs while a PyTorch `Adam` or `AdamW` has empty state. Small gradients are especially sensitive to rounding when the second moment starts at zero. Restoring populated optimizer state also restores normal kernel selection. The optimizer settings and random draws are unchanged.

## Supported wavefunction families

`ExcitedVMC` preserves the single-state contract (`int64[B, L] -> logψ[B]`) across independent state lists (`StateCollection`) and multi-head shared trunks (`SharedBackboneStates`):

| Capability | Ordinary `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| Route A (`OverlapPenalty`) & Route B (`NES`) | Yes | Yes | Yes | Yes |
| Real & complex (`float64` / `complex128`) | Yes | Yes | Yes | Yes |
| Node-safe `amplitude(x, log_scale=...)` | Optional (required at nodes) | Yes | Finite log-softmax | Yes (when nodal factors implement `amplitude`) |
| Exact AR mixture proposal (`ar_mixture` / `ar_mh`) | No | No | Yes (with full-support guide) | Open-boundary MPS only (not `ProductWavefunction`) |
| Exact total spin $S^2$ conservation | Fixed $M_S$ only | `SpinAdaptedNNBF` | Fixed $M_S$ only | Only with spin-invariant correlator on spin-adapted base |
| Shared trunk (`SharedBackboneStates`), multi-GPU `MinSR`, & HDF5 checkpoints | Yes | Yes | Yes | Yes |

### Spin-adapted multi-orbital-set backflow (`n_orbital_sets`)

`SpinAdaptedNNBF` accepts `n_orbital_sets=D` (default `1`), combining $D$ spatial orbital sets with a shared Clebsch–Gordan spin expansion (`R_spin` terms) across an independent number of target roots $K$. All $(d, r)$ terms sum with log-stabilized signs, complex phases, and exact polynomial cofactor derivatives at nodes. Use `spin_tree=Couple(Spin(left), Spin(right), two_s)` to select a specific coupling tree: `decomposition="fourier"` (default) is exact on general trees, `"projected_cp"` fits a tolerance-controlled CP expansion, and `"real_interpolation"` constructs verified real product factors on one or two symmetric leaves ([SA-NNBF interpolation](https://arxiv.org/abs/2611.22735v1)). On V100 and RTX 4090 D, real `float64` inference automatically batches multiple orbital sets within the active memory budget.

## Objectives and mathematical contracts

### Multi-column raw operator action and node safety

Cross-state matrix elements and NES objectives evaluate $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$ directly via `nqs_torch.local_energy.apply_operator` (`exact`, `semistochastic`, `systematic`, or `direct`). Bra-row connections are shared across all $K$ columns without dividing by $\psi_a(x_i)$. Repeated centers can be evaluated once for exact action. Stochastic action keeps separate draws for each row.

- **Single-entry and global determinant nodes.** Individual zeros $\Phi_{ia} = 0$ require no special handling when $\Phi(X)$ is invertible. At global determinant nodes $\Omega(X) = \det\Phi(X) = 0$, guided `NES` evaluates exact cofactor actions $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ and polynomial derivatives (`node_safe_det`) with no diagonal jitter, sample dropping, or undefined pseudoinverses.
- **Extreme dynamic-range recovery.** `log_scale` accepts a scalar, `[B, 1]`, `[1, M]`, or `[B, M]` (single-state `amplitude` methods may set `amplitude_supports_row_scale = True`; signed-real models may set `real_amplitudes = True`). If a shared column shift causes a tuple row or pivot to underflow, `NES` performs log-domain pivot matching to recover finite entries while preserving complex phases, raising `NumericalValueError` if values exceed `float64` exponent range.

Set `MultiState(..., action_method="systematic", action_threshold=threshold, action_draws=draws)` or call `apply_operator(..., method="systematic")` to use randomly shifted equally spaced quantiles for the weak tail. Strong edges remain exact. Weak terms use their actual integer-grid probabilities. The draws within a row are correlated and can be sensitive to connection ordering. For a variance check, draw two independent actions with `apply_operator_pair`. A zero threshold uses exact action. On eligible packed CUDA rows a one-site frequency estimate guides the systematic grid. A cap on proposal mass reduces repeated evaluations of dominant kets. The proposal retains a component proportional to the Hamiltonian magnitude to cover rare occupations.

### Route A: Sequential deflation (`OverlapPenalty`, `SubspaceProjectorPenalty`)

Given frozen lower states $\phi_0, \ldots, \phi_{k-1}$ and energy-unit penalties $\beta_j > 0$ (each chosen larger than $E_{\text{target}} - E_j$), `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure $q(x) = u(x)/Z_u$. Writing $f = \psi/\sqrt{u}$, $f_j = \phi_j/\sqrt{u}$, $h = (\hat{H}\psi)/\sqrt{u}$, $s_j = \langle f_j^* f\rangle_q$, $p_j = |s_j|^2/(N_j N)$, and complex $E_c = \langle f^* h\rangle_q/N$, the gradient is $g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q$ with $v = (h - E_c f)/N + \sum_j \beta_j [s_j f_j/(N_j N) - p_j f/N]$.

- **Immutable freezing.** `state.freeze(index=0)` deep-copies parameters and buffers into a storage-disjoint `FrozenState` (`eval()`, `requires_grad=False`); unfrozen or storage-sharing references are rejected.
- **Projector penalty and $\beta$ scheduling.** `SubspaceProjectorPenalty` replaces the state sum with the basis-invariant projector $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$ after verifying reference Gram rank. `AdaptiveBetaSchedule` provides a checkpointable sliding-window $\beta$ rule.
- **Sign-frustrated autoregressive states (`MLPPhase`).** Pair `Transformer` with `MLPPhase(local_dims=space.dims, hidden_sizes=(16,), activation="tanh", init_output_weight_scale=math.pi)` and `GuidedMixture(mode="auto")`. Inspect initial phase dispersion $D_\phi = 1 - |\mathbb{E}_{q_0} e^{i\phi(x)}|^2$ on a probe batch via `phase_spread_diagnostics(phase_model, probe_x)`.

### Route B: Joint subspace optimization (`NES`)

Run the [weighted singlet example](../examples/weighted_nes.py) with PySCF for H₄ or O₂ CAS(8e,6o).

Pass `NES(root_weights=(1.5, 0.75, 0.75))` for three roots in ascending physical energy order. Weights must be finite and strictly positive. Increasing weights have no ordered variational guarantee. Omitted or all-one weights use the original trace algorithm. Exact, Born and guided evaluation preserve the measure and metric. Use guided sampling at movable determinant nodes.

To estimate the equal-weight trace from the physical rows in Born tuples, pass `NES(born_estimator="marginal")` with `NESMetropolis(mode="born")`. Each row has inclusion probability $f_x S^{-1} f_x^\dagger$ for the amplitude row $f_x$ and overlap $S$. The moment equation determines $S$ up to scale when no proper $d$-dimensional subspace contains $d$ rows of every tuple with positive weight ($0 < d < K$). If such a subspace exists, the estimator raises a numerical error even when every tuple is invertible. For example, a configuration present in every tuple can fix one row direction without fixing its scale relative to the others.

If the fit reports a saturated row span, increase the number of independent chains (`--chains` in the example) and check which physical rows recur across tuples. More weak-edge draws only refine the Hamiltonian action. If coverage remains insufficient, use the default `NES()` tuple estimator. For guided sampling, pair `NES()` with `NESMetropolis(mode="guided")`. The marginal estimator requires Born tuples.

Small state families use a whitened Newton iteration, and larger families use fixed-point iteration to bound workspace. The force and tangent use frozen inverse inclusion weights and the FullSum projector. This avoids inverting each random determinant for the residual. The fit can be biased in finite samples and fails explicitly on singular or unresolved batches. Inspect `marginal_iterations` and `marginal_residual`, then validate on independent chains. The default `"tuple"` path is unchanged.

Exact actions and a zero threshold are unchanged. With a positive systematic threshold, `NES(born_estimator="marginal", adaptive_draws=True)` spends more weak draws on rows with small amplitude. Each rank sorts the active physical rows by descending norm in the common column scales, before drawing edges. For mean budget D and u = floor(D/8), four equal groups receive D−4u, D−2u, D+u and D+5u draws. The middle remainder keeps D. Each row uses its own draw count in the importance weight. Fewer than four rows, D below eight or recovery of exceptional row gauges keep the uniform budget. This changes the draws and their covariance. The setting is checked on resume. Compare complete-step cost and variance before using it for a new workload. The example exposes it as `--adaptive-draws`.

[Run an equal-weight example](../examples/marginal_nes.py) on a Hubbard chain or supply molecular integrals. It trains all columns with MinSR and evaluates ordered Ritz roots on a separate measure. For independent real heads exposing affine derivative factors, MinSR can form the dual Gram matrix without storing a dense parameter Jacobian. The solver projects both axes across ranks and retains the cross-column terms from whitening.

When each rank’s local rows fit a single derivative batch, replicated Cholesky MinSR can reuse the affine factors from the force calculation for its next Gram construction. The planner reports this temporary allowance as `factor_workspace_bytes`. With insufficient space, deterministic algorithms enabled, or shared parameters, the force uses the usual autograd path.

The example holds the learning rate and MinSR shift fixed for a fraction of updates set by `--decay-start` (default 0.4). Then it decays the learning rate exponentially to `--final-lr-factor` times the initial rate and interpolates the shift geometrically from 0.01 to `--final-shift`. The default shift stays at 0.01. Use `--weak-at 100 0.005 512 --weak-at 201 0.002 1024` in a run of at least 201 updates to change the threshold and mean draws just before updates 100 and 201. The final budget also applies to the example’s independent Monte Carlo readout. Use `--sampling-seed` to vary the chains independently of model initialization. The example sets a 4 GiB model workspace cap on CUDA. The planner can reduce the tile size when memory is tight. Keep the cap fixed when comparing trajectories.

For non-unit weights, `objective_value` reports the weighted loss, `raw_trace` the unweighted sum and `root_energies` individual physical energies. The legacy `physical_energy` keeps the unweighted sum after reduction. With `energy_reduction="mean"`, both loss and `physical_energy` divide by K. To divide by total weight, normalize weights and use `"sum"`. Checkpoints require matching weights. A complex spectrum above tolerance, ill-conditioned basis or unresolved gap between differently weighted roots stops the update. Numerical checks alone cannot establish statistical resolution.

- **FullSum (`ExactSum`).** Evaluates $\mathcal{D}\times K$ physical amplitudes (never $\mathcal{D}^K$ tuples), forms $S = \Psi^\dagger\Psi$ and $H_{\mathrm{sub}} = \Psi^\dagger(H\Psi)$, and applies the orthogonal subspace projector $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ via $P_{\mathrm{sub}}v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ without constructing a $\mathcal{D}\times\mathcal{D}$ matrix.
- **Monte Carlo (`NESMetropolis`).** Samples `[B, K, L]` `TupleBatch` objects ($N$ global tuples = $NK$ physical rows before deduplication). Pass `NES(coalesce_tuples=True)` to evaluate repeated unweighted Born tuples once via integer multiplicities while preserving chain ordering.
- **`energy_reduction="sum"` vs `"mean"`.** `"mean"` scales loss, force $g$, and metric $G$ by $1/K$; matching the exact regularized natural-gradient direction $(G + \lambda I)^{-1}g$ requires $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$.

## Samplers, proposal mixtures, and chain diagnostics

An external sampler can supply `sample_tuples` for NES or `sample_measure` for physical rows. Match the keyword arguments and return the corresponding batch and carried state as in `NESMetropolis` or `GuidedMixture`. The memory planner counts a tuple as $K$ physical rows. For the marginal estimator each physical row contributes $K$ residuals. A fixed batch supplies its actual local count and keeps its full backing storage live. For a real Hamiltonian, declare `real_amplitudes = True` on each head only if its amplitudes are always real, including at nodes. Otherwise the planner reserves room for both real and imaginary residuals even when the parameters are real.

- **Physical mixture (`GuidedMixture`).** Samples single configurations `[B, L]` for Route A and `estimate_subspace`. With a normalized full-support guide $r(x)$ (default `H.space.constrained_proposal`) and finite component witnesses, guide mass satisfies $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$ independent of Hilbert dimension. Pass `component_weights` (e.g. inverse pilot masses) and `fixed_component_log_scales` to balance multi-root evaluation measures; `mode="auto"` selects exact `ar_mixture` when all components are normalized autoregressive decoders.
- **Tuple Metropolis (`NESMetropolis`).**
  - `mode="guided"` (default) samples $u(X) = e^{-2s_\Omega}|\det\Phi(X)|^2 + \varepsilon\prod_{i=1}^K r(x_i)$, guaranteeing $\pi_g \le \varepsilon/(K! + \varepsilon)$ whenever a nonzero determinant witness exists. If initial chains are all nodal across ranks, bounded full-support probes (`anchor_probe_batches`, `anchor_probe_size`) refresh column scales and freeze one consistent $u$, raising a coordinated `NumericalValueError("anchor_not_found: ...")` if exhausted (normal finite-witness steps incur zero extra RNG draws or collectives).
  - `mode="born"` is an explicit fast path for non-nodal determinant support (singular $\Phi$ raises a coordinated `NumericalFailure`). In fixed-electron spaces without an explicit rule, `"born"` mixes uniform singles/doubles and single hops equally alongside `guide_jump_prob`.
  - `mode="ar_mh"` (requires `guide_strength > 0`) proposes replica rows from the AR + guide mixture with exact Hastings corrections.
  - Set `n_rethermalize` for per-step persistent-chain sweeps, `replica_order="random"` (or `"cyclic"`), `state.initialize_chains(tuples, weights=...)` for warm starts, `state.warmup_chains(n_sweeps, seed=...)` for one-time stage-boundary mixing, and `family.cuda_graph_safe = True` on capture-safe `StateCollection` models to replay fixed-shape Born forward passes via CUDA Graphs.
  - With sufficient GPU workspace, real FP64 random-replica chains can replay entire proposals for a single retained sweep. Use `sweep_size=1`, `guide_jump_prob=0.0` and `UniformExcitationRule`, `SpinExchangeRule` or a mixture of those two. Check `record.sampling["trajectory_graph"]`. A proposal requiring amplitude rescaling restores the initial RNG state and repeats the batch with the regular range checks.
- **Proposal rules (`nqs_torch.sampler.rules`).** Combine `UniformExcitationRule(include_doubles=...)`, `SpinExchangeRule()`, `HamiltonianRule(H)`, and `ConstrainedRule()` via `CompositeRule(rules, probabilities)` (random per-attempt mixture) or an ordered tuple `(local_rule, jump_rule)` with `guide_jump_prob=0`. For concentrated states, `IndependentRule(space, rows, weights, table_probability=0.5)` or `IndependentRule.from_model(space, rows, model)` builds a $2^{52}$-level integer-CDF table mixed with full-sector jumps (`retry_occupied=True` retries up to four table draws to avoid within-tuple collisions; `rule.expected_distinct_rows(n_tuples)` estimates in-table coverage).
- **Step and Born support diagnostics.** `engine.step(diagnostics=True)` reports `n_distinct_physical_rows_local`, `n_distinct_unordered_tuples_local`, and `record.sampling` motion counters (`row_changes_local`, `chains_moved_local`, `chains_changed_local`, `n_static_replica_slots_local`). On frozen pure-Born batches, `born_log_marginal_bound(model, batch.configurations)` upper-bounds single-row marginal probabilities to flag transient walkers stuck in tiny-probability tails.

## Natural-gradient solvers, workspace planning, and atomic steps

On RTX 4090 D, replicated MinSR can retain separate real FP64 Gram matrices for independent state parameters in a marginal Born calculation. It eliminates one block by a Schur complement, including the full coupling from the transformed diagonal shift. Both absolute and relative shifts use the original metric. Poorly conditioned mixing, a failed pivot, or an excessive residual in the original system triggers a dense retry on all ranks. Deterministic mode keeps the dense path.

With `gram_storage="replicated"`, `solver="auto"` and `preconditioner="auto"`, MinSR can reuse the same force factors as Cholesky. For the independent blocks above it first tries Chebyshev semi-iteration with exact diagonal block solves. The normalized off-diagonal coupling must have maximum absolute row sum at most 0.2 and the iteration estimate must fit `max_steps`. Every rank checks the original shifted system against a relative residual limit of `min(1e-10, 0.1 * tolerance)`. If any rank declines, all ranks try Schur elimination. The default `solver="cholesky"` skips the iteration.

The optional `MinSR(solver="refine32")` uses the [same correction limits as VMC](vmc.md) on eligible replicated marginal systems. It forms a coupled FP32 preconditioner and applies the original FP64 blocks and transformed shift for each correction. Both the transformed and original equations must meet the stricter relative residual limit of `min(2e-14, 0.01 * tolerance)`. If any worker declines, all workers retry Schur elimination and can fall back to the dense FP64 solve.

You can supply a stateless object as `ExcitedVMC(preconditioner=...)` without subclassing a built-in solver. Implement `solve_tangent(*, force, tangent, target, parallel, memory_budget_bytes)`. Use the global real force and `tangent.matvec(v)` for a parameter-space solve. For a sample-space solve, `target` is the local Euclidean right-hand side if available. Return a `nqs_torch.optimizer.solver.SolveResult` with a flat FP64 direction on the force device, a finite relative residual and the iteration count. All ranks must enter the same collectives in order. The driver coordinates failures and rejects invalid results before the optimizer step. Use `checkpoint_metadata()` to identify any additional solver settings on resume.

To declare memory use, implement `tangent_workspace(sizes, rows, samples, ranks)`. The inputs give the real parameter counts per tensor, local design rows, local sampling units and world size. Return a pair of a mode and the extra workspace in bytes. Use `"dense"` for a materialized design, `"matrix_free"` for tangent products or `"bounded"` when the solver can switch to a smaller representation. The solver must respect the actual shared `memory_budget_bytes`, including construction buffers. No collectives are allowed in this local estimate.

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

## Train all heads with JointPenalty

The [three-site Hubbard example](../examples/joint_penalty.py) trains two singlets, prints the head energies and squared overlap before each update, and computes the final physical roots by an independent full sum.

```bash
torchrun --standalone --nproc-per-node=2 examples/joint_penalty.py --sampling common --sides one
```

Use the following objective with an `ExcitedVMC` driver and two heads. Each positive energy weight follows its output head even when the energy ordering changes. The spin term uses the complete $S^2$ operator in a spatial-orbital sector, including the fixed magnetization contribution.

```python
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.objective import AdaptiveAlpha, JointPenalty

objective = JointPenalty(
    energy_weights=(1.0, 0.5),
    alpha=AdaptiveAlpha(),
    beta=0.1,
    spin_operator=SpinSquaredOperator(H.space),
    sampling="common",
    sides="one",
)
```

Each pair contributes once, with the squared overlap of normalized states. With `sides="both"`, both heads differentiate this term. With `sides="one"`, the lower-index endpoint is detached for this pair. It still learns from its own energy, spin and earlier heads. Shared parameters can move all outputs. Use `diagnostics["energy_order"]` for the ordering of measured head energies and `estimate_subspace` to identify physical roots.

| Sampling policy | Meaning of `n_samples` and support |
| --- | --- |
| `ExactSum()` | All physical configurations, once each. Both sampling settings use the same exact expression. |
| `GuidedMixture(mode="metropolis", guide_strength=0)` with `sampling="common"` | One global budget for the sum of raw squared amplitudes. The sampler refreshes the density as parameters change. A positive guide strength adds full support with measure correction. |
| Same policy with `sampling="independent"` | One global budget per head under its Born density. The product of opposite overlap ratios may be negative at finite sample size. Values are reported without clipping. |

Independent chains can miss derivatives at moving nodes. When a probe finds a node, all ranks issue a warning and redraw the step from a common measure with guide strength 0.001. Check `diagnostics["node_fallback"]`. Probes cannot prove full support. For known nodes, choose a common positive guide and implement a differentiable `amplitude` method.

A scalar `alpha` applies to every pair. A matrix must be real, symmetric, nonnegative and zero on the diagonal. `AdaptiveAlpha()` smooths energies and local energy standard deviations at rate 0.05. For each pair it uses four times the largest of the absolute smoothed energy gap, the lower head's smoothed deviation and 0.001 in Hamiltonian units. Supplying `alpha_init` also smooths the penalty. For the fixed two-sided objective, `wheeler_lambda_c(energies, weights)` gives the critical uniform penalty, and `wheeler_weights_from_lambda_c(energies, lambda_c)` returns normalized weights.

Use `energy_mode="subspace"` with unit weights to replace the energy sum by the subspace trace. Set `mixing="ritz"` independently to accumulate a change of basis after differentiation and before the optimizer step. All mixing modes require a first-order optimizer. The stored basis is `objective.mixing_matrix`. It multiplies the raw amplitude matrix on the right.

The driver commits the step counter, running statistics and mixing matrix together. Keep `atomic_step=True` for rollback. Checkpoints include these fields. Custom `alpha` and `beta` schedules must be pure functions of the committed step. For checkpointing, implement `checkpoint_config()` returning their JSON-compatible settings and include the spin operator and all other training inputs in the checkpoint fingerprint.

### Finite-sample matrix conventions

For a common measure with weights $W$, the projected action $A=F^\dagger W H F$ can be non-Hermitian even for a Hermitian operator. The subspace force uses $A$ by default. Set `subspace_hermitian=True` with `energy_mode="subspace"` to use $(A+A^\dagger)/2$ in its normalization term. Both expressions agree in an exact sum.

With diagonal energies, `mixing="projected"` solves the unsymmetrized generalized eigenproblem. It sorts eigenvalues by real part and reports their imaginary parts, eigenvector condition number and residual. Real models reject a change of basis when the raw coefficient matrix has imaginary components above $10^{-8}$. With `complex_mixing="keep"`, rank zero warns, retains the current basis and broadcasts its decision. The optimizer still applies the original gradient. Count actual basis rotations via `mixing_applied` in the step diagnostics. `mixing_max_abs_imag` and `mixing_skip_reason` explain skipped rotations. Use `mixing="ritz"` for Hermitian orthonormalization. The two settings have distinct checkpoint identities.

For independent Born chains, the squared amplitude ratios measured on the first chain fix all relative norms in the subspace estimator. The estimated overlap and Hamiltonian are Hermitian averaged before the trace solve. With diagonal energies and `mixing="projected"`, each matrix entry instead uses the reverse chain's norm ratio and the bra chain's local energy, preserving the nonsymmetric estimator. Inspect `scaled_norm_ratios` for the ratios in the working column scales. Missing support, an unresolved overlap spectrum or complex eigenvectors incompatible with real states can invalidate an update. Use a common guided measure when support is uncertain.
