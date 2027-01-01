# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Example](../examples/nes_sa_nnbf.py) · [Kramers doublets](kramers.md)

`nqs.torch` provides an ansatz-agnostic excited-state framework for lattice and electronic-structure Hamiltonians, supporting three variational routes on one shared multi-state infrastructure:

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)** — sequential state-by-state deflation against storage-disjoint frozen lower states (`FrozenState`).
- **Route B (`NES` & **Marginal NES**)** — joint Natural Excited States optimization minimizing $\operatorname{Tr}(S^{-1}H)$; **`NES(born_estimator="marginal")`** is our recommended practical route for large molecular excited states, pairing single-row inclusion weights with `SpinAdaptedNNBF` or `SpinAdaptedTransformer` (`AutoregressiveBorn` / `DirectAR`).
- **Route C (`JointPenalty`)** — simultaneous multi-head optimization with pairwise normalized overlap penalties, `AdaptiveAlpha` scheduling, and optional total-spin penalties.

## Quick start

```bash
python examples/marginal_nes.py         # Recommended: Marginal NES on SA-NNBF (FCIDUMP optional)
python examples/ar_marginal_nes.py      # AR Marginal NES & DirectAR on SpinAdaptedTransformer
python examples/nes_sa_nnbf.py          # 2-root H₂ singlet NES vs FCI (requires pyscf)
python examples/weighted_nes.py         # 3-root ordered H₄ / O₂ singlet NES (requires pyscf)
python examples/joint_penalty.py        # 2-root Hubbard singlet JointPenalty (no extra deps)
```

### Born NES with MinSR and AdamW

Given a compiled `Hamiltonian` `H` and a `StateCollection` `family` of $K$ wavefunctions (see [examples/nes_sa_nnbf.py](../examples/nes_sa_nnbf.py)):

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.logging import ConsoleLogger
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import GuidedMixture, NESMetropolis
from nqs_torch.vqs import MultiState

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

# Resolve physical Ritz eigenvalues and <S²> on an independent physical sample:
audit = vmc.audit(
    sampling=GuidedMixture(n_chains=64),
    n_samples=4096,
    measure_spin=True,
    seed=99,
)
print(audit.values, audit.half_widths, audit.issues)
```

Training logs report the joint NES trace. Use the [independent audit](audit.md) to resolve physical roots and gaps, and [ModelSpaceRefinement](model_space_refinement.md) for optional refinement.

## Supported wavefunction families

`ExcitedVMC` preserves the single-state contract (`int64[B, L] -> logψ[B]`) across independent state lists (`StateCollection`) and multi-head shared trunks (`SharedBackboneStates`):

| Capability | Ordinary `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `SpinAdaptedTransformer` / `Transformer` / `RNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| Route A (`OverlapPenalty`), Route B (`NES` / `DirectAR`), & Route C (`JointPenalty`) | Yes | Yes | Yes | Yes |
| Real & complex (`float64` / `complex128`) | Yes | Yes | Yes | Yes |
| Node-safe `amplitude(x, log_scale=...)` | Optional (required at nodes) | Yes | Yes (`SpinAdaptedTransformer` / finite log-softmax) | Yes (when nodal factors implement `amplitude`) |
| Exact AR sampling (`AutoregressiveBorn`, `ar_mixture`, `ar_mh`) | No | No | Yes | Open-boundary MPS only (not `ProductWavefunction`) |
| Exact total spin $S^2$ conservation | Fixed $M_S$ only | `SpinAdaptedNNBF` | `SpinAdaptedTransformer` | Only with spin-invariant correlator on spin-adapted base |
| Shared trunk (`SharedBackboneStates`), multi-GPU `MinSR`, & HDF5 checkpoints | Yes | Yes | Yes | Yes |

### Spin-adapted multi-orbital-set backflow (`n_orbital_sets`)

`SpinAdaptedNNBF` shares the spin expansion across `n_orbital_sets` spatial orbital sets, independently of the number of roots $K$. [Real spin quadrature](models.md#real-spin-quadrature) supports every projection of the default tree. Run `python examples/marginal_nes.py --two-s 2 --steps 3` for three triplets. Add `--two-sz 0` for $M=0$.

## Objectives and mathematical contracts

### Multi-column raw operator action and node safety

Cross-state matrix elements evaluate $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$ directly via `nqs_torch.local_energy.apply_operator` (`exact`, `semistochastic`, `systematic`, or `direct`), sharing bra-row connections across all $K$ columns without dividing by $\psi_a(x_i)`.

Both Born estimators use the same tuple sampler, multi-column Hamiltonian action and derivatives of physical amplitudes. Ordinary NES contracts the derivatives with each tuple's inverse matrix. Marginal NES fits row weights and projects the whitened derivatives orthogonally to the state subspace. For $B$ tuples of $K$ real states, the uncompressed dual MinSR system has $B$ rows in the first case and $BK^2$ in the second. Independent real heads can share the same Gram construction up to the final contraction. The two updates generally differ.

For large packed batches on two RTX 4090 D GPUs, compatible spatial models can evaluate identical neighbors once across both ranks, including at nonzero spin projection. Each rank retains its own weak-edge draws, coefficients and row order. Spin-reversed configurations share a value only when the model supplies the corresponding parity. If either rank declines the exchange, both evaluate locally.

- **Exact cofactor actions at determinant nodes.** At global determinant nodes $\Omega(X) = \det\Phi(X) = 0$, guided `NES` evaluates exact cofactor actions $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ and polynomial derivatives (`node_safe_det`) without diagonal jitter or sample dropping. Log-domain pivot matching recovers finite entries across extreme dynamic ranges.
- **Systematic weak-tail quantiles.** Setting `MultiState(..., action_method="systematic", action_threshold=tau, action_draws=D)` samples weak tails via randomly shifted equally spaced quantiles over exact integer-CDF probabilities (use `apply_operator_pair` when independent dual-replica variance checks are needed).

### Route A: Sequential deflation (`OverlapPenalty`, `SubspaceProjectorPenalty`)

Given storage-disjoint frozen lower states $\phi_0, \ldots, \phi_{k-1}$ (`state.freeze(index=0)`) and energy-unit penalties $\beta_j > E_{\text{target}} - E_j$, `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure (`GuidedMixture`). `SubspaceProjectorPenalty` replaces the state sum with the basis-invariant projector $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$, and `AdaptiveBetaSchedule` provides a checkpointable sliding-window $\beta$ rule. For sign-frustrated autoregressive states, pair `Transformer` with `MLPPhase` and inspect initial phase dispersion via `phase_spread_diagnostics(phase_model, probe_x)`.

### Route B: Joint subspace optimization (`NES`)

- **Core trace objective (`NES()`).** Under `ExactSum()`, `NES` evaluates $\mathcal{D} \times K$ physical amplitudes (never $\mathcal{D}^K$ tuples) and projects tangents via $(I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$. Under `NESMetropolis`, it samples `[B, K, L]` `TupleBatch` objects (`coalesce_tuples=True` compresses repeated unweighted Born tuples; `energy_reduction="mean"` scales loss, force, and metric by $1/K$, so match damping via $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$).
- **Ordered root weights (`root_weights`).** Pass strictly positive weights (preferably non-increasing) `NES(root_weights=(1.5, 1.0, 0.5))` to order physical roots in ascending energy while optimizing the subspace ([examples/weighted_nes.py](../examples/weighted_nes.py)). Step diagnostics report weighted `objective_value`, unweighted `raw_trace`, and `root_energies`.
- **Marginal Born row estimator (`born_estimator="marginal"` — recommended).** Paired with `NESMetropolis(mode="born")` or `AutoregressiveBorn`, `NES(born_estimator="marginal", adaptive_draws=..., coalesce_rows=...)` reconstructs the overlap $S$ up to scale directly from single-row inclusion probabilities $f_x S^{-1} f_x^\dagger$ across the $NK$ physical rows—avoiding per-tuple matrix inversions in the residual ([examples/marginal_nes.py](../examples/marginal_nes.py)). If row coverage is rank-deficient across tuples, the solver fails explicitly (`marginal_residual`); increase independent chains (`n_chains`) or switch to the default `"tuple"` estimator. With `action_method="systematic"`, `adaptive_draws=True` allocates more weak-edge draws to small-amplitude rows while reweighting unbiasedly.
- **Weighted Marginal NES (experimental / unvalidated).** Passing `root_weights` alongside `born_estimator="marginal"` (e.g. `NES(born_estimator="marginal", root_weights=(2.0, 1.0, 1.0), energy_reduction="mean")`) applies weights to ascending Ritz roots of the Hermitianized whitened matrix while keeping the Born measure and Grassmann metric unchanged (`relative_antihermitian` monitors skew-Hermitian error; assign equal weights within degenerate clusters). *Note: weighted Marginal NES is implemented but has not yet undergone dedicated production convergence benchmarks; validate independently via `vmc.audit(...)`.*

### Frozen-batch stability checks

Use `NES(born_estimator="marginal", marginal_diagnostics=True)` and enable step diagnostics. The optional global row merge reports `marginal_unique_rows`, `marginal_max_inclusion` and `marginal_effective_rows`. Each physical row inherits its tuple mass. With inclusion masses $p_x$ summing to $K$, the latter is $K^2/\sum_x p_x^2$. This measures concentration of row coverage. Use ordered chains separately to assess autocorrelation.

`marginal_tyler_curvature` is the smallest curvature after removing the overall scale. `marginal_tyler_condition` is the ratio of largest to smallest curvature. `marginal_tyler_method` distinguishes the undamped Newton spectrum (`eigh`), a 24-step maximum matrix-free estimate for larger families (`krylov_estimate`), and the scalar case with no shape degrees of freedom. A Krylov estimate can miss extreme directions. Undefined condition numbers return `None`. These readouts do not alter the fit, checkpoints or optimizer.

For a small frozen batch use `nqs_torch.stats.compare_sr_updates(g, G, reference_force=g0, reference_metric=G0, diag_shift=shift)` at each chosen absolute shift. Supply the same real parameter coordinates, for example a shared orthonormal reduction of both design matrices. The two vectors `force_change` and `metric_change` add to the update error. Their inner product measures cancellation. Avoid materializing dense parameter metrics on production models.

### Autoregressive Born sampling (`AutoregressiveBorn`), `DirectAR`, and `coalesce_rows`

For independently normalized autoregressive heads (`SpinAdaptedTransformer`, `Transformer`, `RNN`), [examples/ar_marginal_nes.py](../examples/ar_marginal_nes.py) compares four sampling strategies at a fixed 192 retained physical rows per update:

| `--sampler` | Sampler & objective | Proposal / update law | Samples per step |
| --- | --- | --- | --- |
| `local` | `NESMetropolis(mode="born")` + Marginal `NES` | Local Metropolis moves targeting pure Born tuples | 64 tuples |
| `rejection` | `AutoregressiveBorn(method="rejection")` + Marginal `NES` | Independent AR rows from $q(x) = \frac{1}{K}\sum_r|\psi_r(x)|^2$ accepted with row-normalized $|\det|^2$ (optional `proposal_margin=3.0` reduces decoder launches) | 64 tuples |
| `metropolis` (default) | `AutoregressiveBorn(method="metropolis", row_updates=3)` + Marginal `NES` | Rejection initialization + 3 random row replacements per chain with AR mixture independence-MH proposals | 64 tuples |
| `direct` | `GuidedMixture(mode="ar_mixture", guide_strength=0.0)` + `DirectAR()` | Independent physical rows integrated directly with weights $n_x/(BKq(x))$, skipping tuple construction and overlap fitting | 192 rows |

- **Compressing repeated physical rows (`coalesce_rows=True`).** On concentrated autoregressive batches with many duplicate determinants, setting `coalesce_rows=True` on marginal `NES` or `DirectAR` keeps each occurrence's original operator action while projecting derivatives onto one row per distinct configuration—preserving the exact force and SR normal equations with shorter residuals and lower Jacobian memory.

### Route C: Simultaneous penalty optimization (`JointPenalty`)

`JointPenalty` optimizes all $K$ heads jointly under `ExactSum()` or `GuidedMixture` (`sampling="common"` or `"independent"`) with normalized pairwise overlap penalties and optional spin control ([examples/joint_penalty.py](../examples/joint_penalty.py)):

```python
from nqs_torch.estimator import SpinSquaredOperator
from nqs_torch.objective import AdaptiveAlpha, JointPenalty

objective = JointPenalty(
    energy_weights=(1.0, 0.5),
    alpha=AdaptiveAlpha(),
    beta=0.1,
    spin_operator=SpinSquaredOperator(H.space),
    sampling="common",
    sides="one",  # detach lower-index head on each overlap pair, or "both"
)
```

`AdaptiveAlpha()` dynamically sets pairwise penalties from smoothed energy gaps and local-energy standard deviations (`wheeler_lambda_c` and `wheeler_weights_from_lambda_c` compute critical uniform penalties for two-sided objectives). Additional options include `energy_mode="subspace"` (`subspace_hermitian=True` symmetrizes finite-sample projected actions) and post-gradient basis rotations `mixing="ritz"` or `"projected"` (`complex_mixing="keep"` skips non-real rotations on real ansätze).

## Samplers, proposal mixtures, and chain diagnostics

- **Physical mixture (`GuidedMixture`).** Samples `[B, L]` configurations for Route A, Route C, and `estimate_subspace`, bounding guide mass by $\pi_g \le \varepsilon / (\sum_a w_a + \varepsilon)$ independent of Hilbert dimension (`mode="auto"` selects exact `ar_mixture` when all heads are normalized autoregressive models).
- **Tuple Metropolis (`NESMetropolis`).** Supports `mode="guided"` (nodal-safe determinant + full-support guide with coordinated `anchor_probe_batches` recovery), `mode="born"` (non-nodal fast path; supports single-sweep trajectory CUDA Graphs when `family.cuda_graph_safe = True`), and `mode="ar_mh"`.
- **Composable proposal rules (`nqs_torch.sampler.rules`).** Combine `UniformExcitationRule`, `SpinExchangeRule`, `HamiltonianRule(H)`, `ConstrainedRule`, and `IndependentRule` (`from_model`) via `CompositeRule` or sequential tuples. Inspect walker motion via `engine.step(diagnostics=True)` and tail concentration via `born_log_marginal_bound`.

## Natural-gradient solvers, workspace planning, and atomic steps

- **Built-in and custom tangent solvers.** `ExcitedVMC` pairs `SR`, `MinSR` (replicated Cholesky, factored multi-head Schur/Chebyshev or `"refine32"` solves verified against full FP64 shifted residuals, multi-GPU `"sharded"` CG, or zero-Gram implicit dual CG), or `MatrixFreeSR` with PyTorch optimizers or `BoundedSGD`. Stateless custom solvers can also plug into `ExcitedVMC(preconditioner=...)` by implementing `solve_tangent(...) -> SolveResult` and collective-free `tangent_workspace(sizes, rows, samples, ranks)`.
- **Real Born NES with independent heads.** Replicated MinSR can reuse affine amplitude derivatives across the force, Gram and parameter update. Tuple NES contracts each head with the inverse transpose of the sampled amplitude matrix, then centers the weighted scores over all ranks. Marginal NES projects the physical columns against the sampled subspace before mixing them. Shared parameters, complex amplitudes, unsupported heads or a tight workspace retain the existing solver paths.
- **FP64 marginal estimation on Ada.** For two to four real columns, the optional CUDA extension can fit the Tyler shape from the same short rows on each rank. A dense change of basis excludes a saturated subspace. Inconclusive support, small curvature or a failed fit sends all ranks through the general checks and solver. The general solver checks both the moment residual and the shape correction to avoid premature convergence for nearly orthogonal tuples. Diagnostics measure curvature on the accepted fit.
- **Parameter blocks.** Ordinary and marginal Born NES can accumulate the MinSR Gram one parameter block at a time. With replicated Cholesky this also works for custom modules when the full design exceeds the budget. The budget must still accommodate the Gram solve and a block containing the largest trainable tensor. Complex derivatives retain separate real and imaginary rows.
- **Projected MinSR.** With `MinSR(solver="auto")`, eligible independent FP64 columns can use block preconditioned conjugate gradients on Ada. A Nyström approximation accelerates the iteration. The operator still uses every sample and all cross-column couplings. Each rank checks the residual of the original shifted system before accepting. If any rank declines, all ranks retry the direct solve. Explicit `solver="cholesky"` remains the default.
- **Collective-free preflight and transactional steps (`atomic_step=True`).** `MultiState` preflights rank-local peak memory before collectives; every `step()` snapshots parameters, buffers, optimizer state, chains, and RNGs, retrying bounded `NumericalFailure` events deterministically and rolling back all ranks immediately on exceptions.

## Independent subspace evaluation and HDF5 checkpoints

- **Ritz & transition certification (`estimate_subspace`, `estimate_nes_matrix`).** Evaluates whitened Hermitian generalized eigenvalues ($C^\dagger\widetilde{S}C = I$), $\langle S^2\rangle$ (`measure_spin=True`), transition elements (`observables={...}`), and rank-checked leave-one-block-out jackknife uncertainties (`energy_errors`, `gap_errors`, `energy_sum_error`, `sampling_diagnostics["statistical_status"]`) on an isolated RNG stream.
- **Physical rows and edge noise.** A saved `MeasureBatch` or `TupleBatch` moves to the model device before distributed normalization. The quadrature ESS and largest weight refer to individual draws, including coalesced counts. With `ExactSum` and stochastic weak edges, `statistical_status="stochastic_action"` indicates that only the physical rows were enumerated. Residuals use two independent actions. Repeat the edge draws to assess uncertainty.
- **Versioned HDF5 restart (`nqs-torch-excited` v2).** `save_checkpoint` and `load_checkpoint` persist weights, frozen reference digests, optimizer state, sampler/stage settings, chains, and per-rank RNG streams (`load_checkpoint_metadata` inspects saved `n_samples` and `diag_shift` prior to staged resume).

## Matched four-arm comparison

The [three-root SA-NNBF comparison](../examples/nes_ablation.py) fixes the two symmetric blocks, highest projection $M=S$, three independent heads, unit root weights, FP64, Born tuple count and MinSR/AdamW schedule. R/Q selects real interpolation or spin quadrature. T/M selects the tuple or marginal estimator. Each arm gets a fresh process and output directory. The default is an open four-site Hubbard chain.

```bash
for arm in RT RM QT QM; do
    python examples/nes_ablation.py "$arm" --out "results/$arm" --seed 6151
done
```

- Use the same `--solver auto` option on both arms to enable automatic solver selection. For repeated physical rows, `--coalesce-rows` compresses marginal derivatives after the stochastic action. It has no effect on tuple scores. Record the options in matched runs.
- Match hardware, software stack and seed across the four arms. Replace `python` with `torchrun --standalone --nproc-per-node=2` for two devices. `--tuples` is global. Check each worker's `pair_id`, `initial` parameter hash and runtime in `rank-*.jsonl`. Identical seeds allow chains to diverge after parameter updates.
- Supply `h`, `g`, `nelec` and `ecore` in an `--input` NPZ. An optional real `orbital_seed[sites, active slots]` may be computed independently from the input integrals. Set a positive `--audit-samples` for larger sectors. With exact audits on small sectors, the first update after each audit compares the actual MinSR direction sent to AdamW against the full-sum solve at the same parameters.
- Only the audit reads `--reference`. The NPZ holds sorted physical `energies` and optionally a coefficient `table` in `H.index` order with interleaved electron phases. Check all three roots and three gaps every `--audit-every` updates and at the last step. The default `--tol 0.001` uses Hamiltonian units. First passage refers to the first successful scheduled audit and never triggers early stopping. `first_certified` is null without a reference or a passing audit.
- `update.seconds` measures a complete update on the slowest rank. `training` includes cold updates. Audits and exact direction checks have separate totals. `wall` also includes setup, checks, logging and final checkpoint storage. Use `final.h5` and each worker's `audit-*.pt` to revisit the final model and independent measurement.

---

Related: [NES example](../examples/nes_sa_nnbf.py) · [Weighted NES](../examples/weighted_nes.py) · [Marginal NES](../examples/marginal_nes.py) · [Joint penalty](../examples/joint_penalty.py) · [Model-space refinement](model_space_refinement.md)
