# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Example](../examples/nes_sa_nnbf.py)

`nqs.torch` provides an ansatz-agnostic excited-state framework for lattice and electronic-structure Hamiltonians, supporting three variational routes on one shared multi-state infrastructure:

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)** — sequential state-by-state deflation against storage-disjoint frozen lower states (`FrozenState`).
- **Route B (`NES`)** — joint Natural Excited States optimization minimizing $\operatorname{Tr}(S^{-1}H)$, supporting equal-weight trace, ordered `root_weights`, and single-row `born_estimator="marginal"` estimators.
- **Combining marginal estimation with root weights.** `NES(born_estimator="marginal", root_weights=(2., 1., 1.), energy_reduction="mean")` optimizes $(2E_0+E_1+E_2)/3$. The divisor for `mean` is always the number of roots $K$. For a weighted average, use normalized weights with `"sum"`. Weights follow ascending Ritz energies of the Hermitian part of the whitened matrix and act on the orthogonal residual. The Born measure, row integration weights, weak-edge allocation and Grassmann metric stay unchanged. The finite-sample force estimates the population derivative by substitution. `relative_antihermitian` reports the relative norm of the skew-Hermitian part before symmetrization. Assign identical weights within unresolved clusters.
- **Route C (`JointPenalty`)** — simultaneous multi-head optimization with pairwise normalized overlap penalties, `AdaptiveAlpha` scheduling, and optional total-spin penalties.

## Quick start

```bash
python examples/nes_sa_nnbf.py          # 2-root H₂ singlet NES vs FCI (requires pyscf)
python examples/weighted_nes.py         # 3-root ordered H₄ / O₂ singlet NES (requires pyscf)
python examples/marginal_nes.py         # 3-root marginal Born NES (no extra deps; FCIDUMP optional)
python examples/joint_penalty.py        # 2-root Hubbard singlet JointPenalty (no extra deps)
```

### Born NES with MinSR and AdamW

Given a compiled `Hamiltonian` `H` and a `StateCollection` `family` of $K$ wavefunctions (see [examples/nes_sa_nnbf.py](../examples/nes_sa_nnbf.py)):

```python
import torch
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator import estimate_subspace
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
audit = estimate_subspace(
    H,
    states=family,
    sampling=GuidedMixture(n_chains=64),
    n_samples=4096,
    measure_spin=True,
    seed=99,
)
```

Training logs report the joint NES trace; individual physical roots and observables are resolved on frozen parameters via `estimate_subspace` (and optionally refined with [`ModelSpaceRefinement`](model_space_refinement.md)).

## Supported wavefunction families

`ExcitedVMC` preserves the single-state contract (`int64[B, L] -> logψ[B]`) across independent state lists (`StateCollection`) and multi-head shared trunks (`SharedBackboneStates`):

| Capability | Ordinary `nn.Module` | `NNBF` / `SpinAdaptedNNBF` | `Transformer` / `RNN` / `MPSRNN` | `TensorNetworkWavefunction` / `NeuralTensorNetwork` |
| --- | --- | --- | --- | --- |
| Route A (`OverlapPenalty`), Route B (`NES`), & Route C (`JointPenalty`) | Yes | Yes | Yes | Yes |
| Real & complex (`float64` / `complex128`) | Yes | Yes | Yes | Yes |
| Node-safe `amplitude(x, log_scale=...)` | Optional (required at nodes) | Yes | Finite log-softmax | Yes (when nodal factors implement `amplitude`) |
| Exact AR mixture proposal (`ar_mixture` / `ar_mh`) | No | No | Yes (with full-support guide) | Open-boundary MPS only (not `ProductWavefunction`) |
| Exact total spin $S^2$ conservation | Fixed $M_S$ only | `SpinAdaptedNNBF` | Fixed $M_S$ only | Only with spin-invariant correlator on spin-adapted base |
| Shared trunk (`SharedBackboneStates`), multi-GPU `MinSR`, & HDF5 checkpoints | Yes | Yes | Yes | Yes |

### Spin-adapted multi-orbital-set backflow (`n_orbital_sets`)

`SpinAdaptedNNBF` accepts `n_orbital_sets=D` (default `1`), combining $D$ spatial orbital sets with a shared Clebsch–Gordan spin expansion across an independent number of target roots $K$. Choose `decomposition="fourier"` (exact on general `Couple(Spin(...), Spin(...), two_s)` trees), `"singlet_quadrature"` ($\lfloor n/2\rfloor + 1$ exact real Gauss–Legendre terms on two symmetric $n$-spin blocks coupled to $S = 0$), `"real_interpolation"`, or `"projected_cp"`.

## Objectives and mathematical contracts

### Multi-column raw operator action and node safety

Cross-state matrix elements evaluate $B_{ia} = e^{-s_{ia}}(\hat{H}\psi_a)(x_i)$ directly via `nqs_torch.local_energy.apply_operator` (`exact`, `semistochastic`, `systematic`, or `direct`), sharing bra-row connections across all $K$ columns without dividing by $\psi_a(x_i)`.

- **Exact cofactor actions at determinant nodes.** At global determinant nodes $\Omega(X) = \det\Phi(X) = 0$, guided `NES` evaluates exact cofactor actions $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia}\operatorname{cof}_{ia}(\Phi)B_{ia}$ and polynomial derivatives (`node_safe_det`) without diagonal jitter or sample dropping. Log-domain pivot matching recovers finite entries across extreme dynamic ranges.
- **Systematic weak-tail quantiles.** Setting `MultiState(..., action_method="systematic", action_threshold=tau, action_draws=D)` samples weak tails via randomly shifted equally spaced quantiles over exact integer-CDF probabilities (use `apply_operator_pair` when independent dual-replica variance checks are needed).

### Route A: Sequential deflation (`OverlapPenalty`, `SubspaceProjectorPenalty`)

Given storage-disjoint frozen lower states $\phi_0, \ldots, \phi_{k-1}$ (`state.freeze(index=0)`) and energy-unit penalties $\beta_j > E_{\text{target}} - E_j$, `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k}\beta_j\frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure (`GuidedMixture`). `SubspaceProjectorPenalty` replaces the state sum with the basis-invariant projector $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1}\Phi_{\mathrm{low}}^\dagger$, and `AdaptiveBetaSchedule` provides a checkpointable sliding-window $\beta$ rule. For sign-frustrated autoregressive states, pair `Transformer` with `MLPPhase` and inspect initial phase dispersion via `phase_spread_diagnostics(phase_model, probe_x)`.

### Route B: Joint subspace optimization (`NES`)

- **Core trace objective (`NES()`).** Under `ExactSum()`, `NES` evaluates $\mathcal{D} \times K$ physical amplitudes (never $\mathcal{D}^K$ tuples) and projects tangents via $(I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$. Under `NESMetropolis`, it samples `[B, K, L]` `TupleBatch` objects (`coalesce_tuples=True` compresses repeated unweighted Born tuples; `energy_reduction="mean"` scales loss, force, and metric by $1/K$, so match damping via $\lambda_{\mathrm{mean}} = \lambda_{\mathrm{sum}}/K$).
- **Ordered root weights (`root_weights`).** Pass strictly positive weights (preferably non-increasing) `NES(root_weights=(1.5, 1.0, 0.5))` to order physical roots in ascending energy while optimizing the subspace ([examples/weighted_nes.py](../examples/weighted_nes.py)). Step diagnostics report weighted `objective_value`, unweighted `raw_trace`, and `root_energies`.
- **Marginal Born row estimator (`born_estimator="marginal"`).** Paired with `NESMetropolis(mode="born")`, `NES(born_estimator="marginal", adaptive_draws=...)` reconstructs the overlap $S$ up to scale directly from single-row inclusion probabilities $f_x S^{-1} f_x^\dagger$ across the $NK$ physical rows—avoiding per-tuple matrix inversions in the residual ([examples/marginal_nes.py](../examples/marginal_nes.py)). If row coverage is rank-deficient across tuples, the solver fails explicitly (`marginal_residual`); increase independent chains (`n_chains`) or switch to the default `"tuple"` estimator. With `action_method="systematic"`, `adaptive_draws=True` allocates more weak-edge draws to small-amplitude rows while reweighting each row unbiasedly.

### Autoregressive Born sampling and direct integration

For independently normalized heads, use [the three-singlet example](../examples/ar_marginal_nes.py) with `NES(born_estimator="marginal")`. Each draw is a complete $K$-row tuple. `AutoregressiveBorn(method="rejection")` samples each row from the uniform mixture $q(x)=\sum_r |\psi_r(x)|^2/K$ and accepts with the squared determinant of the row-normalized amplitude matrix. The mean acceptance is $K!\det(S)/K^K$. Nearly parallel heads can exhaust `max_proposals` (default 256 times the local tuple count). Exhaustion raises an error. `draw_method="tree"` randomizes the order of expanded counts before forming tuples.

For rejection sampling, an optional `proposal_margin` adds a multiple of the estimated standard deviation of the number of successes to each round’s target. For instance, `proposal_margin=3.0` can reduce the number of decoder launches at the expense of extra candidates. The sampler still takes the first accepted tuples in order and respects the chunk and proposal caps. The default is zero. Changing this setting changes random number consumption and is recorded in the checkpoint.

`AutoregressiveBorn(method="metropolis", row_updates=3)` initializes by rejection, then updates a random row three times per call with the mixture proposal. The ratio of squared row-normalized determinants includes the proposal correction. Chains persist, densities are recomputed at each call, and adjacent samples can be correlated.

For direct integration use `objective=DirectAR()`, `sampling=GuidedMixture(mode="ar_mixture", guide_strength=0.)`, and `n_samples=B*K` for the same physical row count as $B$ tuples. This equal-weight objective uses independent physical rows with integration weights $n_x/(BKq(x))$, where $n_x$ counts occurrences. It skips tuple construction and overlap shape fitting. The resulting finite-batch estimates need not coincide with marginal NES.

Run `python examples/ar_marginal_nes.py --sampler rejection` to train three singlets on a four-site Hubbard chain. The example keeps the work at 192 retained physical rows per update and uses a separate exact sum for its final energies and spin.

| `--sampler` | Proposal and update | Samples per step |
|---|---|---|
| `local` | Local Metropolis moves targeting the pure Born tuple law | 64 tuples |
| `rejection` | Independent AR rows with determinant rejection | 64 tuples |
| `metropolis` (default) | Three random row replacements per chain with an AR proposal and MH correction | 64 tuples |
| `direct` | Independent AR mixture draws with `DirectAR` | 192 rows |

Only the first three options fit marginal weights. The number of proposals and independent samples can differ substantially at the same retained row count. The five updates illustrate the interfaces. Assess chain mixing and convergence separately for a production run.

With many repeated determinants, set `coalesce_rows=True` on marginal `NES` or `DirectAR`. Each occurrence keeps its original operator action. Projection onto one derivative row per distinct configuration preserves the force and SR normal equations. Relative damping uses the original physical row count. For a padded gather of at most 8 MiB, ranks split the global set of distinct configurations. Larger batches are compressed locally. The residual vector is shorter and its norm may change.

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
- **Collective-free preflight and transactional steps (`atomic_step=True`).** `MultiState` preflights rank-local peak memory before collectives; every `step()` snapshots parameters, buffers, optimizer state, chains, and RNGs, retrying bounded `NumericalFailure` events deterministically and rolling back all ranks immediately on exceptions.

## Independent subspace evaluation and HDF5 checkpoints

- **Ritz & transition certification (`estimate_subspace`, `estimate_nes_matrix`).** Evaluates whitened Hermitian generalized eigenvalues ($C^\dagger\widetilde{S}C = I$), $\langle S^2\rangle$ (`measure_spin=True`), transition elements (`observables={...}`), and rank-checked leave-one-block-out jackknife uncertainties (`energy_errors`, `gap_errors`, `energy_sum_error`, `sampling_diagnostics["statistical_status"]`) on an isolated RNG stream.
- **Physical rows and edge noise.** A saved `MeasureBatch` or `TupleBatch` moves to the model device before distributed normalization. The quadrature ESS and largest weight refer to individual draws, including coalesced counts. With `ExactSum` and stochastic weak edges, `statistical_status="stochastic_action"` indicates that only the physical rows were enumerated. Residuals use two independent actions. Repeat the edge draws to assess uncertainty.
- **Versioned HDF5 restart (`nqs-torch-excited` v2).** `save_checkpoint` and `load_checkpoint` persist weights, frozen reference digests, optimizer state, sampler/stage settings, chains, and per-rank RNG streams (`load_checkpoint_metadata` inspects saved `n_samples` and `diag_shift` prior to staged resume).

---

Related: [NES example](../examples/nes_sa_nnbf.py) · [Weighted NES](../examples/weighted_nes.py) · [Marginal NES](../examples/marginal_nes.py) · [Joint penalty](../examples/joint_penalty.py) · [Model-space refinement](model_space_refinement.md)
