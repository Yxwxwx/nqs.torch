# Excited States and Multi-State VMC

[简体中文](zh/excited_states.md) · [Documentation](README.md) · [Examples](../examples/excited_states.py)

`nqs.torch` provides a composable excited-state layer for static electronic-structure and lattice Hamiltonians with two independent variational routes sharing one infrastructure:

- **Route A (`OverlapPenalty` / `SubspaceProjectorPenalty`)**: sequential deflation against immutable, storage-disjoint frozen lower states.
- **Route B (`NES`)**: Natural Excited States joint subspace optimization minimizing $\mathcal{E}_{\mathrm{NES}} = \operatorname{Tr}(S^{-1}H)$ (or mean-reduced $\frac{1}{K}\operatorname{Tr}(S^{-1}H)$ with matching force and metric scaling).

Both routes share the same method-neutral containers (`StateCollection`, `SharedBackboneStates`), node-safe multi-column operator action (`apply_operator`), sampling measures (`ExactSum`, `GuidedMixture`, `NESMetropolis`), independent subspace Ritz and transition estimation (`estimate_subspace`, `SpinSquaredOperator`, `OneBodyOperator`), natural-gradient solvers (`SR`, `MinSR`, `MatrixFreeSR`), memory planning (`MemoryPolicy`), and atomic HDF5 checkpoints (`save_checkpoint` / `load_checkpoint`).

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
- Global determinant nodes $\Omega(X) = \det\Phi(X) = 0$ cannot be dropped in discrete Hilbert spaces. The default `NESMetropolis(mode="guided")` targets $u(X) = |\Omega(X)|^2 + \varepsilon \prod_{i=1}^K r(x_i)$ with a full-support guide $r(x)$ (default `H.space.constrained_proposal`), computes $(\widehat{\mathcal{H}}\Omega)(X) = \sum_{ia} \operatorname{cof}_{ia}(\Phi) B_{ia}$ without jitter or pseudoinverse, and differentiates $\Omega(X)$ via exact polynomial cofactors (`node_safe_det`).
- Pure determinant Born mode (`mode="born"`) is available only when the non-nodal support condition holds; singular $\Phi$ raises `NumericalValueError` rather than silently altering the objective.

### Route A: Sequential Overlap Penalty and Freezing

Given frozen lower states $\phi_0, \ldots, \phi_{k-1}$ and energy-unit penalty multipliers $\beta_j > 0$, `OverlapPenalty` minimizes

$$\mathcal{L}_k = \frac{\langle\psi|\hat{H}|\psi\rangle}{N} + \sum_{j<k} \beta_j \frac{|\langle\phi_j|\psi\rangle|^2}{N_j N}$$

under a frozen common measure $q(x) = u(x)/Z_u$. With $f = \psi/\sqrt{u}$, $f_j = \phi_j/\sqrt{u}$, $h = (\hat{H}\psi)/\sqrt{u}$, $s_j = \langle f_j^* f \rangle_q$, $p_j = |s_j|^2/(N_j N)$, and complex $E_c = \langle f^* h \rangle_q / N$, the complex amplitude source is

$$v(x) = \frac{h(x) - E_c f(x)}{N} + \sum_j \beta_j \left[\frac{s_j f_j(x)}{N_j N} - \frac{p_j f(x)}{N}\right], \qquad g_\mu = 2\operatorname{Re}\langle(\partial_\mu f)^* v\rangle_q.$$

- `state.freeze(index=0)` creates an immutable `FrozenState` with deep-copied, storage-disjoint parameters and buffers (including shared trunks, spin plans, and tensor-network leaves). Training subsequent roots never mutates any frozen lower state.
- `SubspaceProjectorPenalty` is an explicit, basis-invariant alternative using $\Phi_{\mathrm{low}} S_{\mathrm{low}}^{-1} \Phi_{\mathrm{low}}^\dagger$; it validates the Gram rank of the reference set and is never silently swapped with `OverlapPenalty(mode="state_sum")`.
- `AdaptiveBetaSchedule` is an opt-in, checkpointable window schedule that never mutates $\beta$ on single-batch noise.

### Route B: Natural Excited States (NES)

- **FullSum (`ExactSum`)** enumerates only the physical basis $\mathcal{D}$ ($\mathcal{D}\times K$ amplitudes, never $\mathcal{D}^K$ tuples), forms $S = \Psi^\dagger \Psi$ and $H_{\mathrm{sub}} = \Psi^\dagger (H\Psi)$, and computes the exact joint subspace tangent $T_\mu = (I - P_{\mathrm{sub}})\partial_\mu\Psi\,S^{-1/2}$ with $P_{\mathrm{sub}} v = \Psi\,\mathrm{solve}(S, \Psi^\dagger v)$ (never materializing a $\mathcal{D}\times\mathcal{D}$ projector).
- **Monte Carlo (`NESMetropolis`)** operates on explicit `[B, K, L]` `TupleBatch` objects. Per-head independent autoregressive sampling $\prod_i |\psi_i(x_i)|^2$ is *not* NES Born sampling and can miss support where $\det\Phi(X) \ne 0$ (for example $\Phi = \begin{pmatrix}0&1\\1&0\end{pmatrix}$). For autoregressive models, `NESMetropolis(mode="ar_mh")` proposes replica rows from the full-support mixture $r_{\mathrm{mix}}(x) = \sum_a \alpha_a p_a(x) + \alpha_g r(x)$ with exact Metropolis–Hastings correction, and `mode="importance"` records explicit proposal densities and ESS diagnostics.
- `NES(energy_reduction="sum")` (default) and `NES(energy_reduction="mean")` scale objective, force, and joint metric consistently by $1$ or $1/K$.

### Natural-Gradient Solvers (`SR`, `MinSR`, `MatrixFreeSR`)

`ExcitedVMC` passes explicit `(force, tangent, target)` payloads to `solve_natural_gradient`, reusing `QGT.from_design(X, parallel=parallel, complex_rows=False)` and `MinSR.solve_target(qgt, y, euclidean=True)` (including P3 row-sharded Gram overlap, block-checked CG, preconditioning, and implicit-dual fallback) with $X^\top X = G$ and $X^\top y = g$. It never reconstructs an implicit single-state energy RHS, so overlap penalties and NES cross-state couplings enter every solver identically.

### Independent Subspace Evaluation, Ritz Roots, and Transitions

Final energies, gaps, overlaps, residuals, spin diagnostics, and transition matrix elements are evaluated on frozen states via `estimate_subspace(H, states=..., sampling=...)`:

- Computes globally reduced $\widetilde{S}_{ab}$, $\widetilde{H}_{ab}$, and $\widetilde{O}_{ab}$ under one common measure and column balancing so the unknown scale $Z_u$ cancels identically.
- Solves the generalized Hermitian eigenproblem $W^\dagger \widetilde{H} W V = V \operatorname{diag}(E)$ with $C = W V$ satisfying $C^\dagger \widetilde{S} C = I$, explicitly reporting anti-Hermitian norms, Gram eigenvalues, effective rank, and rank deficiency without clamping negative Gram eigenvalues.
- Retains non-Hermitian NES direct matrix eigenvalues of $\widetilde{S}^{-1}\widetilde{H}$ as complex diagnostics without silent `.real` truncation.
- Transforms arbitrary transition observables via $O^{\mathrm{Ritz}} = C^\dagger \widetilde{O} C$ (with built-in `SpinSquaredOperator` and `OneBodyOperator` helpers) and provides `subspace_principal_angles` for degenerate clusters.

## Spin-Adapted Multi-Orbital-Set Models (`n_orbital_sets`)

`SpinAdaptedNNBF` accepts `n_orbital_sets=D` (default `1`, matching prior behavior and checkpoints). All $D$ spatial orbital sets share the fixed spin expansion (`R_spin` terms) and sum over $(d, r)$ with log-stabilized signs, complex phases, cancellations, and exact determinant polynomial derivatives at nodes. The spatial orbital-set count $D_{\mathrm{orb}}$, spin-expansion rank $R_{\mathrm{spin}}$, and NES root count $K$ are independent parameters.

Fixed $M_S$ does not imply pure total spin $S$: ordinary `Transformer` or spin-dependent neural correlators mix spin sectors, while exact Fourier `SpinAdaptedNNBF` constructs exact $S^2$ eigenstates ($r_S = \|(\hat{S}^2 - S(S+1))\psi\|/\|\psi\| \approx 0$). Projected-CP spin expansions are controlled approximations whose `spin_loss` is reported separately from measured wavefunction $\langle S^2\rangle$ and $\operatorname{Var}(S^2)$.

## Quick Start

Run the three-ansatz electronic Hubbard demonstration (physical `NNBF`, `Transformer`, and `quimb` TN + NN hybrid on both Route A and Route B):

```bash
python examples/excited_states.py --ansatz all --route both
```

Run the frozen-integral molecular H₄ (`SpinAdaptedNNBF`, $D=2$, PySCF FCI reference, $\langle S^2\rangle$, and transition dipole):

```bash
python examples/molecular_excited_states.py --two-s 0 --n-roots 2
python examples/molecular_excited_states.py --two-s 2 --n-roots 2
```

## Checkpoints, Memory Budgets, and Reproducibility Scope

- `save_checkpoint` / `load_checkpoint` write atomic, versioned HDF5 payloads (`nqs-torch-excited` v1) containing model weights, parameter-sharing metadata, frozen reference fingerprints, optimizer state, solver/sampling settings, `AdaptiveBetaSchedule` state, `MeasureSamplerState` / `TupleSamplerState`, and per-rank CPU/CUDA/sampler/estimator RNG streams.
- `MultiState(..., memory=MemoryPolicy(budget_bytes=...))` accounts for deduplicated backing storage across all candidate states, frozen references, optimizer state, TN fixed plans, and simultaneous `[B, K, K]` determinant/action buffers, shrinking chunks or raising `MemoryError` before allocation.
- For large electronic benchmarks referencing arXiv:2611.22735v1 (O₂ 6-31G 16e/18o and Fe₂S₂ 30e/20o), public arXiv v1 omits its Supplementary Information (exact O₂ geometry, orbital ordering, training hyperparameters, and exact multi-root FCI/DMRG tables). Accordingly, `nqs.torch` distinguishes `unit_oracle`, `same_hamiltonian`, `adapted_protocol`, `short_prefix`, and `paper_protocol_pending` in benchmark manifests rather than guessing missing paper parameters.
