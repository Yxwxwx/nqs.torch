# Model-Space Refinement (MSR)

`ModelSpaceRefinement` is an optional, post-processing Rayleigh–Ritz readout for frozen single-state (VMC) and multi-state (NES) wavefunctions. Training itself remains completely unchanged and off by default.

For a state wrapper exposing a PyTorch `model`, the default estimate uses the full sector when both `normalized_state()` and `rayleigh_data(H)` are available. Plain modules default to sampling. Pass `exact=True` for a small full sector or `exact=False` to request sampling explicitly.

## Overview

Given a frozen wavefunction (single-state `MCState` / `FullSumState` / `nn.Module`, or multi-state `MultiState` / `StateCollection` / `SharedBackboneStates`) and a caller-supplied reference space `T` (e.g., a thin spin-complete CSF `SparseBasis`), `ModelSpaceRefinement` evaluates a low-dimensional generalized eigenvalue problem on nested subspaces:

- **Single-state**: bare `[f]` vs `[T, f]`
- **Multi-state**: bare `[F]` vs `[T, F]`, and optionally `[T, Z0, F]` when explicit `anchors=Z0` are passed

Selection is strictly separated across three independent panels:

1. **Panel A (fit only)**: Assembles centered, column-balanced `S = B†B` and `K_c = B†(H - cI)B` (using exact `DD` on `T`, unbiased source-side semistochastic `DO` across the core boundary, and outer MC `OO` without enumerating the Hilbert space) and freezes candidate `RefinedWavefunction` objects.
2. **Panel V (paired selection only)**: Evaluates frozen candidates on a fresh common defensive proposal (mean-calibrated proposal scale + symmetric single/opposite-spin-double fermion hops) with shared centers and paired weak-edge RNGs, applying joint leave-one-group-out jackknife with Bonferroni family-wise error control (5%), ground-state drift protection, and chain-level quality gates (`split-Rhat`, chain ESS, weight concentration). Falls back automatically to the frozen bare baseline whenever improvement is not statistically resolvable or any quality gate fails.
3. **Panel B (independent report only)**: Reports final energies, SEs, paired differences, real chain diagnostics, and optional cross-fitted cross-replica physical residuals (`apply_operator_pair`) and non-negative $\langle S^2 \rangle$ upper bounds on a brand-new panel without re-selecting. If Panel B fails a quality gate, the solver falls back to the bare state and marks `status="unresolved"`.

## Minimal Usage

```python
from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis

T = SparseBasis.from_patterns(H.space, patterns, two_s=0)
refiner = ModelSpaceRefinement(
    H, reference=T, method="semistochastic", threshold=1e-3, n_draws=1000
)

ground = refiner.solve(vmc.state, seed=123)
multi = refiner.solve(nes_state, n_roots=3, seed=456)
with_anchor = refiner.solve(nes_state, anchors=Z0, n_roots=3, seed=456)

psi = ground.state          # Frozen, mutation-isolated RefinedWavefunction
ground.save("refined.pt")   # SHA-256 verified serialization
```

## Notes, Guarantees, and Boundaries

- Calling `refiner.solve(...)` never modifies the caller's model parameters, buffers, training mode, optimizer, sampler chains, or RNG state.
- Single-root `RefinedWavefunction` follows the ordinary 1D `[B]` operator contract (does not expose `n_states`); multi-root `RefinedWavefunction` exposes `n_states == n_roots` and follows the `[B, M]` contract.
- A `RefinedWavefunction` combining `T` with an autoregressive model is no longer normalized in Born space and therefore does not expose `conditional_log_probs`.
- On already well-converged mature multi-state NES wavefunctions, post-processing refinement typically yields no statistically resolvable gain and safely returns the frozen bare state. Explicit large-support anchors `Z0` should only be deployed after passing Panel V selection and ground-state drift protection.
- Complete standalone example: [examples/model_space_refinement.py](../examples/model_space_refinement.py).
