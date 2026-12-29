# Model-Space Refinement (`ModelSpaceRefinement`)

[简体中文](zh/model_space_refinement.md) · [Documentation](README.md)

`ModelSpaceRefinement` is an opt-in post-processing Rayleigh–Ritz readout for frozen single-state (`VMC`) and multi-state (`ExcitedVMC`) wavefunctions. Training itself remains completely unchanged and off by default.

```bash
python examples/model_space_refinement.py
```

## Overview

Given a frozen wavefunction (single-state `MCState` / `FullSumState` / `nn.Module`, or multi-state `MultiState` / `StateCollection` / `SharedBackboneStates`) and a caller-supplied reference space `T` (such as a thin spin-complete CSF `SparseBasis`), `ModelSpaceRefinement` solves a low-dimensional generalized eigenvalue problem on nested subspaces:

- **Single-state**: bare `[f]` vs `[T, f]`
- **Multi-state**: bare `[F]` vs `[T, F]`, and optionally `[T, Z0, F]` when explicit `anchors=Z0` are passed

Both single- and multi-state solves accept `anchors=Z0` alone. Without `reference`, exact and Monte Carlo solves compare the bare state to the augmented space `[Z0, F]` (label `reference_anchor`). This gives one paired comparison on panel V. With both inputs the three spaces give three planned comparisons.

For Monte Carlo, use `0 <= alpha < 1`, `0 < family_alpha < 1` and at least two groups on each of V and B. The defensive sampler uses spin excitations on a complete fixed particle-number and spin-projection sector. For additional point-group constraints or other local spaces it samples uniformly inside the allowed sector, retaining the core component when supplied.

For a single autoregressive state, panel A draws directly from the physical Born distribution mixed with the prior. This works with site conditionals or an exact physical-row sampler such as `SpinAdaptedTransformer`. A non-unit norm requires the `log_born_normalizer` operation. The proposal divides out that norm while the Ritz matrices retain the original amplitudes. Panels V and B still have their own independent chains.

Selection is strictly separated across three independent panels:

1. **Panel A (fit only)**: Assembles centered, column-balanced $S = B^\dagger B$ and $K_c = B^\dagger(H - cI)B$ (using exact `DD` on `T`, unbiased source-side semistochastic `DO` across the core boundary, and outer MC `OO` without enumerating the Hilbert space) and freezes candidate `RefinedWavefunction` objects.
2. **Panel V (paired selection only)**: Evaluates frozen candidates on a fresh common defensive proposal with shared centers and paired weak-edge RNGs, applying joint leave-one-group-out jackknife with Bonferroni family-wise error control (5%), ground-state drift protection, and chain-level quality gates (`split-Rhat`, chain ESS, weight concentration). Falls back automatically to the frozen bare baseline whenever improvement is not statistically resolvable or any quality gate fails.
3. **Panel B (independent report only)**: Reports final energies, SEs, paired differences, chain diagnostics, and optional cross-replica physical residuals (`apply_operator_pair`) on a brand-new panel without re-selecting.

## Minimal Usage

```python
from nqs_torch.estimator import ModelSpaceRefinement, SparseBasis
from nqs_torch.models import RefinedWavefunction

# Spin-complete singlet CSF reference space from spatial occupation patterns (2, 1, 0):
T = SparseBasis.from_patterns(H.space, [[2, 2, 0, 0], [2, 1, 1, 0]], two_s=0)
refiner = ModelSpaceRefinement(
    H, reference=T, method="semistochastic", threshold=1e-3, n_draws=1000
)

ground = refiner.solve(vmc.state, seed=123)
multi = refiner.solve(nes_state, n_roots=3, seed=456)
with_anchor = refiner.solve(nes_state, anchors=Z0, n_roots=3, seed=456)

psi = ground.state  # Frozen, mutation-isolated RefinedWavefunction
ground.save("refined.pt")
reloaded = RefinedWavefunction.load("refined.pt", H.space, network=model_template, verify=True)
```

`SparseBasis.from_arrays(H.space, rows, values, orthonormalize=True)` also accepts arbitrary sparse determinant tables, and `ModelSpaceRefinementResult` exposes `state`, `selected`, `status`, `reason`, `a_fits`, `v_selection`, and `b_audit`.

## Notes, Guarantees, and Boundaries

- Calling `refiner.solve(...)` never modifies the caller's model parameters, buffers, training mode, optimizer, sampler chains, or RNG state.
- Single-root `RefinedWavefunction` follows the 1D `[B]` operator contract (no `n_states`); multi-root `RefinedWavefunction` exposes `n_states == n_roots` (`[B, M]`).
- A `RefinedWavefunction` combining `T` with an autoregressive model is no longer normalized in Born space and therefore does not expose `conditional_log_probs`.
- On well-converged multi-state NES wavefunctions, post-processing refinement typically yields no statistically resolvable gain and safely returns the frozen bare state.

---

Related: [Model-space refinement example](../examples/model_space_refinement.py) · [One-step Lanczos](one_step_lanczos.md) · [Variational Monte Carlo](vmc.md) · [Excited states](excited_states.md)
