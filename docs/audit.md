# Independent scientific auditing (`vmc.audit`)

[简体中文](zh/audit.md) · [Documentation](README.md) · [Examples](../examples/ar_marginal_nes.py)

Training losses and running traces reflect pre-update parameters on correlated optimization batches. After any committed `VMC` or `ExcitedVMC` update, call `vmc.audit(...)` across all ranks to certify the **current** parameters on a fresh, isolated physical sample—without mutating training chains, gradients, optimizer moments, or training RNG streams:

```python
from nqs_torch.sampler import GuidedMixture

report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
)
print("Values (roots + gaps):", report.values)
print("95% joint half-widths:", report.half_widths)
print("Spin squared <S²>:    ", report.estimate.spin_squared)
print("Issues:               ", report.issues)
```

Without a driver, call `nqs_torch.estimator.audit_subspace(H, states=model, ...)` directly with a single module, a list of modules, or a `StateCollection` (passing the same `parallel` group, sampling settings, global `n_samples`, `seed`, and named observables on every rank; default is a fresh `GuidedMixture` with 2,048 global draws).

## Reading an `AuditReport`

| Field | Scientific meaning |
| --- | --- |
| `values`, `gaps` | Ascending Ritz energies followed by all pairwise excitation gaps in Hamiltonian units (for 3 roots: $E_0, E_1, E_2, E_1{-}E_0, E_2{-}E_0, E_2{-}E_1$; `gaps` slices the gap entries). |
| `root_covariance`, `half_widths` | Leave-one-block-out jackknife covariance across root energies (resolving the spectrum and all gaps jointly per replica) and two-sided Student intervals with Bonferroni correction over all roots and gaps (default 95% joint confidence). |
| `estimate` | Full physical `SubspaceEstimate` containing energies, variances, `spin_squared` (when `measure_spin=True`), custom `observables`, and `sampling_diagnostics` (importance weights, rank stability, block variance dominance). |
| `mixing`, `issues` | Per-root effective sample size and split $\hat{R}$ for the real energy influence function. Static chains, incomplete histories, or split $\hat{R} > \text{max\_r\_hat}$ (default `1.05`) are flagged in `issues` and prevent false certification. |
| `gap_mixing` | ESS and split R̂ computed on the paired difference of root influences in the order of `gaps`. A gap with poor mixing also prevents certification. |
| `max_chain_shift`, `influential_chain_ids` | Largest absolute change in each entry of `values` when omitting one chain, in Hamiltonian units, and the original chain label. The fields are `None` without valid individual chain replicas. The diagnostic never removes a chain from the estimate. |
| `within_tolerance` | Three-valued verdict (`True` / `False` / `None`) when `reference_energies` and `tolerance` are supplied: `True` only when diagnostics are valid and every $|e_i| + h_i \le \text{tol}$; `False` when any $|e_i| - h_i > \text{tol}$; `None` when unresolved or diagnostics fail. |
| `tracking` | When `reference_states` are provided on the same rows, `tracking.assignment` matches reference roots to current roots by maximum total squared overlap, and `tracking.cluster_cosines` reports principal-angle subspace cosines across near-degenerate clusters. |

## Reference certification, root tracking, and observation replay

```python
# Certify against sorted reference energies (keep references strictly outside training!)
# and track root identity against an earlier frozen checkpoint family:
report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
    reference_energies=[-1.13728, -0.53109],
    tolerance=1.6e-3,
    reference_states=previous_frozen_family,
    retain_observations=True,
)
print(report.within_tolerance, report.tracking.assignment, report.tracking.cluster_cosines)
```

- **Small sectors (`ExactSum`).** Pass `sampling=ExactSum()` (omitting `n_samples`) for zero-sampling-width exact certification on enumerable spaces (stochastic weak-edge actions on enumerated rows still require repeated draws for uncertainty).
- **Retaining raw observations (`retain_observations=True`).** Stores each rank's local configurations, integration weights, scaled amplitudes, and operator actions (plus a second independent action when weak edges are sampled) on `report.estimate.observations` for offline analysis or paired checkpoint comparisons.

---

Related: [AR Marginal NES example](../examples/ar_marginal_nes.py) · [Marginal NES example](../examples/marginal_nes.py) · [Excited states and multi-state VMC](excited_states.md) · [Variational Monte Carlo](vmc.md)
