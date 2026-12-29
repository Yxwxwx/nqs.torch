# Independent energy measurements

[简体中文](zh/audit.md) · [Documentation](README.md) · [Runnable example](../examples/marginal_nes.py)

Call `audit` after the last committed step of [VMC](vmc.md) or [ExcitedVMC](excited_states.md). Every rank participates. The driver copies the wavefunction in evaluation mode, starts fresh physical sampling and leaves training chains, gradients and optimizer state untouched. The measurement uses the current parameters. A training record describes the state before its update.

```python
from nqs_torch.sampler import GuidedMixture

report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
)
print(report.seed, report.values, report.half_widths, report.issues)
print(report.estimate.spin_squared, report.mixing)
```

Use `measure_spin` on a compatible spin space. Without a driver, call `nqs_torch.estimator.audit_subspace(H, states=model, ...)` with a single module, a sequence or a state collection. Supply the same `parallel` group on all workers. The default sampler is a fresh `GuidedMixture` with 2048 global draws. Pick a global count divisible by the total number of chains. Choose a seed disjoint from training or omit it to generate and record one. Replay requires the same input, parameters, partition and options.

In distributed measurements, use the same sampling method, global sample count, seed, action and statistical settings, references and named observables on every rank. The count and seed can also be omitted on every rank. Observable insertion order may differ. Each name must still refer to the same physical operator. The check compares names and settings without copying the models or operators between ranks.

## Reading the result

- `estimate` holds the physical Ritz solve, variances and requested observables. For three states, `values` contains $E_0,E_1,E_2, E_1-E_0, E_2-E_0, E_2-E_1$ in Hamiltonian units. `gaps` gives the final three entries. Roots are ordered by energy.
- `root_covariance` is the block jackknife covariance of the root energies. Each replica resolves the spectrum and forms all gaps together. `half_widths` uses two-sided Student intervals with a Bonferroni correction over all roots and gaps, at 95% joint confidence by default. This approximate interval assumes representative draws and independent blocks. It excludes training variation, systematic bias and uncertainty in a reference.
- `mixing` gives per-root diagnostics for the real energy influence, including effective sample size and classical split R-hat where available. Check `estimate.sampling_diagnostics` for importance weights, time halves, rank loss and dominance by a single block. Static chains, incomplete histories and split R-hat above `max_r_hat` (default 1.05) can invalidate a decision. Good diagnostics cannot establish full support.
- Supply sorted `reference_energies` and an absolute `tolerance` in the same units to test all entries. With valid diagnostics, `within_tolerance` is `True` when every absolute error plus its half width fits. It is `False` when any absolute error minus its half width exceeds tolerance. Otherwise it is `None`, including when evidence is missing. Examine `issues` and keep the reference separate from tuning.
- Supply `reference_states` to resolve another frozen family on the same rows. `tracking.assignment` maps reference roots to current roots by maximizing total squared overlap. Near degeneracy, inspect `tracking.cluster_cosines` for the corresponding subspace. The reference states must have support under the sampling law.

## Replaying physical observations

For small spaces use `sampling=ExactSum()` without `n_samples`. Exact enumeration with exact actions has zero sampling width. Stochastic actions on enumerated rows require independent uncertainty measurements. A supplied `MeasureBatch` is labeled `source="provided"`. You are responsible for its independence. Keep chain IDs globally unique, with one rank per chain and integer draw times. Retain unmerged observations for blocking.

Set `retain_observations=True` to keep the local batch, integration weights, scaled amplitudes and operator actions in `estimate.observations`, including an independent second action when weak edges are sampled. Save each rank separately. These tensors remain on the model device and can be large. For matrix elements alone, use `estimate_subspace` directly.
