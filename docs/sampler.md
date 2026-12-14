# Sampling wavefunctions

[简体中文](zh/sampler.md) · [VMC](vmc.md) · [Runnable six-site Hubbard example](../examples/fermion_sampling.py) · [Slater sampling](../examples/slater_sampling.py)

The sampler defines transitions. `MCState` owns the walkers, samples and random streams. A deterministic PyTorch model maps integer rows `[B,L]` to real or complex log amplitudes `[B]`. For a fixed electron count, start without specifying a rule or graph.

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = NNBF(H.space, (16,))
sampler = MetropolisSampler(H.space, n_chains=64)
optimizer = torch.optim.SGD(model.parameters(), lr=0.025)
state = MCState(model, sampler, n_samples=512, seed=42)
vmc = VMC(H, state=state, optimizer=optimizer, preconditioner=MinSR(1e-2))
vmc.run(10)
```

### Initialization and warmup

- By default each chain starts at a random legal configuration. At each site the sampler draws uniformly among local IDs that can reach the requested sector. Every legal row has support, with generally unequal probabilities. No enumeration is required. Model parameters are initialized separately.
- In a recognized fixed-electron basis a sweep tries three single excitations (including a possible null) and one full-sector jump. Each has its own Hastings test. For an explicit size other than four, each attempt independently selects these kernels in a 3 to 1 ratio. The default cold discard covers at least 16 sweeps and at least `20 * L` attempts. Check this heuristic on a frozen model. Other spaces default to one full-sector proposal per sweep.
- `state.initialize_chains(hf)` copies one row `[L]` across chains. Pass `[C,L]` for individual local starts. Encode spatial occupations as `0,1,2,3` for empty, α, β and doubly occupied. For a CI bank, `state.initialize_chains(det, weights=ci.abs().square())` draws with replacement. The weights only affect initialization. All ranks participate and retain the previous state on validation failure. Skip initialization after checkpoint restore. See the [N₂ example](../examples/molecular_vmc.py).
- To replay the previous default, specify `rule=ConstrainedRule()` and the original sweep and warmup counts. Explicit rules retain a default of 16 cold sweeps. Compare distinct starts at frozen weights before trusting short, flat traces.

## Choose a transition

| Sampler | Law and assumptions |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | Uniform over all singles, doubles and one null move. Fixed spin projection preserves both spin populations. Extra charges are checked against the sector. |
| `MetropolisFermionHop(space)` | Singles and one null move. Optional `bonds` restricts active hops to the listed site pairs. Duplicate undirected bonds count once. |
| `MetropolisHamiltonian(H)` | Propose distinct off-diagonal neighbors in proportion to absolute matrix elements. Requires `H.space` and the [row contract](hamiltonian.md). Isolated rows stay put. |
| `MetropolisSampler(space, rule=rule)` | Custom Metropolis–Hastings. The `ConstrainedRule` proposes across the sector without enumerating it. |
| `AutoregressiveSampler(space, method="tree")` | Independent Born draws represented by unique leaves with occurrence counts. Use `method="iid"` for individual draws. See [conditional models](autoregressive.md). |
| `ExactSampler(space)` | Independent categorical draws on a small, explicitly enumerated sector. |

## Mixing near a reference determinant

For concentrated states, supply an HF determinant `[L]` or a CI bank `[N,L]` on the model device. Freeze Born weights on these rows and their Hamiltonian neighbors at construction time. Each sweep then tries a single, a double, a single and one independent jump.

```python
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(model, sampler, n_samples=4096)
print(probe.sampling_statistics(lambda x: (x == reference).all(dim=1)))
```

The example measures one reference occupation. The jump draws equally from the table and the full sector, with the complete mixture in the Hastings ratio. The `max_rows` cap (65,536) checks declared capacity up front and actual neighbor counts before deduplication. For a custom H without a bound, the returned rows must first fit in memory. To resume, rebuild from the same model snapshot and include `sampler.rule[-1].fingerprint()` in the checkpoint fingerprint. With only a space, `IndependentRule.from_reference(space, reference, model)` builds a table of singles.

## Optional lattice bonds

`nqs_torch.lattice.grid_bonds` returns a two-column integer array. The Hamiltonian and the sampler can share a bond list or use different ones. External graphs can supply site pairs via `bonds=g.edges()`. For a six-site ring use

```python
from nqs_torch.lattice import grid_bonds
from nqs_torch.sampler import MetropolisFermionHop

bonds = grid_bonds((6,), periodic=True)
ring_sampler = MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)
```

For bond hops, let $d(x)$ count active hops before testing extra sector constraints. The log Hastings correction is $\log[(1+d(x))/(1+d(y))]$. Forbidden trials are rejected. The self loop avoids a period-two walk. The existing `FermionHopRule(pairs=bonds)` draws from all edges, including blocked hops, with a symmetric proposal. Both preserve each spin population on four-state sites. A connected lattice need not connect the nonzero support, especially with extra charges or exact nodes.

Import proposal rules from `nqs_torch.sampler.rules`. A callable `rule(space, x, *, generator)` returns a proposed int64 batch and either real `log(q_reverse/q_forward)[B]` or `None` for symmetry. Use the supplied generator and keep the input unchanged. A zero reverse probability gives negative infinity. For example, `CompositeRule((FermionHopRule(bonds, active=True), ConstrainedRule()), (9, 1))` randomly selects one independently corrected transition per chain. A tuple of rules instead runs each transition in order. Each component preserves the target. Their ordered composition need not be reversible.

## Diagnose before trusting the result

A sweep contains `sweep_size` attempts per chain. The first call discards `n_discard` sweeps. Later calls refresh the current log amplitudes and discard `n_rethermalize` sweeps (default zero). `state.reset(chains=True)` starts new chains. Save the bonds, rule, order and thermalization settings in the checkpoint fingerprint.

At fixed parameters, collect fresh chains with a separate seed. Here the observable is the number of electrons on site zero, encoded as up plus twice down.

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
print(evaluation.samples.shape)  # (64, 64, 6) on one rank
print(evaluation.samples[0, 0])


def occupation(x):
    return (x[:, 0] & 1) + (x[:, 0] >> 1)


print(evaluation.sampling_statistics(occupation))
```

- `acceptance_rate` counts state changes per attempted move after burn-in. `static_chains` counts repeatedly observed chains with no change between retained draws. A chain can move within a sweep and return to its starting point.
- `weight_ess` treats counts as separate occurrences. `effective_configurations` is the reciprocal sum of squared normalized masses after merging identical configurations across ranks. Both describe the observed batch. Neither measures unseen probability.
- `split_r_hat` compares within- and between-half variances for the real observable under the sampling law. The classical split uses equal lengths from both ends of each chain. The autocorrelation estimate uses the weighted centered observable, up to 32 lags by default. `effective_samples` divides weight ESS by the estimated autocorrelation time, floored at one draw.
- `frozen`, `insufficient_history` (fewer than four draws on the shortest chain) and `constant` suppress the time ESS. A constant within-chain observable with different chain means gives infinite R-hat. `observed` does not certify convergence. Compare independent starts and monitor several observables. Missing chain IDs imply independent draws.

Diagnostics are opt-in. `state.sampling_statistics()` uses the current batch and group. In distributed runs all ranks must read samples and request diagnostics in the same order. Sample count is global and chain count is per rank. Exact coverage gathers the locally distinct rows on each rank. Use a bounded diagnostic batch. With `sampling_power < 2`, MCState shares the weight shift across ranks. Direct sampler calls require the same group on the sampler itself.

## Fast paths

For supported NVIDIA batches, `UniformExcitationRule` uses a Triton prefix scan to locate occupied and empty orbitals from the same PyTorch random draws. Other layouts use the portable implementation. Eligible NVIDIA batches fuse active-edge selection and reverse counting in Triton. CUDA Graph replay is limited to supported model, rule, device and generator combinations. `sampler.graph_report()` reports capture and fallback decisions when available. Ordinary PyTorch remains the default fallback.

For repeated proposals a model or [external adapter](models.md) can implement `prepare_metropolis(x)`. It returns a callable `evaluate(current, log_psi, proposed)` that computes absolute proposed log amplitudes, including phase. Returning `None` from either call uses ordinary forward evaluation. Rebuild the prepared data for every sampling call. Never assume that the previous proposal was accepted. Hooks and lowered precision use ordinary evaluation. Large FP64 Jastrow batches reuse a triangular matrix throughout the trajectory to avoid expanding every pair per chain.
