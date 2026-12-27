# Samplers

[简体中文](zh/sampler.md) · [Variational Monte Carlo](vmc.md) · [Custom sampling rule](../examples/custom_sampler.py)

Samplers define transition laws or direct probability draws, while `MCState` and `MultiState` manage walker populations, cached batches, and isolated RNG streams. In recognized fixed-electron spaces, `MetropolisSampler(H.space)` automatically configures sector-preserving moves and cold burn-in without requiring an explicit bond graph or basis enumeration:

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

model = NNBF(H.space, (16,))
sampler = MetropolisSampler(H.space, n_chains=64)
state = MCState(sampler, model, n_samples=512, seed=42)
vmc = VMC(
    H,
    state=state,
    optimizer=torch.optim.SGD(model.parameters(), lr=0.025),
    preconditioner=MinSR(1e-2),
)
vmc.run(10)
```

## Chain initialization and burn-in defaults

- **Enumeration-free sector starts.** By default, each walker starts from an independent legal configuration sampled site-by-site via `H.space.constrained_proposal` (giving full support across the symmetry sector without global indexing).
- **Automatic fixed-electron proposals.** On recognized fixed-electron bases, each default sweep runs three single-excitation proposals (including a self-loop) followed by one full-sector jump, each with an exact Hastings decision (or chooses them in a 3:1 ratio when a custom `sweep_size != 4` is requested). Cold burn-in defaults to at least 16 sweeps and at least `20 * L` proposals per chain; non-electronic spaces default to one full-sector `ConstrainedRule` proposal per sweep (`rule=ConstrainedRule()` restores legacy behavior everywhere).
- **Explicit HF or CI starts.** Call `state.initialize_chains(hf)` to seed all local chains from a single determinant `[L]` (spatial occupations encoded as `0, 1, 2, 3` for `[0, α, β, αβ]`), `[C, L]` for distinct per-chain starts, or `state.initialize_chains(ci_dets, weights=ci_coeffs.abs().square())` to draw with replacement from a CI bank across all ranks (do not re-initialize chains after `load_checkpoint`; see [tools/molecular_vmc.py](../tools/molecular_vmc.py)).

## Built-in samplers

| Sampler | Target distribution and transition law |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | Uniform over all single excitations, double excitations (`include_doubles=True`), and one null move; preserves $(N_\alpha, N_\beta)$ and extra declared sector charges. |
| `MetropolisFermionHop(space, bonds=...)` | Single excitations plus one null self-loop, optionally restricted to undirected lattice `bonds` with exact degree-ratio Hastings correction $\log[(1+d(x))/(1+d(y))]$. |
| `MetropolisHamiltonian(H)` | Proposes distinct off-diagonal connected neighbors proportional to $|H_{xy}|$ using the [bra-row contract](hamiltonian.md). |
| `MetropolisSampler(space, rule=...)` | General Metropolis–Hastings (`sampling_power=2.0` for $|\psi|^2$, or tempered `< 2.0` with automatic Born importance weights). |
| `AutoregressiveSampler(space, method="tree" \| "iid")` | Independent Born draws for [autoregressive decoders](autoregressive.md) and [open-boundary MPS](tensor_network.md#sampling-an-open-boundary-mps). |
| `ExactSampler(space)` | Independent categorical Born draws over small enumerated sectors. |
| `GuidedMixture` / `NESMetropolis` | Common-measure mixture and $K$-tuple samplers for [excited-state and multi-state VMC](excited_states.md). |

## Mixing near concentrated references and lattice graphs

- **Reference-neighborhood jump tables (`from_reference`).** For concentrated molecular wavefunctions, `MetropolisSampler.from_reference(H, model, reference, n_chains=64)` freezes Born weights over an HF row `[L]` or CI bank `[N, L]` and its Hamiltonian neighbors (capped by `max_rows=65536`), then runs `(single, double, single, independent_jump)` per sweep—where the jump mixes the frozen table equally with full-sector proposals under an exact mixture Hastings ratio (include `sampler.rule[-1].fingerprint()` in checkpoint fingerprints; without `H`, `IndependentRule.from_reference(space, reference, model)` builds a singles table):

```python
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(sampler, model, n_samples=4096)
print(probe.sampling_statistics(lambda x: (x == reference).all(dim=1)))
```

- **Lattice bond proposals and custom rules.** Build bond arrays with `nqs_torch.lattice.grid_bonds` (or any two-column edge list) for `MetropolisFermionHop` or `FermionHopRule(pairs=bonds, active=...)`:

```python
from nqs_torch.lattice import grid_bonds
from nqs_torch.sampler import MetropolisFermionHop

bonds = grid_bonds((6,), periodic=True)
ring_sampler = MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)
```

Any callable `rule(space, x, *, generator) -> (proposed_x, log_q_rev_over_fwd | None)` from `nqs_torch.sampler.rules` composes cleanly: `CompositeRule((rule_a, rule_b), probabilities=(0.9, 0.1))` selects one transition randomly per chain, whereas passing a tuple `(rule_a, rule_b)` executes each transition sequentially with its own Hastings test.

## Auditing chain convergence (`sampling_statistics`)

Always verify mixing across independent starts on frozen parameters before trusting small error bars:

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
occupation = lambda x: (x[:, 0] & 1) + (x[:, 0] >> 1)
print(evaluation.sampling_statistics(occupation))
```

- **Motion and concentration.** `acceptance_rate` measures state-changing moves per post-burn-in proposal, while `static_chains` counts chains whose retained draws never changed configuration. `weight_ess` measures per-draw importance-weight efficiency, and `effective_configurations` computes $1 / \sum_u p_u^2$ after merging identical configurations across ranks (both summarize observed samples only and cannot detect unvisited modes).
- **R-hat and integrated autocorrelation.** `split_r_hat` compares within- and between-half variances across equal chain halves; `autocorrelation_time` integrates up to 32 lags on the weighted centered observable, yielding `effective_samples = max(1, weight_ess / autocorrelation_time)`. Pathological series (`frozen`, `insufficient_history` with $<4$ draws/chain, or `constant`) suppress time ESS explicitly rather than reporting spurious precision. In multi-GPU runs, call `state.sampling_statistics()` in matching order across all ranks.

## GPU fast paths and incremental proposal hooks

On eligible NVIDIA batches, `UniformExcitationRule` locates occupied and virtual orbitals via a Triton prefix scan over PyTorch random draws, active bond hops fuse edge selection and reverse-degree counting in Triton, and supported `(model, rule, device)` combinations replay Metropolis sweeps as CUDA Graphs (inspect `sampler.graph_report()`). Models or [external `nqs_torch.wavefunction` adapters](models.md#accelerating-a-custom-ansatz-without-subclassing) can also implement `prepare_metropolis(x)` to evaluate proposed log amplitudes incrementally along a trajectory (for example, large `float64` `Jastrow` batches reuse a triangular coupling matrix across sweeps).

With a standalone sampler or `MCState(memory=None)` on V100 or RTX 4090 D, a module can set `cuda_graph_safe = True` to replay its proposed log amplitudes for 64–2048 chains. The entire forward must be deterministic, capture-safe and free of side effects. Keep any changing input in registered parameters or buffers. Proposal rules and random draws still run eagerly. A prepared evaluator takes priority. Memory-managed states and deterministic-algorithm runs skip this opt-in cache.

## Single-state parallel tempering

Use `ParallelTempering(space, betas=(1, 0.5, 0), n_chains=64)` from `nqs_torch.sampler` with the same rules and sweep settings as `MetropolisSampler`. Inverse temperatures decrease strictly from one. Proposals keep the Hastings correction unscaled. The zero endpoint admits nodes. Neighbor exchanges alternate after each sweep and only the first replica contributes samples. The state stores all replicas in temperature order. Acceptance counts include all local proposals and exclude swaps. Restoring training requires the same ladder, rule and chain layout.

### Fixed-node projection

`sampler.fixed_node_step(H, guide, x, weights, shift=shift, generator=g, branch=True)`
advances a rank-local walker population using coalesced real rows and signed real
guide amplitudes in log convention. It returns new rows, unnormalized weights
and local energies on the old rows. Normalize weights between steps. Save rows,
weights and generator state together. Branching resamples within each rank.
Choose a shift yielding nonnegative diagonal mass and positive row sums.
