# Samplers

[简体中文](zh/sampler.md) · [Variational Monte Carlo](vmc.md) · [Custom sampling rule](../examples/custom_sampler.py)

Samplers define Markov transition laws or direct Born draws, while `MCState` and `MultiState` manage walker populations, cached batches, and isolated RNG streams. In recognized fixed-electron spaces, `MetropolisSampler(H.space)` automatically configures sector-preserving moves and cold burn-in without requiring an explicit bond graph or basis enumeration:

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import NNBF
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import MetropolisSampler
from nqs_torch.vqs import MCState

# Given any fixed-electron Hamiltonian H (e.g. from examples/spin_adapted_vmc.py):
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
- **Automatic fixed-electron proposals.** On recognized fixed-electron bases, each default sweep runs three single-excitation proposals (including a self-loop) followed by one full-sector jump, each with an exact Hastings decision (or chooses them in a 3:1 ratio when `sweep_size != 4`). Cold burn-in defaults to at least 16 sweeps and `20 * L` proposals per chain (`rule=ConstrainedRule()` restores uniform full-sector jumps everywhere).
- **Explicit HF or CI starts.** Call `state.initialize_chains(hf)` to seed all local chains from one determinant `[L]` (spatial occupations `0, 1, 2, 3` for `[0, α, β, αβ]`), `[C, L]` for distinct per-chain starts, or `state.initialize_chains(ci_dets, weights=ci_coeffs.abs().square())` to draw from a CI bank across ranks (do not re-initialize chains after `load_checkpoint`).

## Built-in samplers

For a single wavefunction, `Sampler[State]` describes the state passed between calls.
`sample(model, n_samples=n, generator=rng, state=previous)` returns a `SampleBatch` and
the next state. Keep the generator and state together when resuming a trajectory.
`ExactSampler` and `AutoregressiveSampler` use `Sampler[None]`.
`MetropolisSampler` and `ParallelTempering` use `Sampler[SamplerState]`. A request for
zero draws leaves the supplied state unchanged. In a compressed tree batch,
`counts.sum()` gives the number of draws and `len(configurations)` counts distinct leaves.

| Sampler | Target distribution and transition law |
| --- | --- |
| `MetropolisSampler(space, rule=UniformExcitationRule())` | Uniform over single excitations, double excitations (`include_doubles=True`), and one null move; preserves $(N_\alpha, N_\beta)$ and declared sector charges (`sampling_power=2.0` for $|\psi|^2$, or `< 2.0` tempered with automatic Born importance weights). |
| `MetropolisFermionHop(space, bonds=...)` | Single excitations plus one null self-loop restricted to undirected `bonds` with exact degree-ratio Hastings correction. |
| `MetropolisHamiltonian(H)` | Proposes distinct off-diagonal connected neighbors proportional to $|H_{xy}|$ via the [bra-row contract](hamiltonian.md). |
| `ParallelTempering(space, betas=(1.0, 0.5, 0.0))` | Single-state replica-exchange Metropolis across a strictly decreasing inverse-temperature ladder (`betas[0] == 1`; `0` admits nodes), alternating neighbor exchanges after each sweep and collecting samples from the $\beta = 1$ replica. |
| `AutoregressiveSampler(space, method="tree" \| "iid")` | Independent Born draws for [autoregressive decoders](autoregressive.md) and [open-boundary MPS](tensor_network.md#sampling-an-open-boundary-mps). |
| `ExactSampler(space)` | Independent categorical Born draws over small enumerated sectors. |
| `GuidedMixture` / `NESMetropolis` | Common-measure mixture and $K$-tuple samplers for [excited-state and multi-state VMC](excited_states.md). |

## Mixing near concentrated references, lattice graphs, and walker projection

- **Reference-neighborhood jump tables (`from_reference`).** For concentrated molecular states, `MetropolisSampler.from_reference(H, model, reference, n_chains=64)` freezes Born weights over an HF row `[L]` (e.g. `reference = torch.tensor([3, 3, 0, 0])`) or CI bank `[N, L]` and its Hamiltonian neighbors (`max_rows=65536`), mixing the frozen table equally with full-sector jumps under an exact mixture Hastings ratio (include `sampler.rule[-1].fingerprint()` in checkpoint fingerprints):

```python
reference = torch.tensor(
    [3, 0], dtype=torch.int64
)  # doubly-occupied HOMO in [0, alpha, beta, alpha-beta]
sampler = MetropolisSampler.from_reference(H, model, reference, n_chains=64)
probe = MCState(sampler, model, n_samples=4096, seed=7)
```

- **Lattice bond proposals and custom rules.** Pair `nqs_torch.lattice.grid_bonds` with `MetropolisFermionHop(H.space, bonds=bonds, n_chains=64)`, or compose any callable `rule(space, x, *, generator) -> (proposed_x, log_q_rev_over_fwd | None)` via `CompositeRule((rule_a, rule_b), probabilities=(0.9, 0.1))` (random per-attempt choice) or an ordered tuple `(rule_a, rule_b)` (sequential per-move Hastings tests). See [examples/custom_sampler.py](../examples/custom_sampler.py).
- **Fixed-node walker projection (`fixed_node_step`).** For projector-style walker populations under coalesced real Hamiltonian rows and a signed real log-guide:

```python
from nqs_torch.sampler import fixed_node_step

new_rows, weights, eloc = fixed_node_step(
    H, guide, x, weights, shift=shift, generator=rng, branch=True
)
weights = weights / weights.sum()
```

Choose `shift` so diagonal mass is nonnegative and row sums remain positive, and checkpoint `(rows, weights, rng)` together.

## Auditing chain convergence (`sampling_statistics`)

Always verify mixing across independent starts on frozen parameters before trusting small error bars:

```python
evaluation = MCState(sampler, model, n_samples=4096, seed=43)
occupation = lambda x: (x[:, 0] & 1) + (x[:, 0] >> 1)
stats = evaluation.sampling_statistics(occupation)
print(stats.acceptance_rate, stats.split_r_hat, stats.autocorrelation_time, stats.effective_samples)
```

`sampling_statistics` reports state-changing `acceptance_rate`, `static_chains`, `weight_ess`, deduplicated `effective_configurations` ($1/\sum_u p_u^2$), two-half `split_r_hat`, and 32-lag integrated `autocorrelation_time` (explicitly flagging `frozen`, `insufficient_history`, or `constant` series instead of reporting spurious ESS). Call `sampling_statistics` in matching order across all ranks in multi-GPU runs.

## GPU fast paths and incremental proposal hooks

On eligible NVIDIA batches, `UniformExcitationRule` and bond hops run in Triton, and capture-safe models (`model.cuda_graph_safe = True` or built-in ansätze) replay fixed-shape Metropolis proposal sweeps as CUDA Graphs within `MemoryPolicy` limits (inspect `sampler.graph_report()` or `state.memory_report()["sampler_graph"]`). Models and [`nqs_torch.wavefunction` adapters](models.md#accelerating-a-custom-ansatz-without-subclassing) can also implement `prepare_metropolis(x)` for trajectory-local incremental updates.

---

Related: [Variational Monte Carlo](vmc.md) · [Excited states and multi-state VMC](excited_states.md) · [Custom sampling rule](../examples/custom_sampler.py)
