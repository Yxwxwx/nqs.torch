# Autoregressive wavefunctions

[简体中文](zh/autoregressive.md) · [Documentation](README.md)

`Transformer`, `RNN`, and `MPSRNN` factorize the Born probability distribution into a product of causal conditionals,

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

paired with an optional learned phase $\phi(x)$. `AutoregressiveSampler` draws strictly independent configurations from $|\psi(x)|^2$—eliminating Markov-chain autocorrelation and burn-in—while local energy and parameter gradients evaluate the full complex wavefunction.

```bash
python examples/autoregressive_vmc.py --model transformer
python examples/autoregressive_vmc.py --model rnn
python examples/autoregressive_vmc.py --model mps-rnn  # requires the tensor-network extra
```

```python
import torch
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2)
sampler = AutoregressiveSampler(H.space, method="tree", validate=True)
state = MCState(sampler, model, n_samples=2048, seed=42)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
VMC(H, state=state, optimizer=optimizer).run(n_steps=10)
```

## Choosing a decoder and phase architecture

Swap the model below while keeping the exact same `AutoregressiveSampler` and `VMC` driver:

- **Causal Transformer + full-configuration phase (`Transformer`, `MLPPhase`).** On sign-frustrated molecular or fermionic Hamiltonians where a 1-body additive phase cannot represent multi-site sign structure, pair the causal decoder with `MLPPhase` from `nqs_torch.models`: `Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))` (following the causal-probability / global-phase split of [QiankunNet](https://www.nature.com/articles/s41467-025-63219-2)). Eligible `float64` RTX 4090 D decoders use contiguous KV storage and fused LayerNorm during incremental inference. When restoring older checkpoints, reconstruct the original phase architecture.
- **Recurrent GRU (`RNN`).** `RNN(H.space, hidden_size=64)` shares a GRU across Born logits and local site phases (accumulating $\pi\,\mathrm{Softsign}(\cdot)$ over sites; see [Hibat-Allah et al.](https://arxiv.org/abs/2002.02973)). Pass `phase_model=module` for a separate global phase or `complex_phase=False` for positive states. Full-sequence forward passes use PyTorch's native GRU, while functional derivative transforms use explicit gate equations.
- **MPS-initialized matrix recurrence (`MPSRNN`).** `MPSRNN(H.space, mps, edges=[(0, 3)])` implements the tensor-seeded recurrence of [Wu et al.](https://arxiv.org/abs/2507.19276) from a site-ordered dense open-boundary `quimb` MPS. The constructor right-canonicalizes a copy, initializes extra long-range forward edges at zero, and releases hidden vectors immediately after their last consumer. An in-sector MPS seed reproduces the exact normalized MPS amplitudes and phases; if the seed has support outside the sector, prefix masks renormalize each step locally (use [exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps) when global sector projection of an unadapted MPS is required).

## Stabilizing early sign and amplitude training

When a configuration carries an inaccurate sign, driving its amplitude toward zero can temporarily lower the variational energy; once several prefix conditionals become tiny, Born sampling rarely revisits that configuration ([Ou et al.](https://arxiv.org/abs/2510.02051); [Jreissaty et al.](https://arxiv.org/abs/2509.12365)). Three built-in tools prevent sign-collapse bottlenecks:

- **Split amplitude/phase target velocity (`phase_scale`).** Single-state `SR`, `MinSR`, and `MatrixFreeSR` accept `phase_scale=s` (default `1.0`). Writing centered local energies as $u + i v$, the natural-gradient RHS becomes $2(u + i s v)$ while preserving the exact QGT. Disjoint amplitude and phase networks move at controlled relative target speeds, while shared trunks receive a unified preconditioned direction (explicit TDVP targets are unaffected, and multi-state solves require `phase_scale=1.0`).
- **Physical warm-start (`MPSRNN`, `autoregressive_loss`).** `MPSRNN(space, mps, init_noise=0.01)` optionally applies a one-time perturbation (RMS row norm `0.01`, default `0.0`) so exact zeros in a truncated DMRG seed do not block exploration. For general normalized models, `nqs_torch.objective.autoregressive_loss(model, x, c)` supervises distinct basis rows `x` against unnormalized real or complex CI coefficients `c`, combining Born KL divergence with teacher-weighted wrapped phase squared error referenced to the dominant determinant (pass the complete sparse CI table on each call).
- **Amplitude step warm-up.** Ramp the SGD learning rate up while scaling `phase_scale` inversely so the phase aligns before large amplitude shifts occur (when resuming from a checkpoint, instantiate the solver with the saved `phase_scale`):

```python
from nqs_torch.optimizer import MinSR

steps, warmup_steps = 500, 100
vmc = VMC(H, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.05))

for step in range(steps):
    ramp = 0.25 + 0.75 * min(step / warmup_steps, 1.0)
    vmc.optimizer.param_groups[0]["lr"] = 0.05 * ramp
    vmc.preconditioner = MinSR(diag_shift=1e-3, phase_scale=2 / ramp)
    vmc.step(diagnostics=False)
```

### Direct finite-sample phase differentiation

For deterministic fixed-support models under a Hermitian Hamiltonian with exact `connections`, `direct_energy_gradient` differentiates phase differences $\phi(y) - \phi(x)$ directly along connected edges at fixed Born samples while retaining the standard log-magnitude covariance ([direct phase differentiation](https://arxiv.org/abs/2606.13912)). This standalone first-order estimator requires neighbor backpropagation, bypasses `MinSR`, and is distinct from `local_energy(..., method="direct")`:

```python
from nqs_torch.estimator import direct_energy_gradient
from nqs_torch.gradient import trainable_parameters

optimizer.zero_grad(set_to_none=True)
energy, grads = direct_energy_gradient(H, model, state.sample(), parallel=state.parallel)
for p, g in zip(trainable_parameters(model), grads, strict=True):
    p.grad = g
optimizer.step()
state.reset()
```

## Sampling modes, exact symmetry masking, and prefix reuse

| `AutoregressiveSampler` option | Behavior |
| --- | --- |
| `method="iid"` | Draws `n_samples` independent trajectories and returns one row per draw in draw order. |
| `method="tree"` | Propagates sample counts down the prefix tree via conditional multinomial draws, returning each distinct leaf configuration once with its integer `counts`—following the exact same Born law while avoiding redundant forward passes on concentrated wavefunctions. |
| `chunk_size`, `memory_budget_bytes` | Bound concurrent prefix batches, KV decode caches, and sampler workspace. |
| `validate=True` | Audits symmetry masks, conditional normalization, and sampled $\log\psi$ against full `forward` evaluation (recommended when integrating a custom model). |

- **Enumeration-free Abelian symmetry masking.** Before normalizing each site conditional, `PrefixConstraint` masks out local states that cannot reach the target symmetry sector via a dynamic-programming table over conserved charges—enforcing exact Abelian symmetries across heterogeneous site dimensions and Hilbert spaces far beyond enumeration limits. Every reachable prefix must retain at least one legal successor with a finite logit.
- **KV caching and `torch.compile`.** On eligible `float64` V100 shapes, counted-tree sampling shares a paged KV cache across sibling branches; other shapes use contiguous KV caches (`cache="none"` recomputes prefixes, and `execution="torch"` forces the portable reference path). For fixed-shape binary pure-tensor conditionals, `AutoregressiveSampler(space, cache="none").compile()` compiles the IID rollout loop with `torch.compile`.
- **Sampler-to-estimator log reuse.** `MCState` forwards sampled center $\log\psi(x)$ directly into `local_energy`, so `method="tree"` + `method="exact"` evaluates each unique center only once (stochastic local-energy tails still draw independently per multiplicity). Setting `neighbor_cache_bytes` on `Transformer` additionally reuses shared prefix histories across compact exact neighbors.

## Supplying a custom autoregressive or recurrent decoder

Wrap any causal network via `Autoregressive(space, amplitude_model, phase_model=None)`:

- `amplitude_model` consumes right-shifted `int64[B, T]` tokens (prefixed by BOS token ID `D = max(space.dims)`) and returns real `[B, T, D]` logits; the optional `phase_model` maps complete `int64[B, L]` configurations to real `[B]` phases.
- Models that already emit normalized conditionals can implement `conditional_log_probs(prefix, *, site) -> float64[B, d_site]` (`-inf` on illegal successors) and optional `prepare_autoregressive` (see [src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py)).
- Recurrent decoders can implement `prepare_recurrent(self)` (or `@prepare_recurrent.register(MyDecoder)`) returning `RecurrentKernel(step, state_bytes, workspace_bytes)` with per-row byte bounds, where `step(token, state, *, site)` maps `int64[B]` and a batch-first state tuple (empty at site 0) to `([B, D]` logits, new state tuple`) while the sampler manages tree branching, masking, and buffer lifetime. Always verify custom decoders with `validate=True` and `cache="none"`.

---

[Autoregressive VMC](../examples/autoregressive_vmc.py) · [Exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps) · [Variational Monte Carlo](vmc.md) · [Memory budgets](memory.md)

## Mixtures of normalized densities

`AutoregressiveMixture(space, [a, b], weights=(3, 1))` from `nqs_torch.models` gives a positive wavefunction with Born probabilities 0.75 times the first distribution plus 0.25 times the second. Default weights are equal. The sampler recomputes each component's posterior weight from the prefix. Each expert must supply normalized conditionals on all reachable prefixes. This construction discards expert phases. It supports IID and tree sampling.
