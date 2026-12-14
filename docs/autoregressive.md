# Autoregressive wavefunctions

[简体中文](zh/autoregressive.md) · [Documentation](README.md)

`Transformer`, `RNN` and `MPSRNN` factorize the Born distribution into a product of causal conditionals,

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

with an optional learned phase $\phi(x)$. `AutoregressiveSampler` draws independent configurations directly from $|\psi(x)|^2$—eliminating Markov-chain autocorrelation—while local energy and parameter gradients use the full complex wavefunction.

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
state = MCState(model, sampler, n_samples=2048, seed=42)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
VMC(H, state=state, optimizer=optimizer).run(n_steps=10)
```

## Choosing a decoder

Swap the model in the example above without changing the sampler or VMC driver.

- **Transformer.** For molecular signs, use `Transformer(H.space, phase_model=MLPPhase(H.space.dims, hidden_sizes=(32,)))` from `nqs_torch.models`. Following [QiankunNet](https://www.nature.com/articles/s41467-025-63219-2), the causal network determines the probabilities and a separate network sees the complete configuration. The molecular example uses this phase. Restore older checkpoints with their original phase architecture. Eligible FP64 RTX 4090 D decoders use contiguous KV storage and fused normalization during incremental inference.
- **GRU.** `RNN(H.space, hidden_size=64)` shares a GRU between Born logits and local phases. The phase is the sum of π times Softsign of each selected phase output. Set `phase_model=module` to use a separate phase. Use `complex_phase=False` for positive wavefunctions. The decoder uses PyTorch GRU for sequence evaluation and explicit gates for function transforms. See [Hibat-Allah et al.](https://arxiv.org/abs/2002.02973).
- **MPS initialization.** `MPSRNN(H.space, mps, edges=[(0, 3)])` implements the matrix recurrence of [Wu et al.](https://arxiv.org/abs/2507.19276). Pass a dense open-boundary quimb MPS in site order. The model right-canonicalizes a copy, starts extra forward links at zero and retains hidden vectors only until their last use. A sector-pure seed reproduces the normalized MPS, including its phase. With support outside the sector, masks renormalize each prefix locally. For global projection use [exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps).

## Stabilizing early training

When a configuration has the wrong sign, suppressing its magnitude can lower the energy temporarily. Several small conditional probabilities can then make the configuration practically invisible to Born sampling. Track conditional probabilities and relative phases along important prefixes. See [Ou et al.](https://arxiv.org/abs/2510.02051) and [Jreissaty et al.](https://arxiv.org/abs/2509.12365).

- **Two rates in one SR solve.** For single-state VMC, `SR`, `MinSR` and `MatrixFreeSR` accept `phase_scale` (default 1). Given centered local energies $u+iv$, the target becomes $2(u+i\,s v)$ with the full QGT unchanged. Separate networks can move at different rates. Shared parameters receive a joint direction. The scale $s$ sets a target velocity. Projection, regularization and the optimizer determine the actual step. The standard fused MCState path reports the norm of this effective force. Explicit TDVP targets are unchanged. Multi-state solves reject nondefault scales.
- **Physical initialization.** `MPSRNN(space, mps)` preserves a normalized in-sector seed. Exact zeros in a truncated seed can block exploration. Optional `init_noise=0.01` perturbs canonical tensors once with RMS row norm 0.01. Zero is the default. For other normalized models, pass distinct rows and unnormalized real or complex CI coefficients in the same basis to `nqs_torch.objective.autoregressive_loss(model, x, c)`. It adds Born KL to the teacher-weighted squared wrapped phase error relative to the largest coefficient. Zero coefficients are ignored. All other rows need nonzero model support. Pass the complete sparse table because teacher weights normalize on each call.
- **Warm-up.** The [standalone example](../examples/autoregressive_sr.py) imports a short quimb DMRG run. Add `--distill` to transfer sampled coefficients to a GRU. With SGD, ramp up the amplitude step while holding the phase target speed fixed. For restart, construct the solver with the saved `phase_scale` and resume scheduling from the restored iteration.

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

### Phase gradients with finite samples

[Direct phase differentiation](https://arxiv.org/abs/2606.13912) differentiates phase differences along edges at fixed Born samples and retains the magnitude covariance. Use a deterministic model with fixed support and a Hermitian Hamiltonian with exact `connections`. This requires neighbor backpropagation and can increase variance near an eigenstate. The standalone optimizer step below bypasses MinSR. It is independent of the local-energy `method="direct"` setting.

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

## Sampling modes, symmetry masking, and memory

| Option | Behavior |
| --- | --- |
| `method="iid"` | Draws `n_samples` configurations independently and returns one row per draw in draw order. |
| `method="tree"` | Propagates sample counts down the prefix tree via conditional multinomial draws, returning each distinct leaf configuration once together with its integer multiplicity. The empirical distribution follows the exact same Born law while avoiding redundant evaluations on concentrated wavefunctions. |
| `chunk_size`, `memory_budget_bytes` | Cap concurrent prefix batch sizes and bound decode caches, outputs, and sampler workspace. Model parameters and PyTorch's caching allocator carry separate memory costs. |
| `validate=True` | Cross-checks symmetry masks, conditional normalization, and sampled log amplitudes against full `forward` evaluation. Enable this when wiring up a new custom model. |

Before each conditional distribution is normalized, `H.space` masks out local successors that cannot reach the declared symmetry sector. Because reachability is tracked through a dynamic-programming table over conserved charges rather than a global basis index, exact symmetry enforcement works on heterogeneous site dimensions and Hilbert spaces far too large to enumerate. Every reachable prefix must have at least one legal successor with a finite logit.

## Prefix reuse and compilation

- **KV caching.** On eligible `float64` V100 shapes, counted-tree sampling uses a paged KV cache shared across sibling branches so each prefix writes its attention history once and descendants read ancestor pages. Other shapes use a contiguous KV cache by default. Pass `cache="none"` to recompute prefixes, or set `execution="torch"` on both model and sampler for a portable reference run (note that changing cache or execution settings can alter the order in which RNG values are consumed).
- **Compiled binary IID rollouts.** For fixed-shape binary systems whose conditionals are pure tensor operations, `AutoregressiveSampler(space, cache="none").compile()` compiles the IID rollout loop with `torch.compile`. Measure first-step compilation overhead separately.
- **Sampler-to-estimator reuse.** `MCState` can forward sampled center log amplitudes directly into the current `local_energy` call. With `method="tree"` and exact local energy, each unique center is evaluated once; with stochastic local-energy estimators, every occurrence still receives its own independent weak-tail draws. For compact exact Hamiltonian rows, passing `neighbor_cache_bytes` to `Transformer(...)` lets neighbors reuse shared prefix histories.

## Supplying a custom autoregressive network

Wrap any causal network with `Autoregressive(space, amplitude_model, phase_model=None)`:

- `amplitude_model` receives right-shifted `int64[B, T]` tokens starting with a BOS token equal to the largest local site dimension `D`, and returns real `[B, T, D]` logits.
- The optional `phase_model` receives complete `int64[B, L]` configurations and returns one real phase per row.

If you already have a model that produces normalized conditionals directly, implement `conditional_log_probs(prefix, *, site)` returning same-device `float64[B, d_site]` with `-inf` for illegal successors. To also support incremental cached decoding, implement `prepare_autoregressive` as defined in [src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py).

For a recurrent amplitude decoder, implement `prepare_recurrent(self)` or register `@prepare_recurrent.register(MyDecoder)` from `nqs_torch.wavefunction`. Return `RecurrentKernel(step, state_bytes, workspace_bytes)` with byte bounds per live row. The call `step(token, state, *, site)` consumes `int64[B]` (BOS first, then the previous ID) and an initially empty tuple. Return real logits `[B,D]` and a tuple of batch-first tensors on the same device. The sampler handles branching, masks and state lifetime. Use `validate=True` and compare with `cache="none"` before relying on the adapter.

---

Examples and related guides: [Custom conditional model](../examples/custom_autoregressive.py) · [Molecular autoregressive VMC and restart](../examples/molecular_autoregressive_vmc.py) · [Exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps) · [Distributed VMC](vmc.md) · [Memory budgets](memory.md)
