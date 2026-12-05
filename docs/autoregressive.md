# Autoregressive wavefunctions

[简体中文](zh/autoregressive.md) · [Documentation](README.md)

`Transformer` factorizes the Born distribution into a product of causal conditionals,

$$|\psi(x)|^2 = \prod_{i=1}^L P(x_i \mid x_{<i}), \qquad \log\psi(x) = \frac{1}{2}\sum_{i=1}^L \log P(x_i \mid x_{<i}) + i\phi(x),$$

with an optional learned phase $\phi(x)$. `AutoregressiveSampler` draws independent configurations directly from $|\psi(x)|^2$—eliminating Markov-chain autocorrelation—while local energy and parameter gradients use the full complex wavefunction.

```bash
python examples/autoregressive_vmc.py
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

---

Examples and related guides: [Custom conditional model](../examples/custom_autoregressive.py) · [Molecular autoregressive VMC and restart](../examples/molecular_autoregressive_vmc.py) · [Exact MPS sampling](tensor_network.md#sampling-an-open-boundary-mps) · [Distributed VMC](vmc.md)

In sampled VMC, a [per-rank memory budget](memory.md) can further limit the built-in sampler's decode workspace.
