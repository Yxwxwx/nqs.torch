# Batch local energy

[简体中文](zh/local_energy.md) · [Documentation](README.md)

`local_energy(H, model, x)` evaluates the local energy

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)}$$

for a batch of configurations `x` (`int64[batch, sites]`). `model` can be any deterministic PyTorch `nn.Module` or callable returning `logψ[batch]` on the device of `x`: real outputs represent strictly positive amplitudes ($\log\psi$), while complex outputs represent $\log|\psi| + i\phi$.

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x, chunk_size=1024)
rng = torch.Generator(device=x.device).manual_seed(42)
sampled = local_energy(
    H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng
)
```

Output ordering and repeated rows in `x` are preserved exactly. Reductions accumulate in `float64` or `complex128` using log-sum-exp scaling, with the diagonal term included once. Neighbors at a wavefunction node ($\log|\psi(y)| = -\infty$) contribute zero, whereas a center configuration on a node raises a `ValueError` listing the offending row indices. Evaluation runs under `torch.no_grad()` and leaves the caller's train/eval mode untouched.

## Choosing an estimator

| `method` | Strategy |
| --- | --- |
| `exact` | Sums every nonzero matrix element $H_{xy}$. Default choice for sparse lattice rows, small molecules, and reference checks. |
| `semistochastic` | Generates and merges each full row first. Keeps the diagonal and strong off-diagonals ($\lvert H_{xy}\rvert \ge \tau$) exact, then importance-samples the weak tail ($\lvert H_{xy}\rvert < \tau$) by magnitude. |
| `direct` | Avoids enumerating weak off-diagonal connections altogether: keeps a deterministic core and draws weak events directly from a precompiled proposal (excitation tables for molecular Hamiltonians, or coefficient-bounded operator paths for custom Hamiltonians). |

Setting `threshold=0` always selects exact evaluation without touching `generator`. For a positive threshold $\tau$, each center configuration that has a weak tail takes `n_draws` independent attempts with replacement. Every valid event with actual bra coefficient $h$ and unconditional proposal probability $p$ contributes

$$\frac{h}{n_{\mathrm{draws}}\,p}\,\exp\!\bigl(\log\psi(y) - \log\psi(x)\bigr).$$

Null attempts (such as Pauli-blocked excitations in `direct` mode) still count toward `n_draws` and contribute zero; keeping them in the unconditional probability law $p$ ensures the estimator stays unbiased without having to normalize over valid transitions for every configuration. Repeated rows in `x` receive independent random draws. To choose `threshold` and `n_draws` for a new system, benchmark both wall time and estimator error on a small pilot batch against `method="exact"`.

Fixed-electron RHF, UHF, GHF, and DHF Hamiltonians support molecular direct proposals, including compatible symmetry sectors. For a custom operator string whose symmetry conservation relies on cancellation between distinct paths, use `semistochastic` instead of `direct`. See [examples/semistochastic_local_energy.py](../examples/semistochastic_local_energy.py) (requires `--extra pyscf`) for a side-by-side comparison of per-row estimates and errors.

## Performance controls and deduplication

- **Execution dispatch.** Leave `execution="auto"` to select packed kernels and fused reductions based on device, dtype, layout, and row width. Pass `execution="torch"` to run the portable PyTorch tensor path as a numerical reference.
- **Pre-decode filtering.** On supported packed molecular paths, weak events are filtered and sampled in bit-packed form before decoding target configurations. Molecular direct proposals rank excitation candidates by integral magnitude and pre-filter occupation conflicts in a bounded high-weight prefix while keeping the full weak tail represented in the proposal.
- **Windowed deduplication.** Packed events stream in bounded memory windows; shared target configurations within each window are evaluated by `model` only once, while each event retains its own matrix element, probability, and parent row index for the final reduction.
- **Batching and caching.** `chunk_size` caps the batch size passed to each model forward call. Setting `amplitude_cache_bytes > 0` optionally caches exact configuration amplitudes across windows within a single `local_energy` call; pass `cache_info={}` to inspect hit counts and forward evaluations. Static Hamiltonian tables persist across calls, whereas cached amplitudes are scoped strictly to the current call.

For multi-GPU runs, shard center configurations across ranks and pass a rank-specific `torch.Generator`. The [VMC driver](vmc.md) manages this partitioning and the subsequent weighted reductions automatically.

## Plugging in a custom row provider

Any object can stand in for `H` in `local_energy`:

- For `exact` or `semistochastic`, expose a `dtype` attribute and `connections(x, *, execution="auto")` returning a [`Connections`](hamiltonian.md#querying-hamiltonian-rows) object with merged, nonzero off-diagonal entries.
- To also support `direct`, implement `prepare_connections(*, threshold, device)` returning a plan with `deterministic(x)` and `draw(x, *, n_draws, generator)`. `draw` must return `ConnectionEvents` carrying the actual bra coefficient and the unconditional log probability of each attempt (accounting for null attempts).

The exact `Connections` and `ConnectionEvents` definitions live in [src/nqs_torch/hamiltonian/__init__.py](../src/nqs_torch/hamiltonian/__init__.py).
