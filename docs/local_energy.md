# Batch local energy

[简体中文](zh/local_energy.md) · [Documentation](README.md)

`local_energy(H, model, x)` evaluates the local energy

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)}$$

over a batch of configurations `x` (`int64[batch, sites]`) for any deterministic PyTorch `nn.Module` or callable returning `logψ[batch]` on `x.device` (real $\log\psi$ for positive states, or complex $\log|\psi| + i\phi$). Companion multi-column operator actions $e^{-s}(\hat{H}\psi_a)(x)$ for [excited-state VMC](excited_states.md) and post-VMC readout share the same estimation modes (`exact`, `semistochastic`, `systematic`, `direct`) via `apply_operator` and `apply_operator_pair`.

```python
import torch
from nqs_torch import local_energy

exact = local_energy(H, model, x, chunk_size=1024)
rng = torch.Generator(device=x.device).manual_seed(42)
sampled = local_energy(H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng)
```

Row order and repeated centers in `x` are preserved identically. Sums accumulate in `float64` or `complex128` via log-sum-exp scaling, counting the diagonal once; neighbors on a node ($\log|\psi(y)| = -\infty$) contribute zero, while a center on a node raises `ValueError` with the offending indices. Calls execute under `torch.no_grad()` without altering the model's train/eval mode.

## Choosing an estimator (`exact`, `semistochastic`, `direct`)

| `method` | Strategy and when to use |
| --- | --- |
| `exact` | Sums every nonzero matrix element $H_{xy}$. Default for sparse lattice models, small active spaces, TDVP, and reference checks (`threshold=0` always selects `exact` without touching `generator`). |
| `semistochastic` | Generates merged rows, keeps the diagonal and strong connections ($\lvert H_{xy}\rvert \ge \tau$) exact, and importance-samples the weak tail ($\lvert H_{xy}\rvert < \tau$). Recommended starting point for large molecular spaces when wavefunction evaluation dominates. |
| `systematic` | Available on `apply_operator` / `apply_operator_pair` (and `MultiState(action_method="systematic")`): replaces independent weak-tail draws with randomly shifted equally spaced quantiles over exact integer-CDF widths to reduce per-row sampling variance. |
| `direct` | Keeps a deterministic strong core and samples weak transitions directly from a precompiled proposal without enumerating full rows. Advantageous when full bra-row construction itself dominates runtime. |

For $\tau > 0$, each center with a nonempty weak tail takes `n_draws` draws (repeated rows in `x` receive independent draws). Every valid event with bra element $h$ and proposal probability $p$ contributes $\frac{h}{n_{\mathrm{draws}}\,p}\exp(\log\psi(y) - \log\psi(x))$, while Pauli-blocked or null attempts count toward `n_draws` with zero value so the estimator remains strictly unbiased without per-configuration normalization. Always benchmark `semistochastic` and `direct` **at equal wall time** against `method="exact"` on a pilot batch.

### Proposal optimizations and windowed deduplication

- **Heat-bath molecular `direct` & occupation-weighted `semistochastic`.** Fixed-electron RHF, UHF, GHF, and DHF `direct` plans evaluate singles from active occupations and sample doubles from sorted pair lists inspired by [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576). Packed molecular `semistochastic` indexes two-electron terms by conserved pair charge, scans oversized rows in bounded integer-CDF segments, and on compact GPU batches mixes $|H_{xy}|$ weights with batch-occupation weights $|H_{xy}|\prod_j\sqrt{c_j(y_j) + 1/2}$.
- **Bit-packed deduplication and caching.** Under `execution="auto"`, packed molecular and 1–2 bit operator paths filter, sample, and deduplicate targets in bit-packed form across [`MemoryPolicy`](memory.md)-bounded windows so `model` evaluates each unique configuration once per window (`execution="torch"` forces the uncompressed reference path). `chunk_size` caps model forward batches, and `amplitude_cache_bytes > 0` caches exact amplitudes across windows within one call (`cache_info={}` reports hit rates and planned limits).

## Plugging in a custom row provider

Any external object exposing `H.dtype` and `H.connections(x)` returning [`Connections`](hamiltonian.md#querying-hamiltonian-rows) works out of the box with `exact` and `semistochastic`. To dispatch a fast device-specific or bit-packed row generator without modifying `local_energy`, register `@prepare_rows.register(YourHamiltonian)` (see [examples/custom_rows.py](../examples/custom_rows.py)):

```python
import torch
from nqs_torch.hamiltonian import PackedRows, PaddedConnections, PreparedRows, prepare_rows


@prepare_rows.register(Chain)
def packed(h, *, device, execution):
    n = len(h.space.dims)
    if n > 64:
        return None  # Fall back to h.connections(x)
    mask = 1 << torch.arange(n, device=device)

    def evaluate(x):
        keys = (x * mask).sum(1)
        diag, values = h.elements(x)  # diag: [B], values: [B, n]
        return PackedRows(keys, PaddedConnections(diag, keys[:, None] ^ mask, values), 1)

    return PreparedRows(evaluate, capacity=n)
```

With `execution="auto"`, local energy, `FullSumState` and exact diagonalization use the same `prepare_rows(*, device)` hook. It may also accept `execution`. Return `None` to use `connections(x)` for a particular device. The portable `execution="torch"` path always calls `connections` directly. All external rows must have monotonically increasing or equal offsets from zero to the number of off-diagonal elements.

- **Packed layout conventions.** `bits` (`1` for binary sites, `2` for canonical 4-state `SZ` sites) places site `0` in the low bits (`nqs_torch.hilbert.pack_configurations(space, x)` returns `int64[B, words]`. Use `words[:, 0]` for one word or `words.mT` for multiple words). `evaluate(x)` may return variable-degree `PackedConnections` or fixed-width `PaddedConnections(diagonal, targets, values)` (zero-weight padding lanes are masked before model evaluation, and `capacity` bounds total slots per row to enable fused GPU reductions and multi-batch `semistochastic` event counting).
- **Custom `direct` proposals.** Implement `prepare_connections(*, threshold, device)` or register `@nqs_torch.hamiltonian.prepare_connections.register(YourType)` returning an object with `deterministic(x) -> (diagonal, strong_events)` and `draw(x, *, n_draws, generator) -> ConnectionEvents | None`.

Run the complete complex Pauli-chain verification on CPU or multi-worker `torchrun`:

```bash
python examples/custom_rows.py
torchrun --standalone --nproc-per-node=2 examples/custom_rows.py
```

---

Related: [Custom Hamiltonians](hamiltonian.md) · [Molecular Hamiltonians](molecular_local_energy.md) · [Memory budgets](memory.md)
