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
sampled = local_energy(H, model, x, method="direct", threshold=0.01, n_draws=100, generator=rng)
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

For large systems, start with `semistochastic` and a positive threshold. Try `direct` when forming the full row dominates. If most of the time goes into evaluating distinct neighbors, reducing row construction alone buys little. Compare error **at equal time** against an exact subset. The two proposals can have different variances at the same draw count.

Molecular `direct` evaluates singles from the current occupations. For doubles it uses the sorted pair lists of [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576). The cutoff here is on the matrix element itself. It partitions work, leaving the entire weak tail in the probability law. Eligible GPU plans compact the above-threshold lists of occupied pairs, then use spare slots to reject Pauli conflicts among the largest weak integrals before sampling. A draw outside this prefix can still be blocked. Changes in proposal layout or backend can change individual draws at the same seed.

Fixed-electron RHF, UHF, GHF, and DHF Hamiltonians support molecular direct proposals, including compatible symmetry sectors. For a custom operator string whose symmetry conservation relies on cancellation between distinct paths, use `semistochastic` instead of `direct`. See [examples/semistochastic_local_energy.py](../examples/semistochastic_local_energy.py) (requires `--extra pyscf`) for a side-by-side comparison of per-row estimates and errors.

The same three modes are available for multi-column `apply_operator` and `MultiState.action_method`. Packed molecular semistochastic rows store two-electron interactions by conserved pair charge and can scan large candidate rows in bounded segments. The segmented path uses the original integer CDF and draw probabilities. Direct mode uses the Hamiltonian's proposal across all columns.

For `semistochastic` estimates in `local_energy` and multi-column `apply_operator`, compact NVIDIA batches can use a second proposal that favors occupations frequent in the current centers. Write $c_j(a)$ for the count of label $a$ at site $j$. The kernel mixes the normalized weak weights $|H_{xy}|$ and $|H_{xy}| \prod_j \sqrt{c_j(y_j)+1/2}$ equally. It uses the actual integer CDF intervals to correct the original signed or complex coefficients. The proposal is fixed before the draws. Changing the batch or available workspace can change individual draws. Large tables and multiword configurations keep the magnitude proposal. Compare variance against exact action for your model.

## Performance controls and deduplication

- **Execution dispatch.** Leave `execution="auto"` to select packed kernels and fused reductions based on device, dtype, layout, and row width. Pass `execution="torch"` to run the portable PyTorch tensor path as a numerical reference.
- **Pre-decode filtering.** On supported packed molecular paths, weak events are filtered and sampled in bit-packed form before decoding target configurations. Molecular direct proposals rank excitation candidates by integral magnitude and pre-filter occupation conflicts in a bounded high-weight prefix while keeping the full weak tail represented in the proposal.
- **Windowed deduplication.** Packed events stream in bounded memory windows; shared target configurations within each window are evaluated by `model` only once, while each event retains its own matrix element, probability, and parent row index for the final reduction.
- **Batching and caching.** `chunk_size` caps the batch size passed to each model forward call. Setting `amplitude_cache_bytes > 0` optionally caches exact configuration amplitudes across windows within a single `local_energy` call; pass `cache_info={}` to inspect hit counts and forward evaluations. Static Hamiltonian tables persist across calls, whereas cached amplitudes are scoped strictly to the current call.

For multi-GPU runs, shard center configurations across ranks and pass a rank-specific `torch.Generator`. The [VMC driver](vmc.md) manages this partitioning and the subsequent weighted reductions automatically. For memory-constrained evaluations, pass a [`MemoryPolicy`](memory.md) to bound row windows and forward chunks independently.

All three methods can lower real local operator strings to occupation tests, bit flips and sign masks on eligible NVIDIA devices. Each local transition must admit a fixed flip and a parity sign over one or two bits per site. Other operators keep their existing row evaluator.

## Plugging in a custom row provider

For `exact` and `semistochastic`, a custom Hamiltonian needs a `dtype` attribute and `connections(x)` returning [`Connections`](hamiltonian.md#querying-hamiltonian-rows). The query may accept an `execution` keyword. The estimator deduplicates configurations and reuses the shared reduction for eligible compact exact rows. Supplying a compatible `Space` as `H.space` lets deduplication use its local dimensions.

Provide a `prepare_rows(*, device, execution)` method, or register an adapter with `nqs_torch.hamiltonian.prepare_rows.register(YourType)`, to select a device-specific row generator once per call. Return `PreparedRows(evaluate, capacity=...)` with a batched evaluator that returns the same exact bra rows. `capacity` is an optional upper bound on the nonzero off-diagonal count of any row. It bounds scratch usage and lets eligible NVIDIA layouts use fused segmented reduction. Return `None` to use `connections`. Select `execution="torch"` to compare with the portable query.

The evaluator can return `Connections` or `PackedRows(centers, PackedConnections(diagonal, row_offsets, states, values), bits)`. Packed rows use one signed `int32` or `int64` word per configuration or target. The first site occupies the lowest bits, with one or two bits per site. Keep all tensors on the input device, and use CSR offsets from zero through the total number of off-diagonal coefficients. The estimator handles decoding, wavefunction evaluation, and reduction. [Runnable packed-row adapter](../examples/custom_hamiltonian_rows.py).

For `direct`, implement `prepare_connections(*, threshold, device)` or register an adapter with `nqs_torch.hamiltonian.prepare_connections.register(YourType)`. Return a proposal with two methods.

- `deterministic(x)` returns the diagonal and a `ConnectionEvents` containing all deterministic off-diagonal events.
- `draw(x, *, n_draws, generator)` returns `None` for an empty tail or `ConnectionEvents` with actual bra coefficients and unconditional log probabilities. Set `count` when merging repeated occurrences of the same event. Both `local_energy` and `apply_operator` accept arbitrary event order and apply the multiplicity once.

A proposal may implement `sample_events(x, *, n_draws, generator)` to return `(diagonal, strong, weak)` in one pass. A full-row provider alone supports `exact` and `semistochastic`. Selecting `direct` requires a proposal.
