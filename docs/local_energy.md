# Batch local energy

[简体中文](zh/local_energy.md) · [Documentation](README.md)

`local_energy(H, model, x)` evaluates the local energy

$$E_{\mathrm{loc}}(x) = \frac{(H\psi)(x)}{\psi(x)} = \sum_y H_{xy}\,\frac{\psi(y)}{\psi(x)}$$

over a batch of configurations `x` (`int64[batch, sites]`) for any deterministic PyTorch `nn.Module` or callable returning `logψ[batch]` on `x.device` (real $\log\psi$ for positive states, or complex $\log|\psi| + i\phi$). Companion multi-column operator actions $e^{-s}(\hat{H}\psi_a)(x)$ for [excited-state VMC](excited_states.md) share the same three estimation modes via `apply_operator` and `apply_operator_pair`.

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
| `direct` | Keeps a deterministic strong core and samples weak transitions directly from a precompiled proposal without enumerating full rows. Advantageous when full bra-row construction itself dominates runtime. |

For $\tau > 0$, each center with a nonempty weak tail takes `n_draws` independent draws with replacement (repeated rows in `x` receive independent draws). Every valid event with bra element $h$ and unconditional proposal probability $p$ contributes

$$\frac{h}{n_{\mathrm{draws}}\,p}\,\exp\!\bigl(\log\psi(y) - \log\psi(x)\bigr),$$

while Pauli-blocked or null attempts count toward `n_draws` with zero value so the estimator remains strictly unbiased without per-configuration normalization. Always benchmark `semistochastic` and `direct` **at equal wall time** against `method="exact"` on a pilot batch.

### Proposal optimizations for molecular and multi-state actions

- **Heat-bath molecular `direct` proposals.** Supported across fixed-electron RHF, UHF, GHF, and DHF Hamiltonians (and compatible symmetry sectors): single excitations evaluate from active occupations, while doubles sample sorted pair lists inspired by [heat-bath CI](https://github.com/sanshar/Dice/blob/f0f0850de73f2f02953ff6552315889d47255b6f/SHCI/SHCIgetdeterminants.cpp#L510-L576). Eligible GPU plans compact above-threshold lists and pre-screen Pauli conflicts in a high-weight weak prefix while keeping the full weak tail in the probability law (for custom operator strings whose symmetry conservation relies on multi-path cancellation, use `semistochastic`).
- **Occupation-weighted `semistochastic` and segmented multi-column scans.** Packed molecular `semistochastic` stores two-electron terms by conserved pair charge and scans oversized candidate rows in bounded segments under exact integer-CDF probabilities. On compact NVIDIA batches, `local_energy` and `apply_operator` can also mix magnitude weights $|H_{xy}|$ equally with batch-occupation-weighted proposals $|H_{xy}|\prod_j\sqrt{c_j(y_j) + 1/2}$ (reweighting signed/complex matrix elements by exact integer-CDF widths).

## Windowed deduplication, caching, and GPU lowering

- **Bit-packed filtering and deduplication.** Under `execution="auto"`, packed molecular paths filter and sample weak transitions before decoding, and eligible real 1–2 bit local operator strings lower directly to occupation masks, bit flips, and parity signs on NVIDIA GPUs (`execution="torch"` forces the portable tensor path). Target configurations stream through [`MemoryPolicy`](memory.md)-bounded windows so duplicate targets within a window evaluate `model` only once.
- **Forward chunking and call-scoped cache.** `chunk_size` caps model forward batches; `amplitude_cache_bytes > 0` caches exact configuration amplitudes across windows within a single `local_energy` call (`cache_info={}` records hit rates and planned window limits).

## Plugging in a custom row provider

- **Full-row providers (`exact` & `semistochastic`).** Any object exposing `H.dtype` and `H.connections(x)` returning [`Connections`](hamiltonian.md#querying-hamiltonian-rows) (plus optional `H.space`) works automatically. To dispatch a device-specific row generator once per call, implement `prepare_rows(*, device, execution)` or register `@nqs_torch.hamiltonian.prepare_rows.register(YourType)` returning `PreparedRows(evaluate, capacity=...)` (`capacity` bounds max off-diagonal neighbors per row, enabling fused segmented GPU reductions; `evaluate(x)` may return `Connections` or 1–2 bit `PackedRows(centers, PackedConnections(...), bits)`).
- **Direct proposals (`direct`).** Implement `prepare_connections(*, threshold, device)` or register `@nqs_torch.hamiltonian.prepare_connections.register(YourType)` returning a proposal with `deterministic(x) -> (diagonal, strong_events)` and `draw(x, *, n_draws, generator) -> ConnectionEvents | None` (plus optional single-pass `sample_events(x, *, n_draws, generator)`).

For a packed provider, site zero occupies the low bits. Use a vector of signed integer codes for a single word (int32 when it fits, or int64). For longer rows, use int64 arrays of shape `[words, batch]` and `[words, edges]`. The first word contains the lowest sites. For binary or four-state spaces, `pack_configurations(space, x).mT.squeeze(0)` supplies both layouts. Preserve row offsets and coefficients in bra order. The semistochastic estimator samples before deduplication, so multiple draws of a ket retain their weights and share one decoded configuration.

A fixed-width provider can return `PackedRows(centers, PaddedConnections(diagonal, targets, values), bits)`. Give `values` shape `[batch, slots]`, including zero-weight padding, and include every slot in `capacity`. Use the same shape for the packed targets, adding a leading word axis if needed. The last two target axes may also be flattened. Zero-weight lanes are masked before model evaluation. Eligible exact GPU reductions work directly on this layout. Sampling and ED compact it in row order.

For `semistochastic` local energies on NVIDIA GPUs, declaring a row capacity lets the evaluator batch several small row queries within the workspace and `chunk_size`. It preserves the original random draws for each window. When many draws hit the same event, it can apply the observed multiplicity to the event weight before decoding targets. Frozen `apply_operator` calls can also count repeated events for both independent and systematic draws. Counting changes the floating-point summation order. Use `execution="torch"` for the uncompressed reference.

[Custom spin-chain rows](../examples/custom_rows.py) pairs a complex Pauli Hamiltonian with ordinary PyTorch modules. It checks the packed and portable paths against analytic spin flips, verifies the SR and MinSR directions, then performs a sampled VMC update. Run it with Python or with `torchrun --standalone --nproc-per-node=2 examples/custom_rows.py`.
