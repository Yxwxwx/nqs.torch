# Wavefunction models and extension points

[简体中文](zh/models.md) · [Documentation](README.md)

Every wavefunction ansatz in `nqs.torch` is an ordinary `torch.nn.Module` mapping an `int64[B, L]` tensor of local state IDs to `logψ[B]` on the same device. A real return value denotes a strictly positive wavefunction ($\log\psi$), while a complex return value stores $\log|\psi| + i\phi$. At fixed parameters, evaluation must be deterministic for each configuration. This single contract is shared by [batch local energy](local_energy.md), [VMC](vmc.md), and `FullSumState`.

## Built-in models

| Model | Role and key options |
| --- | --- |
| `NNBF` | Neural-network backflow determinants for fixed-electron spaces. Set `complex_phase=True` to learn a continuous phase, or `spin_restricted=True` in a balanced ($N_\alpha = N_\beta$), spin-exchange-invariant SZ sector. |
| `SpinAdaptedNNBF` | Spin-adapted backflow combining spatial backflow orbitals with an exact or compact Clebsch–Gordan spin eigenfunction for fixed total spin $S$. |
| `Transformer`, `RNN`, `MPSRNN`, `Autoregressive` | Causal Born-probability models for [independent autoregressive sampling](autoregressive.md). |
| `NeuralTensorNetwork`, `TensorNetworkWavefunction`, `ProductWavefunction` | [quimb tensor networks and hybrid TN + NN correlators](tensor_network.md) behind the standard PyTorch wavefunction interface. |
| `Slater`, `MultiSlater` | Single Slater determinant or weighted determinant sum. Orbital tensors have shape `[modes, N]` or `[terms, modes, N]` in the Hamiltonian's Fock mode order. |
| `RBM`, `Jastrow` | Positive-amplitude ansätze. Pass `encoding="occupation"` for canonical four-state SZ sites. |

The overview script demonstrates the core physical models.

```bash
python examples/builtin_wavefunctions.py
```

### Built-in runtime optimizations

- **`NNBF`** reuses orbital buffers during inference; on V100 GPUs, eligible real `float64` batches fuse occupied-row selection with the orbital projection. When the [optional CUDA extension](native_development.md) is loaded, `nqs_torch.linalg.slogdet` automatically dispatches among PyTorch, warp-parallel LU, and cuBLAS batched LU according to matrix order, batch size, and dtype. Training relies on differentiable PyTorch operations or validated exact adjoints.
- **`Slater` and `Jastrow`** can amortize center-state work across connected configurations—reusing center factorizations for `Slater` and local fields for `Jastrow` whenever the row layout and neighbor count justify the setup cost.
- **`MultiSlater`** bounds its intermediate workspace via `memory_budget_bytes` and `determinant_chunk_size`.
- **Node-safe derivatives.** For full-sum gradients that must remain well-defined at wavefunction nodes ($\psi(x) = 0$), models expose `model.amplitude(x, log_scale=s)` to evaluate $e^{-s}\psi(x)$ directly. `NNBF` accepts a scalar or one shift per configuration (shape `[B]`).

## Spin-adapted backflow (`SpinAdaptedNNBF`)

```python
from nqs_torch.models import SpinAdaptedNNBF

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,))
```

`SpinAdaptedNNBF` targets a canonical fixed-electron SZ basis in which $\alpha$ and $\beta$ share spatial orbitals. Any extra sector constraint must remain closed under spin exchanges; interpreting eigenstates by total spin $S$ further requires $[H, S^2] = 0$.

- **Spin expansion.** The default `decomposition="fourier"` represents the fixed-magnetization spin eigenfunction exactly up to floating-point roundoff. Setting `decomposition="projected_cp"` fits a compact CP tensor decomposition to tolerance (`spin_tol`). Keep in mind that the spin-tensor fitting error and the final wavefunction's $S^2$ residual are distinct quantities and should be verified separately. Use `max_spin_terms`, `max_spin_rank`, and `memory_budget_bytes` to bound expansion size.
- **Electron–hole duality and precision.** `representation="auto"` switches between electrons and holes based on the smaller effective particle count while restoring the exact electronic Fock phase. High-order determinant sums can experience significant cancellation, so train in `float64` and check the $S^2$ residual.
- **Grouping before tiling.** With a managed workspace, large packed batches can group neighbors by spatial occupation before splitting them into tiles. At $M_S=0$, real states with the same exact spin-reversal phase rule can also evaluate one representative of each reversed pair. The evaluator restores the phase and original row order before applying Hamiltonian weights. A custom backbone may enable reuse by declaring `rowwise_occupations = True` if its outputs are deterministic, independent across rows and free of forward side effects.
- **Derivatives.** Reuse is limited to frozen inference. Qualified FP64 batches on V100 and RTX 4090 D use Triton cofactors to preserve the determinant polynomial derivative at nodes. Build spin plans with `prepare_spin_expansion` and restore them via `SpinExpansion.from_state_dict`.
- **Spin assembly.** On RTX 4090 D, large real FP64 inference tiles of orders 8–16 can combine spin selection and orbital multiplication in one Triton pass. This writes the occupied matrices directly into the LU workspace while preserving term order and determinant signs.
- **Single-state MinSR.** With the default real FP64 backbone, MinSR can build its sample Gram from each linear layer’s inputs and output derivatives. This avoids storing one full parameter gradient per configuration. A custom `nn.Sequential` with a parameter-free occupation encoder followed by an MLP can use this path when it satisfies both `real_orbitals = True` and `rowwise_occupations = True`. Shared or frozen parameters, hooks and unsupported layers use the general derivative path.

See [examples/spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) for both decomposition modes and a custom spin-coupling tree.

With the optional native kernels installed, determinant inference can use a multi-warp panel LU for large real FP64 matrices. On RTX 4090 D, qualified large complex128 batches use batched cuBLAS LU with a Triton phase and log-magnitude reduction. Selection uses the matrix order, batch size, layout, dtype, and GPU architecture.

## Optimizing a custom ansatz

A plain `forward` method is all you need to run any custom PyTorch ansatz. If your model can reuse intermediate quantities across connected neighbors, full-sum adjoints, or natural-gradient iterations, implement the corresponding optional method on the module—or register an external adapter via `nqs_torch.wavefunction` without modifying the model class. Returning `None` cleanly falls back to the generic path. Any prepared state must stay scoped to the current parameters, buffers, device, and batch.

| Optional operation | What it reuses |
| --- | --- |
| `real_log_derivatives()` | Return `True` only if every trainable phase derivative vanishes away from nodes. MinSR can then omit the imaginary block. |
| `prepare_metropolis(x)` | Evaluate proposals using [trajectory-local data](sampler.md). |
| `prepare_recurrent()` | Optional decoder interface. A [decoder step and per-row memory bounds](autoregressive.md) for incremental IID and tree sampling. |
| `prepare_neighbors(x, *, n_neighbors)` | Center log amplitudes and a batch evaluator `evaluate(parent, y)` for compact exact Hamiltonian rows. |
| `inference_chunk_size(*, device, chunk_size)` | A model-specific batch-size cap during direct local-energy inference. |
| `prepare_log_adjoint(x, *, chunk_size, memory_budget_bytes)` | A prepared log-amplitude VJP for `FullSumState`. |
| `linearize_log_wavefunction` / `log_derivative_factors` | JVP/VJP operators for `MatrixFreeSR`, or factored log derivatives for `MinSR`. |

See [examples/custom_ansatz_dispatch.py](../examples/custom_ansatz_dispatch.py) for an external adapter registration and [src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py) for the exact signatures and return types. Register adapters once per process, validate outputs against ordinary `forward`, and cross-check consumers with `execution="torch"`.
