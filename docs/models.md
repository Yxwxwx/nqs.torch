# Wavefunction models and extension points

[简体中文](zh/models.md) · [Documentation](README.md)

Every wavefunction ansatz in `nqs.torch` is an ordinary `torch.nn.Module` mapping an `int64[B, L]` tensor of local state IDs to `logψ[B]` on the same device. A real return value denotes a strictly positive wavefunction ($\log\psi$), while a complex return value encodes $\log|\psi| + i\phi$. At fixed parameters, evaluation must be deterministic per configuration. This single contract connects [batch local energy](local_energy.md), ground-state [VMC](vmc.md), multi-state [ExcitedVMC](excited_states.md), and [TDVP / tVMC](tdvp.md)—so you can prototype with any custom PyTorch module and switch to specialized ansätze without changing drivers or solvers.

## Built-in models

| Model | Role and key options |
| --- | --- |
| `NNBF` | Neural-network backflow determinants for fixed-electron spaces. Set `complex_phase=True` for a continuous phase, or `spin_restricted=True` in balanced ($N_\alpha = N_\beta$) spin-exchange-invariant $S_z$ sectors. |
| `SpinAdaptedNNBF` | Spin-adapted backflow combining spatial backflow orbitals (`n_orbital_sets`) with an exact Fourier, projected-CP, or real-interpolation Clebsch–Gordan spin eigenfunction for fixed total spin $S$. |
| `Transformer`, `RNN`, `MPSRNN`, `Autoregressive`, `MLPPhase` | Causal Born-probability decoders and full-configuration phase networks supporting [independent autoregressive sampling](autoregressive.md). |
| `NeuralTensorNetwork`, `TensorNetworkWavefunction`, `ProductWavefunction` | Differentiable [`quimb` tensor networks, attention-corrected tensors, and hybrid TN × NN correlators](tensor_network.md). |
| `Slater`, `MultiSlater` | Single Slater determinant or weighted determinant expansion (`[modes, N]` or `[terms, modes, N]` in Hamiltonian Fock mode order). |
| `RBM`, `Jastrow` | Positive-amplitude correlators; pass `encoding="occupation"` on canonical four-state $S_z$ sites. |
| `StateCollection`, `SharedBackboneStates`, `FrozenState` | Multi-state containers and storage-isolated frozen references for [excited-state VMC](excited_states.md). |

Run a minimal custom PyTorch wavefunction on CPU:

```bash
python examples/custom_vmc.py
```

### Runtime optimizations and node-safe amplitudes

- **Determinant and orbital dispatch (`NNBF`, `SpinAdaptedNNBF`).** Inference reuses orbital workspaces; on V100, eligible real `float64` `NNBF` batches fuse occupied-row selection with orbital projection. When the [optional CUDA extension](native_development.md) is loaded, `nqs_torch.linalg.slogdet` automatically dispatches among PyTorch, multi-warp / warp-parallel pivoted LU, and cuBLAS batched LU + Triton log-magnitude/phase reduction according to matrix order, batch size, layout, dtype (`float64` or `complex128`), and GPU architecture. Training always uses differentiable PyTorch operations or validated exact adjoints.
- **Neighbor reuse (`Slater`, `Jastrow`, `MultiSlater`).** Whenever Hamiltonian row width justifies setup cost, `Slater` reuses center LU factorizations across connected neighbors and `Jastrow` reuses local fields. `MultiSlater` bounds intermediate determinant workspaces via `memory_budget_bytes` and `determinant_chunk_size`.
- **Node-safe derivatives.** Full-sum, multi-state, and TDVP gradients that remain regular across wavefunction nodes ($\psi(x) = 0$) evaluate $e^{-s}\psi(x)$ directly through `model.amplitude(x, log_scale=s)` (`s` may be a scalar or row/column shift).

## Spin-adapted backflow (`SpinAdaptedNNBF`)

```python
from nqs_torch.models import SpinAdaptedNNBF

model = SpinAdaptedNNBF(H.space, two_s=0, hidden_sizes=(128,), n_orbital_sets=1)
```

`SpinAdaptedNNBF` requires a canonical fixed-electron $S_z$ basis where $\alpha$ and $\beta$ share spatial orbitals; extra sector constraints must be closed under spin exchanges, and labeling eigenstates by total spin $S$ requires $[H, S^2] = 0$.

- **Spin eigenfunction expansions.** `decomposition="fourier"` (default) reconstructs the fixed-$M_S$ Clebsch–Gordan spin function to machine precision across general coupling trees (`Couple(Spin(...), Spin(...), two_s)`). `decomposition="projected_cp"` fits a compact CP tensor to `spin_tol` (verify the wavefunction's physical $\langle S^2\rangle$ residual separately from the tensor fit tolerance), and `decomposition="real_interpolation"` constructs verified real product factors for one or two symmetric leaves. Bound term counts and workspace via `max_spin_terms`, `max_spin_rank`, and `memory_budget_bytes`; serialize plans with `prepare_spin_expansion` / `SpinExpansion.from_state_dict`. For a singlet of two symmetric blocks with $n$ active spins each, `decomposition="singlet_quadrature"` uses $\lfloor n/2\rfloor+1$ real terms. Gauss–Legendre quadrature integrates the fixed-projection spin coefficients exactly up to roundoff.
- **Electron–hole duality.** `representation="auto"` selects electrons or holes by whichever gives smaller determinant matrices while restoring the exact electronic Fock sign. Because high-order determinant sums exhibit strong cancellation, train in `float64` and monitor $\langle S^2\rangle$.
- **Spatial grouping, fused assembly, and factored MinSR.** Under an active `MemoryPolicy`, large packed neighbor batches group configurations by spatial occupation before tiling (and exploit exact spin-reversal symmetry at $M_S = 0$ for real states). On V100 and RTX 4090 D, eligible FP64 batches of orders 8–16 load occupied spin rows directly into indexed LU. Both devices use Triton cofactors for polynomial derivatives at nodes. The model’s `memory_budget_bytes` limits the tile size. The planner can lower it further. Changing tile size can affect rounding. For single-state `MinSR`, default real `float64` backbones (or custom parameter-free encoder + MLP `nn.Sequential` backbones declaring `real_orbitals = True` and `rowwise_occupations = True`) assemble the sample-space Gram directly from layer activations and output sensitivities without materializing full per-sample parameter gradients.
- **FP64 linear layers on V100 and RTX 4090 D.** On an unhooked spatial `nn.Sequential`, a small input dimension allows a single CUDA kernel to evaluate a linear layer with its bias and SiLU, or a final linear layer before `nn.Unflatten`. The fused activation can use a PyTorch matrix product and a Triton bias and SiLU kernel when the native operator is unavailable. Gradients, hooks, custom precision and unsupported layouts continue through the original modules. On RTX 4090 D, large batches can combine a three-value embedding and the first linear map into a small table per site. A Triton kernel sums selected entries and applies the bias and SiLU. Each forward builds a fresh table from the current weights, subject to the workspace budget. Embeddings with `max_norm` keep their in-place normalization.
- **Occupied orbitals on V100 and RTX 4090 D.** Unhooked FP64 spatial backbones with matching native operators can skip empty sites in the final linear projection. The reshape must expose sites and orbital columns, with a leading orbital-set dimension for multiple sets. RTX 4090 D also supports a single set and short sampler batches in CUDA graphs. Only the spin sum uses these partial outputs. Calling the backbone directly always returns dense results. Index lists, hidden activations and output storage must fit the inference budget. Small budgets, unsupported layouts, differentiation, deterministic algorithms and `execution="torch"` select dense evaluation. FP64 summation order can differ between kernels.

See [spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) for an H₂ singlet VMC benchmark against exact diagonalization (requires `pyscf`).

## Accelerating a custom ansatz without subclassing

A plain `forward(x)` method is sufficient for every workflow. When a custom model admits incremental reuse across Metropolis trajectories, connected Hamiltonian neighbors, autoregressive prefixes, or natural-gradient solves, implement the optional hook on the module—or register an external adapter via `nqs_torch.wavefunction` without modifying the model class. Returning `None` cleanly falls back to standard `forward` / autograd evaluation. Any prepared cache must remain scoped to the active parameters, buffers, device, and batch.

| Optional operation (`nqs_torch.wavefunction`) | What it accelerates |
| --- | --- |
| `real_log_derivatives` | Return `True` only when all trainable phase derivatives vanish off nodes, letting `MinSR` omit the imaginary Gram block. |
| `prepare_metropolis(x)` | Trajectory-local proposal evaluation `evaluate(current, log_psi, proposed)` for [Metropolis chains](sampler.md). |
| `prepare_neighbors(x, *, n_neighbors)` | Center log amplitudes plus batched neighbor evaluator `evaluate(parent, y)` for compact exact Hamiltonian rows. |
| `packed_spatial_order()` | Return `SpatialOrder()` for row-independent inference on two-bit SZ configurations. Groups equal spatial charges before splitting batches. |
| `shared_log_values(x, *, cache)` | Share read-only transforms for one inference tile. Key by transform and all conventions. Ordered tiles may supply `cache[SpatialOrder]` with packed two-bit electron counts and their tile-local inverse. Never cache parameters or orbital outputs. Return ordinary logs or `None` for fallback. |
| `state_columns()` | Return the scalar modules producing the family's raw columns in order, including their scaled amplitudes and derivatives. This permits block Jacobians and factorized sample Grams. Return `None` for mixed outputs. Shared trainable parameters automatically use the full family. |
| `reusable_signed_logs()` | Return `True` only for deterministic, side-effect-free complex128 logs with phase 0 or ±π and exact real FP64 rescaling. A complete frozen batch can then supply the local and global column gauges. Differentiation still uses `amplitude` at nodes. |
| `inference_chunk_size(*, device, chunk_size)` | Model-specific batch-size cap during `direct` local-energy inference. |
| `prepare_log_adjoint(x, *, chunk_size, memory_budget_bytes)` | Budgeted log-amplitude VJP for `FullSumState`. |
| `linearize_log_wavefunction` / `log_derivative_factors` | Reusable JVP/VJP operators for `MatrixFreeSR`, or factored layer derivatives for `MinSR`. |
| `prepare_recurrent` / `prepare_autoregressive` / `conditional_log_probs` | Incremental single-site decoding and prefix caching for [autoregressive samplers](autoregressive.md). |

Inspect [src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py) for exact return types (`PreparedNeighbors`, `PreparedLogAdjoint`, `LogLinearization`, `FactorLayout`, `RecurrentKernel`), and cross-check any custom adapter against `execution="torch"`.

For a multi-head `nn.Module` with `n_states`, register `state_columns`, `packed_spatial_order`, `shared_log_values` and `reusable_signed_logs` directly on the module type as needed. The automatic `SharedBackboneStates` wrapper forwards these operations when both forwards are unmodified. Forward hooks or a wrapper subclass disable forwarding. Signed log reuse also requires the module's `amplitude` method.

### Spatial grouping and spin reversal

A row-independent model may opt into grouping by spatial charge. In each two-bit field the low bit is alpha and the high bit is beta. A registered adapter needs no changes to the model.

```python
from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order

@packed_spatial_order.register(MyAnsatz)
def order(model):
    return SpatialOrder()
```

Use `SpatialOrder(flip_parity=p)` only for signed real amplitudes with `real_amplitudes = True` when exchanging all alpha and beta bits multiplies the amplitude by $(-1)^{p+D}$, where $D$ counts doubly occupied sites. Set $p$ to 0 or 1. Verify this relation including nodes. A collection needs identical plans for all columns.

On two V100s or two RTX 4090 D cards, a sufficiently large single-window NES action can share signed ket inference across workers. The sample-parallel model, parameters and buffers must be identical. Each worker retains its own weak-edge draws and bra reductions. On RTX 4090 D, the scheduler can rotate the ordered kets before splitting them in half to balance both row count and the number of distinct spatial occupations. Tight workspaces, deterministic algorithms, hooks and unsupported layouts use the local path. Grouping can change floating-point rounding.
