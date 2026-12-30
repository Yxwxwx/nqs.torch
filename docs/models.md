# Wavefunction models and extension points

[简体中文](zh/models.md) · [Documentation](README.md)

Every wavefunction ansatz in `nqs.torch` is an ordinary `torch.nn.Module` mapping an `int64[B, L]` tensor of local state IDs to `logψ[B]` on the same device. A real return value denotes a positive wavefunction ($\log\psi$), while a complex return value encodes $\log|\psi| + i\phi$. At fixed parameters, evaluation must be deterministic per configuration:

```python
import torch
from torch import nn


class CustomAnsatz(nn.Module):
    def __init__(self, n_sites: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_sites, width), nn.SiLU(), nn.Linear(width, 2)).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_abs, phase = self.net(2.0 * x.double() - 1.0).unbind(-1)
        return torch.complex(log_abs, phase)
```

This single contract connects [batch local energy](local_energy.md), ground-state [VMC](vmc.md), multi-state [ExcitedVMC](excited_states.md), and [TDVP / tVMC](tdvp.md) without subclassing ([examples/custom_vmc.py](../examples/custom_vmc.py)).

## Built-in models

| Model | Role and key options |
| --- | --- |
| `SpinAdaptedNNBF` | Exact $SU(2)$ spin-adapted neural backflow determinants combining `n_orbital_sets` with exact `"spin_quadrature"` (Gauss–Jacobi high-spin & singlet), `"fourier"`, `"singlet_quadrature"`, `"real_interpolation"`, or `"projected_cp"`. |
| `SpinAdaptedTransformer` | Exact $SU(2)$ spin-adapted autoregressive Transformer combining a ternary spatial-orbital decoder with coherent Clebsch–Gordan spin coupling ([Autoregressive wavefunctions](autoregressive.md#sampling-determinants-at-fixed-total-spin)). |
| `NNBF` | Spin-orbital neural backflow determinants for fixed-electron spaces (`complex_phase=True` for continuous phase; `spin_restricted=True` for balanced $N_\alpha = N_\beta$ sectors). |
| `SymmetryProjected` | Coherent 1D finite-group projection wrapper for lattice permutations, `AbelianPG` orbital phases, and $S_z = 0$ spin-flip parity ([Finite-group symmetry projection](symmetry_projected.md)). |
| `Transformer`, `RNN`, `MPSRNN`, `Autoregressive`, `AutoregressiveMixture`, `MLPPhase` | Causal Born-probability decoders, posterior density mixtures, and full-configuration phase networks ([Autoregressive wavefunctions](autoregressive.md)). |
| `NeuralTensorNetwork`, `TensorNetworkWavefunction`, `ProductWavefunction` | Differentiable [`quimb` tensor networks, attention-corrected tensors, and hybrid TN × NN correlators](tensor_network.md). |
| `Slater`, `MultiSlater`, `RBM`, `Jastrow` | Reference determinants and positive correlators with neighbor-update reuse (`encoding="occupation"` on 4-state $S_z$ sites). |
| `StateCollection`, `SharedBackboneStates`, `FrozenState`, `LinearCombinationWavefunction` | Multi-state containers, storage-isolated frozen references, and linear superpositions for [excited states](excited_states.md), [`OneStepLanczos`](one_step_lanczos.md), and [`ModelSpaceRefinement`](model_space_refinement.md). |

When loading a saved `RefinedWavefunction`, `LanczosWavefunction` or `SymmetryProjected`, pass a matching module or factory. Loading leaves the supplied template untouched. New archives record the `log_scale_offset` of each nested `FrozenState` in the deployment digest. For older archives, set the original offsets on the template.

### Node-safe amplitudes and determinant dispatch

- **Node-safe derivatives (`amplitude`).** Full-sum, multi-state, post-VMC, and TDVP gradients that remain regular across wavefunction nodes ($\psi(x) = 0$) evaluate $e^{-s}\psi(x)$ directly through `model.amplitude(x, log_scale=s)`.
- **Hardware-aware determinant & neighbor reuse.** `Slater` and `Jastrow` reuse center factorizations/fields across connected Hamiltonian neighbors. On NVIDIA GPUs, `NNBF` and `SpinAdaptedNNBF` dispatch automatically across PyTorch, Triton, multi-warp / warp-parallel pivoted LU, and cuBLAS batched LU ([Optional CUDA operators](native_development.md)) while using differentiable PyTorch operations or verified exact adjoints during training.

## Spin-adapted backflow (`SpinAdaptedNNBF`)

```python
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import Couple, Spin

model = SpinAdaptedNNBF(
    H.space,
    two_s=0,
    hidden_sizes=(128,),
    n_orbital_sets=2,
    decomposition="fourier",  # or "spin_quadrature", "singlet_quadrature", "real_interpolation", "projected_cp"
)
```

`SpinAdaptedNNBF` operates on canonical fixed-electron $S_z$ spaces where $\alpha$ and $\beta$ share spatial orbitals (`[H, S^2] = 0`).

| Option | Behavior |
| --- | --- |
| `two_s`, `spin_tree` | Target total spin $2S$ and optional binary coupling tree `Couple(Spin(left), Spin(right), two_s)`. |
| `decomposition` | The default `"fourier"` supports general trees. `"spin_quadrature"` and `"singlet_quadrature"` use exact real quadrature. `"real_interpolation"` accepts one or two symmetric blocks. `"projected_cp"` fits to `spin_tol`. Check physical $\langle S^2\rangle$ independently. |
| `n_orbital_sets` | Number of spatial backflow orbital sets summed coherently across the shared spin expansion. |
| `representation` | `"auto"` (default), `"electron"`, or `"hole"`—chooses the smaller active determinant order while restoring exact electronic Fock signs. Train in `float64` to preserve determinant cancellation accuracy. |
| `memory_budget_bytes` | Explicit per-call workspace cap (or automatic sharing with [`MemoryPolicy`](memory.md)). |

Under `execution="auto"` with an active `MemoryPolicy`, large `float64` GPU batches automatically group configurations by spatial occupation, exploit $M_S = 0$ spin-reversal parity, fuse small-input MLP / occupied-orbital projections, evaluate orders 8–16 spin determinants via indexed LU (with Triton polynomial cofactors at nodes), and assemble single- and multi-state `MinSR` sample Grams directly from layer activations and sensitivities without materializing full per-sample parameter Jacobians (`execution="torch"` selects the portable dense PyTorch reference path). See [examples/spin_adapted_vmc.py](../examples/spin_adapted_vmc.py) and [examples/marginal_nes.py](../examples/marginal_nes.py).

When fewer than $2S$ spatial orbitals are singly occupied, the amplitude and its parameter derivatives vanish exactly and the log modulus is $-\infty$. This rule is identical for electrons and holes. It uses no amplitude cutoff and preserves raw derivatives at movable nodes.

### Real spin quadrature

`decomposition="spin_quadrature"` generalizes exact real singlet quadrature to **arbitrary high-spin sectors** via analytic singlet embedding and Gauss–Jacobi quadrature—with **no auxiliary physical orbitals** and **no numerical fitting**:

- **Coverage.** Supports every legal spin projection $2M$ of the default coupling tree, and $M = \pm S$ or $2S = |a - b|$ on two symmetric blocks of $a, b$ active slots (reusing the Gauss–Legendre `singlet_quadrature` plan identically for $S = 0$; unsupported trees raise immediately).
- **Analytic construction.** For $M = \pm S$, each block is analytically extended to $(a + b + 2S)/2$ slots coupled to a singlet, and the $2S$ auxiliary spins are projected onto $\beta$ ($M = S$) or $\alpha$ ($M = -S$). With $k = (a + b - 2S)/2$ and $B = (a + b - 2M)/2$ beta spins, the projected product integrates exactly with $\lfloor k/2 \rfloor + 1$ real terms under the Jacobi weight $t^{|b - B|}(1 - t)^{|a - B|}$ on $[0, 1]$ and is verified against exact Clebsch–Gordan coefficients at setup time.

For a 10-hole active space at $M = S$, `spin_quadrature` cuts the spin-expansion term count by up to 2× compared to `real_interpolation` (delivering up to **1.285×** full-step speedup on high-spin Fe₂S₂ on 2× RTX 4090 D):

| Total spin $S$ | `real_interpolation` terms | `spin_quadrature` terms |
| ---: | ---: | ---: |
| 0 | 6 | **3** |
| 1 | 5 | **3** |
| 2 | 4 | **2** |
| 3 | 3 | **2** |
| 4 | 2 | **1** |
| 5 | 1 | **1** |

```python
from nqs_torch.models import SpinAdaptedNNBF
from nqs_torch.models.spin import prepare_spin_expansion

# 1. Model constructor takes the electronic projection (reversed internally for holes):
model = SpinAdaptedNNBF(H.space, two_s=4, decomposition="spin_quadrature")

# 2. Standalone expansion plan takes the effective (hole) projection directly:
plan = prepare_spin_expansion(
    10, two_s=4, two_sz=-4, decomposition="spin_quadrature", representation="hole"
)
assert plan.factors.shape == (2, 10, 2)  # 2 real quadrature terms for 10 holes, S = 2
```

## Accelerating a custom ansatz without subclassing

A plain `forward(x)` method is sufficient for every workflow. To unlock incremental reuse on a custom class without inheritance, define an optional method or register an external adapter via `nqs_torch.wavefunction` (returning `None` falls back cleanly to `forward` / autograd):

| Optional operation (`nqs_torch.wavefunction`) | What it accelerates |
| --- | --- |
| `real_log_derivatives` | Return `True` when all trainable phase derivatives vanish off nodes, halving real `MinSR` Gram dimension. |
| `prepare_metropolis(x)` | Incremental trajectory-local proposal evaluation for [Metropolis chains](sampler.md). |
| `prepare_neighbors(x, *, n_neighbors)` | Center log amplitudes plus batched neighbor evaluator for compact exact Hamiltonian rows. |
| `packed_spatial_order()` | Return `SpatialOrder(flip_parity=None \| 0 \| 1)` to group two-bit `SZ` configurations by spatial occupation (and optional $M_S = 0$ spin reversal) before tiling. |
| `shared_log_values(x, *, cache)` | Share read-only feature transforms across a `StateCollection` within one inference tile ([examples/custom_rows.py](../examples/custom_rows.py)). |
| `state_columns()` / `reusable_signed_logs()` | Expose scalar column modules for block Jacobians / factored Grams, and mark deterministic real-signed logs ($0$ or $\pm\pi$) eligible for frozen batch gauge reuse. |
| `prepare_log_adjoint` / `linearize_log_wavefunction` / `log_derivative_factors` | Budgeted `FullSumState` VJP, reusable JVP/VJP for `MatrixFreeSR`, or factored layer derivatives for `MinSR`. |
| `prepare_recurrent` / `prepare_autoregressive` / `conditional_log_probs` | Incremental single-site decoding and prefix caching for [autoregressive samplers](autoregressive.md). |

```python
from nqs_torch.wavefunction import SpatialOrder, packed_spatial_order, shared_log_values


@packed_spatial_order.register(CustomAnsatz)
def order(model):
    return (
        SpatialOrder()
    )  # pass flip_parity=0 or 1 only when verified for all configurations incl. nodes


@shared_log_values.register(CustomAnsatz)
def share(head, x, *, cache):
    if "spin_features" not in cache:
        cache["spin_features"] = 2.0 * x.double() - 1.0
    log_abs, phase = head.net(cache["spin_features"]).unbind(-1)
    return torch.complex(log_abs, phase)
```

Inspect [src/nqs_torch/wavefunction.py](../src/nqs_torch/wavefunction.py) for exact return types and verify any custom adapter against `execution="torch"`.

---

Related: [Finite-group symmetry projection](symmetry_projected.md) · [Autoregressive wavefunctions](autoregressive.md) · [Tensor-network wavefunctions](tensor_network.md)
