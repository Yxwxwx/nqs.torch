# Wavefunction compute precision

[简体中文](zh/precision.md) · [Documentation](README.md)

`MCState`, `MultiState`, `evaluate`, and `precision_scope` preserve your model's native dtype by default (construct models in `torch.float64` for reference `float64` / `complex128` calculations). Reduced-precision neural layers activate only when you explicitly supply a `PrecisionPolicy`, while sensitive quantum-mechanical reductions, Slater assembly, linear solves, and master weights always remain in `float64` / `complex128`.

```bash
python examples/mixed_precision_vmc.py
```

```python
import torch
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

# Portable FP32 neural evaluation across CPU, V100 (SM70), A100 (SM80), and RTX 4090 D (SM89):
fp32_policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
state = MCState(sampler, model, n_samples=1024, precision=fp32_policy)
print(state.precision_report()["effective"])

# Preset precision="mixed" requests FP16 value / FP32 derivative on SM80/SM89
# (automatically falling back to reference FP64 on CPU and SM70 when unsupported):
sm89_state = MCState(sampler, model, n_samples=1024, precision="mixed")
```

`precision_scope` yields a `PrecisionReport`. Inspect `effective` for the value and derivative dtypes of each module and `fallback` for the reason a request was declined. `MCState.precision_report()` also records numerical retries and checkpoint policy changes in `numerical_fallback` and `resume`. `MultiState.precision_report()` returns `None` when using native model arithmetic.

## Region- and role-based precision boundaries

`PrecisionPolicy` assigns arithmetic independently by **region** (module path or algebraic stage) and **role** (`"value"` for sampling and local-energy inference vs `"derivative"` for gradient replay):

| Region | Effective arithmetic |
| --- | --- |
| Qualified affine neural layers | `float32` under `PrecisionPolicy.mixed(forward_dtype=torch.float32)` across CPU/SM70/SM80/SM89; `float16` value operands with `float32` GEMM accumulation on SM80/SM89 when explicitly enabled |
| Activations and layer normalization | `float32` or model precision |
| `Transformer` attention, KV cache, masks, and $\log P$ | Integer/Boolean masks with `float64` probabilities and model-precision attention |
| Wavefunction phase, Slater matrices, determinants, and spin-adapted assembly | Model precision (orbital projections upcast prior to matrix assembly) |
| Local-energy ratios, weights, force, QGT, linear solves, and master parameters | Strict `float64` / `complex128` and master-parameter representation |

- **Automatic model qualification.** Stateless real `nn.Module` graphs qualify automatically for `float32` execution when tracing is invariant across train/grad/inference states. Built-in `NNBF` and `SpinAdaptedNNBF` lower spatial/backflow affine layers to `float32`, while `Transformer` lowers feed-forward blocks to `float32` and keeps attention, residuals, and logits in `float64`. On `MultiState`, passing `value_dtype=torch.float32` lowers eligible dense layers during sampling and raw operator actions while keeping derivatives, Gram solves, and Ritz algebra in `float64`.

## Error-bounded FP64 Tensor Core & SIMT kernels on SM89

With `execution="auto"`, eligible FP64 operations on Ada SM89 use the following paths within the available workspace.

1. **Exact base-256 integer Tensor Core FP64 products (`SpinAdaptedNNBF` & `MinSR`).** Large aligned `float64` occupied-orbital projections, replicated single- and multi-state `MinSR` feature Grams ($A A^\mathsf{T}$, $D D^\mathsf{T}$, $D^\mathsf{T} A$), and replicated Cholesky trailing updates decompose scaled `float64` inputs into ten exact signed base-256 digits accumulated on `int32` Tensor Cores (relative dot-product error $< 4 \cdot 2^{-53}$). Any subtile encountering unsafe exponents, cancellation below threshold, or nonfinite values automatically retries via direct `float64` arithmetic, and every Cholesky / coupled solve must pass strict relative residual checks on the original `float64` shifted equations (otherwise all ranks retry in standard `float64`). For real systems of order 1536 to 4096 on RTX 4090 D, an optional FP64 kernel factors the diagonal tiles. Ranks agree on availability before use and fall back together if the factorization fails or the original residual exceeds its limit.
2. **Wide Jacobians in complex MinSR.** On Ada, a compressed amplitude basis can use independently scaled 1,024-column panels. Each normalized FP64 entry is rounded to a signed fixed-point grid with 80 fractional bits. For a panel of width $H$ including padding, nonzero scaled dot products below $H 2^{-28}$, zero results from nonzero rows, unsafe scales and nonfinite operands trigger direct FP64 recomputation. The panel sums and solve stay in FP64. Cancellation between panels can still affect the final relative error. The number of live panels depends on the workspace. With too little space, the solver uses the existing symmetric product.
3. **1-ULP corrected indexed spin-determinant LU.** On Ada, real indexed `SpinAdaptedNNBF` determinants of orders 2–7 use one thread per matrix. Orders 8–11 use a half-warp or a register-resident single-thread factorization. The latter corrects pivot quotients using FMA residuals. Both paths accumulate pivots in the same column order. When all magnitudes lie in $[2^{-76},2^{77})$, one log of a compensated product suffices. Even eleven factors stay within the normal FP64 range. Zeros, extreme scales and nonfinite inputs retain the sum of individual logs.
4. **Portable reference override.** Pass `execution="torch"` on the model or estimator (or enable `torch.use_deterministic_algorithms(True)`) at any time to force pure PyTorch `float64` evaluation.

## Certified INT8 Tensor Core projection (`certified_projection`)

For large real unrestricted `float64` `NNBF` runs on RTX 4090 D (Slater order $N \in [48, 64]$, 1–2 determinants, backflow width $128$–$256$, $1.5N \le \text{modes} \le 128$, value chunks of $1024$–$2048$ rows), `PrecisionPolicy.certified_projection()` accelerates occupied-row projections on INT8 Tensor Cores with a per-configuration determinant error certificate: any row whose estimated log-magnitude bound exceeds `1e-9` (including near-node configurations) is automatically recomputed in `float64`:

```python
state = MCState(sampler, model, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
```

## Module overrides, custom models, and CUDA Graph replay

```python
import torch
from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")

values = evaluate(model, x, precision=policy)
with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

For custom complex models, register `precision_regions(model) -> {module_path: include_in_mixed}` and call `nqs_torch.precision.dense(layer, inputs)` inside lowered regions before upcasting into phase or determinant algebra.

On PyTorch 2.12–2.14 CUDA builds, fixed-shape inner loops automatically replay as CUDA Graphs within `MemoryPolicy` limits across short Metropolis proposal blocks (SM89), full-size `local_energy` neighbor tiles and burn-in blocks when the [native wheel](native_development.md#installing-native-wheels) is installed (SM80/SM89), and single-rank `Dense` FullSum TDVP stages ([TDVP / tVMC](tdvp.md#verified-execution-acceleration-and-hardware-scope)).

## Two-stage `float64` refinement, coordinated fallback, and checkpoints

- **Mixed pretraining $\to$ `float64` refinement.** Train with `PrecisionPolicy.mixed(...)` on `float64` master weights, call `state.set_precision("reference")` (preserving master weights, optimizer moments, and RNG streams while refreshing Markov chains in `float64`), and finish with `float64` refinement ([examples/mixed_precision_vmc.py](../examples/mixed_precision_vmc.py)).
- **Coordinated fallback and v2 checkpoints.** `on_failure="reference"` triggers a rank-coordinated retry in `"reference"` precision on pre-update numerical failures. V2 HDF5 checkpoints persist both requested and effective policies alongside `float64` master weights; always audit final energies in `"reference"` precision on an independent sampler seed.

---

Related: [Mixed-precision VMC example](../examples/mixed_precision_vmc.py) · [Memory budgets](memory.md) · [Optional CUDA operators](native_development.md)
