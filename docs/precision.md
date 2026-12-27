# Wavefunction compute precision

[简体中文](zh/precision.md) · [Documentation](README.md)

`MCState`, `evaluate`, and `precision_scope` preserve your model's native dtype by default (construct models with `torch.float64` for reference `float64` / `complex128` calculations). Reduced-precision neural layers activate only when you explicitly request `precision="mixed"` or a `PrecisionPolicy`, while eligible `float64` `NNBF` orbital projections on RTX 4090 D can use certified INT8 Tensor Core products with `float64` error-bounded reconstruction (`precision="reference"` forces native arithmetic everywhere).

```python
from nqs_torch.vqs import MCState

state = MCState(sampler, model, precision="mixed")
print(state.precision_report())
```

Run [examples/mixed_precision_vmc.py](../examples/mixed_precision_vmc.py) for an end-to-end demonstration of mixed-precision pretraining, seamless `float64` refinement, and independent final reference evaluation on a plain `nn.Module`.

## Region- and role-based precision boundaries

`PrecisionPolicy` assigns arithmetic independently by **region** (module path or algebraic stage) and **role** (`"value"` for sampling and local-energy inference vs `"derivative"` for gradient replay)—keeping sensitive quantum-mechanical reductions in `float64` / `complex128` even while neural backbones run in lower precision:

| Region | Effective arithmetic |
| --- | --- |
| Qualified affine neural layers | `float32` by default under mixed policy (`float16` value operands with `float32` GEMM accumulation on SM80/SM89 when explicitly enabled) |
| Activations and layer normalization | `float32` or model precision (Volta fused LayerNorm casts directly to the next projection's dtype) |
| `Transformer` attention, KV cache, masks, and $\log P$ | Integer/Boolean masks with `float64` probabilities and model-precision attention |
| Wavefunction phase, Slater matrices, determinants, and spin-adapted assembly | Model precision (orbital projections upcast prior to matrix assembly) |
| Local-energy ratios, weights, force, QGT, linear solves, and master parameters | Strict `float64` / `complex128` and master-parameter representation |

Sampling, center evaluations, and connected-neighbor evaluations always share one consistent `"value"` policy. On V100 (SM70), explicit FP32 dense execution is available. FP16 requests still follow `on_unsupported`. For `MultiState`, set `value_dtype=torch.float32` to lower eligible dense layers during sampling and raw operator evaluation. Derivatives, Gram solves and Ritz algebra retain their original precision. This samples a distinct numerical target. Use `state.precision_report()` to inspect the resolved regions. The default preserves model precision.

- **Automatic qualification of plain `nn.Module` and built-in ansätze.** Stateless real PyTorch graphs qualify automatically for `float32` value/derivative execution when tracing is invariant across train/grad/`inference_mode`/`autocast` states. Built-in `NNBF` and `SpinAdaptedNNBF` lower spatial/backflow affine layers to `float32`, while `Transformer` lowers feed-forward expansions to `float32` and keeps attention, residuals, and logits in `float64` (reducing repeated CUDA token/phase gradients locally in `float64` without atomic table contention).

## Occupied spatial orbitals in FP64

On SM89, `SpinAdaptedNNBF(execution="auto")` can use integer Tensor Cores
for the last occupied spatial affine map. Eligible value passes have a plain
FP64 sequential backbone, at least 1,024 hidden rows (256 inside a captured
proposal trajectory), 12–32 sites, 8–64 outputs
per site and hidden width 128–512 divisible by 64. Hooks, AD, explicit
precision overrides and insufficient workspace retain the ordinary paths.
Use `execution="torch"` on the model to request the PyTorch implementation.

For a three-value occupation embedding followed by an affine map and SiLU,
the SM89 lookup kernel can precompute all prefixes of seven sites for at
least 8,192 rows. The extra table requires $8\cdot 3^7 H$ bytes at hidden
width $H$. It uses the same FP64 additions in the original site order.
With less workspace the kernel looks up each site separately.

With spare workspace, narrow projections process up to 20,480 rows at a time.
The planner limits the input digits to 50 MiB for cache reuse and includes
the weight digits, exponents, row indices, counts and retry flags in the budget.

Each input and weight row has a power-of-two scale. Ten signed base-256 digits
encode each scaled input exactly. The occupied projection accumulates the
first ten product diagonals in int32, with at most $10H\cdot128^2$ per
diagonal for hidden width $H$. Reconstruction adds the bias in FP64
before the low part. In units of the two scales' product, the minimum
accepted magnitude is $T=12288H\cdot2^{-40}$. The omitted tail is bounded
by $9H\cdot128^2\cdot2^{-96}\cdot256/255 < 1.51\cdot2^{-53}T$.
The low part is smaller than $0.027T$. Including the three FP64 roundings
gives a relative error below $4\cdot2^{-53}$ for each accepted output.
Unsafe exponents, inexact encodings, cancellation below the threshold
and nonfinite results trigger a direct FP64 dot product for affected entries
in 16 by 8 subtiles. A retry leaves neighboring accepted values untouched.
Determinants near nodes can amplify orbital errors. This bound covers only
the affine map. The sampler and optimizer still operate in their original dtypes.

## FP64 spin determinants on SM89

For indexed matrices of order 8 through 11, a batch of 3,072 to 12,287
matrices uses one warp per block with one matrix per thread. Larger batches
use four warps per block. Short batches use half a warp per matrix.
The largest absolute pivot is found
by comparing the high words as unsigned integers. On ties the low words
decide, with the first original column winning an exact tie. The two halves
have disjoint masks for the [CUDA warp reductions](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#warp-reduce-functions).

The indexed row kernel shares the correctly rounded reciprocal of a pivot
$d$ across numerators $x$. For $2^{-400}\le |x|\le |d|<2^{401}$ it forms
$q=\mathrm{RN}(x\,\mathrm{RN}(1/d))$ and corrects its magnitude by one
representable step towards $|x/d|$ if
$|\mathrm{fma}(-q,d,x)|>|d|\,\mathrm{ulp}(q)/2$. Other nonzero pivots use
ordinary FP64 division. Zero pivots keep the singular-matrix path.

To see the rounding bound, write $|x/d|=2^e A/B$ with 53-bit integer
significands $A,B$ and let $h=2^{e-52}$. Before rounding the product, the
reciprocal error contributes at most $Ah/2^{54}<h/2$. For $A>B$ the spacing
is $h$. For $A<B$ it is $h/2$ and the rounded product is within $3h/4$ of
the quotient. In either case the nearest value is the candidate or an
immediate neighbor. If the product rounds up to $2^e$ from below, the true
gap is at least $2^e/B>h/2$, so the test selects the predecessor. For
$A=B$ the product can only round to $2^e$ or its predecessor.

In units of $|d|\,\mathrm{ulp}(q)/B$, the exact residual is an integer
and the threshold is $B/2$. Every integer near the threshold is exactly
representable, and an exact midpoint would require a reduced numerator
with more than 53 bits. The exponent bounds keep the test in the normal range.

## Real sample Gram matrices in FP64

After moment initialization, replicated affine factors on SM89 can use the
same ten-digit inputs for $A A^\mathsf{T}$ and $D D^\mathsf{T}$. These
products retain eleven diagonals. Through width 512 the omitted tail
is below $3.33\cdot10^{-24}$ and the minimum magnitude is $2^{-22}$.
Each rank uses the
smallest available panel budget across replicas. For 1,792 to 22,528 rows
aligned to 128, each feature block of width 32 through $\min(1024,n/2)$
can use a panel padded to a multiple of 64. Above width 512 the accumulation
and tail bounds double and the minimum accepted magnitude becomes $2^{-21}$.
The relative bound applies to each accepted dot product. It does not cover
the assembled metric or the solution of an ill-conditioned system. Small
budgets retain the cuBLAS triangular update. The solver and damping stay
unchanged.

For single-state real Grams with 8,193 to 22,528 rows, the planner can
replicate narrow factors when all ranks have room for the factors, the
communication buffers and four FP64 matrices. Both temporary feature
products are released before Cholesky uses the same workspace.

The FP64 affine adjoint $D^\mathsf{T}A$ can reuse these panels for real
multi-state factors. Sample counts from 512 to 2,048 must be multiples of 64.
Each sample is balanced with opposite powers of two before the expansion.
A nonzero lost to underflow, subnormal scaled value or overflow triggers
recomputation from the original FP64 inputs. For more than 1,024 samples
the minimum accepted magnitude is $2^{-20}$, with at most
$10\cdot2048\cdot128^2$ per integer diagonal. Globally replicated adjoints
use the smallest available workspace on any rank.

On SM89, a real replicated Cholesky solve of order 3,584 through 8,192
aligned to 32 or any order from 8,193 through 22,528 can also use these
products for trailing updates. Shortening the first panel keeps each
trailing block aligned after duplicate samples have been combined. Each
diagonal block and triangular solve stays in FP64. A rejected tile is
subtracted exactly once using its original FP64 panel. The private factor
and temporary panels fit the existing three-matrix allowance. A failed
pivot or residual check on any rank triggers a collective retry. A direct
solve must reach a relative residual of at most the smaller of $10^{-11}$
and one tenth of the requested tolerance. Reduced systems are checked
against their original shifted equations before acceptance.

For an aligned first pivot in a coupled real column solve on SM89, the
solver starts with 32 independent triangular inverses and merges adjacent
blocks in pairs. The last merge can reuse the FP64 product panels above
within the coupled solve budget. The full shifted system must pass the
residual test before the step can use this result.

## Certified INT8 Tensor Core projection (`certified_projection`)

On RTX 4090 D (SM89, PyTorch 2.12/2.14, CUDA 12.6 + Triton), `PrecisionPolicy.certified_projection()` accelerates large real unrestricted `float64` `NNBF` occupied-row projections using INT8 Tensor Cores (`int32` tile accumulation + `float64` reconstruction) with a strict per-configuration determinant error bound: any row whose estimated log-magnitude bound exceeds `1e-9`—including near-node or sign-uncertain configurations—is automatically recomputed in `float64`:

```python
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

state = MCState(sampler, model, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
print(state.precision_report())
```

Eligible layouts have Slater order $N \in [48, 64]$, 1–2 determinants, backflow input width in $[128, 256]$ (`128` or `256` for automatic selection without padding), $1.5N \le \text{modes} \le 128$, and eager no-grad value chunks of 1024–2048 rows; out-of-range batches and all derivative passes run in `float64`.

## Module overrides, custom models, and standalone scopes

```python
import torch
from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")

values = evaluate(model, x, precision=policy)
replayed = evaluate(model, x, precision=policy, role="derivative")
with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

For custom complex models, implement or register `precision_regions(model) -> {module_path: include_in_mixed}` and invoke `nqs_torch.precision.dense(layer, inputs)` inside lowered regions before upcasting into phase or determinant algebra. Reduced-precision weight copies refresh automatically via PyTorch parameter `_version` counters (call `state.invalidate_precision()` only after untracked out-of-band mutations).

## CUDA Graph replay

On PyTorch 2.12–2.14 CUDA builds, fixed-shape inner loops automatically capture and replay as CUDA Graphs within `MemoryPolicy` limits while preserving exact numerical and RNG behavior:

- **Short Metropolis proposal blocks (RTX 4090 D)** across mixed `NNBF`, qualified real networks, and steady-state `float64` chains (with multi-stream LRU isolation across production, measurement, and validation RNGs).
- **Full-size `local_energy` neighbor tiles and long `float64` Metropolis burn-in blocks (A100 & RTX 4090 D, PyTorch 2.14)** when the matching [native wheel](native_development.md#installing-native-wheels) provides `float64` batched LU.
- **Single-rank `Dense` FullSum TDVP stages (RTX 4090 D)**; see [TDVP / tVMC](tdvp.md#verified-execution-acceleration-and-hardware-scope).

## Two-stage `float64` refinement, coordinated fallback, and checkpoints

- **Mixed pretraining $\to$ `float64` refinement.** Initialize `float64` master parameters, run `vmc.run(pretrain_steps)`, call `state.set_precision("reference")` (preserving master weights, optimizer state, and RNG streams while discarding old chains for fresh `float64` burn-in), and finish with `vmc.run(refine_steps)`.
- **Coordinated failure fallback and v2 checkpoints.** Setting `on_failure="reference"` triggers one rank-coordinated retry under reference arithmetic if a pre-update numerical failure occurs, staying in reference mode thereafter. V2 HDF5 checkpoints record both requested and effective policies alongside master weights; always report final scientific energies on frozen master parameters in `"reference"` precision with an independent sampler seed.
