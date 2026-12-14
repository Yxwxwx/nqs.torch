# Wavefunction compute precision

[简体中文](zh/precision.md) · [Documentation](README.md)

`MCState`, `evaluate` and `precision_scope` preserve the model dtype by default. Eligible FP64 NNBF projections can automatically use INT8 Tensor Core products with FP64 reconstruction. Set `precision="reference"` to force native arithmetic. Reduced-precision layers require an explicit `precision="mixed"` or a custom policy. Construct the model with `torch.float64` for FP64 training.

```python
from nqs_torch.vqs import MCState

state = MCState(sampler, model, precision="mixed")
print(state.precision_report())
```

See [examples/mixed_precision_vmc.py](../examples/mixed_precision_vmc.py) for a complete workflow covering mixed-precision pretraining, `float64` refinement, and an independent final reference estimate with an ordinary `nn.Module`.

## Compute boundaries and built-in rules

A precision policy assigns arithmetic separately by **region** (which module or operation runs) and by **role** (`"value"` for sampling and local-energy forward passes versus `"derivative"` for gradient replay). On A100 (SM80) and RTX 4090 D (SM89), qualified `float16` affine layers accumulate and emit in `float32` GEMMs, while reduced-precision derivative regions replay in `float32`. V100 (SM70) retains reference arithmetic; requesting lower precision there follows the policy's `on_unsupported` setting (`"fallback"` or `"error"`), including when restoring a mixed-precision checkpoint.

| Region | Arithmetic |
| --- | --- |
| Qualified affine layers | `float32` by default for reduced-precision regions; `float16` value operands where enabled |
| Nonlinearities and network normalization | `float32` or model precision |
| Transformer attention and KV cache | Model precision under the default mixed policy |
| Wavefunction phase | Model precision |
| Slater matrices, determinants, and spin-adapted assembly | Model precision (orbital projection cast before matrix assembly) |
| Autoregressive masks, normalization, and accumulated $\log P$ | Integer/Boolean masks with `float64` probabilities |
| Local-energy ratios, weights, energy force, QGT, and linear solve | Existing `float64` or `complex128` contracts |
| Master parameters, optimizer state, and TN contractions | Original representation |

Sampling, center evaluations, and connected-neighbor evaluations always share the same effective value policy.

- **Plain PyTorch modules.** Any ordinary `nn.Module` qualifies automatically when tracing yields a stateless real graph of supported operations. Automatically qualified affine layers use `float32` for both value and derivative roles; once you have validated a layer's accuracy, you can opt it into `float16` value evaluation with an explicit module rule. Qualification checks combinations of training, grad, `inference_mode`, and device `autocast` settings—if those modes alter the traced graph, the model stays on its original `forward` in native precision unless you declare explicit boundaries.
- **Built-in ansätze.** `NNBF` lowers its hidden affine layers and orbital displacement (`backflow`), including the first layer reading occupations, to `float32`; `SpinAdaptedNNBF` likewise uses `float32` for its spatial-orbital backbone. `Transformer` uses `float32` for feed-forward expansions while keeping attention, residual updates, and output logits in `float64`. Eligible neural factors inside `ProductWavefunction` follow their own rules, while other models and unqualified devices stay in native arithmetic. Pass `on_unsupported="error"` to fail fast when a model or device does not statically qualify.
- **Transformer kernels.** On eligible Volta inference shapes, a fused kernel computes LayerNorm in `float64` and writes directly in the dtype expected by the next projection (`float32` for mixed feed-forward expansions, or `float64` for full-sequence reference passes); `execution="torch"` falls back to PyTorch LayerNorm under the same policy. For bounded CUDA batches, mixed Transformer derivative replay reduces repeated token and phase gradients in `float64` without atomic table updates, while larger layouts use PyTorch's standard lookup backward.

## Certified INT8 NNBF projection on RTX 4090 D

For large real Slater heads, `PrecisionPolicy.certified_projection()` accelerates the occupied-row NNBF orbital displacement with INT8 Tensor Cores while keeping a strict per-configuration error bound. The kernel accumulates tile products in `int32`, reconstructs the orbital projection in `float64`, and bounds how the quantization error propagates through the signed determinant sum. Any configuration whose estimated log-magnitude error bound exceeds `1e-9`—including uncertain signs and near-node states—is automatically recomputed in `float64`. Hidden layers, derivative replay, master parameters, and natural-gradient solves remain in `float64`.

```python
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

state = MCState(sampler, model, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
print(state.precision_report())
```

Automatic selection requires a backflow input width of 128 or 256 to avoid padding the inner dimension. Explicit selection accepts the full range below. The kernel requires a real FP64 unrestricted NNBF on SM89 with PyTorch 2.12 or 2.14, CUDA 12.6 and Triton.

- Slater matrix order $N \in [48, 64]$, 1 or 2 determinants, backflow input width in $[128, 256]$, and $1.5 N \le \text{modes} \le 128$;
- Eager, no-gradient value chunks of 1024–2048 configurations (if you construct an estimator explicitly, match its `chunk_size` to `1024`).

Out-of-range chunks, differentiation, CUDA Graph capture, and unsupported layouts fall back to reference arithmetic. A qualified report lists `backflow = ["certified_projection", "reference"]` for value and derivative roles; pass `on_unsupported="error"` to require static qualification. Because this screen bounds wavefunction projection error rather than Monte Carlo noise, still estimate final VMC energy and variance with independent reference samples as described below.

## Module overrides, custom regions, and standalone evaluation

```python
import torch

from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
values = evaluate(model, x, precision=policy)
replayed_values = evaluate(model, x, precision=policy, role="derivative")

with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

Passing the same `policy` to `MCState(sampler, model, precision=policy)` applies `float32` across qualified regions during training. To keep a sensitive layer in native precision—for example, the `NNBF` orbital projection—attach a module override:

```python
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")
```

Overrides target registered affine module paths, and `precision_report()` displays the effective path list and dtypes for each role. Unknown paths or conflicting rules on shared parameters raise an error. Explicit `float32` value and derivative policies are also supported on CPU.

- **Custom complex models.** Register `precision_regions` for your model class (or implement a `precision_regions()` method) returning a `{module_path: include_in_mixed}` mapping. Inside those regions, invoke `nqs_torch.precision.dense(layer, inputs)` and cast outputs back to the sensitive dtype before phase or determinant algebra. Outside `MCState`, opt in via `evaluate` or `precision_scope`; direct calls to `model(x)` keep their ordinary `forward` behavior.
- **Operand cache and CUDA matmul flags.** No-gradient reduced-precision operand copies refresh automatically whenever PyTorch parameter version counters advance. If you mutate tensors out-of-band or alter model structure, call `state.invalidate_precision()`. CUDA mixed scopes temporarily enforce IEEE `float32` matmul and `float32` accumulation for `float16` value operations, restoring process-wide flags on exit—avoid modifying those flags concurrently from another thread. Compiled reference autoregressive rollouts retain their compiled path, whereas mixed autoregressive rollouts use matching eager decoding.

## CUDA Graph replay

On supported PyTorch 2.12–2.14 CUDA builds, eligible VMC and TDVP workloads automatically capture and replay fixed-shape GPU graphs to cut Python and kernel-launch overhead while preserving exact numerical and RNG semantics:

- **Short Metropolis trajectories (RTX 4090 D).** For eligible mixed-precision `NNBF` models, qualified real networks, and steady-state `float64` Metropolis short blocks (via a budgeted multi-stream LRU cache isolating production, measurement, and validation RNG streams), fixed-shape trajectories replay as CUDA Graphs using live master parameters and the sampler's CUDA RNG.
- **Fixed-size local-energy neighbor chunks (A100 and RTX 4090 D, PyTorch 2.14).** When the matching [native wheel](native_development.md#installing-native-wheels) supplies `float64` batched LU, eligible `NNBF` models replay full-size neighbor batches in `local_energy`, leaving only variable-length remainder chunks on the eager path.
- **Long `float64` Metropolis burn-in (A100 and RTX 4090 D, PyTorch 2.14).** Under the same runtime and native `float64` LU, eligible `float64` `NNBF` models replay fixed-size blocks of a long Metropolis burn-in. The graph is captured at chain initialization and preserves every chain's RNG stream and sweep count.
- **FullSum `Dense` TDVP stages (RTX 4090 D).** Single-rank pure-tensor FullSum stages also replay via a bounded CUDA Graph; see [TDVP / tVMC](tdvp.md#verified-execution-acceleration-and-hardware-scope).

Each shape incurs a one-time capture cost, respects active `MemoryPolicy` limits, and is rebuilt on demand after checkpoint restore.

## Two-stage refinement, fallback, and final measurement

### Pretraining and `float64` refinement

To pretrain in reduced precision and polish in `float64`, initialize with `float64` master parameters and keep the same `MCState` and optimizer across the precision switch:

```python
vmc.run(pretraining_steps)
state.set_precision("reference")
vmc.run(refinement_steps)
```

`set_precision("reference")` preserves trained parameters, optimizer history, and RNG streams, discards the old chains, and applies the sampler's configured burn-in to fresh chains before the next gradient step. Choose a burn-in length sufficient to rethermalize from the pretrained wavefunction. To run refinement in a separate job, construct `MCState(..., precision="reference")` before calling `load_checkpoint` on the pretraining checkpoint. Base the switch point on a fixed step budget or a pre-specified criterion rather than inspecting reference energies during training.

### Numerical failure fallback and checkpoints

When `on_failure="reference"` is set, a numerical failure detected before an optimizer step triggers one rank-coordinated retry: all ranks discard the failed estimate and stored chains, keep their advanced RNG streams, rethermalize chains under reference arithmetic, and remain in reference mode on subsequent steps until `set_precision(...)` is called explicitly. Custom distributed components must keep rank-local work and collective calls in matching order. Before long production runs, compare reduced-precision and reference evaluations on a fixed configuration batch to verify rounding error.

V2 HDF5 checkpoints record both the requested and effective precision policies alongside the single master state:

- Constructing `MCState` without an explicit `precision` restores the saved request.
- Passing an explicit `precision` overrides the saved request and rethermalizes chains whenever numerical execution changes.
- Legacy checkpoints without precision metadata load in `"reference"` mode.

Note that changing either precision policy or hardware changes the subsequent Monte Carlo trajectory.

### Independent scientific evaluation

For reported scientific results, evaluate the final master parameters in reference precision using a fresh sampler, burn-in, and independent random seed, and report energy, variance, Monte Carlo standard error, and evaluation cost together. For a `float64` oracle, use `float64` master parameters or an independently validated `float64` compute view.
