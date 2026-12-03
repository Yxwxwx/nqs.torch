# Wavefunction compute precision

[简体中文](zh/precision.md) · [Documentation](README.md)

`MCState` uses the model's native arithmetic by default. `precision="mixed"` opts into separate value evaluation and derivative replay. `precision="reference"` explicitly selects the model's native arithmetic, so a model with FP32 master parameters also uses FP32 in reference mode.

```python
from nqs_torch.vqs import MCState

state = MCState(model, sampler, precision="mixed")
print(state.precision_report())
```

See [the complete VMC example](../examples/mixed_precision_vmc.py) for an ordinary `nn.Module`, a transverse-field Ising Hamiltonian, and a fresh reference estimate after training.

## Compute boundaries

The mixed policy selects lower precision by region and role. On NVIDIA SM70, FP16 affine evaluation uses FP32 GEMM accumulation and output. Lower-precision derivative regions replay the forward computation with FP32 operands. Replay derivatives describe that computation.

| Region | Arithmetic |
| --- | --- |
| Qualified affine layers | FP32 by default for reduced-precision regions, with FP16 value operands where enabled on SM70 |
| Nonlinearities and network normalization | FP32 or model precision |
| Transformer attention and KV cache | Model precision under the default mixed policy |
| Phase | Model precision |
| Slater matrices, determinant and spin-adapted assembly | Model precision, with the projection cast before orbital assembly |
| Autoregressive mask, normalization and accumulated log probability | Integer or Boolean masks with FP64 probabilities |
| Local-energy ratios, weights, force, QGT and solve | Existing FP64 or complex128 contracts |
| Master parameters, optimizer and TN contraction | Original representation |

The same value policy serves sampling, center configurations, and connected configurations. Ordinary PyTorch modules qualify when they have a stateless real graph of supported operations. Automatically qualified modules use FP32 for both roles. Use an explicit module rule to select FP16 evaluation for a region whose accuracy you have verified. NNBF uses FP16 for the first hidden affine that reads occupations. Its later hidden layers and orbital displacement use FP32. The spin-adapted backbone also uses FP32 because it directly produces spatial orbitals. Transformer uses FP32 for feed-forward expansions and retains FP64 attention, residual updates, and logits. Eligible neural factors of `ProductWavefunction` use the rules for their own network. Other models and unqualified devices retain native arithmetic. `on_unsupported="error"` makes static ineligibility explicit.

Automatic graph qualification checks combinations of training, gradient, inference and device autocast modes. If these settings change the traced graph, the model follows its original `forward` with native arithmetic. Use explicit precision boundaries to opt into lowering for a mode-dependent model.

During eligible Volta Transformer inference, one kernel computes LayerNorm in FP64 and writes directly to the dtype of the next projection. The FP32 feed-forward expansion reads the FP32 output of that kernel. Eligible full-sequence reference evaluations keep both the LayerNorm reduction and its output in FP64. `execution="torch"` uses PyTorch LayerNorm with the same precision policy.

For bounded CUDA Transformer batches, mixed derivative replay reduces repeated token and phase contributions in FP64 without atomic updates to their parameter tables. Larger layouts use the existing PyTorch lookup backward. This local reduction leaves the sampling and optimizer settings intact.

## Overrides and standalone evaluation

```python
import torch

from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(on_failure="reference").with_module(
    "backflow", forward_dtype=torch.float32, derivative_dtype=torch.float32
)
values = evaluate(model, x, precision=policy)
replayed_values = evaluate(model, x, precision=policy, role="derivative")

with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

The `backflow` override applies to `NNBF`. Rules name registered affine module paths. `"reference"` selects the native dtype of that region. The report lists the effective paths and precision for each role. Unknown names and incompatible rules for shared parameters raise errors. Explicit FP32 value and replay policies can also be used on CPU.

For complex custom models, register `precision_regions` for the model type or define a `precision_regions()` method. Return a mapping from affine module paths to booleans indicating which regions the mixed preset includes. Call `nqs_torch.precision.dense(layer, inputs)` within those regions and cast their outputs to the required sensitive dtype before phase or determinant algebra. Use `evaluate` or `precision_scope` to opt in outside `MCState`. Ordinary calls to a model's own `forward` retain its usual behavior outside the scope.

No-gradient operand copies refresh after parameter changes. Use `state.invalidate_precision()` after out-of-band mutations that bypass PyTorch's version counters or changes to the model structure. The SM70 value scope temporarily sets process-wide CUDA matmul flags to enforce FP32 accumulation and restores them on exit. Keep concurrent changes to those flags outside mixed evaluation. A compiled reference autoregressive rollout keeps its existing path. Mixed autoregressive rollout uses the matching eager decode arithmetic.

On Volta with PyTorch 2.14, VMC can replay short fixed-shape Metropolis trajectories as CUDA Graphs for eligible mixed-precision NNBFs and qualified real networks. Capture has a one-time cost per shape and uses live master parameters and the sampler's RNG on replay. Checkpoint restore rebuilds the graph on demand.

For packed molecular rows, eligible mixed-precision NNBFs can also replay full neighbor batches. Each block refreshes the compute operands from the current master parameters and preserves the configured wavefunction chunk size. The last partial chunk uses eager evaluation.

Qualified external networks can replay complete neighbor batches and the local covariance VJP for bounded, fixed-size batches. The VJP retains each occurrence's normalized weight and reads live master parameters. The global gradient reduction uses the existing FP64 path.

## Retry, resume and final evaluation

With `on_failure="reference"`, a detected numerical failure before the optimizer update can trigger one coordinated retry. The state discards the failed estimates and stored chains, preserves advanced random streams, and reruns with reference arithmetic and the sampler's configured burn-in. Later steps retain reference arithmetic until `set_precision(...)` changes it. Independently supplied distributed components must keep rank-local work and collectives in matching order. Use fixed-configuration comparisons to detect finite rounding errors before long runs.

V2 HDF5 checkpoints store the requested and effective policy alongside the single master state. A state constructed without an explicit policy restores the saved request. An explicit constructor policy overrides it and rethermalizes chains if the numerical execution changes. Older checkpoints without precision metadata use reference mode. Restarting with a different policy or device changes the numerical trajectory.

For scientific results, run an independent reference estimate from the final master parameters with a fresh sampler, burn-in, and seed. Report the energy, variance, Monte Carlo error and evaluation cost. For an FP64 oracle, use FP64 master parameters or an independently supported FP64 compute view.
