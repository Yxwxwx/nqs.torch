# Training logs and restart

[简体中文](zh/logging.md) · [Documentation](README.md)

`VMC`, `ExcitedVMC`, and `TDVP` share one unified `log` interface in `nqs_torch.logging`: pass a file path to append JSON Lines, a logger or callable `(step_record) -> None`, or a tuple combining multiple sinks simultaneously:

```python
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# Reconstruct the matching driver in a new process before resuming:
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

## Step indexing, overhead control, and distributed sinks

- **Zero-based `step` vs committed `iteration`.** `VMC` and `ExcitedVMC` label the **pre-update** state with a zero-based `step` index: the first 100-step call logs `0, 10, ..., 90, 99` (always including the final update), and the resumed run continues cleanly at `100`. `RuntimeLog` (`history.data`) and JSONL records also store `iteration`, the count of **committed** updates used by callbacks and checkpoints. `TDVP` counts accepted evolution endpoints (`10, 20, ...` and the final time, or explicit physical `times=[...]`; call `driver.measure(observe)` beforehand if you need $t_0$ observables).
- **Zero-overhead non-reporting steps.** By default, drivers write no files and print nothing; when neither `log` nor `callback` is supplied, `run(n_steps)` collects detailed timing, coverage, and diagnostic eigensolves only on the final step (prefer a single `run(n_steps)` over repeated `run(1)` calls, or pass `step(diagnostics=False)` in manual loops; numerical finiteness checks remain active on every step).
- **Distributed reporting and buffered JSONL.** All ranks agree on reporting cadence at the start of `run()`. Only rank 0 invokes `log` sinks (recording slowest-rank stage timings), whereas `callback` executes on every rank where supplied. Nonfinite scalars serialize as JSON `null`. For custom single-process loops, use `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` and `log.flush()` for immediate disk visibility.

## Atomic HDF5 restart

Call `save_checkpoint` and `load_checkpoint` across **all** ranks with a `fingerprint` string identifying your Hamiltonian, basis, symmetry sector, and training protocol. Exact trajectory continuation requires matching world size and device type (`load_model_state` imports weights alone without restoring walkers or RNG streams).

Checkpoints write typed HDF5 datasets with SHA-256 metadata and publish via atomic rename after staged transfers complete. On CUDA, adjacent same-dtype tensors batch through pinned host buffers up to 8 MiB, while large models restore through CPU state dictionaries to avoid holding a second full model copy in VRAM.

## Check a training plateau

From the repository root, run `python tools/check_convergence.py run.jsonl --window 20 --atol 0.001`. The check uses the last 20 logged observations, including the final step. It returns 0 if the maximum minus the minimum of `energy_real` is within the absolute tolerance, 1 for a larger range or insufficient data, and 2 for invalid input. Use `--metric` to check another scalar. Choose the tolerance in the metric’s units.

A frozen sampler can also produce a flat trace. Check chain motion, coverage and independent energy estimates before claiming physical convergence.
