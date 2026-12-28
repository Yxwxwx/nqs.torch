# Training logs and restart

[简体中文](zh/logging.md) · [Documentation](README.md)

`VMC`, `ExcitedVMC`, and `TDVP` share one unified `log` interface in `nqs_torch.logging`: pass a file path to append JSON Lines, a logger or callable `(step_record) -> None`, or a tuple combining multiple sinks simultaneously:

```python
from nqs_torch.checkpoint import (
    load_checkpoint,
    load_checkpoint_metadata,
    load_model_state,
    save_checkpoint,
)
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# Reconstruct the matching driver in a new process before resuming:
meta = load_checkpoint_metadata("state.chk")
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

## Step indexing, overhead control, and distributed sinks

- **Zero-based `step` vs committed `iteration`.** `VMC` and `ExcitedVMC` label the **pre-update** state with a zero-based `step` index: the first 100-step call logs `0, 10, ..., 90, 99` (always including the final update), and the resumed run continues cleanly at `100`. `RuntimeLog` (`history.data`) and JSONL records also store `iteration`, the count of **committed** updates used by callbacks and checkpoints. `TDVP` counts accepted evolution endpoints (`10, 20, ...` and the final time, or explicit physical `times=[...]`; call `driver.measure(observe)` beforehand if you need $t_0$ observables).
- **Zero-overhead non-reporting steps.** By default, drivers write no files and print nothing; when neither `log` nor `callback` is supplied, `run(n_steps)` collects detailed timing, coverage, and diagnostic eigensolves only on the final step (prefer a single `run(n_steps)` over repeated `run(1)` calls, or pass `step(diagnostics=False)` in manual loops; numerical finiteness checks remain active on every step).
- **Distributed reporting and buffered JSONL.** All ranks agree on reporting cadence at the start of `run()`. Only rank 0 invokes `log` sinks (recording slowest-rank stage timings), whereas `callback` executes on every rank where supplied. Nonfinite scalars serialize as JSON `null`. For custom single-process loops, use `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` and `log.flush()`.

## Atomic HDF5 restart

Call `save_checkpoint` and `load_checkpoint` across **all** ranks with a `fingerprint` string identifying your Hamiltonian, basis, symmetry sector, and training protocol. Exact trajectory continuation requires matching world size and device type (`load_model_state(path)` imports weights alone without restoring walkers or RNG streams, and `load_checkpoint_metadata(path)` inspects saved stage settings before allocating solver workspaces).

Checkpoints write typed HDF5 datasets with SHA-256 metadata and publish via atomic rename after staged transfers complete. On CUDA, adjacent same-dtype tensors batch through pinned host buffers up to 8 MiB, while large models restore through CPU state dictionaries to avoid holding a second full model copy in VRAM.

## Checking a training plateau (`tools/check_convergence.py`)

```bash
python tools/check_convergence.py run.jsonl --metric energy_real --window 20 --atol 0.001
```

Inspects the last `--window` logged observations (including the final step) and exits with `0` if `max - min <= atol` (in the metric's units), `1` if the range exceeds `atol` or fewer than `window` records exist, and `2` on invalid input. Because a frozen Markov chain can also produce a flat trace, always verify chain motion (`sampling_statistics`) and independent energy estimates before claiming physical convergence.

---

Related: [Variational Monte Carlo](vmc.md) · [Excited states and multi-state VMC](excited_states.md) · [TDVP / tVMC](tdvp.md)
