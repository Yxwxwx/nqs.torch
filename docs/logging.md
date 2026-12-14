# Training logs and restart

[简体中文](zh/logging.md) · [Documentation](README.md)

Use the same `log` argument for VMC, ExcitedVMC and TDVP. A path appends one JSON record per report. Callables receive the completed step record. Combine outputs in a tuple.

```python
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# Recreate a compatible driver before restarting in another process.
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

VMC and ExcitedVMC label the **pre-update** state with a zero-based `step`. The first run above reports 0, 10, …, 90 and 99. The final update is always included. The next run continues at 100. JSONL and RuntimeLog also retain `iteration`, the number of **committed** updates used by callbacks and checkpoints. The [custom VMC example](../examples/custom_vmc.py) prints the trained energy separately.

TDVP counts accepted endpoints. With `log_every=10`, it reports steps 10, 20, … and the final endpoint. Explicit `times` select observation times instead. To measure the initial state, call `driver.measure(observe)` before evolving.

By default, VMC and ExcitedVMC write no files and print nothing. Without a logger or callback, `run(n_steps)` collects detailed diagnostics only for the last step. Distributed ranks agree on reporting once at the start of each run. Prefer one long call to repeated `run(1)` calls. For a manual loop, `step(diagnostics=False)` skips detailed measurements. Numerical checks and the returned scalar metrics still require host interaction. Logging every step enables detailed measurements every step, even with an in-memory sink. Call `save_checkpoint` explicitly to write HDF5.

Only rank zero calls the log sinks. Pass a path for distributed file output. The separate `callback` still runs on each rank where supplied. Stage timings include the slowest rank. Reporting may synchronize the device. Non-reporting VMC steps skip detailed timings, coverage and the Born NES diagnostic eigensolve. Numerical validity checks remain active.

`history.data` holds scalar records. JSON encodes nonfinite metrics as `null`. Use `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` from `nqs_torch.logging` for buffered single-process writes. Call `log.flush()` for immediate visibility. Use a callback for arrays and custom serialization.

## HDF5 restart

Call save and load on all ranks. Use a fingerprint that identifies your physics, basis, inputs and training protocol. Keep the same rank layout for an exact continuation. Loading only model weights does not restore walkers or random streams.

Checkpoints retain typed datasets, checksums and atomic publication. Adjacent CUDA tensors of the same dtype can share a pinned host transfer of up to 8 MiB. Small model restores also batch transfers. Large models load through the usual CPU state dictionary to avoid a second full model in VRAM. Saving waits for staged data before writing. The HDF5 path requires host memory even when the system exposes cuFile.
