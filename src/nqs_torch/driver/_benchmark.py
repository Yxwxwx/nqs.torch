"""Opt-in timing of committed updates without stage-level synchronization."""

from operator import index
from typing import TYPE_CHECKING, TypedDict

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.runtime import RuntimeInfo, runtime_info

from ._excited_vmc import ExcitedVMC
from ._loop import StepMonitor
from ._vmc import VMC

if TYPE_CHECKING:
    from nqs_torch.objective import ExcitedObjective

    from ._vmc import _State


class UpdateBenchmark(TypedDict):
    """JSON record for a matched workload. Window times cover all steps in each window."""

    workload: str
    driver: str
    runtime: RuntimeInfo
    device_name: str
    ranks: int
    threads: int
    parameters: int
    dtypes: list[str]
    samples: int | None
    start_iteration: int
    end_iteration: int
    warmup: int
    steps_per_window: int
    first_seconds: float
    warmup_seconds: float
    window_seconds: list[float]
    retries: int
    precision_fallback_steps: int
    peak_cpu_bytes: int
    peak_gpu_bytes: int | None
    peak_gpu_reserved_bytes: int | None


def benchmark_updates[S: _State, O: ExcitedObjective](
    driver: VMC[S] | ExcitedVMC[O],
    *,
    workload: str,
    warmup: int = 3,
    steps_per_window: int = 10,
    windows: int = 3,
) -> UpdateBenchmark:
    """Advance a disposable driver by warmup + windows * steps_per_window updates.

    Run on all ranks. Identify the inputs, checkpoint and effective settings in
    ``workload``. The first step is included in warmup. Timed windows measure the
    slowest rank without diagnostics or logging. GPU peaks include warmup and
    reset PyTorch's device counters. CPU peak is the process lifetime RSS.
    """
    state = driver.state
    parallel = getattr(state, "parallel", SampleParallel())
    device = model_device(state.model)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    start = driver.iteration

    def validate():
        if not isinstance(workload, str) or not workload.strip():
            raise ValueError("identify the benchmark workload")
        counts = warmup, steps_per_window, windows
        if any(isinstance(n, bool) or index(n) < 1 for n in counts):
            raise ValueError("warmup, steps_per_window and windows must be positive integers")
        return tuple(map(index, counts))

    with coordination_scope(parallel, device):
        warmup, steps_per_window, windows = before_collective(validate)
    schedule = (workload, warmup, steps_per_window, windows, start, name, torch.get_num_threads())
    if parallel.group is not None:
        mismatch = parallel.broadcast_object(schedule) != schedule
        if parallel.max_(torch.tensor(int(mismatch), device=device)):
            raise ValueError("benchmark schedule and hardware must match on every rank")
    started_in_fallback = getattr(state, "_precision_fallback", None) is not None
    retries = fallbacks = cpu = gpu = reserved = 0

    def measure(count):
        nonlocal retries, fallbacks, cpu, gpu, reserved
        if parallel.group is not None:
            parallel.max_(torch.zeros((), dtype=torch.int32, device=device))
        timer = StepMonitor("benchmark", device, True)
        for _ in range(count):
            step = driver.step(diagnostics=False)
            retries += getattr(step, "attempts_used", 1) - 1
            fallbacks += int(getattr(step, "precision_fallback", None) is not None)
        elapsed, _, host, allocated, pool = timer.finish(parallel)
        cpu = max(cpu, host or 0)
        gpu = max(gpu, allocated or 0)
        reserved = max(reserved, pool or 0)
        return elapsed

    first = measure(1)
    cold = first + (measure(warmup - 1) if warmup > 1 else 0.0)
    seconds = [measure(steps_per_window) for _ in range(windows)]
    # MCState retains its first precision fallback on all subsequent updates.
    if fallbacks and not started_in_fallback:
        retries += 1
    incomplete = int(driver.iteration - start != warmup + windows * steps_per_window)
    if parallel.group is not None:
        incomplete, retries, fallbacks = parallel.max_(
            torch.tensor([incomplete, retries, fallbacks], device=device)
        ).tolist()
    if incomplete:
        raise RuntimeError("incomplete benchmark updates")
    params = tuple(p for p in state.model.parameters() if p.requires_grad)
    return UpdateBenchmark(
        workload=workload,
        driver=type(driver).__name__,
        runtime=runtime_info(device),
        device_name=name,
        ranks=parallel.size,
        threads=torch.get_num_threads(),
        parameters=sum(p.numel() for p in params),
        dtypes=sorted({str(p.dtype) for p in params}),
        samples=getattr(state, "n_samples", None),
        start_iteration=start,
        end_iteration=driver.iteration,
        warmup=warmup,
        steps_per_window=steps_per_window,
        first_seconds=first,
        warmup_seconds=cold,
        window_seconds=seconds,
        retries=retries,
        precision_fallback_steps=fallbacks,
        peak_cpu_bytes=cpu,
        peak_gpu_bytes=gpu if device.type == "cuda" else None,
        peak_gpu_reserved_bytes=reserved if device.type == "cuda" else None,
    )
