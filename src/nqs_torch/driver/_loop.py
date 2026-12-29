"""Observation schedule shared by the variational drivers."""

from collections.abc import Callable
from operator import index
from os import PathLike
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import torch

from nqs_torch._precision.failure import before_collective, coordination_scope
from nqs_torch._wavefunction import model_device
from nqs_torch.distributed import SampleParallel
from nqs_torch.estimator import SpectrumAudit, audit_subspace
from nqs_torch.logging import JSONLLogger

type _Callback[T] = Callable[[T], object]
type _Sink[T] = _Callback[T] | str | PathLike[str]
type _Log[T] = _Sink[T] | list[_Sink[T]] | tuple[_Sink[T], ...]


def audit_state(H, state, **options) -> SpectrumAudit:
    """Use the state's rank partition and value chunk, leaving its sampling streams untouched."""
    options.setdefault("chunk_size", getattr(state, "chunk_size", 4096))
    return audit_subspace(
        H, states=state.model, parallel=getattr(state, "parallel", SampleParallel()), **options
    )


class StepMonitor:
    """Same profiler scopes, slowest-rank times and memory peaks for both VMC drivers."""

    def __init__(self, name, device, enabled):
        self.name = name
        self.device = device
        self.enabled = enabled
        self.timings = {}
        if enabled and device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()

    def __call__(self, name, fn, *args, **kwargs):
        start = perf_counter() if self.enabled else 0.0
        with torch.profiler.record_function(f"{self.name}::{name}"):
            value = fn(*args, **kwargs)
        if self.enabled:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.timings[name] = perf_counter() - start
        return value

    def finish(self, parallel):
        cuda = self.device.type == "cuda"
        if cuda and self.enabled:
            torch.cuda.synchronize(self.device)
        seconds = perf_counter() - self.start
        if not self.enabled:
            return seconds, None, None, None, None
        # One reduction for all counters. Integer byte counts fit exactly in FP64.
        packed = torch.tensor(
            [
                *self.timings.values(),
                seconds,
                getrusage(RUSAGE_SELF).ru_maxrss * 1024,
                torch.cuda.max_memory_allocated(self.device) if cuda else 0,
                torch.cuda.max_memory_reserved(self.device) if cuda else 0,
            ],
            device=self.device,
            dtype=torch.float64,
        )
        *times, seconds, cpu, gpu, reserved = parallel.max_(packed).tolist()
        timings = dict(zip(self.timings, times, strict=True))
        return (
            seconds,
            timings,
            int(cpu),
            int(gpu) if cuda else None,
            int(reserved) if cuda else None,
        )


def chain_acceptance(state, parallel, device):
    # Empty ranks participate even if their sampler has no persistent state.
    chains = getattr(state, "sampler_state", None)
    counts = torch.tensor(
        [getattr(chains, "accepted", 0), getattr(chains, "attempts", 0)],
        dtype=torch.int64,
        device=device,
    )
    accepted, attempts = parallel.sum_(counts).tolist()
    return accepted / attempts if attempts else None


def finite_direction(vector, gradients):
    """Check the solver result and casts to each real parameter dtype."""
    valid = torch.isfinite(vector).all()
    for gradient in gradients:
        if gradient.dtype != vector.dtype:
            valid &= torch.isfinite(gradient).all()
    return valid


def apply_direction(optimizer, parameters, gradients):
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient
    optimizer.step()


def reporter(state, callback, log):
    """Publish only committed records. Coordinate failures before the next step."""
    parallel = getattr(state, "parallel", None)
    if not isinstance(parallel, SampleParallel):
        parallel = SampleParallel()
    root = parallel.rank == 0
    writers = () if log is None else log if isinstance(log, (list, tuple)) else (log,)
    writers = tuple(JSONLLogger(w) if isinstance(w, (str, PathLike)) else w for w in writers)
    # A sink may exist only on rank zero. Agree once per run, including
    # validation failures, before scheduling any diagnostic collectives.
    request = int(callback is not None or (root and bool(writers)))
    if any(not callable(w) for w in writers):
        request = 2
    if parallel.group is not None:
        flag = torch.tensor(request, dtype=torch.int32, device=model_device(state.model))
        request = int(parallel.max_(flag).item())
    if request == 2:
        raise TypeError("log expects a path, a callable or a sequence of these")
    if not request:
        return None

    def publish(record):
        if root:
            for writer in writers:
                writer(record)
        if callback is not None:
            callback(record)

    if parallel.group is None:
        return publish

    def coordinated_report(record):
        with coordination_scope(parallel, model_device(state.model)):
            before_collective(publish, record)

    return coordinated_report


def run_steps(driver, n_steps, callback, log_every, log=None):
    n_steps, log_every = index(n_steps), index(log_every)
    if n_steps < 0 or log_every < 1:
        raise ValueError("n_steps must be nonnegative and log_every positive")

    publish = reporter(driver.state, callback, log)
    result = None
    for step in range(n_steps):
        report = step == n_steps - 1 or (publish is not None and driver.iteration % log_every == 0)
        result = driver.step(diagnostics=report)
        if publish is not None and report:
            publish(result)
    return result
