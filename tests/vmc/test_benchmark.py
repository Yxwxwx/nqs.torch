"""Benchmark real committed steps. No performance threshold depends on test hardware."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC, benchmark_updates
from nqs_torch.hilbert import Q, Space
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import FullSumState, MultiState

from ._dense import _DenseOp, _TableState


def _driver(device="cpu", parallel=SampleParallel()):
    space = Space([[Q(groups=())] * 4])
    h = _DenseOp(space, np.diag([1.0, 2.0, 3.0, 4.0]))
    model = _TableState(space, [1, 0.5, -1, 1]).to(device)
    state = FullSumState(space, model, parallel=parallel)
    return VMC(h, state=state, optimizer=torch.optim.SGD(model.parameters(), lr=0.01))


def test_benchmark_counts_cold_and_warm_steps_and_checks_regressions(tmp_path):
    vmc = _driver()
    for opts in (dict(warmup=0), dict(steps_per_window=-1), dict(windows=False)):
        with pytest.raises(ValueError, match="positive"):
            benchmark_updates(vmc, workload="table", **opts)
    assert vmc.iteration == 0
    report = benchmark_updates(vmc, workload="table", warmup=2, steps_per_window=2, windows=3)
    assert report["start_iteration"] == 0 and report["end_iteration"] == vmc.iteration == 8
    assert report["warmup_seconds"] >= report["first_seconds"] > 0
    assert len(report["window_seconds"]) == 3 and min(report["window_seconds"]) > 0
    assert report["peak_gpu_bytes"] is None and report["peak_cpu_bytes"] > 0
    assert report["ranks"] == 1 and report["retries"] == 0

    tool = Path(__file__).resolve().parents[2] / "tools/check_performance.py"
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(dict(report, window_seconds=[1.0, 50.0, 1.0])))

    def compare(*options, **kwargs):
        new.write_text(json.dumps(dict(report, **kwargs)))
        return subprocess.run(
            [sys.executable, tool, old, new, "--min-speedup", "1.2", *options],
            capture_output=True,
            text=True,
        )

    good = compare(window_seconds=[0.5, 0.5, 20.0])
    assert good.returncode == 0 and "speedup=2" in good.stdout
    slow_cold = dict(window_seconds=[0.5] * 3, warmup_seconds=report["warmup_seconds"] + 100)
    assert compare(**slow_cold).returncode == 0
    assert compare("--min-total-speedup", "1", **slow_cold).returncode == 1
    assert compare("--min-total-speedup", "inf").returncode == 2
    repeat = tmp_path / "repeat.json"
    repeat.write_text(json.dumps(dict(report, window_seconds=[4.0] * 3)))
    result = compare("--repeat", old, repeat, window_seconds=[0.5] * 3)
    assert result.returncode == 1 and "speedup=1.125" in result.stdout
    assert compare(runtime=dict(report["runtime"], triton="other")).returncode == 2
    assert compare(peak_gpu_bytes=3).returncode == 2
    assert compare(window_seconds=[1, 1, 1]).returncode == 1
    assert compare(window_seconds=[1, 2, float("nan")]).returncode == 2
    assert compare(window_seconds=[1, 2]).returncode == 2
    assert compare(dtypes=[]).returncode == 2
    assert compare(peak_cpu_bytes=-1).returncode == 2
    assert compare(precision_fallback_steps=9).returncode == 2
    assert compare(first_seconds=report["warmup_seconds"] + 1).returncode == 2
    for change in (dict(workload="other"), dict(ranks=2), dict(samples=10), dict(retries=1)):
        assert compare(**change).returncode == 2


@pytest.mark.distributed
def test_benchmark_uses_matching_windows_and_reduces_peak_and_time(distributed_device):
    p = SampleParallel(torch.distributed.group.WORLD)
    vmc = _driver(distributed_device, p)
    with pytest.raises(ValueError, match="match"):
        benchmark_updates(vmc, workload="table", windows=p.rank + 1)
    with pytest.raises((ValueError, RuntimeError), match="positive|another rank"):
        benchmark_updates(vmc, workload="table", windows=True if p.rank == 0 else 1)
    assert vmc.iteration == 0
    space = vmc.state.space
    other = _TableState(space, [1, 1, 1, 1]).to(distributed_device)
    family = StateCollection([vmc.state.model, other])
    excited = ExcitedVMC(
        vmc.H,
        state=MultiState(space, model=family, parallel=p, sampling=ExactSum()),
        optimizer=torch.optim.SGD(family.parameters(), lr=0.001),
        objective=NES(),
    )
    for driver in (vmc, excited):
        result = benchmark_updates(
            driver, workload="table", warmup=1, steps_per_window=2, windows=2
        )
        assert result["end_iteration"] == 5 and result["ranks"] == p.size
        assert result["window_seconds"] == p.broadcast_object(result["window_seconds"])
        assert result["peak_gpu_bytes"] == p.broadcast_object(result["peak_gpu_bytes"])
        if distributed_device.type == "cuda":
            assert result["peak_gpu_bytes"] and result["peak_gpu_reserved_bytes"]
