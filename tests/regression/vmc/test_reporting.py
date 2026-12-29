"""Training schedules, logging, benchmark accounting and checkpoint transport."""

import io
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from nqs_torch.checkpoint import _hdf5
from nqs_torch.distributed import SampleParallel
from nqs_torch.driver import VMC, ExcitedVMC, ExcitedVMCStep, TDVPStep, VMCStep, benchmark_updates
from nqs_torch.driver._loop import run_steps
from nqs_torch.hilbert import Q, Space
from nqs_torch.logging import ConsoleLogger, JSONLLogger, RuntimeLog
from nqs_torch.models import StateCollection
from nqs_torch.objective import NES
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import FullSumState, MultiState
from tests._fixtures.dense import _DenseOp, _TableState


def test_log_sinks_share_the_driver_schedule(tmp_path):
    records, console, history = [], io.StringIO(), RuntimeLog()
    path = tmp_path / "run.jsonl"

    def step(*, diagnostics):
        driver.iteration += 1
        return VMCStep(
            driver.iteration, -1 + 0.25j, 0.5, 0.125, acceptance_rate=0.625 if diagnostics else None
        )

    driver = SimpleNamespace(iteration=0, state=SimpleNamespace(), step=step)
    run_steps(driver, 6, records.append, 3, log=(ConsoleLogger(console), history, path))
    assert [step.iteration for step in records] == [1, 4, 6]
    assert [row["step"] for row in history.data] == [0, 3, 5]
    assert [row["iteration"] for row in history.data] == [1, 4, 6]
    assert [int(line.split()[0]) for line in console.getvalue().splitlines()[1:]] == [0, 3, 5]
    assert "62.5%" in console.getvalue() and console.getvalue().count("Re(E)") == 1
    assert history.data == [json.loads(line) for line in path.read_text().splitlines()]
    assert history.data[-1]["energy_imag"] == 0.25
    run_steps(driver, 4, None, 3, log=history)
    assert [row["step"] for row in history.data] == [0, 3, 5, 6, 9]

    with JSONLLogger(path, provenance={"seed": 7}) as writer:
        writer(
            ExcitedVMCStep(1, 1.0, 2.0, 0.0, 4.0, 0.1, diagnostics={"unavailable": float("nan")})
        )
        writer(
            TDVPStep(
                2, 0.5, 0.1, 1.0, -0.1, None, None, None, 1, 0, 0, 0.3, observables={"z": 2 + 3j}
            )
        )
    seed, excited, tdvp = [json.loads(line) for line in path.read_text().splitlines()[-3:]]
    assert seed == {"seed": 7, "type": "provenance"}
    assert excited["step"] == 0 and excited["iteration"] == 1 and tdvp["step"] == 2
    assert excited["energy_real"] == 2 and excited["diagnostics"]["unavailable"] is None
    assert tdvp["energy_imag"] == -0.1 and tdvp["observables"]["z"] == {"real": 2, "imag": 3}
    with pytest.raises(ValueError, match="scalar"):
        history(ExcitedVMCStep(1, 1.0, 2.0, 0.0, 4.0, 0.1, diagnostics={"large": torch.zeros(2)}))


@pytest.mark.gpu
def test_checkpoint_coalesces_cuda_transfers_without_casts(monkeypatch, tmp_path):
    device = torch.device("cuda", torch.cuda.current_device())
    path = tmp_path / "cuda.chk"
    x = torch.arange(24, device=device, dtype=torch.float64)
    z = torch.complex(x, -x)
    state = OrderedDict(
        a=x[::2], b=x[3], c=x[:0], d=z.conj(), e=z[1:3], f=x.bfloat16(), g=x[::3].bfloat16()
    )
    transfers = []
    pack = _hdf5._pack

    def capture(rows, target):
        transfers.append((len(rows), target.type))
        return pack(rows, target)

    monkeypatch.setattr(_hdf5, "_pack", capture)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream(device))
        with h5py.File(path, "w") as out:
            _hdf5.write(out, "model", state)
        with h5py.File(path, "r") as inp:
            restored = _hdf5.read_model(inp["model"], device)
            cpu = _hdf5.read(inp["model"])
        for name, tensor in state.items():
            torch.testing.assert_close(restored[name], tensor, rtol=0, atol=0)
            torch.testing.assert_close(cpu[name], tensor.cpu(), rtol=0, atol=0)
    assert transfers == [(n, d) for d in ("cpu", "cuda") for n in (3, 2, 2)]


def test_vmc_reports_only_observed_steps():
    calls = []
    records = []

    def step(*, diagnostics):
        driver.iteration += 1
        calls.append(diagnostics)
        return driver.iteration

    driver = SimpleNamespace(iteration=0, state=SimpleNamespace(), step=step)
    assert run_steps(driver, 3, None, 1) == 3
    assert calls == [False, False, True]
    calls.clear()
    run_steps(driver, 4, callback=records.append, log_every=2)
    assert calls == [False, True, False, True] and records == [5, 7]
    calls.clear()
    run_steps(driver, 2, None, 1, log=())
    assert calls == [False, True]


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

    tool = Path(__file__).resolve().parents[3] / "tools/check_performance.py"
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
