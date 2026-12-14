"""Check scalar logging and checkpoint transport separately from the optimizer."""

import io
import json
from collections import OrderedDict
from types import SimpleNamespace

import h5py
import pytest
import torch

from nqs_torch.checkpoint import _hdf5
from nqs_torch.driver import ExcitedVMCStep, TDVPStep, VMCStep
from nqs_torch.driver._loop import run_steps
from nqs_torch.logging import ConsoleLogger, JSONLLogger, RuntimeLog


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
