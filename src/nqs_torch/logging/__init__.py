"""Host-side summaries for VMC, excited-state VMC and TDVP."""

import json
import math
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path

import torch

__all__ = ["ConsoleLogger", "JSONLLogger", "RuntimeLog"]


def _plain(value):
    # Avoid dataclasses.asdict's deep copies, especially for optional diagnostics.
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("log scalar metrics only, use a checkpoint for tensors")
        return _plain(value.detach().item())
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, complex):
        return {"real": _plain(value.real), "imag": _plain(value.imag)}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _step_index(step):
    # VMC measures before the update but publishes after committing it.
    # TDVP records the accepted endpoint itself.
    return step.iteration - 1 if hasattr(step, "iteration") else step.step


def _record(step):
    data = {f.name: getattr(step, f.name) for f in fields(step)}
    data["step"] = _step_index(step)
    energy = data.pop("energy", data.get("physical_energy"))
    data["energy_real"] = None if energy is None else energy.real
    data.setdefault("energy_imag", None if energy is None else energy.imag)
    return _plain({"type": "step", **data})


class RuntimeLog:
    """Retain a list of scalar records without holding the model or its graph."""

    def __init__(self):
        self.data = []

    def __call__(self, step):
        self.data.append(_record(step))


class JSONLLogger:
    """Append JSON lines. Use a context manager for buffered writes."""

    def __init__(self, path, *, provenance=None):
        self.path = Path(path)
        self._stream = None
        if provenance is not None:
            self._write(_plain({"type": "provenance", **provenance}))

    def __enter__(self):
        if self._stream is not None:
            raise RuntimeError("logger is already open")
        self._stream = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def flush(self):
        if self._stream is not None:
            self._stream.flush()

    def _write(self, record):
        line = json.dumps(record, allow_nan=False) + "\n"
        if self._stream is not None:
            self._stream.write(line)
        else:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)

    def __call__(self, step):
        self._write(_record(step))


class ConsoleLogger:
    """Print aligned training metrics at the driver's reporting interval."""

    def __init__(self, stream=None):
        self.stream = stream
        self._columns = None

    def __call__(self, step):
        energy = getattr(step, "energy", getattr(step, "physical_energy", None))
        columns = [("step", _step_index(step), 7, "d")]
        if hasattr(step, "time"):
            columns.append(("time", step.time, 11, ".5g"))
        columns.append(("Re(E)", None if energy is None else energy.real, 19, ".10f"))
        if hasattr(step, "energy_imag") or isinstance(energy, complex):
            columns.append(
                ("Im(E)", getattr(step, "energy_imag", getattr(energy, "imag", None)), 11, ".3e")
            )
        if getattr(step, "statistics", None) is not None:
            columns.append(("stderr", step.statistics.standard_error, 11, ".3e"))
        if hasattr(step, "gradient_norm"):
            columns.append(("|grad|", step.gradient_norm, 11, ".3e"))
        if getattr(step, "acceptance_rate", None) is not None:
            columns.append(("accept", step.acceptance_rate, 8, ".1%"))
        columns.append(("seconds", step.seconds, 10, ".4f"))
        if getattr(step, "peak_gpu_bytes", None) is not None:
            columns.append(("peak MiB", step.peak_gpu_bytes / (1 << 20), 10, ".1f"))
        stream = self.stream if self.stream is not None else sys.stdout
        header = "  ".join(f"{label:>{width}}" for label, _, width, _ in columns)
        if self._columns != header:
            print(header, file=stream)
            self._columns = header
        print(
            "  ".join(
                f"{'-':>{width}}" if value is None else format(value, f">{width}{fmt}")
                for _, value, width, fmt in columns
            ),
            file=stream,
            flush=True,
        )
