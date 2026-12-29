"""Host-side summaries for VMC, excited-state VMC and TDVP."""

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from os import PathLike
from pathlib import Path
from typing import Protocol, Self, TextIO

import torch

__all__ = ["ConsoleLogger", "JSONLLogger", "RuntimeLog"]


class _Update(Protocol):
    @property
    def iteration(self) -> int: ...

    @property
    def seconds(self) -> float: ...


class _Endpoint(Protocol):
    @property
    def step(self) -> int: ...

    @property
    def seconds(self) -> float: ...


type _Step = _Update | _Endpoint


def _plain(value: object) -> object:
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


def _step_index(step: _Step) -> int:
    # VMC measures before the update but publishes after committing it.
    # TDVP records the accepted endpoint itself.
    iteration = getattr(step, "iteration", None)
    return iteration - 1 if iteration is not None else getattr(step, "step")


def _tagged(kind: str, values: Mapping[str, object]) -> dict[str, object]:
    # The convergence tool must never interpret provenance as a committed update.
    record: dict[str, object] = {"type": kind}
    for key, value in values.items():
        if key != "type":
            record[key] = _plain(value)
    return record


def _record(step: _Step) -> dict[str, object]:
    if not is_dataclass(step) or isinstance(step, type):
        raise TypeError("expected a dataclass step record")
    data = {f.name: getattr(step, f.name) for f in fields(step)}
    data["step"] = _step_index(step)
    energy = data.pop("energy", data.get("physical_energy"))
    data["energy_real"] = None if energy is None else energy.real
    data.setdefault("energy_imag", None if energy is None else energy.imag)
    return _tagged("step", data)


class RuntimeLog:
    """Retain a list of scalar records without holding the model or its graph."""

    def __init__(self) -> None:
        self.data: list[dict[str, object]] = []

    def __call__(self, step: _Step) -> None:
        self.data.append(_record(step))


class JSONLLogger:
    """Append JSON lines. Use a context manager for buffered writes.

    The logger sets the top-level `type` for both provenance and step records.
    """

    def __init__(
        self, path: str | PathLike[str], *, provenance: Mapping[str, object] | None = None
    ) -> None:
        self.path: Path = Path(path)
        self._stream: TextIO | None = None
        if provenance is not None:
            self._write(_tagged("provenance", provenance))

    def __enter__(self) -> Self:
        if self._stream is not None:
            raise RuntimeError("logger is already open")
        self._stream = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Flush and close the buffered stream, if open."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def flush(self) -> None:
        """Make buffered records visible to readers without closing the log."""
        if self._stream is not None:
            self._stream.flush()

    def _write(self, record: dict[str, object]) -> None:
        line = json.dumps(record, allow_nan=False) + "\n"
        if self._stream is not None:
            self._stream.write(line)
        else:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)

    def __call__(self, step: _Step) -> None:
        self._write(_record(step))


class ConsoleLogger:
    """Print aligned training metrics at the driver's reporting interval."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream: TextIO | None = stream
        self._columns: str | None = None

    def __call__(self, step: _Step) -> None:
        energy = getattr(step, "energy", getattr(step, "physical_energy", None))
        columns: list[tuple[str, float | None, int, str]] = [("step", _step_index(step), 7, "d")]
        if (time := getattr(step, "time", None)) is not None:
            columns.append(("time", time, 11, ".5g"))
        columns.append(("Re(E)", None if energy is None else energy.real, 19, ".10f"))
        if hasattr(step, "energy_imag") or isinstance(energy, complex):
            columns.append(
                ("Im(E)", getattr(step, "energy_imag", getattr(energy, "imag", None)), 11, ".3e")
            )
        if (stats := getattr(step, "statistics", None)) is not None:
            columns.append(("stderr", stats.standard_error, 11, ".3e"))
        if (norm := getattr(step, "gradient_norm", None)) is not None:
            columns.append(("|grad|", norm, 11, ".3e"))
        if (rate := getattr(step, "acceptance_rate", None)) is not None:
            columns.append(("accept", rate, 8, ".1%"))
        columns.append(("seconds", step.seconds, 10, ".4f"))
        if (peak := getattr(step, "peak_gpu_bytes", None)) is not None:
            columns.append(("peak MiB", peak / (1 << 20), 10, ".1f"))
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
