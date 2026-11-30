"""Structured JSONL records for VMC training."""

import json
from dataclasses import asdict
from pathlib import Path


class JSONLLogger:
    """Append provenance and completed iteration records to a JSONL file."""

    def __init__(self, path, *, provenance):
        self.path = Path(path)
        self._write({"type": "provenance", **provenance})

    def _write(self, record):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def __call__(self, step):
        record = asdict(step)
        energy = record.pop("energy")
        if record["statistics"] is not None and not record["statistics"]["standard_error"] >= 0:
            record["statistics"]["standard_error"] = None
        self._write(
            {"type": "step", "energy_real": energy.real, "energy_imag": energy.imag, **record}
        )
