"""The plateau check must reject incomplete or invalid training traces."""

import json
import subprocess
import sys
from pathlib import Path

from nqs_torch.driver import VMCStep
from nqs_torch.logging import JSONLLogger

TOOL = Path(__file__).resolve().parents[2] / "tools/check_convergence.py"


def test_plateau_requires_a_complete_ordered_window(tmp_path):
    path = tmp_path / "log.jsonl"

    def check(values, code, expected):
        rows = [{"type": "provenance", "seed": 5}]
        rows.extend({"type": "step", "step": i, "energy_real": v} for i, v in values)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = subprocess.run(
            [sys.executable, TOOL, path, "--window", "3", "--atol", "0.01"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == code
        assert expected in result.stdout + result.stderr

    check([(0, 1)], 1, "insufficient")
    check([(0, 0), (5, 1), (7, 0)], 1, "not stable")
    check([(0, 1), (5, 0), (7, 0.001), (9, 0)], 0, "plateau")
    check([(0, None)], 2, "finite scalar")
    check([(0, True)], 2, "finite scalar")
    check([(2, 0), (2, 0)], 2, "increasing step")


def test_plateau_reads_logged_metric_and_includes_last_observation(tmp_path):
    path = tmp_path / "run.jsonl"
    with JSONLLogger(path, provenance={"seed": 5, "type": "step"}) as log:
        for i, norm in [(1, 4.0), (11, 0.5), (12, 0.25)]:
            log(VMCStep(iteration=i, energy=-i, gradient_norm=norm, seconds=1.0))

    cmd = [sys.executable, TOOL, path, "--metric", "gradient_norm", "--atol", "0.25"]
    result = subprocess.run([*cmd, "--window", "2"], capture_output=True, text=True, check=True)
    assert "step=11" in result.stdout and "gradient_norm range=0.25" in result.stdout
    invalid = subprocess.run([*cmd, "--window", str(sys.maxsize + 1)], capture_output=True)
    assert invalid.returncode == 2
