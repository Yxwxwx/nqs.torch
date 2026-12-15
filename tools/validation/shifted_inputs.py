"""Recreate the recorded Phase II workload under a fresh run ID.

This configuration has already been evaluated. Use new inputs for blind tests.
Use Slurm single-thread workers as in tools/cpu.sbatch. Supply a new root with
input, train and score directories on shared storage. The prepare worker alone
needs PySCF until all endpoints and independent evaluations are frozen.

    python shifted_inputs.py shifted_phase2.json RUN
    python shifted_joint.py train RUN/main.json RUN/main INDEX
    python shifted_joint.py train RUN/high.json RUN/high INDEX

Use one worker per zero-based index. The input worker prints each array bound.
Wait for all arrays. For each PROFILE in main, high execute the commands below,
completing each phase on all profiles before proceeding to the next.

    python shifted_joint.py freeze RUN/PROFILE.json RUN/PROFILE RUN/PROFILE_score
    python shifted_joint.py evaluate RUN/PROFILE.json RUN/PROFILE RUN/PROFILE_score
    python shifted_joint.py score RUN/PROFILE.json RUN/PROFILE RUN/PROFILE_score
    python shifted_summary.py RUN/main_score RUN/high_score RUN/tables

Fixed budgets in seconds include shared integral preparation charged per arm.
Times exclude interpreter imports, scheduling and the post-seal FCI audit. Callers
must preserve the manifest, source snapshot, physics and hardware across arms.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _spectral import digest, prepare, save


def build(protocol: Path, root: Path):
    cfg = json.loads(protocol.read_text())
    groups = cfg.pop("profiles")
    cases = cfg["geometry"]
    if cfg["eta"] != 0 or cfg["guide"] != 1 or len(cfg["B"]) != 2:
        raise ValueError("expected the two-look IID protocol with zero eta")
    proposals = cfg.get("proposals", {})
    if proposals and (
        set(proposals) - {"V", "B1", "B2", "F", "T"}
        or any(set(group["arms"]) - {"D1", "D4"} for group in groups.values())
    ):
        raise ValueError("per-stream proposals require tracked D1 or D4")
    if len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("seeds must be distinct")
    files = {x.name: digest(x) for x in Path(__file__).parent.glob("*.py")}
    root.mkdir(parents=True)
    path = root / "inputs"
    manifest = path / "manifest.json"
    save(manifest, dict(cases=cases))
    for name, group in groups.items():
        if not name.isidentifier() or any(
            c not in cases or k not in cases[c]["roots"] for c, k in group["tasks"]
        ):
            raise ValueError("unknown study or geometry/root")
        (root / name).mkdir()
        save(
            root / (name + ".json"),
            dict(**cfg, **group, manifest=digest(manifest), inputs=str(path), prereg=files),
        )
        n = len(group["tasks"]) * len(group["arms"]) * len(cfg["seeds"])
        print(f"{name} --array=0-{n - 1}")
    for case, data in cases.items():
        if not case.isidentifier():
            raise ValueError("expected a case identifier")
        prepare(data, path / case, digest(manifest))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
