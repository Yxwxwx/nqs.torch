"""One locked single-device trajectory. Stage with Phase 1 common.py and train.py."""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from nqs_torch.driver import IPIBranch, IPIPolicy

if TYPE_CHECKING:
    from tools.validation.ipi_phase1.common import fingerprint, json_line, read_problem, save
    from tools.validation.ipi_phase1.train import History, born, state_digest, train_born
else:
    from common import fingerprint, json_line, read_problem, save
    from train import History, born, state_digest, train_born


def problem(directory, row):
    path, target, _ = read_problem(directory, row["case"])
    if row["roots"] == "8":
        target = IPIBranch((1, 3, 3, 0, 1, 0), 8)
    if tuple(map(int, row["roots"].split())) != target.roots:
        raise ValueError("target mismatch")
    return path, target


def build(path, target, cfg, seed):
    if "recipe" in cfg:
        return born(path, cfg, seed, "cuda"), {}
    support = path.prepare(target)
    measure = support.sampling(cfg["samples"], first=cfg["first"], capacity=cfg["capacity"])
    driver = support.driver(
        measure,
        seed=seed,
        device="cuda",
        floor=cfg["floor"],
        rcond=cfg["rcond"],
        shared=cfg["shared"],
        lift=cfg["lift"],
        guard_ridge_rel=cfg["xi"],
        guard_rows=cfg["guard_rows"],
    )
    return driver, dict(preparation=support.metadata, allocation=measure.checkpoint_metadata())


class Ledger(History):
    """Only a committed snapshot can be used at a wall-clock cutoff."""

    def __init__(self, output, model, start, seconds, nes):
        super().__init__(output, model, start, seconds)
        self.nes = nes
        self.cuts.append(seconds)

    def __call__(self, row, model):
        kind = row["event"]
        if row.get("design", {}).get("exact_sum"):
            raise RuntimeError("unexpected enumeration")
        self.peak = max(self.peak, torch.cuda.max_memory_allocated(), row.get("peak", 0))
        self.reserved = max(self.reserved, torch.cuda.max_memory_reserved())
        self.count += 1
        elapsed = self.now()
        row.update(wall=elapsed, event_id=self.count)
        self.f.write(json_line(row) + "\n")
        self.f.flush()
        while self.cuts and elapsed > self.cuts[0]:
            self.store(self.prev, f"before_{self.cuts.pop(0)}")
        if elapsed > self.budget:
            return
        committed = (
            kind == "start"
            or (self.nes and kind == "step")
            or (kind == "segment_end" and row["valid"])
            or (kind == "monitor" and row.get("final") and row["reports"] >= 2)
        )
        snapshot = kind in (
            "start",
            "segment_start",
            "segment_end",
            "rollback",
            "failure",
            "endpoint",
            "predictor",
            "monitor",
        ) or (kind == "step" and (row["attempt"] % (64 if self.nes else 8) == 0))
        if not (committed or snapshot):
            return
        meta = {
            k: row[k] for k in ("event_id", "attempt", "accepted", "coordinate", "wall", "event")
        }
        meta.update(
            lam=row.get("lam", row["coordinate"]),
            committed=committed,
            candidate=kind == "monitor" and committed,
        )
        frame = (meta, self.layout.pack_parameters().cpu())
        if committed:
            self.prev = frame
        if snapshot:
            self.store(frame, kind)
        if kind in ("segment_end", "failure", "endpoint"):
            print(
                kind,
                row["attempt"],
                round(elapsed, 3),
                row["coordinate"],
                row.get("error"),
                flush=True,
            )


def run(request):
    if any(find_spec(p) for p in ("pyscf", "pyblock2", "block2")):
        raise RuntimeError("reference code visible")
    lock = json.loads(Path("recipe.json").read_text())
    matrix = Path("matrix.csv")
    if fingerprint(matrix) != lock["matrix_sha256"]:
        raise ValueError("matrix changed")
    row = next(r for r in csv.DictReader(matrix.open()) if r["run_id"] == request)
    cfg = lock["parameters"][request]
    suite = row["case"]
    seed = int(row["seed"])
    if fingerprint(Path(suite + ".npz")) != lock["inputs"][suite]:
        raise ValueError("input changed")
    output = Path("out")
    output.mkdir(exist_ok=True)
    start = perf_counter()
    if torch.cuda.device_count() != 1 or row["hardware"] not in torch.cuda.get_device_name(0):
        raise ValueError("assigned device differs from registration")
    torch.cuda.reset_peak_memory_stats()
    path, target = problem(".", row)
    d, info = build(path, target, cfg, seed)
    net = d.state.model
    seconds = 1800.0
    nes = "recipe" in cfg
    history = Ledger(output, net, start, seconds, nes)
    torch.save(net.state_dict(), output / "initial.pt")
    gpu = torch.cuda.get_device_properties(0)
    save(
        output / "header.json",
        dict(
            case=row,
            settings=cfg,
            labels=target.roots,
            path=path.fingerprint,
            sha256=lock["inputs"][suite],
            matrix_sha256=fingerprint(matrix),
            lock=fingerprint(Path("recipe.json")),
            script=fingerprint(Path(__file__)),
            job=os.environ["SLURM_JOB_ID"],
            node=os.uname().nodename,
            model=state_digest(net),
            dim=path.space.index.dimension,
            parameters=history.layout.n_parameters,
            heads=net.n_states,
            frozen=sum(p.numel() for p in net.parameters() if not p.requires_grad),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            card=gpu.name,
            uuid=str(gpu.uuid),
            threads=torch.get_num_threads(),
            build_seconds=history.now(),
            seed=seed,
            **info,
        ),
    )
    history(dict(event="start", attempt=0, accepted=0, coordinate=float(nes)), net)
    if nes:
        result = train_born(d, cfg, history, output, None)
    else:
        policy = IPIPolicy(**{**cfg["policy"], "groups": tuple(cfg["policy"]["groups"])})
        save(output / "policy.json", asdict(policy))
        try:
            reply = d.transport(
                path=path,
                target=target,
                policy=policy,
                checkpoint=output / "state.chk",
                max_seconds=seconds,
                callback=history,
                initial_seconds=history.now(),
            )
        except ValueError as err:
            if "anchor_unresolved" not in str(err):
                raise
            result = dict(
                status="unresolved",
                reason=str(err),
                attempts=0,
                accepted=0,
                coordinate=0.0,
                costs={},
            )
            torch.save(net.state_dict(), output / "state.chk")
        else:
            result = dict(
                status=reply.status,
                reason=reply.reason,
                attempts=reply.attempts,
                accepted=reply.accepted,
                coordinate=reply.coordinate,
                costs=reply.costs,
                diagnostics=reply.estimates,
            )
    history.finish()
    if "pyscf" in sys.modules:
        raise RuntimeError("reference contamination")
    elapsed = history.now()
    save(
        output / "sealed.json",
        dict(
            case=row,
            matrix_sha256=fingerprint(matrix),
            files={p.name: fingerprint(p) for p in output.iterdir()},
            smoke=False,
            peak=history.peak,
            peak_reserved=history.reserved,
            elapsed=elapsed,
            excess=max(0.0, elapsed - seconds),
            last=history.items[-1],
            **result,
        ),
    )
    print(request, result["reason"], result["attempts"], result["accepted"], elapsed, flush=True)


if __name__ == "__main__":
    (name,) = sys.argv[1:]
    run(name)
