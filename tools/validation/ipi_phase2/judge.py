"""Independent spin-resolved endpoint and branch audit, outside the training wheel.

The validation process needs ipi_phase1 and protocol/ on its Python search path.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch

if TYPE_CHECKING:
    from tools.validation.ipi_phase1.common import save, tensor_identity
    from tools.validation.ipi_phase1.reference import Reference, digest, sealed
    from tools.validation.ipi_phase1.score import (
        check_action,
        evaluate,
        path_check,
        rotate,
        weakest,
        write_rows,
    )
    from tools.validation.ipi_phase1.train import born_model, state_digest
else:
    from common import save, tensor_identity
    from reference import Reference, digest, sealed
    from score import check_action, evaluate, path_check, rotate, weakest, write_rows
    from train import born_model, state_digest
from worker import problem

from nqs_torch.gradient._amplitude import RealParameterLayout


def inputs(root, name):
    lock = json.loads((root / "development_lock.json").read_text())
    folder = root / name
    seal = json.loads((folder / "sealed.json").read_text())
    header = json.loads((folder / "header.json").read_text())
    case = header["case"]
    if case["role"] == "heldout":
        sealed(root)
    if (
        name != case["run_id"]
        or case != seal["case"]
        or seal["smoke"]
        or lock["matrix_sha256"] != seal["matrix_sha256"]
        or digest(root / "matrix_locked.csv") != seal["matrix_sha256"]
        or lock["parameters"][name] != header["settings"]
        or header["lock"] != lock["recipe_sha256"]
        or header["script"] != lock["script"]
        or any(digest(folder / k) != sha for k, sha in seal["files"].items())
    ):
        raise ValueError("archive or registration mismatch")
    return folder, header, seal


def independent(ref, wave, labels):
    import importlib

    judge = importlib.import_module("accept")
    e, v, check = ref.get(1.0)
    if wave.shape[1] > len(labels):
        try:
            _, _, wave, _ = rotate(ref, wave)
        except ArithmeticError:
            return {"ok": False, "reason": "rank_loss"}
        wave = wave[:, labels]
    return judge.score(
        wave,
        v[:, labels],
        e[labels],
        ref.gap(e),
        max(check["residual0"], check["residual1"]),
        ref.apply,
        lambda z: ref.ss @ z,
    )


@torch.no_grad()
def audit(root, directory, name):
    start = perf_counter()
    folder, header, seal = inputs(root, name)
    row = header["case"]
    path, target = problem(directory, row)
    ref = Reference(directory, row["case"])
    cfg = header["settings"]
    labels = header["labels"]
    if (
        ref.sha != header["sha256"]
        or path.fingerprint != header["path"]
        or labels != list(target.roots)
    ):
        raise ValueError("Hamiltonian, phase or target mismatch")
    _, _, cert = ref.get(1.0)
    controls = check_action(ref, path)
    seconds = perf_counter() - start
    nes = "recipe" in cfg
    model = (
        born_model(path, cfg["n"], header["seed"], "cpu")
        if nes
        else path.prepare(target).model(header["seed"], floor=cfg["floor"], shared=cfg["shared"])
    )
    model.load_state_dict(torch.load(folder / "initial.pt", map_location="cpu", weights_only=True))
    if state_digest(model) != header["model"]:
        raise ValueError("model identity mismatch")
    layout = RealParameterLayout(model)
    x = torch.tensor(ref.rows, dtype=torch.long)
    events = [json.loads(line) for line in (folder / "events.jsonl").open()]
    if any(
        a.get("design", {}).get("exact_sum")
        or a.get("design", {}).get("observations", 0) >= ref.dim
        for a in events
    ):
        raise ValueError("invalid center panel")
    tic = perf_counter()
    branch = (
        path_check(ref, labels, [a["lam"] for a in events if a["event"] == "segment_start"])
        if not nes
        else dict(resolved=True)
    )
    branch_seconds = perf_counter() - tic
    stage_ok = branch["resolved"]
    frames = []
    roots = []
    last_hash = None
    wave = None
    outcome = {}
    per_root = []
    previous = None
    trial = {}
    with h5py.File(folder / "frames.h5") as f:
        for key in range(len(f)):
            ds = f[str(key)]
            if not isinstance(ds, h5py.Dataset):
                raise ValueError("bad frame")
            m = json.loads(str(ds.attrs["record"]))
            theta = torch.tensor(ds[...])
            if tensor_identity(theta) != m["theta"]:
                raise ValueError("frame mismatch")
            if not m["committed"]:
                continue
            if last_hash != m["theta"]:
                for p, t in zip(layout.parameters, layout.unflatten(theta), strict=True):
                    p.copy_(t)
                wave = (
                    torch.cat([model.amplitude(z) for z in x.split(2048)]).numpy()
                    * ref.phase[:, None]
                )
                outcome, per_root = evaluate(ref, wave, labels)
                last_hash = m["theta"]
            assert wave is not None
            rec: dict = {**m, **outcome}
            if not nes and m["tag"] in ("start", "segment_end"):
                lam = m["coordinate"]
                if not lam:
                    previous = ref.shell()[0]
                    rec["branch"] = weakest(previous, np.linalg.qr(wave)[0])
                    stage_ok &= rec["branch"] > 1 - 1e-10
                elif previous is not None:
                    _, energies, q, hq = rotate(ref, wave, lam)
                    _, vecs, _ = ref.get(lam)
                    rec.update(
                        branch=weakest(vecs[:, labels], q),
                        retained=weakest(previous, q),
                        stage_residual=float(np.linalg.norm(hq - q * energies, axis=0).max()),
                    )
                    stage_ok &= min(rec["branch"], rec["retained"]) >= 0.5
                    previous = q
            rec.update(
                valid_path=bool(stage_ok),
                passed=bool(stage_ok and m["coordinate"] == 1 and rec["ok"]),
            )
            if m["coordinate"] != 1:
                rec["reason"] = "incomplete+" + rec["reason"]
            if not stage_ok:
                rec["reason"] = "path_unresolved+" + rec["reason"]
            if m["tag"] == "final":
                trial = independent(ref, wave, labels)
                if trial["ok"] != outcome["ok"]:
                    raise ArithmeticError("inconsistent offline judgments")
            frames.append(rec)
            roots.extend(
                dict(key=m["key"], attempt=m["attempt"], wall=m["wall"], **item)
                for item in per_root
            )
    last = frames[-1]
    if last["theta"] != seal["last"]["theta"] or last["wall"] > 1800 or last["tag"] != "final":
        raise ValueError("wrong endpoint")
    first = next((i for i, item in enumerate(frames) if item["passed"]), None)
    online = bool(seal["status"] == "candidate" and last["candidate"])
    report = root / "scores" / name
    report.mkdir(parents=True, exist_ok=True)
    write_rows(report / "frames.csv", frames)
    write_rows(report / "roots.csv", roots)
    save(report / "path.json", branch)
    summary = dict(
        case=row,
        job=header["job"],
        initial=header["model"],
        card=header["card"],
        uuid=header["uuid"],
        seconds=seal["elapsed"],
        build_seconds=header["build_seconds"],
        reference=cert,
        reference_seconds=seconds,
        path_seconds=branch_seconds,
        score_seconds=perf_counter() - start,
        controls=controls,
        peak=max(seal["peak"], seal["costs"].get("peak_bytes", 0)),
        reserved=seal["peak_reserved"],
        reason=seal["reason"],
        attempts=seal["attempts"],
        accepted=seal["accepted"],
        costs=seal["costs"],
        last=last,
        online=online,
        qualified=bool(last["passed"] and online),
        false_positive=bool(online and not last["passed"]),
        maintained=first is not None and all(a["passed"] for a in frames[first:]),
        first=[frames[max(0, first - 1)]["wall"], frames[first]["wall"]]
        if first is not None
        else None,
        per_root=per_root,
        independent=trial,
        judge_job=os.environ["SLURM_JOB_ID"],
    )
    save(report / "summary.json", summary)
    print(
        name,
        seal["reason"],
        last["coordinate"],
        last.get("weakest"),
        last.get("ratio"),
        last["passed"],
        flush=True,
    )


if __name__ == "__main__":
    for request in sys.argv[3:]:
        audit(Path(sys.argv[1]), Path(sys.argv[2]), request)
