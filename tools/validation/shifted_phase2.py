"""Phase II staged development runner. Only the scoring process loads an oracle."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from _spectral import digest, load, prepared, save
from _st_paired import Guide, draw, monitor, rows
from _st_training import train_mc
from shifted_molecules import model

from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def study_guide(h, root, prior, cfg, k, arm):
    # Explicitly enumerated calibration prior. Not used by the sparse path.
    if "broad" not in cfg or cfg["broad"][arm] == 1.0:
        return Guide(h.space, cfg["guide"])
    payload = root / "priors.npz"
    if digest(payload) != prior["vectors"]:
        raise ValueError("changed prior vectors")
    with np.load(payload) as data:
        coeff = torch.from_numpy(data[f"{cfg['prior']}_{k}"][:, 1])
    ids = coeff.abs().argsort(descending=True)[: min(64, len(coeff) // 2)]
    return Guide.sparse(h.space, h.index.unrank(ids), coeff[ids].abs().square(), cfg["broad"][arm])


def train(manifest, directory, task, index):
    cfg = json.loads(manifest.read_text())
    case, k = cfg["tasks"][task]
    arm, seed = divmod(index, len(cfg["seeds"]))
    seed = cfg["seeds"][seed]
    root = Path(cfg["inputs"]) / case
    out = directory / str(index)
    out.mkdir()
    start = perf_counter()
    cpu = process_time()
    _, h, info = prepared(root, cfg["manifest"], 1000)
    prior = json.loads((root / "proposed.json").read_text())
    if prior["prepared"] != digest(root / "prepared.json"):
        raise ValueError("changed reference")
    entry = prior["priors"][str(k)][cfg["prior"]]
    prior_s = info["seconds"] + prior["setup_s"] + entry["seconds"]
    omega = entry["omega"]
    head = model(h, seed, cfg["width"])
    guide = study_guide(h, root, prior, cfg, k, arm)
    outcome = train_mc(
        h,
        head,
        guide,
        seed,
        cfg,
        cfg["arms"][arm],
        omega,
        0.09 * entry["gap"],
        out,
        start + cfg["seconds"] - prior_s,
    )
    torch.save(head.state_dict(), out / "model.pt")
    save(
        out / "trained.json",
        dict(
            **outcome,
            case=case,
            k=k,
            seed=seed,
            arm=arm,
            manifest=digest(manifest),
            omega=omega,
            prior=digest(root / "proposed.json"),
            prior_s=prior_s,
            model=digest(out / "model.pt"),
            log=digest(out / "events.jsonl"),
            cpu=process_time() - cpu,
            seconds=perf_counter() - start,
            job=os.getenv("SLURM_JOB_ID"),
        ),
    )


def freeze(manifest, directory):
    cfg = json.loads(manifest.read_text())
    sealed = {}
    for i in range(len(cfg["arms"]) * len(cfg["seeds"])):
        path = directory / str(i)
        meta = json.loads((path / "trained.json").read_text())
        if (
            meta["manifest"] != digest(manifest)
            or meta["model"] != digest(path / "model.pt")
            or meta["log"] != digest(path / "events.jsonl")
        ):
            raise ValueError("artifacts changed before sealing")
        sealed[str(i)] = digest(path / "trained.json")
    save(directory / "seal.json", dict(manifest=digest(manifest), runs=sealed))


def score(manifest, directory, out):
    sealed = json.loads((directory / "seal.json").read_text())
    cfg = load(manifest, sealed["manifest"])
    records = []
    for i, sha in sealed["runs"].items():
        path = directory / i
        meta = load(path / "trained.json", sha)
        if meta["model"] != digest(path / "model.pt") or meta["log"] != digest(
            path / "events.jsonl"
        ):
            raise ValueError("artifacts changed after sealing")
        case = meta["case"]
        root = Path(cfg["inputs"]) / case
        load(root / "proposed.json", meta["prior"])
        _, h, _ = prepared(root, cfg["manifest"], 1000)
        tic = perf_counter()
        seed = meta["seed"]
        head = model(h, seed, cfg["width"])
        head.load_state_dict(torch.load(path / "model.pt", weights_only=True))
        guide = Guide(h.space, cfg["guide"])
        state = MultiState(
            h.space, model=head, sampling=GuidedMixture(mode="importance", guide=guide), memory=None
        )
        sample = draw(guide, cfg["F"], seed, 0, 0, "F")
        ev = monitor(rows(h, state, sample, meta["omega"]), meta["omega"])
        records.append(dict(**meta, F=ev, final_s=perf_counter() - tic))
    save(out / "independent.json", records)
    from _molecular_score import level_metrics, reference, states, window
    from shifted_molecules import columns

    a, h, _ = prepared(Path(cfg["inputs"]) / records[0]["case"], cfg["manifest"], 1000)
    ref = reference(a, h)
    for i, m in zip(sealed["runs"], records, strict=True):
        head = model(h, m["seed"], cfg["width"])
        head.load_state_dict(torch.load(directory / i / "model.pt", weights_only=True))
        state = MultiState(h.space, model=head, sampling=GuidedMixture())
        result = level_metrics(ref, columns(state.model, states(h))[:, 0], m["k"])
        ev = m["F"]
        cost = m["prior_s"] + m["seconds"] + m["final_s"]
        verified = (
            ev["healthy"] and abs(ev["energy"] - ref[0][m["k"]]) + ev["energy_radius"] <= 0.0016
        )
        m.update(
            exact=result,
            window=window(ref[0], m["k"], m["omega"]),
            seconds_total=cost,
            hit=bool(
                result["hit"]
                and verified
                and cost <= cfg["seconds"]
                and m["status"] in ("stopped_candidate", "budget_exhausted")
            ),
        )
        print(
            m["arm"],
            m["seed"],
            m["accepted"],
            m["status"],
            round(cost, 2),
            m["hit"],
            result["nearest"],
            result["delta_mEh"],
            result["sigma_mEh"],
        )
    save(out / "scored.json", records)


if __name__ == "__main__":
    command, path, folder, *args = sys.argv[1:]
    if command == "train":
        train(Path(path), Path(folder), *map(int, args))
    elif command == "freeze":
        freeze(Path(path), Path(folder))
    elif command == "score":
        score(Path(path), Path(folder), Path(args[0]))
    else:
        raise ValueError(command)
