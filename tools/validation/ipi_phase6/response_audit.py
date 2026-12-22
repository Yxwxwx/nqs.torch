"""Audit matched single-state development controls outside the frozen formal matrix."""

import argparse
import csv
import json
import math
import tarfile
from decimal import Decimal
from pathlib import Path

from .ledger import emit, read, require, trajectory
from .seal import FILES, digest, verify


def audit(inputs, directory, scores, job, name):
    folder = directory / job / "out"
    seal = verify(folder)
    cfg = read(folder / "config.json")
    summary = read(folder / "summary.json")
    require(summary["job"] == job and cfg["family"] == "ppp", "wrong controller")
    times, _, _ = trajectory(folder, cfg, summary)
    require(
        (
            cfg["seed"],
            cfg["levels"],
            cfg["capacity"],
            cfg["m"],
            cfg["count"],
            cfg["seconds"],
            cfg["backend"],
        )
        == (104109, 3, 144, 96, 8192, 2100, "pools")
        and cfg["conditioned"]
        and cfg["response"]
        and cfg["cross"]
        and not cfg["linear"],
        "workload drift",
    )
    package = inputs / "bundles" / (name + ".tar.gz")
    checksum = digest(package)
    require(checksum == package.with_suffix(".gz.sha").read_text().split()[0], "source drift")
    with tarfile.open(package) as src:
        member = src.extractfile("./source")
        if not member:
            raise ValueError("missing source revision")
        revision = member.read().decode().strip()
    expected = {job + ".out", job + ".err", "result-" + job + ".tgz"}
    hashes = {
        f: h
        for h, f in (line.split() for line in (directory / (job + ".sha")).read_text().splitlines())
    }
    require(
        set(hashes) == expected and all(digest(directory / f) == h for f, h in hashes.items()),
        "archive mismatch",
    )
    with tarfile.open(directory / ("result-" + job + ".tgz")) as archive:
        for f in FILES:
            member = archive.extractfile("out/" + f)
            require(member and member.read() == (folder / f).read_bytes(), "output changed")
    log = (directory / (job + ".out")).read_text().splitlines()
    env = next(json.loads(x) for x in log if x.startswith('{"job":') and '"devices"' in x)
    require(
        revision == log[0]
        and env["job"] == job
        and env["visible_gpus"] == env["allocated_gpus"] == 1
        and "V100" in env["devices"][0]["name"],
        "incorrect platform",
    )
    bill = read(directory / (job + "-billing.json"))["items"]
    require(
        bill and all(x["slurm_job_id"] == job and x["status"] == "settled" for x in bill),
        "unsettled",
    )
    cost = sum(Decimal(x["amounts"]["gross_amount"]) for x in bill)
    result = dict(
        job=job,
        n=cfg["n"],
        target=cfg["target"],
        coulomb=cfg.get("coulomb", False),
        linked=cfg.get("linked", False),
        dressed=cfg.get("dressed", False),
        rtol=cfg.get("gram_rtol", 1e-9),
        tau=times[-1],
        accepted=summary["accepted"],
        attempts=summary["attempts"],
        stop=summary["reason"],
        train_s=summary["wall"],
        peak_MiB=summary["allocated"] / 2**20,
        cost_cny=str(cost),
        revision=revision,
        bundle=checksum,
        seal=seal,
        gpu=env["devices"][0]["name"],
        torch=env["torch"],
        triton=env["triton"],
    )
    if cfg["n"] == 6:
        file = scores / (job + "-check.csv")
        with file.open() as stream:
            data = list(csv.DictReader(stream))
        require(
            [float(x["tau"]) for x in data] == times
            and all(x["seal"] == seal and x["train"] == job for x in data),
            "ED mismatch",
        )
        result.update(
            judge=data[-1]["job"],
            mode="ED",
            rho_meV=float(data[-1]["rho_meV"]),
            path_max_meV=max(float(x["rho_meV"]) for x in data),
            min_F=min(float(x["F"]) for x in data),
            max_S2=max(float(x["S2"]) for x in data),
        )
    else:
        file = scores / (job + "-pilot.json")
        measurements = read(file)
        require(
            measurements["seal"] == seal
            and measurements["train"] == job
            and measurements["tau"] == times[-1],
            "panel mismatch",
        )
        panels = measurements["panels"]
        require(
            len(panels) == 4
            and all(
                row["count"] == 8192 and row["seed"] == 500000000 + 32 * int(job) + 3 * i
                for i, row in enumerate(panels)
            ),
            "sampling drift",
        )
        result.update(
            judge=measurements["job"],
            mode="independent pilot",
            rho_meV=1000 * math.sqrt(sum(x["rho2"] for x in panels) / 4),
            min_ESS=min(x["residual_ess"] for x in panels),
            max_share=max(x["max_residual"] for x in panels),
        )
    result["judge_hash"] = digest(file)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("sai", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("jobs", nargs="+")
    a = parser.parse_args()
    ids = dict(line.split("\t")[:2] for line in (a.sai / "jobs.tsv").read_text().splitlines())
    require(len(a.jobs) == len(set(a.jobs)), "duplicate control")
    results = [audit(a.inputs, a.sai, a.scores, j, ids[j]) for j in a.jobs]
    emit(a.scores / "responses.csv", results)
    for x in results:
        print(x["job"], x["judge"], x["tau"], x["rho_meV"], x["train_s"])
