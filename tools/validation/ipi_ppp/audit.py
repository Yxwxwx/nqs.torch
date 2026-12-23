"""Audit sealed single-GPU development evidence. Never promote a partial branch."""

from __future__ import annotations

import csv
import json
import tarfile
from math import isclose
from pathlib import Path
from typing import Any

import torch

from tools.validation.ipi_phase6.seal import digest

ROOT = Path("logs/ipi_ppp_repair")
RUN = Path("runs/ipi_ppp_repair")
SAI = ROOT / "sai"


def write(name, records):
    if not records:
        return
    fields = list(dict.fromkeys(key for row in records for key in row))
    with (ROOT / f"{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(records)


def verify_job(j, tag):
    for line in (SAI / f"{j}.sha").read_text().splitlines():
        checksum, path = line.split()
        if digest(SAI / path) != checksum:
            raise ValueError(f"changed artifact {path}")
    # Check the actual files used for analysis against the transferred archive.
    with tarfile.open(SAI / f"result-{j}.tgz") as archive:
        members = {x.name: x for x in archive if x.isfile()}
        outputs = {str(x.relative_to(SAI / j)) for x in (SAI / j / "out").rglob("*") if x.is_file()}
        if outputs != set(members):
            raise ValueError(f"archive mismatch for job {j}")
        for name in outputs:
            f = archive.extractfile(members[name])
            if f is None or f.read() != (SAI / j / name).read_bytes():
                raise ValueError(f"changed output {j}/{name}")
    src = RUN / "bundles" / (tag + ".tar.gz")
    key = digest(src)
    if key != Path(str(src) + ".sha").read_text().split()[0]:
        raise ValueError("source digest changed")
    logs = (SAI / f"{j}.out").read_text().splitlines()
    env = next(
        json.loads(row) for row in logs if row.startswith('{"job":') and '"allocated_gpus"' in row
    )
    assert (
        env["job"] == j and env["visible_gpus"] == env["allocated_gpus"] == env["active_ranks"] == 1
    )
    assert env["devices"][0]["capability"] == [7, 0]
    return dict(
        device=env["devices"][0]["name"],
        cards=1,
        torch=env["torch"],
        triton=env["triton"],
        cuda=env["cuda_build"],
        revision=logs[1],
        source=key,
    )


def passed(sample):
    return (
        0 <= sample["rho"] <= sample["upper"] <= 0.004
        and sample["norm_ess"] >= 32
        and (sample["residual_ess"] >= 32 or sample["upper"] < 1e-11)
    )


def verify_groups(folder, data):
    """Rebuild both independent ratio estimates from the saved physical rows."""
    first, second = torch.load(folder / "groups.pt", map_location="cpu", weights_only=True)

    def ratio(rows):
        n = data.get("observations", 8192)
        if rows.shape != (n, 2) or not torch.isfinite(rows).all() or (rows[:, 1] < 0).any():
            raise ValueError("invalid physical rows")
        blocks = rows.view(8, -1, 2).sum(1)
        total = blocks.sum(0)
        a, b = (total - blocks).T
        err = (a / b).std() * (7 / 8**0.5)
        return total[0] / total[1], err

    if (second[:, 0] < 0).any():
        raise ValueError("negative residual weight")
    e, se = ratio(first)
    r, sr = ratio(second)
    for name, value in {
        "energy": e,
        "se": se,
        "rho": r.sqrt(),
        "upper": (r + 3 * sr).sqrt(),
        "rho2_per_site": r / 30,
    }.items():
        if not isclose(data[name], float(value), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"inconsistent {name}")
    ess = second.sum(0).square() / second.square().sum(0)
    torch.testing.assert_close(ess, ess.new_tensor(data["ess"]), rtol=1e-10, atol=1e-10)
    parts = second.view(8, -1, 2).sum(1)
    a, b = (parts.sum(0) - parts).T
    deleted = (a / b).sqrt()
    mass = second[:, 0] / second[:, 0].sum()
    return dict(
        max_residual_mass=float(mass.max()),
        top10_mass=float(mass.topk(min(len(mass), 10)).values.sum()),
        delete_min=float(deleted.min()),
        delete_max=float(deleted.max()),
    )


def paired_gain(control, lifted):
    """Compare two sealed states at the same H on the same independent rows."""
    for label in ("target", "tau", "seed", "observations"):
        if control[label] != lifted[label]:
            raise ValueError(f"mismatched {label}")

    def read(row):
        folder = SAI / row["job"] / "out"
        _, second = torch.load(folder / "groups.pt", map_location="cpu", weights_only=True)
        parts = second.view(8, -1, 2).sum(1)
        total = parts.sum(0)
        a, b = (total - parts).T
        return a / b

    jk = 100 * (1 - read(lifted) / read(control))
    return dict(
        target=control["target"],
        tau=control["tau"],
        control=control["job"],
        lifted=lifted["job"],
        gain_percent=100 * (1 - (lifted["rho"] / control["rho"]) ** 2),
        se_percent=float(jk.std()) * 7 / 8**0.5,
    )


def ground_trace(folder, data):
    parent = SAI / data["parent"] / "out"
    source = json.loads((parent / "log.json").read_bytes())
    assert source["mode"] == "sr" and source["seed"] == data["seed"]
    assert data["initial"] == digest(parent / "leg1.pt") == source["legs"][-1]["sha"]
    assert data["coupling"] == [1.0] * 3 and data["width"] == source["width"]
    assert data["seal"] == digest(folder / "sealed.pt")
    previous = torch.load(parent / "leg1.pt", map_location="cpu", weights_only=True)
    assert previous["cursor"] == data["initial_cursor"]
    steps = data["steps"]
    assert data["completed"] == data["start"] + len(steps) - int("failure" in data)
    assert all(s["fit"] <= 0.1 for s in steps[: data["completed"] - data["start"]])
    rows = []
    for check in data["checks"]:
        assert digest(folder / f"vmc{check['step']}.pt") == check["sha"]
        rows.append(dict(job=data["job"], stage="monitor", **check))
    obs = data["independent"]
    rows.append(
        dict(job=data["job"], step=data["completed"], stage="held", sha=data["seal"], **obs)
    )
    for row in rows:
        row.update(rho2_per_site=row["rho"] ** 2 / 30, residual_ok=passed(row))
    return rows


def branch(folder, data, events):
    tau = data["origin"]["tau"]
    j = data["job"]
    method = data.get("arm", "refresh" if "initial_check" in data else "retained")
    for i, step in enumerate(data["events"]):
        if step["start"] != tau:
            raise ValueError("branch continuity")
        if "checkpoint" not in step:
            events.append(
                dict(
                    job=j,
                    index=i,
                    start=tau,
                    trial=step["trial"],
                    accepted=False,
                    reason="incomplete",
                )
            )
            break
        if digest(folder / f"step{i}.pt") != step["checkpoint"]:
            raise ValueError("checkpoint digest")
        assert step["next_cursor"] > step["cursor"]
        history = step["steps"]
        if step["accepted"]:
            mid = (tau + step["trial"]) * 0.5
            approvals = [x for x in history if "approval" in x and passed(x["approval"])]
            assert [s["tau"] for s in approvals] == [step["trial"], mid, step["trial"]]
            assert all(passed(s["screen"]) and s["overlap"] >= 0.9 for s in approvals)
            assert all(0 <= s["fit"] <= 0.10 for s in history)
            assert step["distance"] <= 0.01 and step["overlap"] >= 0.9
            tau = step["trial"]
        screen = history[-1].get("screen", {}) if history else {}
        events.append(
            dict(
                job=j,
                index=i,
                start=step["start"],
                method=method,
                trial=step["trial"],
                end=tau,
                accepted=step["accepted"],
                reason=step.get("reason", ""),
                n=len(history),
                total_updates=sum(len(e["steps"]) for e in data["events"][: i + 1]),
                max_fit=max((s["fit"] for s in history if "fit" in s), default=None),
                approvals=sum("approval" in s for s in history),
                overlap=step.get("overlap"),
                distance=step.get("distance"),
                elapsed=step["elapsed"],
                last_rho=screen.get("rho"),
                last_upper=screen.get("upper"),
                last_residual_ess=screen.get("residual_ess"),
                hash=step["checkpoint"],
            )
        )
    assert tau == data["end"]


def main():
    accounts = {
        x[0]: x
        for x in csv.reader((SAI / "futr-sacct.psv").read_text().splitlines(), delimiter="|")
    }
    jobs = []
    legs = []
    events = []
    checks = []
    ground = []
    for line in (SAI / "jobs.tsv").read_text().splitlines():
        j, tag, submitted, command = line.split("\t")
        if not (SAI / f"{j}.sha").exists():
            print("pending retrieval", j)
            continue
        state = accounts[j]
        info: dict[str, Any] = dict(
            job=j,
            tag=tag,
            submitted=submitted,
            command=command,
            status=state[4],
            elapsed_slurm=int(state[9]),
            **verify_job(j, tag),
        )
        folder = SAI / j / "out"
        files = [
            folder / k
            for k in ("log.json", "data.json", "pilot.json", "data.jsonl")
            if (folder / k).is_file()
        ]
        if files:
            path = files[0]
            data = json.loads(
                path.read_bytes() if path.suffix == ".json" else path.read_bytes().splitlines()[-1]
            )
            info.update(
                seconds=data.get("elapsed", data.get("seconds", "")),
                peak=data.get("peak", ""),
                log_hash=digest(path),
            )
            for i, leg in enumerate(data.get("legs", [])):
                assert digest(folder / f"leg{i}.pt") == leg["sha"]
                a, b, c = leg["abc"]
                obs = leg["verify"]
                legs.append(
                    dict(
                        job=j,
                        tag=tag,
                        index=i,
                        a=a,
                        b=b,
                        c=c,
                        steps=len(leg["steps"]),
                        reject=leg.get("rejected", ""),
                        overlap=leg["overlap"],
                        rho2_site=obs["rho"] ** 2 / 30,
                        **obs,
                    )
                )
            if "events" in data:
                branch(folder, data, events)
            if data.get("mode") == "energy_sr" and "independent" in data:
                ground.extend(ground_trace(folder, data))
            if "defects" in data:
                tails = verify_groups(folder, data)
                parent = next(
                    x
                    for x in reversed(events)
                    if x["job"] == data["parent"]
                    and "hash" in x
                    and ("index" not in data or x["index"] == data["index"])
                )
                assert data["hash"] == parent["hash"] and data["tau"] == parent["end"]
                ok = (
                    0 <= data["rho"] <= data["upper"] <= 0.004
                    and min(data["ess"]) >= 32
                    and max(
                        data["defects"][k] for k in ["spin_raise", "inversion", "charge", "action"]
                    )
                    < 1e-8
                )
                assert ok == data["local_pass"]
                checks.append(
                    dict(
                        job=j,
                        branch=parent["job"],
                        method=parent["method"],
                        index=parent["index"],
                        seed=data["seed"],
                        observations=data.get("observations", 8192),
                        target=data["target"],
                        tau=data["tau"],
                        energy=data["energy"],
                        se=data["se"],
                        rho=data["rho"],
                        upper=data["upper"],
                        rho2_per_site=data["rho2_per_site"],
                        ess=min(data["ess"]),
                        **data["defects"],
                        **tails,
                        local_ok=ok,
                        status="intermediate" if data["tau"] < 1 else "identity_unresolved",
                    )
                )
        jobs.append(info)
    write("cost", jobs)
    write("coupling", legs)
    write("segments", events)
    write("judge", checks)
    write("ground", ground)
    control, variant = (
        ("fixed", "refresh")
        if any(x["method"] == "fixed" for x in checks)
        else ("refresh", "retained")
    )

    def key(row):
        return row["target"], row["tau"], row["seed"], row["observations"]

    controls = {key(x): x for x in checks if x["method"] == control}
    matches = [
        paired_gain(controls[key(x)], x)
        for x in checks
        if x["method"] == variant and key(x) in controls
    ]
    write("paired", matches)
    print(len(jobs), "jobs", sum(x["elapsed_slurm"] for x in jobs) / 3600, "GPU h")
    print("Synchronous segments", len(events), "checked states", len(checks))


if __name__ == "__main__":
    main()
