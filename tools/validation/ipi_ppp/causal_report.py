"""Recompute held statistics and reconcile receipts for the PPP causal experiments."""

import csv
import json
from math import isclose

import torch

from nqs_torch.estimator._product_guard import _jk
from tools.validation.ipi_phase6.seal import digest
from tools.validation.ipi_ppp import audit
from tools.validation.ipi_ppp.causal import ROOT as RUN
from tools.validation.ipi_ppp.first_jet import ROOT
from tools.validation.ipi_ppp.ground_probe import paired, stats
from tools.validation.ipi_ppp.replay_terms import raw


def interval(d):
    v, se = stats(d)
    return dict(value=v, se=se, low=v - 2.039513446 * se, high=v + 2.039513446 * se)


def close(x, y):
    if not isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-11):
        raise ValueError((x, y))


def ground(folder, log, record):
    first = None
    prev = None
    values = []
    for obs in log["held"]:
        step = obs["step"]
        a, b, c, d = raw(folder, f"held{step}", obs["sha"])
        e = paired(a, b)
        r = paired(c, d).sqrt()
        for x, y in zip(stats(e) + stats(r), obs["energy"] + obs["rho"], strict=True):
            close(x, y)
        close(r[0] ** 2 / 30, obs["rho2_site"])
        close(obs["upper"], (stats(r * r)[0] + 3 * stats(r * r)[1]) ** 0.5)
        if first is None:
            first = e
            key = log.get(
                "input", log["parents"]["shared" if log.get("start") == "6" else "ground"]
            )
            rank = None
        else:
            key = (
                log["checkpoints"][str(step)]
                if "checkpoints" in log
                else log["events"][step - 1]["sha"]
            )
            path = folder / (f"c{step}.pt" if "checkpoints" in log else f"step{step}.pt")
            assert digest(path) == key
            rank = 29 if "checkpoints" in log else log["events"][step - 1]["rank"]
            for x, y in zip(stats(e - first), obs["delta"], strict=True):
                close(x, y)
        values.append(
            dict(
                **record,
                arm=log["arm"],
                seed=log["seed"],
                parent=log.get("parent_job", log.get("start", "0")),
                added=obs.get("absolute", step),
                checkpoint=key,
                rank=rank,
                energy_eV=float(e[0]),
                se_eV=stats(e)[1],
                rho_eV=float(r[0]),
                rho2_site_eV2=obs["rho2_site"],
                upper_eV=obs["upper"],
                judge_s=obs["seconds"],
                min_ess=min(obs["ess"]),
                held_sha=obs["sha"],
                **(
                    {}
                    if prev is None
                    else dict(
                        delta_eV=obs["delta"][0],
                        delta_se=obs["delta"][1],
                        **{"interval_" + k: v for k, v in interval(e - prev).items()},
                    )
                ),
            )
        )
        prev = e
    return values


def optical(folder, log, record):
    results = []
    parts = []
    arms = {"3874967": "O00", "3874971": "O01", "3874976": "O10", "3874979": "O11"}
    confirm = log["arm"] == "confirm"
    arm = arms[log["parent_job"]] if confirm else log["arm"]
    cfg = json.loads((ROOT / "manifest.json").read_bytes())
    for obs in log["held"]:
        k = obs.get("step", 12 if confirm else 1)
        data = raw(folder, "confirm" if confirm else f"eval{k}", obs["sha"])
        a, b = data["a"], data["b"]
        for t in [a, b]:
            assert t.isfinite().all() and (t[:, 4] >= 0).all()
        assert (b >= 0).all()
        e, _ = _jk(a[:, :4].sum(1), a[:, 4], 8)
        sq, err = _jk(b[:, :4].sum(1), b[:, 4], 8)
        close(e, obs["energy"])
        close(sq.sqrt(), obs["rho"])
        close((sq + 3 * err).sqrt(), obs["upper"])
        group = "repeat" if confirm else "first"
        common = dict(
            **record,
            arm=arm,
            group=group,
            step=k,
            seed=log["seed"] if confirm else cfg["optical"]["held"] + 100 * k,
            tau=log["tau"],
            parent=cfg["parents"]["optical"],
        )
        for j in range(4):
            w = b[:, j]
            x = w.sum() / b[:, 4].sum()
            close(x, obs["shell"][j])
            parts.append(
                dict(
                    **common,
                    shell=("0", "1", "2", "3+")[j],
                    rho2_meV2=float(x) * 1e6,
                    ess=obs["shell_ess"][j],
                    maximum=obs["max_share"][j],
                )
            )
        r = paired(b[:, :4].sum(1), b[:, 4]) * 1e6
        ev = log["events"][k - 1] if log["events"] else log
        results.append(
            (
                dict(
                    **common,
                    rms_meV=1000 * obs["rho"],
                    upper_meV=1000 * obs["upper"],
                    se2_meV2=1e6 * float(err),
                    fit=ev.get("fit"),
                    checkpoint=ev.get("sha", log.get("input")),
                    measurement=obs["sha"],
                    coarse=log.get("coarse_only"),
                    promoted=False,
                ),
                r,
            )
        )
    return results, parts


def main():
    torch.set_num_threads(4)
    audit.ROOT = ROOT
    audit.RUN = RUN
    audit.SAI = ROOT / "sai"
    receipts = {
        line.split("|")[0]: line.split("|")
        for line in (audit.SAI / "futr-sacct.psv").read_text().splitlines()
    }
    jobs = (audit.SAI / "jobs.tsv").read_text()
    (ROOT / "jobs.tsv").write_text(jobs)
    costs = []
    gs = []
    rows = []
    shells = []
    panels = {}
    paths = []
    for j, tag, stamp, cmd in csv.reader(jobs.splitlines(), delimiter="\t"):
        if not (audit.SAI / f"{j}.sha").exists():
            print("not transferred", j)
            continue
        meta = audit.verify_job(j, tag)
        receipt = receipts[j]
        seconds = int(receipt[9])
        record = dict(job=j, tag=tag, source=meta["source"])
        folder = audit.SAI / j / "out"
        log = (
            json.loads((folder / "log.json").read_bytes())
            if (folder / "log.json").is_file()
            else {}
        )
        costs.append(
            dict(
                job=j,
                tag=tag,
                **meta,
                node=receipt[3],
                state=receipt[4],
                seconds=seconds,
                estimate_cny=seconds * 1.5 / 3600,
                elapsed=log.get("elapsed", log.get("seconds")),
                train=log.get("train_seconds"),
                peak_bytes=log.get("peak"),
                submit=stamp,
                cmd=cmd,
            )
        )
        if receipt[4] != "COMPLETED":
            continue
        assert log["job"] == j
        if log.get("arm") in ("G0", "G1", "G2", "G3", "placebo"):
            gs.extend(ground(folder, log, record))
        elif log.get("arm") in ("O00", "O01", "O10", "O11", "confirm", "MRO01", "MRO11"):
            results, parts = optical(folder, log, record)
            shells.extend(parts)
            for row, r in results:
                rows.append(row)
                panels.setdefault((row["group"], row["step"]), {})[row["arm"]] = r
        elif "origin" in log:
            for i, ev in enumerate(log["events"]):
                cp = raw(folder, f"step{i}", ev["checkpoint"])
                assert cp["tau"] == (ev["trial"] if ev["accepted"] else ev["start"])
                paths.append(
                    dict(
                        **record,
                        begin=ev["start"],
                        trial=ev["trial"],
                        end=cp["tau"],
                        accepted=ev["accepted"],
                        elapsed=ev["elapsed"],
                        corrections=len(ev["steps"]),
                        reason=ev.get("reason"),
                        overlap=ev.get("overlap"),
                        distance=ev.get("distance"),
                        checkpoint=ev["checkpoint"],
                        parent=log["origin"]["sha"],
                        seed=log["seed"],
                    )
                )
    comparisons = []
    for (group, k), p in panels.items():
        if not {"O00", "O01", "O10", "O11"} <= p.keys():
            continue
        a, b, c, d = [p[x] for x in ("O00", "O01", "O10", "O11")]
        changes = {"J0": a - c, "J1": b - d, "R0": a - b, "R1": c - d, "interaction": b - d - a + c}
        for arm in ("O01", "O11"):
            if "MR" + arm in p:
                changes["MR" + arm] = p[arm] - p["MR" + arm]
        for effect, change in changes.items():
            comparisons.append(dict(group=group, step=k, effect=effect, **interval(change)))
    for name, records in [
        ("costs", costs),
        ("ground", gs),
        ("optical_factorial", rows),
        ("shell", shells),
        ("transport", paths),
        ("paired_meV2", comparisons),
    ]:
        audit.write(name, records)
        print(name, len(records))


if __name__ == "__main__":
    main()
