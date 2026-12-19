"""Summarize sealed Phase 0 trials. Never consulted for step selection."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from importlib import import_module
from pathlib import Path
from statistics import mean, median

# Approximate log-scale intervals read from arXiv:2510.15030v2, p.3.
# Store the protocol's alternative prose grouping separately.
COLORS = {
    "gs": "#233f98",
    "k00": "#6c39a3",
    "k10": "#a0279a",
    "k11": "#be4058",
    "k21": "#e67726",
    "k22": "#c69a00",
}
IMAGE_RANGES = [
    (1.8e-5, 3.4e-5),
    (2.0e-5, 4e-5),
    (4e-5, 7e-5),
    (2.4e-4, 4.4e-4),
    (1.8e-4, 3.3e-4),
    (1e-4, 2e-4),
]
PROSE = [1e-4, 1e-4, 3e-5, 1e-4, 1e-3, 1e-4]


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def failures(flags):
    return ";".join(label for label, ok in flags.items() if not ok)


def chain_summary(data):
    assert len(data) == 19
    projections = [float(r["fidelity_sq"]) for r in data]
    gap = float(data[-1].get("error", data[-1].get("abs_energy_error")))
    fail = failures(
        dict(
            identity=min(projections) >= 0.99, endpoint=projections[-1] >= 0.999, energy=gap <= 0.01
        )
    )
    return dict(
        passed=not fail,
        reason=fail,
        minimum=min(projections),
        endpoint=projections[-1],
        terminal_error=gap,
        failed_indices=[i + 1 for i, x in enumerate(projections) if x < 0.99],
    )


def square_summary(root):
    rows = csv_rows(root / "r2_points.csv")
    assert len(rows) == 156
    details = []
    for branch, bounds, protocol in zip(COLORS, IMAGE_RANGES, PROSE, strict=True):
        points = [s for s in rows if s["branch"] == branch]
        assert list(map(lambda r: int(r["j"]), points)) == list(range(26))

        def values(k):
            return [float(r[k]) for r in points[1:]]

        loss = mean(values("infidelity"))
        worst = min(values("tracked_manifold"))
        final = values("tracked_manifold")[-1]
        error = max(values("error_site"))
        strict = min(values("sector"))
        physical = failures(
            dict(
                mean=loss <= 2e-3,
                minimum=worst >= 0.99,
                endpoint=final >= 0.999,
                energy=error <= 1e-3,
            )
        )
        reference = (bounds[0] * bounds[1]) ** 0.5
        image = failures(dict(image_order=loss < 10 * reference, prose_order=loss < 10 * protocol))
        reasons = ";".join(f for f in [physical, image] if f)
        details.append(
            dict(
                run_id=points[0]["run_id"],
                branch=branch,
                passed=not reasons,
                reason=reasons,
                physical=not physical,
                single_momentum=strict >= 0.99,
                mean_infidelity=loss,
                including_initial=mean(float(r["infidelity"]) for r in points),
                minimum=worst,
                endpoint=final,
                max_error_site=error,
                mean_variance=mean(values("variance")),
                strict_min=strict,
                mean_strict_infidelity=1 - mean(values("sector")),
                max_parity_leak=max(values("parity_leak")),
                min_momentum_weight=min(values("momentum_weight")),
                image_low=bounds[0],
                image_high=bounds[1],
                image_fold=loss / reference,
                prose_order=protocol,
                failed_indices=[
                    int(r["j"])
                    for r in points[1:]
                    if float(r["tracked_manifold"]) < (0.999 if int(r["j"]) == 25 else 0.99)
                    or float(r["error_site"]) > 1e-3
                ],
                strict_failed_indices=[
                    int(r["j"]) for r in points[1:] if float(r["sector"]) < 0.99
                ],
            )
        )
    save(root / "r2_branches.csv", details)
    return details


def plot(root):
    plt = import_module("matplotlib.pyplot")
    stats = square_summary(root)
    rows = csv_rows(root / "r2_points.csv")
    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    for tag, color in COLORS.items():
        branch = [r for r in rows if r["branch"] == tag]
        x = [float(r["lam"]) for r in branch]
        ax.plot(x, [float(r["reference"]) / 16 for r in branch], color="#171717", lw=1, zorder=1)
        ax.scatter(
            x,
            [float(r["energy"]) / 16 for r in branch],
            color=color,
            s=21,
            label=tag,
            edgecolors="white",
            linewidths=0.3,
            zorder=2,
        )
    ax.set_xlabel(r"Coupling $\lambda$")
    ax.set_ylabel(r"Energy per site  $E/16$")
    ax.set_title("Periodic 4 × 4 Ising model    /    scalar IPI", loc="left", pad=26, weight="bold")
    ax.text(
        0,
        1.02,
        "Black lines show ED. Colored points show the sealed wavefunctions.",
        transform=ax.transAxes,
        color="#505564",
    )
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.64))
    ax.set_xlim(-0.004, 0.334)
    ax.set_ylim(-1.104, -0.837)
    ax.grid(axis="y", color="#e3e6ea")
    ax.spines[["top", "right"]].set_visible(False)
    sub = ax.inset_axes([0.075, 0.055, 0.368, 0.206])
    for i, v in enumerate(stats):
        sub.plot([i, i], [v["image_low"], v["image_high"]], color="#7c8590", lw=4, alpha=0.6)
        sub.scatter(
            [i],
            [v["mean_infidelity"]],
            s=36,
            color=COLORS[v["branch"]],
            edgecolor="black",
            lw=0.5,
            zorder=3,
        )
    sub.set_yscale("log")
    sub.set_xticks(range(6), list(COLORS))
    sub.set_title("Mean manifold infidelity", fontsize=9)
    sub.tick_params(labelsize=8)
    sub.grid(axis="y", alpha=0.2)
    fig.text(
        0.11,
        0.025,
        "Inset  ·  Gray bars are approximate visual ranges from Fig. 2(a), arXiv:2510.15030v2. Points average 25 positive couplings.",
        fontsize=9,
        color="#505564",
    )
    fig.subplots_adjust(bottom=0.15, top=0.87, right=0.84)
    fig.savefig(root / "fig2a.svg", bbox_inches="tight")
    fig.savefig(root / "fig2a.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def first_pass(traj):
    first = next((i for i, q in enumerate(traj) if q["passed"] == "True"), None)
    if first is None:
        return dict(first_lower=None, first_upper=None, held=None)
    return dict(
        first_lower=float(traj[first - 1]["elapsed"]) if first else 0.0,
        first_upper=float(traj[first]["elapsed"]),
        held=all(q["passed"] == "True" for q in traj[first:]),
    )


def selected_points(root, name, times):
    points = csv_rows(root / f"{name}-scored.csv")
    for t in times:
        point = next((rec for rec in reversed(points) if float(rec["elapsed"]) <= t), None)
        if point is None:
            yield dict(run_id=name, budget=t, reason="not_initialized", passed=False)
        else:
            yield dict(point, budget=t, complete=float(point["lam"]) == 1.0)


def records(root, case):
    name = case["run_id"]
    seal = read(root / name / "sealed.json")
    if name.startswith("R"):
        log = [json.loads(s) for s in (root / name / "steps.jsonl").read_text().splitlines()]
        grid = seal["grid"]
        for r in log:
            r.setdefault("lam", grid[r["segment"] - 1])
            r.setdefault("accepted", True)
            r.setdefault("H", case["case_id"])
            if name == "R1-01":
                r.update(
                    source="db4583f8c59756eee0e535ccf429b32973def5d2",
                    theta_sha=r["sha256"],
                    observations=4 * 64,
                )
        if name == "R1-01":
            assert len(log) == len(seal["steps"])
            for i in range(1, 20):
                row = next(s for s in reversed(log) if s["segment"] == i)
                assert abs(row["lam"] - grid[i - 1]) < 1e-12
        return log
    return [read(root / name / f"step-{j:04d}.json") for j in range(1, seal["total"] + 1)]


def readback_seconds(root, name):
    """Match the Slurm reconstruction receipt to the exact archive consumed by FCI."""
    target = root / f"{name}-waves.npz"
    if not target.exists():
        return None
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    for path in sorted(root.glob("ipi-read*.out"), reverse=True):
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) == 4 and fields[0] == name and fields[-1] == digest:
                return float(fields[2])
    return None


def cost(root, case, log, seal):
    name = case["run_id"]
    job = log[-1]["job"]
    gpu = seal.get("gpu")
    if gpu is None and name != "R1-01":
        logfile = next(root.glob(f"ipi-*-{job}.out"))
        device = next(
            json.loads(s)
            for s in logfile.read_text().splitlines()
            if s.startswith('{"job"') and '"devices"' in s
        )
        gpu = device["devices"][0]["uuid"]
    process = root / "processes.jsonl"
    processes = (
        [json.loads(line) for line in process.read_text().splitlines()] if process.exists() else []
    )
    seconds = next(
        (
            q["with_python_s"]
            for q in processes
            if q["name"] == name and q["job"] == job and not q["status"]
        ),
        None,
    )
    steps = [s.get("wall_step", s.get("step_s")) for s in log]
    if name == "R1-01":
        steps = [q["elapsed"] - p["elapsed"] for p, q in zip([{"elapsed": 0.0}] + log, log)]
    phases = list(dict.fromkeys(k for s in log for k in (s.get("stages") or {})))
    peak = max([(q.get("peak", q.get("peak_bytes")) or 0) for q in log] + [seal.get("peak", 0)])

    def count(key, alternate=None):
        vals = [j.get(key, j.get(alternate)) for j in log]
        return sum(vals) if all(v is not None for v in vals) else None

    method = seal.get("method", case["method"])
    tuples = method.startswith("nes_")
    return dict(
        run_id=name,
        job=job,
        source=log[0]["source"],
        device="RTX 4090 D" if gpu else "CPU",
        uuid=gpu,
        method=method,
        seed=case["seed"],
        parameters=seal.get("p", seal.get("n_params", 1138)),
        frozen_parameters=seal.get("fixed", 0),
        steps=len(log),
        accepted=seal.get("accepted", len(log)),
        elapsed=seal["elapsed"],
        gpu_seconds=seal.get("gpu_elapsed"),
        process_seconds=seconds,
        setup=seal.get("setup_seconds"),
        first_step=steps[0],
        median_after_first=median(steps[1:]) if len(steps) > 1 else None,
        allocated_mib=peak / 2**20 if peak else None,
        rejected_s=sum(q["wall_step"] for q in log if q.get("committed") is False),
        observation_unit="four_tuple" if tuples else "row",
        observations=count("tuple_draws") if tuples else count("observations", "training_centers"),
        centers=count("centers") if tuples else count("observations", "training_centers"),
        distinct_centers=count("unique_centers") if tuples else count("training_centers"),
        edge_applications=count("op_edges", "edges"),
        selection_edges=count("selection_edges"),
        confirmation_edges=count("confirm_edges"),
        ket_rows=count("unique_kets"),
        differentiated_rows=count("jvp_rows", "unique_kets"),
        physical_calls=count("Hpsi_calls", "h_actions"),
        hj_columns=count("HJ", "hj_columns"),
        correction_calls=count("candidate_center_calls"),
        candidates=sum(len(q.get("trials", [])) for q in log),
        **{
            f"sum_{stage}": sum((s.get("stages") or {}).get(stage, 0.0) for s in log)
            for stage in phases
        },
    )


def main(root):
    grid = csv_rows(root / "matrix_locked.csv")
    assert len(grid) == 32
    book = {}
    authors = root / "author_full.json"
    if authors.exists():
        book["R1-01"] = chain_summary(read(authors)["points"])
    book["R1-02"] = chain_summary(csv_rows(root / "r1_torch.csv"))
    if (root / "r2_points.csv").exists():
        book.update({d["run_id"]: d for d in square_summary(root)})
    endpoints = []
    costs = []
    equal = []
    with (root / "steps.jsonl").open("w") as output:
        for job in grid:
            name = job["run_id"]
            row = dict(job)
            if not (root / name / "sealed.json").exists():
                row["status"] = "not_sealed"
                endpoints.append(row)
                continue
            seal = read(root / name / "sealed.json")
            log = records(root, job)
            for line in log:
                print(json.dumps(line, allow_nan=False), file=output)
            costs.append(cost(root, job, log, seal))
            row.update(status="sealed", steps=len(log), elapsed=seal["elapsed"], job=log[-1]["job"])
            if name.startswith("M") and (root / f"{name}-judge.json").exists():
                judge = read(root / f"{name}-judge.json")
                row.update(judge["final"])
                row.update(
                    elapsed=seal["elapsed"], method=seal["method"], termination=seal["reason"]
                )
                scored = csv_rows(root / f"{name}-scored.csv")
                row.update(first_pass(scored))
                costs[-1].update(
                    integral_seconds=read(root / f"{job['suite']}.json")["seconds"],
                    reconstruction_seconds=readback_seconds(root, name),
                    judge_seconds=judge["judge_seconds"],
                )
                if name.startswith("M3"):
                    equal.extend(selected_points(root, name, [30, 120, 600]))
            elif name in book:
                row.update(book[name])
            if "passed" in row:
                row["status"] = "passed" if row["passed"] else "failed"
            endpoints.append(row)
    save(root / "endpoints.csv", endpoints)
    save(root / "costs.csv", costs)
    if equal:
        save(root / "equal_time.csv", equal)
    print("rows", len(grid), "sealed", len(costs), "scores", sum("passed" in r for r in endpoints))


if __name__ == "__main__":
    folder = Path(os.environ["IPI_RUN"])
    main(folder)
    if (folder / "r2_points.csv").exists():
        plot(folder)
