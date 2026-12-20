"""Sealed endpoint and timing audit. Invoked on CPU independently of the training job."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from common import read_problem, save, tensor_identity
from reference import Reference, digest, sealed
from train import born_model, state_digest

from nqs_torch.gradient._amplitude import RealParameterLayout


def write_rows(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def weakest(a, b):
    return float(np.linalg.svd(a.conj().T @ b, compute_uv=False)[-1] ** 2)


def load_net(folder, header, directory):
    case = header["case"]
    cfg = header["settings"]
    seed = header["seed"]
    suite = case["suite"].replace("DB", "D").replace("TB", "T")
    path, target, _ = read_problem(directory, suite, single_column=case["method"] == "U3")
    if header["path"] != path.fingerprint or header["labels"] != list(target.roots):
        raise ValueError("path or target mismatch")
    if "recipe" in cfg:
        net = born_model(path, cfg["n"], seed, "cpu")
    else:
        support = path.prepare(target, second_order=bool(cfg["second"]))
        net = support.model(seed, floor=cfg["floor"], shared=cfg["shared"])
    net.load_state_dict(torch.load(folder / "initial.pt", map_location="cpu", weights_only=True))
    if header["model"] != state_digest(net):
        raise ValueError("initial weights or frozen buffers changed")
    return path, net


def check_action(ref, path):
    """Real and imaginary sign-sensitive reference columns in independent row orders."""
    rng = np.random.default_rng(602)
    a = rng.normal(size=(ref.dim, 2))
    x = torch.tensor(ref.rows, dtype=torch.long)
    order = path.space.index.rank(x).numpy()
    if not np.array_equal(np.sort(order), np.arange(ref.dim)):
        raise ArithmeticError("non-bijective determinant order")
    errors = {}
    for lam in (0.0, 0.25, 1.0):
        selected = rng.choice(ref.dim, min(256, ref.dim), replace=False)
        diag, offsets, others, coef = path(lam).connections(x[selected])
        lookup = path.space.index.rank(others).numpy()
        raw = a * ref.phase[:, None]
        p = raw[np.argsort(order)][lookup]
        values = diag.numpy()[:, None] * raw[selected]
        np.add.at(
            values,
            np.repeat(np.arange(len(selected)), offsets.diff().numpy()),
            p * coef.numpy()[:, None],
        )
        errors[str(lam)] = float(
            abs(ref.apply(a, lam)[selected] - values * ref.phase[selected, None]).max()
        )
    if max(errors.values()) > 1e-9:
        raise ArithmeticError(f"Fock phase / constant mismatch {errors}")
    return errors


def rotate(ref, wave, lam=1.0):
    norms = np.linalg.norm(wave, axis=0)
    if not np.isfinite(norms).all() or min(norms) <= 0:
        raise ArithmeticError("zero_or_nonfinite")
    q, s, _ = np.linalg.svd(wave / norms, full_matrices=False)
    ratio = float(s[-1] / s[0])
    if ratio <= 1e-8:
        raise ArithmeticError("rank_loss")
    hq = ref.apply(q, lam)
    a = q.conj().T @ hq
    if np.linalg.norm(a - a.conj().T) > 1e-9:
        raise ArithmeticError("nonhermitian")
    values, u = np.linalg.eigh((a + a.conj().T) * 0.5)
    return ratio, values, q @ u, hq @ u


def evaluate(ref, wave, labels):
    """Always rotate all available columns first. Use only the ordinal requested."""
    e, v, check = ref.get(1.0)
    start, stop = labels[0], labels[-1] + 1
    gap = ref.gap(e, start)
    limit = ref.limit(e, start)
    try:
        ratio, values, q, hq = rotate(ref, wave)
    except ArithmeticError as exc:
        return dict(ok=False, reason=str(exc), gap=gap, limit=limit), []
    indices = list(range(stop)) if q.shape[1] == stop else labels
    assert q.shape[1] == len(indices)
    rows = []
    sub = q[:, -len(labels) :]
    score = weakest(v[:, start:stop], sub)
    upper = abs(e - e[stop]) < 1e-8
    for i, k in enumerate(indices):
        vec = q[:, i]
        r = hq[:, i] - vec * values[i]
        projection = abs(v.conj().T @ vec) ** 2
        same = abs(e - e[k]) < 1e-8
        rows.append(
            dict(
                root=k,
                role="target" if k in labels else "lower",
                energy=float(values[i]),
                reference=float(e[k]),
                error_mEh=float(1000 * (values[i] - e[k])),
                residual=float(np.linalg.norm(r)),
                spin=float(np.linalg.norm(ref.ss @ vec - 2 * vec)),
                eigenspace=float(projection[same].sum()),
                lower_leak=float(projection[:start].sum()),
                upper_leak=float(projection[upper].sum()),
                node_residual=float(np.linalg.norm(r[np.all(wave == 0, axis=1)])),
            )
        )
    target = rows[-len(labels) :]
    worst = max(x["residual"] for x in target)
    err = max(abs(x["error_mEh"]) for x in target)
    spin = max(x["spin"] for x in target)
    reasons = [
        why
        for ok, why in (
            (gap > 1e-8, "boundary"),
            (
                check["adequate"]
                and max(check["residual0"], check["residual1"]) < min(1e-8, 1e-3 * limit),
                "reference",
            ),
            (score >= 0.999, "identity"),
            (err <= 1.6, "energy"),
            (worst <= limit, "residual"),
            (spin <= 1e-8, "spin"),
        )
        if not ok
    ]
    result = dict(
        ok=not reasons,
        reason="+".join(reasons),
        weakest=score,
        rank_ratio=ratio,
        maximum_error_mEh=err,
        maximum_residual=worst,
        ratio=worst / limit if limit > 0 else None,
        maximum_spin=spin,
        limit=limit,
        gap=gap,
        support=int(np.any(wave != 0, axis=1).sum()),
    )
    if indices[0] == 0:
        ground = rows[0]
        result["ground_passed"] = bool(
            abs(ground["error_mEh"]) <= 1.6
            and ground["eigenspace"] >= 0.999
            and ground["residual"] <= min(1e-3, 0.05 * (e[1] - e[0]))
            and ground["spin"] <= 1e-8
        )
    return result, rows


def path_check(ref, labels, stages):
    initial, slopes = ref.shell()
    previous = initial[:, [-1]] if labels == [3] else initial
    report = []
    last = 0.0
    start, stop = labels[0], labels[-1] + 1
    continuous = True
    certify = start == 8
    prior_gap = None
    if certify:
        e0, v0, info = ref.get(0.0)
        prior_gap = ref.gap(e0, start)
        continuous = info["adequate"] and weakest(previous, v0[:, start:stop]) > 1 - 1e-10
    for loc in sorted(set(stages) | {1.0}):
        if loc <= 0:
            continue
        pending = [loc, (last + loc) * 0.5]
        while pending:
            lam = pending.pop()
            e, v, check = ref.get(lam)
            gap = ref.gap(e, start)
            sub = v[:, start:stop]
            keep = weakest(previous, sub)
            # Each adjacent gap is Lipschitz with the spectral width of V in the
            # spin sector. Combine lower cones from both endpoints of a scalar interval.
            bound = (
                (gap + prior_gap - ref.width * (lam - last)) / 2 if prior_gap is not None else None
            )
            ambiguous = bound is not None and bound <= 1e-8
            if (keep < 0.99 or gap < 1e-5 or ambiguous) and lam - last > 1 / 4096:
                pending.extend([lam, 0.5 * (lam + last)])
                continue
            reliable = bool(keep >= 0.99 and gap > 1e-8 and check["adequate"] and not ambiguous)
            if certify:
                prior_gap = gap
            continuous &= reliable
            report.append(
                dict(
                    lam=lam,
                    previous=last,
                    retained=keep,
                    gap=gap,
                    reliable=reliable,
                    gap_lower_bound=bound,
                    values=e.tolist(),
                    **{k: v for k, v in check.items() if k != "gap"},
                )
            )
            last, previous = lam, sub
    return dict(resolved=continuous, initial_slopes=slopes.tolist(), steps=report)


@torch.no_grad()
def score(root, directory, name, *, smoke=False):
    began = perf_counter()
    folder = root / name
    info = json.loads((folder / "header.json").read_text())
    seal = json.loads((folder / "sealed.json").read_text())
    case = info["case"]
    if case["role"] == "heldout":
        sealed(root)
    if (
        case != seal["case"]
        or bool(seal["smoke"]) != smoke
        or any(digest(folder / f) != h for f, h in seal["files"].items())
    ):
        raise ValueError("invalid archive")
    report = root / "scores" / name
    report.mkdir(parents=True, exist_ok=True)
    suite = case["suite"].replace("DB", "D").replace("TB", "T")
    ref = Reference(directory, suite)
    if ref.sha != info["sha256"]:
        raise ValueError("judge/worker integrals mismatch")
    _, _, ref_check = ref.get(1.0)
    ref_seconds = perf_counter() - began
    path, net = load_net(folder, info, directory)
    controls = check_action(ref, path)
    labels = info["labels"]
    nes = "recipe" in info["settings"]
    layout = RealParameterLayout(net)
    x = torch.tensor(ref.rows, dtype=torch.long)
    frames = []
    roots = []
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    stages = [event["lam"] for event in events if event["event"] == "segment_start"]
    rejected = {k["failed"] for k in events if k["event"] == "bisect"}
    verify_path = not nes and not smoke
    if not nes and any(
        e.get("design", {}).get("exact_sum", False)
        or e.get("design", {}).get("observations", 0) >= ref.dim
        for e in events
    ):
        raise ValueError("full center panel in MC")
    path_tic = perf_counter()
    branch = path_check(ref, labels, stages) if verify_path else dict(resolved=True, steps=[])
    path_seconds = perf_counter() - path_tic
    stage_ok = True
    last_hash = None
    outcome = {}
    per_root = []
    wave = None
    previous = None
    with h5py.File(folder / "frames.h5") as data:
        for i in range(len(data)):
            ds = data[str(i)]
            if not isinstance(ds, h5py.Dataset):
                raise ValueError("invalid snapshot dataset")
            meta = json.loads(str(ds.attrs["record"]))
            theta = torch.tensor(ds[...])
            if tensor_identity(theta) != meta["theta"]:
                raise ValueError("corrupt snapshot")
            if last_hash != meta["theta"]:
                for p, v in zip(layout.parameters, layout.unflatten(theta), strict=True):
                    p.copy_(v)
                wave = (
                    torch.cat([net.amplitude(z) for z in x.split(2048)]).numpy()
                    * ref.phase[:, None]
                )
                outcome, per_root = evaluate(ref, wave, labels)
                last_hash = meta["theta"]
            assert wave is not None
            row: dict = dict(**meta, **outcome)
            if not nes and meta["event"] in ("segment_end", "endpoint", "start"):
                lam = meta["lam"]
                if lam == 0.0:
                    anchor, _ = ref.shell()
                    anchor = anchor[:, [-1]] if labels == [3] else anchor
                    identity = weakest(anchor, np.linalg.qr(wave)[0])
                    if identity < 1 - 1.0e-10:
                        raise ArithmeticError("wrong starting shell")
                    row["branch"] = identity
                    previous = anchor
                elif lam not in rejected or events[meta["event_id"] - 1].get("valid", True):
                    try:
                        _, _, sub, _ = rotate(ref, wave, lam)
                        _, vectors, _ = ref.get(lam)
                        row["branch"] = weakest(vectors[:, labels], sub)
                        row["previous"] = weakest(previous, sub) if previous is not None else None
                        stage_ok &= bool(
                            row["branch"] >= 0.5
                            and (previous is None or weakest(previous, sub) >= 0.5)
                        )
                        previous = sub
                    except ArithmeticError:
                        stage_ok = False
            row["valid_path"] = bool(stage_ok and branch["resolved"])
            row["passed"] = bool(row["ok"] and row["coordinate"] == 1 and row["valid_path"])
            if row["coordinate"] != 1:
                row["reason"] = ("incomplete+" + row["reason"]).strip("+")
            if not row["valid_path"]:
                row["reason"] = ("path_unresolved+" + row["reason"]).strip("+")
            frames.append(row)
            roots.extend(
                dict(key=meta["key"], attempt=meta["attempt"], wall=meta["wall"], **r)
                for r in per_root
            )
    last = frames[-1]
    if last["theta"] != seal["last"]["theta"] or last["wall"] > float(case["wall_seconds"]):
        raise ValueError("not the last in-budget state")
    failure = seal["reason"] in (
        "rank_loss",
        "numerical_failure",
        "transport_unresolved",
        "growing_residual",
    )
    if failure:
        last["passed"] = False
        last["reason"] = (seal["reason"] + "+" + last["reason"]).strip("+")
    first = next((i for i, r in enumerate(frames) if r["passed"]), None)
    first_range = (
        None if first is None else [frames[max(0, first - 1)]["wall"], frames[first]["wall"]]
    )
    costs = seal["costs"]
    write_rows(report / "frames.csv", frames)
    write_rows(report / "roots.csv", roots)
    save(report / "path.json", branch)
    summary = dict(
        case=case,
        job=seal.get("job", info["job"]),
        seconds=seal["elapsed"],
        initial=info["model"],
        hardware=info["uuid"],
        device=info["card"],
        peak=max(seal["peak"], costs.get("peak_bytes", 0)),
        reason=seal["reason"],
        status=seal["status"],
        attempts=seal["attempts"],
        accepted=seal["accepted"],
        reference=ref_check,
        reference_seconds=ref_seconds,
        path_seconds=path_seconds,
        controls=controls,
        parameters=info["parameters"],
        heads=info["heads"],
        costs=costs,
        dim=ref.dim,
        last=last,
        per_root=per_root,
        false_candidates=sum(1 for r in frames if r["candidate"] and not r["passed"]),
        first=first_range,
        maintained=first is not None and all(r["passed"] for r in frames[first:]),
        score_seconds=perf_counter() - began,
        judge_job=os.environ["SLURM_JOB_ID"],
    )
    save(report / "summary.json", summary)
    print(
        name,
        last["passed"],
        last["reason"],
        last.get("weakest"),
        last.get("maximum_error_mEh"),
        last.get("maximum_residual"),
        summary["score_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("names", nargs="+")
    arg.add_argument("--smoke", action="store_true")
    opt = arg.parse_args()
    out = Path(os.environ["IPI_RUN"])
    for name in opt.names:
        score(
            out / "smoke" if opt.smoke else out,
            Path(os.environ["IPI_INPUT"]) / "integrals",
            name,
            smoke=opt.smoke,
        )
