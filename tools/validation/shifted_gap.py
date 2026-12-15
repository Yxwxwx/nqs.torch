"""Cold, single-worker sector gaps. Train both endpoints, seal, measure once, then score.

Call run(manifest, output_directory, case, root, seed, arm) on each worker.
Call audit(manifest, output_directory, h, reference) only after all workers finish.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time
from typing import Any

import _st_baseline as baseline
import numpy as np
import torch
from _spectral import digest, load, prepared, save, states
from _st_ground import exact_sparse, fit_column, solve_ground, train_vmc
from _st_paired import draw, freeze_source, frozen_guide, make_guide, monitor, proposal_record, rows
from _st_prior import Exhausted, PriorBudget, keys, seeds, tensor
from _st_training import train_mc, training_memory
from _st_witness import contract, propose
from shifted_molecules import model

from nqs_torch._precision.failure import NumericalFailure
from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def files(root):
    return {p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()}


def verify(root, hashes):
    for name, sha in hashes.items():
        if digest(root / name) != sha:
            raise ValueError(f"changed evidence {name}")


def record_prior(result):
    return dict(status=result.status, history=result.history, cost=result.costs)


def save_vector(out, labels, x, y, record):
    path = out / "columns.npz"
    np.savez(path, x=tensor(x).numpy(), y=y)
    return dict(**record, labels=labels, kind="projection")


def train_endpoint(h, a, info, cfg, k, seed, method, out, deadline) -> dict:
    out.mkdir()
    tic = perf_counter()
    left = min(cfg["prior_s"], deadline - tic)
    if left <= 0:
        return dict(status="timeout")
    if method in {"G2", "Pjoint"}:
        joint = method == "Pjoint"
        prior = solve_ground(
            h,
            PriorBudget(columns=96 if joint else 16, rounds=15, seconds=left),
            initial=seeds(h, a["mo"], active=len(a["mo"]) - 1) if joint else None,
            joint_root=k if joint else None,
        )
        rec = record_prior(prior)
        if prior.vectors is None or prior.status not in {"stopped_candidate", "budget_exhausted"}:
            return rec
        labels = [0, k] if joint else [0]
        return save_vector(out, labels, prior.configurations, prior.vectors[:, labels], rec)
    if method in {"G0", "G1", "G3-2", "G3-4"}:
        net = baseline.family(h, cfg, dict(arm="ground", seed=seed, k=0))
        rec = {}
        if method.startswith("G3"):
            prior = solve_ground(
                h, PriorBudget(columns=int(method[-1]), rounds=3, seconds=left), tolerance=0.0
            )
            if prior.vectors is None or prior.status != "budget_exhausted":
                return record_prior(prior)
            rec.update(
                prior=record_prior(prior),
                fit=fit_column(
                    net.states[0],
                    make_guide(h.space, cfg, stream="fit"),
                    prior,
                    seed + 1000003,
                    cfg["T"],
                ),
                fit_prior_s=perf_counter() - tic,
            )
        if method == "G0":
            result = baseline.train(h, net, cfg, dict(arm="ground", seed=seed), out, deadline)
        else:
            result = train_vmc(h, net, cfg, seed + 1000003, out, deadline)
        torch.save(net.state_dict(), out / "model.pt")
        return dict(**result, **rec, kind="ground", labels=[0])
    if method not in {"D1", "enhanced", "prior"}:
        raise ValueError("unknown arm")
    plan, anchor = propose(h, a, info, k, method, cap=left)
    rec = dict(plan=plan, prior_s=perf_counter() - tic)
    if plan["status"] != "ready":
        return dict(**rec, status=plan["status"])
    if method != "D1":
        if not isinstance(anchor, tuple):
            raise ValueError("missing projected vector")
        return save_vector(
            out,
            [k],
            anchor[0],
            anchor[1][:, [k]],
            dict(
                **rec,
                status="stopped_candidate"
                if plan["sigma"] <= cfg["stop_sigma"]
                else "budget_exhausted",
            ),
        )
    if cfg.get("refine_weak_anchor") and anchor is not None and not isinstance(anchor, tuple):
        from _st_location import refine_anchor

        start = seeds(h, a["mo"], active=len(a["mo"]) - 1)
        remaining = left - (perf_counter() - tic)
        if remaining <= 0:
            return dict(**rec, status="timeout")
        refined, anchor = refine_anchor(
            h, start, k, plan, anchor, PriorBudget(columns=36, rounds=15, seconds=remaining)
        )
        rec.update(plan=refined, prior_s=perf_counter() - tic)
    net = model(h, seed, cfg["width"])
    source = freeze_source(out, cfg, anchor)
    rec.update(
        train_mc(
            h,
            net,
            make_guide(h.space, cfg, source),
            seed,
            dict(cfg, integrals=info["integrals"], root=k, strict_identity=True),
            ("adaptive", cfg["T"], 1, 2),
            plan["omega"],
            0.09 * plan["gap"],
            out,
            deadline,
            reference=anchor,
            method="D1",
        )
    )
    torch.save(net.state_dict(), out / "model.pt")
    return dict(**rec, kind="neural", labels=[k])


def restore(h, cfg, path, r, seed) -> Any:
    if r["kind"] == "projection":
        with np.load(path / "columns.npz") as data:
            return keys(torch.from_numpy(data["x"])), data["y"]
    net = (
        baseline.family(h, cfg, dict(arm="ground", seed=seed, k=0))
        if r["kind"] == "ground"
        else model(h, seed, cfg["width"])
    )
    net.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    return net


@torch.no_grad()
def measure(h, cfg, path, r, seed) -> dict:
    net = restore(h, cfg, path, r, seed)
    if isinstance(net, tuple):
        return exact_sparse(h, net[0], net[1], PriorBudget(columns=96))
    if r["kind"] == "ground":
        return baseline.physical(h, net, cfg, seed + 1000003, "F", 0)
    guide = frozen_guide(path, h.space, cfg, r["files"])
    state = MultiState(
        h.space,
        model=net,
        sampling=GuidedMixture(mode="importance", guide=guide),
        memory=training_memory(cfg),
    )
    batch = draw(guide, cfg["F"], seed, r["epoch"], 0, "F")
    omega = r["final_omega"]
    ev = monitor(rows(h, state, batch, omega), omega)
    return dict(
        **ev,
        draw=proposal_record(batch, seed, r["epoch"], 0, "F"),
        energies=[ev["energy"]],
        radii=[ev["energy_radius"]],
    )


def cached_endpoint(receipt, physics):
    """The training process receives only a ground certificate and no reference data."""
    path = Path(receipt["path"])
    data = load(path, receipt["sha"])
    if (
        data["physics"] != physics
        or data["root"] != 0
        or not data["qualified"]
        or data["radius"] != 0
        or abs(data["energy"] - data["F"]) > 1e-9
        or not all(map(math.isfinite, (data["energy"], data["F"], data["original_s"])))
        or data["original_s"] <= 0
    ):
        raise ValueError("incompatible ground certificate")
    return data


def run(manifest: Path, out: Path, case, k, seed, arm):
    start = perf_counter()
    cpu = process_time()
    cfg = json.loads(manifest.read_text())
    if (
        cfg["eta"] != 0
        or cfg["guide"] != 1
        or k < 1
        or [case, k] not in cfg["tasks"]
        or seed not in cfg["seeds"]
    ):
        raise ValueError("unexpected physics or schedule")
    out.mkdir()
    a, h, info = prepared(Path(cfg["inputs"]) / case, cfg["manifest"], 4096)
    if info != cfg["inputs_sha"][case]:
        raise ValueError("input changed")
    identity = contract(h, a, info)
    charge = info["seconds"]
    end = start + cfg["seconds"] - charge
    if not 0 < cfg["reserve"] < cfg["seconds"]:
        raise ValueError("missing F reserve")
    record: dict = dict(
        manifest=digest(manifest),
        case=case,
        k=k,
        seed=seed,
        arm=arm,
        job=os.getenv("SLURM_JOB_ID"),
        physics=identity,
        setup_s=perf_counter() - start + charge,
        parts={},
    )
    if arm == "cached+D1":
        record["cached"] = cached_endpoint(cfg["cache"][case], identity)
        methods = [("D1", k)]
    elif arm == "G2+set":
        targets = [root for label, root in cfg["tasks"] if label == case]
        if not targets or k != max(targets) or len(set(targets)) != len(targets):
            raise ValueError("invalid set task")
        methods = [("G2", k), *(("D1", j) for j in targets)]
        record["targets"] = targets
    else:
        methods = [(name, k) for name in arm.split("+")]
    for method, root in methods:
        tic = perf_counter()
        tag = f"D1_{root}" if method == "D1" and "targets" in record else method
        part = out / tag
        try:
            t: dict = train_endpoint(
                h, a, info, cfg, root, seed, method, part, end - cfg["reserve"]
            )
        except (ArithmeticError, Exhausted, MemoryError, NumericalFailure) as exc:
            t = dict(status="failed", reason=str(exc))
        t.update(files=files(part), train_s=perf_counter() - tic)
        record["parts"][tag] = t
    save(out / "trained.json", record)
    seal = dict(training=digest(out / "trained.json"), manifest=digest(manifest))
    save(out / "seal.json", seal)
    frozen = load(out / "trained.json", seal["training"])
    if frozen["manifest"] != digest(manifest):
        raise ValueError("manifest changed")
    evaluations = {}
    for method, r in frozen["parts"].items():
        tic = perf_counter()
        folder = out / method
        verify(folder, r["files"])
        if "kind" not in r or tic >= end:
            f = dict(healthy=False, reason="missing_or_timeout")
        else:
            try:
                f = measure(h, cfg, folder, r, seed)
            except (ArithmeticError, Exhausted, MemoryError, NumericalFailure) as exc:
                f = dict(healthy=False, reason=str(exc))
        evaluations[method] = dict(**f, seconds=perf_counter() - tic)
    save(out / "independent.json", evaluations)
    proof = dict(
        seal=digest(out / "seal.json"),
        evaluation=digest(out / "independent.json"),
        peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
        cpu_s=process_time() - cpu,
        actual_s=perf_counter() - start + charge,
    )
    save(out / "evaluation_seal.json", proof)
    return proof


def gap_metrics(ground, target, reference_gap, *, paired_radius=None):
    """Independent intervals have the same critical value. A shared measure requires paired JK."""
    if any(not math.isfinite(r["radius"]) or r["radius"] < 0 for r in (ground, target)):
        raise ValueError("invalid endpoint half width")
    if ground["physics"] != target["physics"] or ground["root"] != 0 or target["root"] <= 0:
        raise ValueError("incompatible sector or energy convention")
    shared = ground["stream"] == target["stream"]
    if shared != (paired_radius is not None):
        raise ValueError("incompatible covariance model")
    radius = paired_radius if shared else math.hypot(ground["radius"], target["radius"])
    if radius is None or not math.isfinite(radius) or radius < 0:
        raise ValueError("invalid half width")
    physical = target["energy"] - ground["energy"]
    measured = target["F"] - ground["F"]
    eligible = (
        ground["qualified"]
        and target["qualified"]
        and abs(physical - reference_gap) <= 0.0016
        and abs(measured - reference_gap) + radius <= 0.0016
    )
    return dict(
        gap_Eh=physical,
        F_gap_Eh=measured,
        radius_mEh=1000 * radius,
        error_mEh=1000 * (physical - reference_gap),
        F_error_mEh=1000 * (measured - reference_gap),
        both=bool(eligible),
    )


@torch.no_grad()
def audit(manifest, out, h, ref):
    from _molecular_score import level_metrics, window

    proof = json.loads((out / "evaluation_seal.json").read_text())
    seal = load(out / "seal.json", proof["seal"])
    cfg = load(manifest, seal["manifest"])
    record = load(out / "trained.json", seal["training"])
    scores = load(out / "independent.json", proof["evaluation"])
    seed, k = record["seed"], record["k"]
    if (
        record["manifest"] != seal["manifest"]
        or record["physics"]["integrals"] != cfg["inputs_sha"][record["case"]]["integrals"]
    ):
        raise ValueError("sealed input changed")
    found = {}
    result = dict(
        **proof,
        case=record["case"],
        arm=record["arm"],
        k=k,
        seed=seed,
        job=record["job"],
        A=False,
        C=False,
        charged_s=cfg["seconds"],
        setup_s=record["setup_s"],
    )
    for method, r in record["parts"].items():
        path = out / method
        verify(path, r["files"])
        f = scores[method]
        result[method + "_s"] = r["train_s"] + f["seconds"]
        result[method + "_status"] = r["status"]
        if "plan" in r and r["plan"].get("omega") is not None:
            result["initial_window"] = window(ref[0], k, r["plan"]["omega"])["inside"]
            result["trusted"] = r["plan"].get("trusted")
            result["identity"] = r.get("online_identity")
        if "kind" not in r or "energies" not in f:
            continue
        net = restore(h, cfg, path, r, seed)
        if isinstance(net, tuple):
            x, y = net
            vectors = np.zeros((h.index.dimension, y.shape[1]), dtype=y.dtype)
            vectors[h.index.rank(tensor(x)).numpy()] = y
        else:
            head = net.states[0] if r["kind"] == "ground" else net
            logs = head(states(h)).reshape(-1, 1)
            vectors = (logs - logs.real.max()).exp().numpy()
            if not np.isfinite(vectors).all() or not np.any(vectors):
                raise ArithmeticError("invalid frozen endpoint")
        for i, label in enumerate(r["labels"]):
            metric = level_metrics(ref, vectors[:, i], label)
            radius = f["radii"][i] if f["radii"] else None
            qualified = bool(
                metric["hit"]
                and f["healthy"]
                and radius is not None
                and abs(f["energies"][i] - ref[0][label]) + radius <= 0.0016
                and r["status"] in {"stopped_candidate", "budget_exhausted"}
            )
            found[label] = dict(
                **metric,
                root=label,
                physics=record["physics"],
                F=f["energies"][i],
                radius=radius,
                stream=f"{seed}:{method}:{label}",
                qualified=qualified,
            )
    if "cached" in record:
        ground = cached_endpoint(cfg["cache"][record["case"]], record["physics"])
        if ground != record["cached"]:
            raise ValueError("changed ground certificate")
        result.update(B=False, original_s=ground["original_s"])
        if k in found and found[k]["radius"] is not None:
            result.update(gap_metrics(ground, found[k], ref[0][k] - ref[0][0]))
            result["B"] = result["both"] and proof["actual_s"] <= cfg["seconds"]
            result["A"] = found[k]["qualified"] and proof["actual_s"] <= cfg["seconds"]
            if result["B"]:
                result["charged_s"] = proof["actual_s"]
        return result, found
    if "targets" in record:
        result["set_verified"] = bool(0 in found and proof["actual_s"] <= cfg["seconds"])
        supported = True
        for j in record["targets"]:
            part = record["parts"][f"D1_{j}"]
            supported &= part.get("online_identity") == "identity_supported"
            both = False
            if (
                j in found
                and 0 in found
                and found[0]["radius"] is not None
                and found[j]["radius"] is not None
            ):
                gap = gap_metrics(found[0], found[j], ref[0][j] - ref[0][0])
                result.update({f"k{j}_{key}": v for key, v in gap.items()})
                both = gap["both"]
            result["set_verified"] = result["set_verified"] and bool(both)
        result["set_online"] = result["set_verified"] and supported
        if result["set_online"]:
            result["charged_s"] = proof["actual_s"]
        return result, found
    if k in found:
        result["A"] = (
            found[k]["qualified"]
            and result["setup_s"]
            + sum(result[m + "_s"] for m, r in record["parts"].items() if k in r.get("labels", []))
            <= cfg["seconds"]
        )
    if record["arm"] == "D1":
        result["A"] = result["A"] and proof["actual_s"] <= cfg["seconds"]
        if result["A"]:
            result["charged_s"] = proof["actual_s"]
    if 0 in found and k in found and all(x["radius"] is not None for x in found.values()):
        result.update(gap_metrics(found[0], found[k], ref[0][k] - ref[0][0]))
        result["C"] = result["both"] and result["actual_s"] <= cfg["seconds"]
        if result["C"]:
            result["charged_s"] = result["actual_s"]
    return result, found
