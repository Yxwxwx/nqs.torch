"""Bounded molecular study. One cold run per worker, group seal before independent scoring."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

import _st_baseline
import numpy as np
import torch
from _spectral import digest, load, prepared, save
from _st_paired import draw, freeze_source, frozen_guide, make_guide, monitor, proposal_record, rows
from _st_prior import keys, tensor
from _st_training import train_mc
from _st_witness import propose
from shifted_molecules import model

from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def spec(cfg, index):
    trial, j = divmod(index, len(cfg["arms"]))
    i, offset = divmod(trial, len(cfg["seeds"]))
    return cfg["tasks"][i], cfg["seeds"][offset], cfg["arms"][(j + offset) % len(cfg["arms"])]


BASELINES = {"nes", "nes_total", "ground", "nes_fit"}
PRIORS = {"prior", "enhanced"}


def network(h, cfg, r):
    if r["arm"] in BASELINES:
        return _st_baseline.family(h, cfg, r)
    return model(h, r["seed"], cfg["width"])


def initialize(head, guide, target, seed, n):
    """Fit an empirical sparse subspace using a separate IID stream with full support."""
    batch = draw(guide, n, seed, 0, 0, "fit")
    x, counts = torch.unique(batch.configurations, dim=0, return_counts=True)
    space, vectors = target
    table = dict(zip(space, vectors, strict=True))
    coeff = torch.from_numpy(
        np.stack([table.get(key, np.zeros(vectors.shape[1])) for key in keys(x)])
    )
    scale = (counts.double().log() - guide.log_probability(x)).mul(0.5).exp()
    column = coeff * scale[:, None]
    family = list(head.states) if hasattr(head, "states") else [head]
    history = []
    for net, ref in zip(family, column.T[-len(family) :], strict=True):
        if ref.norm() == 0:
            return None
        ref = ref / ref.norm()
        opt = torch.optim.LBFGS(net.parameters(), max_iter=100, line_search_fn="strong_wolfe")
        losses = []

        def closure():
            opt.zero_grad()
            y = net.amplitude(x).real.reshape(-1) * scale
            loss = 1 - (y @ ref).square() / (y @ y)
            losses.append(float(loss.detach()))
            loss.backward()
            return loss

        opt.step(closure)
        history.append(losses)
    return history


def train(manifest, folder, index):
    start = perf_counter()
    cpu = process_time()
    cfg = json.loads(manifest.read_text())
    (case, k), seed, arm = spec(cfg, index)
    out = folder / str(index)
    out.mkdir()
    data, h, info = prepared(
        Path(cfg["inputs"]) / case, cfg["manifest"], torch.iinfo(torch.int64).max
    )
    if "geometry" in cfg and info["case"] != cfg["geometry"][case]:
        raise ValueError("unexpected geometry")
    charge = info["seconds"]
    deadline = start + cfg["seconds"] - charge - cfg.get("reserve", 0.0)
    record: dict = dict(
        manifest=digest(manifest),
        case=case,
        k=k,
        seed=seed,
        arm=arm,
        job=os.getenv("SLURM_JOB_ID"),
        node=os.getenv("SLURMD_NODENAME"),
        integrals=info["integrals"],
        setup=charge,
    )
    head = None
    assisted = arm in {"nes_fit", "D0_fit"}
    if arm in BASELINES and not assisted:
        head = network(h, cfg, record)
    else:
        tic = perf_counter()
        plan, reference = propose(
            h, data, info, k, "prior" if assisted else arm, cap=cfg["prior_s"]
        )
        record.update(plan=plan, prior_seconds=perf_counter() - tic, status=plan["status"])
        if plan["status"] == "ready":
            if arm in PRIORS:
                if not isinstance(reference, tuple):
                    raise ValueError("missing sparse prior")
                x, y = reference
                np.savez(out / "prior.npz", x=tensor(x).numpy(), y=y)
                record.update(
                    prior=digest(out / "prior.npz"),
                    status="stopped_candidate"
                    if plan["sigma"] <= cfg["stop_sigma"]
                    else "budget_exhausted",
                )
            else:
                head = network(h, cfg, record)
                if assisted:
                    fit_start = perf_counter()
                    trace = initialize(
                        head, make_guide(h.space, cfg, stream="fit"), reference, seed, cfg["T"]
                    )
                    record.update(fit=trace, fit_s=perf_counter() - fit_start)
                    if trace is None or perf_counter() - tic > cfg["prior_s"]:
                        record.update(status="fit_unresolved")
                        head = None
                    reference = None
                if head is not None and arm not in BASELINES:
                    record.update(
                        train_mc(
                            h,
                            head,
                            make_guide(h.space, cfg, freeze_source(out, cfg, reference)),
                            seed,
                            dict(cfg, integrals=info["integrals"], root=k),
                            ("adaptive", cfg["T"], 1, 2),
                            plan["omega"],
                            0.09 * plan["gap"],
                            out,
                            deadline,
                            reference=reference,
                            method=arm,
                        )
                    )
    if head is not None and arm in BASELINES:
        record.update(_st_baseline.train(h, head, cfg, record, out, deadline))
    if head is not None:
        record["extra"] = {
            f.name: digest(f) for f in out.iterdir() if f.is_file() and f.name != "events.jsonl"
        }
        torch.save(head.state_dict(), out / "model.pt")
        record.update(
            params=sum(p.numel() for p in head.parameters()),
            model=digest(out / "model.pt"),
            events=digest(out / "events.jsonl"),
        )
    record.update(
        seconds=perf_counter() - start + charge,
        cpu=process_time() - cpu,
        peak_kb=getrusage(RUSAGE_SELF).ru_maxrss,
    )
    save(out / "trained.json", record)
    print(case, k, seed, arm, record["status"], record["seconds"])


def freeze(manifest, folder, out):
    cfg = json.loads(manifest.read_text())
    hashes = {}
    for i in range(len(cfg["tasks"]) * len(cfg["arms"]) * len(cfg["seeds"])):
        path = folder / str(i)
        r = json.loads((path / "trained.json").read_text())
        if r["manifest"] != digest(manifest) or spec(cfg, i) != (
            [r["case"], r["k"]],
            r["seed"],
            r["arm"],
        ):
            raise ValueError("incorrect run")
        for name, sha in r.get("extra", {}).items():
            if digest(path / name) != sha:
                raise ValueError("checkpoint changed")
        if "model" in r and (
            digest(path / "model.pt") != r["model"] or digest(path / "events.jsonl") != r["events"]
        ):
            raise ValueError("changed result")
        if "prior" in r and digest(path / "prior.npz") != r["prior"]:
            raise ValueError("changed prior")
        hashes[str(i)] = digest(path / "trained.json")
    save(out / "seal.json", dict(manifest=digest(manifest), runs=hashes))


def evaluate(manifest, folder, out):
    seal = json.loads((out / "seal.json").read_text())
    cfg = load(manifest, seal["manifest"])
    records = []
    for key, sha in seal["runs"].items():
        path = folder / key
        r = load(path / "trained.json", sha)
        records.append(r)
        if "model" not in r and "prior" not in r:
            continue
        tic = perf_counter()
        _, h, info = prepared(
            Path(cfg["inputs"]) / r["case"], cfg["manifest"], torch.iinfo(torch.int64).max
        )
        if info["integrals"] != r["integrals"]:
            raise ValueError("final inputs changed")
        seed = r["seed"]
        if "prior" in r:
            if digest(path / "prior.npz") != r["prior"]:
                raise ValueError("prior changed")
            with np.load(path / "prior.npz") as a:
                x = torch.from_numpy(a["x"])
                y = torch.from_numpy(a["y"])
            # Verify via all bra rows on the sparse support, including external residuals.
            if len(x) > 2048:
                raise ValueError("outside sparse score budget")
            d, o, z, v = h.connections(x)
            mapping = {key: j for j, key in enumerate(keys(x))}
            dst = torch.tensor(
                [mapping.setdefault(key, len(mapping)) for key in keys(z)], dtype=torch.long
            )
            hy = y.new_zeros((len(mapping), y.shape[1]))
            hy[: len(x)] = d[:, None] * y
            hy.index_add_(0, dst, v[:, None] * y.repeat_interleave(o.diff(), 0))
            e = (y * hy[: len(x)]).sum(0)
            hy[: len(x)] -= y * e
            ev = dict(
                healthy=True,
                energies=e.tolist(),
                sigma=hy.norm(dim=0).tolist(),
                radii=[0.0] * len(e),
                gap_radii=[0.0] * (len(e) - 1),
            )
        else:
            if r["model"] != digest(path / "model.pt"):
                raise ValueError("final model changed")
            head = network(h, cfg, r)
            head.load_state_dict(torch.load(path / "model.pt", weights_only=True))
            if r["arm"] in BASELINES:
                ev = _st_baseline.physical(
                    h, head, cfg, seed + (1000003 if r["arm"] == "ground" else 0), "F", 0
                )
            else:
                guide = frozen_guide(path, h.space, cfg, r["extra"])
                state = MultiState(
                    h.space,
                    model=head,
                    sampling=GuidedMixture(mode="importance", guide=guide),
                    memory=None,
                )
                sample = draw(guide, cfg["F"], seed, r["epoch"], 0, "F")
                omega = r["final_omega"]
                ev = monitor(rows(h, state, sample, omega), omega)
                ev.update(
                    draw=proposal_record(sample, seed, r["epoch"], 0, "F"),
                    energies=[ev["energy"]],
                    radii=[ev["energy_radius"]],
                )
        r.update(F=ev, final_s=perf_counter() - tic)
    save(out / "independent.json", records)
    save(
        out / "evaluation_seal.json",
        dict(evaluation=digest(out / "independent.json"), seal=digest(out / "seal.json")),
    )


def score(manifest, folder, out):

    seal = json.loads((out / "seal.json").read_text())
    cfg = load(manifest, seal["manifest"])
    proof = json.loads((out / "evaluation_seal.json").read_text())
    if proof["seal"] != digest(out / "seal.json"):
        raise ValueError("training seal changed")
    records = load(out / "independent.json", proof["evaluation"])
    from _molecular_score import level_metrics, reference, window
    from shifted_molecules import columns, states

    refs = {}
    for key, r in zip(seal["runs"], records, strict=True):
        path = folder / key
        base = load(path / "trained.json", seal["runs"][key])
        if any(r.get(k) != v for k, v in base.items()):
            raise ValueError("changed metadata")
        case, k = r["case"], r["k"]
        if case not in refs:
            data, h, _ = prepared(Path(cfg["inputs"]) / case, cfg["manifest"], 1000)
            refs[case] = h, reference(data, h)
        h, ref = refs[case]
        r.update(
            hit=False,
            total_s=r["seconds"] + r.get("final_s", 0.0),
            truth=ref[0][: k + 2].tolist(),
            errors=ref[-1],
        )
        if "plan" in r and r["plan"].get("omega") is not None:
            r["window"] = window(ref[0], k, r["plan"]["omega"])
        if "F" not in r:
            continue
        ev = r["F"]
        if "prior" in r:
            if digest(path / "prior.npz") != r["prior"]:
                raise ValueError("prior changed")
            with np.load(path / "prior.npz") as a:
                y = np.zeros((h.index.dimension, k + 1))
                y[h.index.rank(torch.from_numpy(a["x"])).numpy()] = a["y"]
        else:
            head = network(h, cfg, r)
            if r["model"] != digest(path / "model.pt"):
                raise ValueError("changed model")
            head.load_state_dict(torch.load(path / "model.pt", weights_only=True))
            if r["arm"] in BASELINES:
                with torch.no_grad():
                    values = head(states(h)).numpy()
                y = np.exp(values - np.array(ev["scales"])) @ (
                    np.array(ev["real"]) + 1j * np.array(ev["imag"])
                )
                if y.shape[1] != head.n_states:
                    r["status"] = "rank_deficient"
                    continue
            else:
                state = MultiState(h.space, model=head, sampling=GuidedMixture())
                y = columns(state.model, states(h))
        cost = r["total_s"]
        labels = list(range(y.shape[1])) if r["arm"] in BASELINES | PRIORS else [k]
        levels = []
        for j, target in enumerate(labels):
            result = level_metrics(ref, y[:, j], target)
            valid = (
                ev["healthy"] and abs(ev["energies"][j] - ref[0][target]) + ev["radii"][j] <= 0.0016
            )
            result.update(
                valid=bool(valid),
                qualified=bool(
                    valid
                    and result["hit"]
                    and cost <= cfg["seconds"]
                    and r["status"] in ("stopped_candidate", "budget_exhausted")
                ),
            )
            levels.append(result)
        r.update(
            exact=levels[-1],
            levels=levels,
            hit=levels[-1]["qualified"],
            joint=all(a["qualified"] for a in levels) and len(levels) == k + 1,
        )
        print(
            case,
            k,
            r["seed"],
            r["arm"],
            r["status"],
            r["hit"],
            levels[-1]["nearest"],
            round(levels[-1]["delta_mEh"], 6),
            round(cost, 2),
        )
    save(out / "scores.json", records)


if __name__ == "__main__":
    cmd, settings, root, extra = sys.argv[1:]
    if cmd == "train":
        train(Path(settings), Path(root), int(extra))
    else:
        {"freeze": freeze, "evaluate": evaluate, "score": score}[cmd](
            Path(settings), Path(root), Path(extra)
        )
