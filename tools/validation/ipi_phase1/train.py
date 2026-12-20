"""Sealed single-device Phase 1 worker, executable from the wheel without reference code."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import h5py
import torch
from common import fingerprint, json_line, read_problem, save, tensor_identity

from nqs_torch._precision.failure import NumericalFailure
from nqs_torch.checkpoint import save_checkpoint
from nqs_torch.driver import ExcitedVMC, IPIPolicy
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.memory import MemoryPolicy
from nqs_torch.models import StateCollection
from nqs_torch.models._ipi import spin_heads
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import NESMetropolis
from nqs_torch.sampler.rules import (
    CompositeRule,
    ConstrainedRule,
    FermionHopRule,
    UniformExcitationRule,
)
from nqs_torch.vqs import MultiState


def resolve(case, settings, lock) -> dict:
    method = case["method"]
    single = method.startswith("single")
    old = lock.get("old", "")
    if method == "single_locked":
        method = lock["single"]
    if method == "split_2plus1":
        method = lock["block"]
    if method.startswith("nes"):
        n = 9 if method.endswith("9") else 4
        return dict(n=n, recipe=lock["nes"][str(n)])
    controlled = method in ("single_controlled", "block_controlled")
    base = old if method in ("block_controlled", "ipi_locked") else method
    if base not in (
        "S",
        "F",
        "L",
        "I",
        "U3",
        "ipi_uniform_extended",
        "single_controlled",
        "single_base",
    ):
        raise ValueError("unlocked base")
    options = lock["controlled"]["single" if single else "block"] if controlled else {}
    policy = IPIPolicy(
        controlled=controlled,
        segments=options.get("segments", 4),
        cosine=options.get("cosine", False),
        predict_shift=options.get("predict_shift", False),
        refit=options.get("refit", False),
        groups=(2, 1) if case["method"] == "split_2plus1" else (),
    )
    n, k, k2, cap = settings
    uniform = base == "ipi_uniform_extended"
    floor = 1.0 if uniform or base == "S" else 0.02 if single or base == "L" else 1.0e-4
    rho = 1e-6 if single else (1e-8 if floor == 1.0 else 1e-3)
    return dict(
        base=base,
        floor=floor,
        shared=base != "I",
        rcond=options.get("rho", rho),
        samples=n,
        first=0 if uniform else k,
        second=k2 if options.get("second") else 0,
        capacity=cap,
        policy=asdict(policy),
    )


def born_model(path, n, seed, device):
    heads = [
        spin_heads(path.space, 1, seed * 1000 + i, shared=False, device=device).states[0]
        for i in range(n)
    ]
    return StateCollection(heads).to(device).eval()


def born(path, cfg, seed, device):
    recipe = cfg["recipe"]
    net = born_model(path, cfg["n"], seed, device)
    rule = None
    if recipe.get("proposal_probabilities"):
        rule = CompositeRule(
            (FermionHopRule(), UniformExcitationRule(), ConstrainedRule()),
            probabilities=tuple(recipe["proposal_probabilities"]),
        )
    sampling = NESMetropolis(guide=path.space.constrained_proposal, rule=rule, **recipe["sampler"])
    stage = recipe["stages"][0]
    state = MultiState(
        path.space,
        model=net,
        sampling=sampling,
        seed=10000 * seed + 7,
        n_samples=stage["n_tuples"],
        chunk_size=recipe["chunk_size"],
        memory=MemoryPolicy(budget_bytes=recipe["budget_bytes"]),
        device=device,
        **recipe["action"],
    )
    return ExcitedVMC(
        path.final,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=torch.optim.SGD(
            [p for p in net.parameters() if p.requires_grad], lr=stage["learning_rate"]
        ),
        preconditioner=MinSR(diag_shift=stage["diag_shift"], **recipe["solver"]),
    )


def build(path, target, cfg, seed, device):
    if "recipe" in cfg:
        return born(path, cfg, seed, device), {}
    tick = perf_counter()
    support = path.prepare(target, second_order=bool(cfg["second"]))
    sampler = support.sampling(
        cfg["samples"], first=cfg["first"], second=cfg["second"], capacity=cfg["capacity"]
    )
    table_seconds = perf_counter() - tick
    engine = support.driver(
        sampler,
        seed=seed,
        device=device,
        rcond=cfg["rcond"],
        floor=cfg["floor"],
        shared=cfg["shared"],
    )
    return engine, dict(
        preparation=support.metadata,
        table_seconds=table_seconds,
        allocation=sampler.checkpoint_metadata(),
    )


def state_digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update((tensor_identity(v) if isinstance(v, torch.Tensor) else repr(v)).encode())
    return h.hexdigest()


class History:
    def __init__(self, output, model, start, seconds):
        self.start = start
        self.budget = seconds
        self.layout = RealParameterLayout(model)
        self.f = (output / "events.jsonl").open("x")
        self.file = h5py.File(output / "frames.h5", "x")
        self.items = []
        self.prev = None
        self.cuts = [x for x in (30, 120, 600) if x <= seconds]
        self.peak = 0
        self.reserved = 0
        self.count = 0

    def now(self):
        torch.cuda.synchronize()
        return perf_counter() - self.start

    def store(self, state, tag):
        if state is None:
            return
        meta, value = state
        key = str(len(self.items))
        self.file.create_dataset(key, data=value.numpy())
        info = dict(meta, key=key, tag=tag, theta=tensor_identity(value))
        self.items.append(info)
        self.file[key].attrs["record"] = json_line(info)
        self.file.flush()

    def __call__(self, row, model):
        kind = row["event"]
        if kind == "step" and row.get("design", {}).get("exact_sum"):
            raise RuntimeError("non-MC training panel")
        self.peak = max(self.peak, torch.cuda.max_memory_allocated(), row.get("peak", 0))
        self.reserved = max(self.reserved, torch.cuda.max_memory_reserved())
        self.count += 1
        elapsed = self.now()
        row["wall"] = elapsed
        row["event_id"] = self.count
        self.f.write(json_line(row) + "\n")
        self.f.flush()
        if kind == "monitor" and row["reports"] < 2:
            return
        if kind not in (
            "start",
            "segment_start",
            "segment_end",
            "bisect",
            "step",
            "endpoint",
            "monitor",
            "failure",
        ):
            return
        while self.cuts and elapsed > self.cuts[0]:
            self.store(self.prev, f"before_{self.cuts.pop(0)}")
        if elapsed > self.budget:
            return
        meta = {
            k: row[k] for k in ("event_id", "attempt", "accepted", "coordinate", "wall", "event")
        }
        meta.update(
            lam=row.get("lam", row["coordinate"]),
            candidate=kind == "monitor" and row.get("reports", 0) >= 2,
        )
        value = self.layout.pack_parameters().cpu()
        self.prev = (meta, value)
        if kind != "step" or row["attempt"] % 8 == 0:
            self.store(self.prev, kind)

    def finish(self):
        for t in self.cuts:
            self.store(self.prev, f"before_{t}")
        self.store(self.prev, "final")
        self.file.close()
        self.f.close()
        if not self.items:
            raise RuntimeError("no in-budget record")


def train_born(d, cfg, history, output, limit):
    state = d.state
    schedule = cfg["recipe"]["stages"]
    phase = 0
    bound = 1.0
    reason = "budget_exhausted"
    centers = 0
    stage_totals = {}
    while history.now() + max(1.5, 1.2 * bound) < history.budget:
        if limit and d.iteration >= limit:
            reason = "smoke"
            break
        start = history.now()
        if phase + 1 < len(schedule) and d.iteration >= schedule[phase]["until"]:
            phase += 1
            stage = schedule[phase]
            state.n_samples = stage["n_tuples"]
            d.preconditioner = replace(d.preconditioner, diag_shift=stage["diag_shift"])
            for group in d.optimizer.param_groups:
                group["lr"] = stage["learning_rate"]
            state.warmup_chains(stage["warmup_sweeps"])
        try:
            rec = d.step(monitor_update=True)
        except NumericalFailure as exc:
            reason = "numerical_failure"
            history(
                dict(
                    event="failure",
                    attempt=d.iteration + 1,
                    accepted=d.iteration,
                    coordinate=1.0,
                    error=str(exc),
                ),
                state.model,
            )
            break
        for k, v in (rec.stage_seconds or {}).items():
            stage_totals[k] = stage_totals.get(k, 0.0) + v
        info = rec.diagnostics
        centers += state.n_samples * cfg["n"]
        history(
            dict(
                event="step",
                attempt=d.iteration,
                accepted=d.iteration,
                coordinate=1.0,
                phase=phase,
                energy_sum=rec.physical_energy,
                solver_residual=rec.solver_residual,
                stages=rec.stage_seconds,
                peak=rec.peak_gpu_bytes or 0,
                tuples=state.n_samples,
                acceptance=rec.acceptance_rate,
                gradient_norm=rec.gradient_norm,
                distinct=info.get("n_distinct_physical_rows_local"),
                support=info["n_distinct_unordered_tuples_local"],
                tuple_fraction=info["n_distinct_unordered_tuples_local"] / state.n_samples,
                lr=d.optimizer.param_groups[0]["lr"],
                ridge=d.preconditioner.diag_shift,
            ),
            state.model,
        )
        if d.iteration % 8 == 0:
            save_checkpoint(d, output / "state.chk", fingerprint=json_line(cfg))
        bound = max(history.now() - start, bound * 0.85)
    save_checkpoint(d, output / "state.chk", fingerprint=json_line(cfg))
    return dict(
        reason=reason,
        status="independent_judge_required",
        attempts=d.iteration,
        accepted=d.iteration,
        coordinate=1.0,
        costs=dict(h_actions=d.iteration, hj_rows=0, centers=centers, stages=stage_totals),
    )


def run(request, limit):
    if importlib.util.find_spec("pyscf") is not None or "pyscf" in sys.modules:
        raise RuntimeError("training environment includes FCI")
    matrix = Path("matrix.csv")
    lock = json.loads(Path("recipe.json").read_text())
    row = next(r for r in csv.DictReader(matrix.open()) if r["run_id"] == request)
    if fingerprint(matrix) != lock["matrix_sha256"] or request not in lock["allowed"]:
        raise ValueError("case not locked")
    if row["role"] == "heldout" and limit:
        raise ValueError("no formal smoke run")
    output = Path("result")
    output.mkdir()
    start = perf_counter()
    if torch.cuda.device_count() != 1 or "4090 D" not in torch.cuda.get_device_name(0):
        raise ValueError("requires one allocated RTX 4090 D")
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"
    suite = row["suite"].replace("DB", "D").replace("TB", "T")
    if fingerprint(Path(f"{suite}.npz")) != lock["inputs"][suite]:
        raise ValueError("input changed")
    path, target, settings = read_problem(".", suite, single_column=row["method"] == "U3")
    seed = int(row["seed"])
    cfg = resolve(row, settings, lock)
    seconds = float(row["wall_seconds"])
    d, info = build(path, target, cfg, seed, device)
    net = d.state.model
    history = History(output, net, start, seconds)
    torch.save(net.state_dict(), output / "initial.pt")
    initial = state_digest(net)
    hardware = torch.cuda.get_device_properties(0)
    header = dict(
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
        model=initial,
        dim=path.space.index.dimension,
        parameters=history.layout.n_parameters,
        heads=net.n_states,
        frozen=sum(p.numel() for p in net.parameters() if not p.requires_grad),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        card=hardware.name,
        uuid=str(hardware.uuid),
        threads=torch.get_num_threads(),
        build_seconds=history.now(),
        seed=seed,
        **info,
    )
    save(output / "header.json", header)
    is_nes = "recipe" in cfg
    history(dict(event="start", attempt=0, accepted=0, coordinate=float(is_nes)), net)
    if is_nes:
        result = train_born(d, cfg, history, output, limit)
    else:
        reply = d.transport(
            path=path,
            target=target,
            policy=IPIPolicy(**cfg["policy"]),
            checkpoint=output / "state.chk",
            max_seconds=seconds,
            max_attempts=limit,
            callback=history,
            initial_seconds=history.now(),
        )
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
        raise RuntimeError("contaminated training process")
    elapsed = history.now()
    seal = dict(
        case=row,
        matrix_sha256=fingerprint(matrix),
        files={p.name: fingerprint(p) for p in output.iterdir()},
        smoke=bool(limit),
        peak=history.peak,
        peak_reserved=history.reserved,
        elapsed=elapsed,
        excess=max(0.0, elapsed - seconds),
        last=history.items[-1],
        **result,
    )
    save(output / "sealed.json", seal)
    print(request, result["reason"], result["attempts"], result["accepted"], elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--smoke", type=int)
    opt = parser.parse_args()
    run(opt.case, opt.smoke)
