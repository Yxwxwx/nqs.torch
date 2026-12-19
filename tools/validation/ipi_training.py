"""Phase 0 molecular transport and paired NES controls. No reference data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ipi_molecule import Molecule, Physical, Reject, Trial, build_model, generator, panel
from nes_sa_nnbf import configure_stage, proposal_rule

from nqs_torch._precision.failure import NumericalFailure
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.driver import ExcitedVMC
from nqs_torch.gradient._amplitude import RealParameterLayout
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import NES
from nqs_torch.optimizer import IPISolver, MinSR
from nqs_torch.sampler import ExactSum, NESMetropolis
from nqs_torch.vqs import MultiState


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def serialize(x):
    if isinstance(x, torch.Tensor):
        return x.detach().tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def write(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False, default=serialize))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


class Clock:
    def __init__(self, device):
        self.device = device
        self.start = time.perf_counter()
        self.extra = 0.0
        self.start_event = None
        if device.type == "cuda":
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
            torch.cuda.reset_peak_memory_stats()

    def elapsed(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self.extra + time.perf_counter() - self.start

    def gpu(self):
        if self.start_event is None:
            return None
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        return self.start_event.elapsed_time(end) / 1000.0


@torch.no_grad()
def nes_engine(mol, net, seed, recipe, device, born):
    config = dict(recipe["sampler"])
    if born:
        config.update(mode="born", guide_strength=0.0)
    sampler = NESMetropolis(
        guide=mol.space.constrained_proposal, rule=proposal_rule(mol.final, recipe), **config
    )
    stage = recipe["stages"][0]
    state = MultiState(
        mol.space,
        model=net,
        sampling=sampler,
        seed=10000 * seed + 7,
        n_samples=stage["n_tuples"],
        chunk_size=recipe["chunk_size"],
        memory=MemoryPolicy(budget_bytes=recipe["budget_bytes"]),
        device=device,
        **recipe["action"],
    )
    if not born:
        support = net.module.core
        ids = torch.arange(4, device=device)
        tuples = torch.stack([torch.cat((support[:4][ids != i], support[-1:])) for i in range(4)])
        amps = net.amplitude(tuples.flatten(0, 1)).view(4, 4, 4)
        prob = torch.linalg.det(amps).square()
        if not prob.max() > 0 or sampler.guide_strength <= 0:
            raise ValueError("no legal guided starting tuples")
        state.initialize_chains(tuples, weights=prob)
        support_info = dict(
            initial_determinants=prob,
            guide="full support, uniform among viable local successors",
            dimension=mol.space.index.dimension,
        )
    else:
        # Check support independently of the actual cold sampler. Never add a guide to Born.
        idx = torch.randint(
            mol.space.index.dimension, (128,), device=device, generator=generator(seed, 8, device)
        )
        probe = mol.space.index.unrank(idx)
        amplitudes = net.amplitude(probe)
        det = torch.linalg.det(amplitudes.view(32, 4, 4))
        if not (
            torch.isfinite(det).all() and det.abs().max() > 0 and (amplitudes.norm(dim=1) > 0).all()
        ):
            raise ValueError("unresolved Born support")
        support_info = dict(
            n_random_tuples=32, non_nodes=int(torch.count_nonzero(det)), max_det=det.abs().max()
        )
    engine = ExcitedVMC(
        mol.final,
        state=state,
        objective=NES(energy_reduction="sum"),
        optimizer=torch.optim.SGD(
            [p for p in net.parameters() if p.requires_grad], lr=stage["learning_rate"]
        ),
        preconditioner=MinSR(diag_shift=stage["diag_shift"], **recipe["solver"]),
    )
    return engine, support_info


def case_spec(root, case, debug) -> dict[str, Any]:
    if debug:
        suite, method = case.split("-", 1)
        return dict(suite=suite, method=method, run_id=case, seed=414)
    row = next(
        row for row in csv.DictReader((root / "matrix_locked.csv").open()) if row["run_id"] == case
    )
    if row["suite"] == "M3":
        lock = read(root / "m3_lock.json")
        if lock["hash"] != sha((root / "M2-all.csv").read_bytes()):
            raise ValueError("M2 selection inputs changed")
        if row["method"] == "ipi_selected":
            row["method"] = lock["selection"]
    row["seed"] = int(row["seed"])
    return row


def run(root, case, device, *, debug=False, interrupt=None):
    clock = Clock(device)
    spec = case_spec(root, case, debug)
    suite, method, seed = spec["suite"], spec["method"], spec["seed"]
    nes = method.startswith("nes_")
    sampled = suite == "M3" or (debug and "mc_" in method)
    if debug and sampled:
        suite = "M2"
        method = method.removeprefix("mc_")
    budget = 600.0 if spec["suite"] == "M3" else math.inf
    output = root / (("smoke-" if debug else "") + case)
    output.mkdir(exist_ok=True)
    if (output / "sealed.json").exists():
        raise FileExistsError(output)
    manifest = read(root / "manifest.json")
    recipe = manifest["nes"]["recipe"]
    mol = Molecule(root, suite)
    net: Any = build_model(mol, seed, device, method=method)
    layout = RealParameterLayout(net)
    first = layout.pack_parameters().cpu().numpy()
    fixed = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    job = os.environ["SLURM_JOB_ID"]
    metadata: dict[str, Any] = dict(
        spec,
        method=method,
        source=source,
        job=job,
        debug=debug,
        device=str(device),
        gpu=str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else None,
        target_kind="branch" if suite == "M1" else "cluster",
        root_origin=0,
        H=mol.digest,
        mo=mol.inputs["mo_sha"],
        initial_sha=sha(first.tobytes()),
        p=len(first),
        fixed=fixed,
        initial_core=mol.core,
        initial_branch=mol.anchor,
        protection_probe=mol.guard,
        slopes=mol.slopes,
        beta=None if not fixed else float(net.module.beta),
        model_seconds=clock.elapsed(),
        representation="electron" if suite == "M1" else "hole",
        tree=[1, 1, 0] if suite == "M1" else [2, 2, 2],
    )
    provenance = dict(
        case=case,
        method=method,
        seed=seed,
        integrals=mol.digest,
        initial=metadata["initial_sha"],
        beta=metadata["beta"],
        solver=IPISolver().checkpoint_metadata() if not nes else recipe,
        manifest=sha((root / "manifest.json").read_bytes()),
        controller="physical-step-v1",
    )
    fingerprint = sha(json.dumps(provenance, sort_keys=True).encode())
    metadata.update(fingerprint=fingerprint)
    scheduling = [1.0] if method == "ipi_direct" or nes else [0.25, 0.5, 0.75, 1.0]
    if nes:
        engine, metadata["support"] = nes_engine(
            mol, net, seed, recipe, device, method == "nes_born"
        )
        state = engine.state
        limit = 512
    else:
        state = MultiState(
            mol.space,
            model=net,
            sampling=object() if sampled else ExactSum(),
            device=device,
            seed=seed * 10000 + 2,
            n_samples=32 if sampled else mol.space.index.dimension,
            chunk_size=1024,
        )
        engine = ExcitedVMC(
            mol.final,
            state=state,
            objective=Trial(method=method),
            preconditioner=IPISolver(),
            optimizer=torch.optim.SGD(layout.parameters, lr=1.0),
        )
        limit = 32 if sampled else (64 if method == "ipi_direct" else 16)
    if debug:
        limit = 2
    flows = [generator(seed, n, device) for n in (2, 3, 4)]
    pos: dict[str, Any] = dict(
        index=0,
        attempt=0,
        total=0,
        accepted=0,
        confirmed=0,
        stage=0,
        shift=None if nes else "ritz",
        peak=0,
        checkpoint=0,
        ends=[],
    )
    cursor = output / "restart.json"
    if cursor.exists():
        meta = read(cursor)
        if meta["fingerprint"] != fingerprint:
            raise ValueError("restart identity mismatch")
        pos = meta["position"]
        if nes:
            configure_stage(engine, recipe["stages"][pos["stage"]])
        else:
            engine.objective = Trial(pos["shift"], method)
        chk = output / meta["path"]
        if sha(chk.read_bytes()) != meta["hash"]:
            raise ValueError("checkpoint generation mismatch")
        load_checkpoint(engine, chk, fingerprint=fingerprint)
        for rng, bits in zip(flows, meta["rng"], strict=True):
            rng.set_state(torch.tensor(bits, dtype=torch.uint8))
        clock.extra = meta["elapsed"]
        metadata.update(setup_seconds=read(output / "initial.json")["setup_seconds"])
        if engine.iteration != pos["accepted"]:
            raise RuntimeError("partial restart")
        print("restored", pos["total"], flush=True)

    def restart():
        state.set_fixed_batch(None)
        previous = read(cursor)["path"] if cursor.exists() else None
        chk = output / ("state-1.h5" if previous == "state-0.h5" else "state-0.h5")
        save_checkpoint(engine, chk, fingerprint=fingerprint)
        write(
            cursor,
            dict(
                path=chk.name,
                fingerprint=fingerprint,
                position=pos,
                hash=sha(chk.read_bytes()),
                rng=[rng.get_state().tolist() for rng in flows],
                elapsed=clock.elapsed(),
            ),
        )

    def snapshot(lam, kind, extra):
        i = pos["checkpoint"]
        theta = layout.pack_parameters().cpu().numpy()
        file = output / f"theta-{i:04d}.npy"
        np.save(file, theta)
        stamp = clock.elapsed()
        rec = dict(
            run_id=case,
            method=method,
            seed=seed,
            source=source,
            job=job,
            checkpoint=i,
            lam=lam,
            kind=kind,
            theta_sha=sha(theta.tobytes()),
            elapsed=stamp,
            total=pos["total"],
            accepted=pos["accepted"],
            segment=pos["index"],
            H=mol.digest,
            mo=metadata["mo"],
            shift=pos["shift"],
            **extra,
        )
        write(output / f"point-{i:04d}.json", rec)
        pos["checkpoint"] += 1
        return rec

    if not cursor.exists():
        metadata.update(setup_seconds=clock.elapsed())
        write(output / "initial.json", metadata)
        print(case, metadata, flush=True)
        snapshot(1.0 if nes else 0.0, "initial", {})
    reason = "attempt_limit"
    while pos["index"] < len(scheduling) and clock.elapsed() < budget:
        j = pos["index"]
        lam = scheduling[j]
        full = None
        opened = False
        if not nes:
            state.reset()
            engine.H = mol.at(lam)
            if not sampled:
                x = mol.space.index.unrank(torch.arange(mol.space.index.dimension, device=device))
                full = Physical(engine.H, x, torch.ones(len(x), device=device, dtype=torch.float64))
                if not pos["attempt"] and state.n_states == 1:
                    with torch.no_grad():
                        opening = full(net)
                    opened = True
                    pos["shift"] = float(opening.energy[0])
        while pos["attempt"] < limit:
            if budget < math.inf and clock.elapsed() + pos.get("last_step_s", 0.0) + 0.2 >= budget:
                reason = "time_limit"
                break
            t0 = clock.elapsed()
            attempt = pos["attempt"] + 1
            total = pos["total"] + 1
            rows = {}
            choice = None
            if not nes:
                if sampled:
                    sample, selection = (panel(mol, gen) for gen in flows[:2])
                    state.set_fixed_batch(sample)
                    choice = Physical(
                        engine.H, selection.configurations, (-selection.log_measure).exp()
                    )
                    rows.update(training=sample.configurations, selection=selection.configurations)
                engine.objective = Trial(pos["shift"], method, choice)
            elif total > recipe["stages"][pos["stage"]]["until"]:
                pos["stage"] += 1
                stage = recipe["stages"][pos["stage"]]
                configure_stage(engine, stage)
                state.warmup_chains(stage["warmup_sweeps"])
            before = layout.pack_parameters()
            ok = True
            extra = {}
            metrics: dict[str, Any] = {}
            try:
                rec = engine.step(monitor_update=True)
                info = rec.diagnostics
                metrics = dict(
                    physical_energy=rec.physical_energy,
                    loss=rec.loss,
                    driver_s=rec.seconds,
                    stages=rec.stage_seconds,
                    gradient=rec.gradient_norm,
                    solver_residual=rec.solver_residual,
                    peak=rec.peak_gpu_bytes,
                    n_samples=state.n_samples,
                    acceptance=rec.acceptance_rate,
                )
                pos["peak"] = max(pos["peak"], rec.peak_gpu_bytes or 0)
                if nes:
                    assert isinstance(engine.preconditioner, MinSR)
                    metrics.update(
                        diagnostics={
                            key: val
                            for key, val in info.items()
                            if isinstance(val, (float, bool, int, str))
                            and (not isinstance(val, float) or math.isfinite(val))
                        },
                        energy_sum=rec.physical_energy,
                        lr=engine.optimizer.param_groups[0]["lr"],
                        ridge=engine.preconditioner.diag_shift,
                        tuple_draws=state.n_samples,
                        Hpsi_calls=1,
                        HJ=0,
                        centers=state.n_samples * 4,
                        unique_centers=info.get("n_distinct_physical_rows_local"),
                    )
                else:
                    metrics.update(
                        {
                            key: info[key]
                            for key in (
                                "ritz_energies",
                                "observations",
                                "edges",
                                "kets",
                                "hj_columns",
                                "jvp_rows",
                                "forward_rows",
                            )
                        }
                    )
                    extra.update(
                        omega=info["ritz_energies"] if pos["shift"] == "ritz" else [pos["shift"]]
                    )
            except NumericalFailure as err:
                # Atomic rollback has already restored the last physical state.
                # Keep the failed attempt and close the trajectory without a new seed.
                reason = "numerical_failure"
                pos.update(total=total, attempt=attempt)
                write(
                    output / f"step-{total:04d}.json",
                    dict(
                        run_id=case,
                        method=method,
                        job=job,
                        source=source,
                        seed=seed,
                        lam=lam,
                        committed=False,
                        total=total,
                        attempt=attempt,
                        failure=str(err),
                        wall_total=clock.elapsed(),
                        wall_step=clock.elapsed() - t0,
                    ),
                )
                break
            except Reject as err:
                ok = False
                metrics["failure"] = str(err)
            if not nes:
                audit = engine.objective.data
                metrics.update(audit["summary"])
                extra.setdefault(
                    "omega",
                    metrics.pop("omega_spectrum") if pos["shift"] == "ritz" else [pos["shift"]],
                )
                metrics.update(
                    Hpsi_calls=3
                    + int(sampled)
                    + int(opened)
                    + sum(event.get("reason") != "condition" for event in metrics["trials"]),
                    candidate_center_calls=sum(
                        event["correction"] != "none" for event in metrics["trials"]
                    ),
                    training_centers=len(audit["rows"].x),
                    op_edges=audit["rows"].stats["edges"],
                    unique_kets=audit["rows"].stats["kets"],
                    HJ=layout.n_parameters,
                    selection_edges=0 if choice is None else len(choice.op.values),
                )
                opened = False
                engine.objective.data.clear()
                del audit
                state.set_fixed_batch(None)
            delta = layout.pack_parameters() - before
            if not delta.isfinite().all():
                raise ArithmeticError("nonfinite displacement")
            if not nes and ok != bool(delta.norm() > 0):
                raise RuntimeError("commit and displacement disagree")
            layers = {
                name: float(d.norm())
                for name, d in zip(layout.names, layout.unflatten(delta), strict=True)
            }
            pos.update(total=total, attempt=attempt, accepted=pos["accepted"] + int(ok))
            done = False
            if not nes:
                if sampled:
                    batch = panel(mol, flows[2])
                    check = Physical(engine.H, batch.configurations, (-batch.log_measure).exp())
                    rows["confirmation"] = batch.configurations
                else:
                    check = full
                assert check is not None
                with torch.no_grad():
                    post = check(net)
                residual = float(post.norm)
                extra.update(residual=residual, energies=post.energy)
                if sampled:
                    pos["confirmed"] = pos["confirmed"] + 1 if residual < 1.0e-5 else 0
                    done = pos["confirmed"] == 3
                else:
                    done = not ok or residual <= 1.0e-9
                metrics.update(confirm_residual=residual, confirm_edges=len(check.op.values))
            if device.type == "cuda":
                pos["peak"] = max(pos["peak"], torch.cuda.max_memory_allocated())
            last = done or attempt == limit
            point = snapshot(lam, "segment_end" if last else "attempt", extra)
            wall = clock.elapsed()
            result = dict(
                point,
                **metrics,
                committed=ok,
                moved=bool(delta.norm() > 0),
                delta=float(delta.norm()),
                per_layer=layers,
                attempt=attempt,
                wall_step=wall - t0,
                wall_total=wall,
                **rows,
            )
            write(output / f"step-{total:04d}.json", result)
            if total == 1 or total % 8 == 0 or last:
                print(
                    case,
                    total,
                    lam,
                    metrics.get("confirm_residual", metrics.get("energy_sum")),
                    ok,
                    wall,
                    flush=True,
                )
            if last:
                pos["ends"].append(
                    dict(
                        index=j,
                        lam=lam,
                        attempts=attempt,
                        step=total,
                        status="unresolved_segment"
                        if not nes and extra["residual"] > 1.0e-3
                        else "finished",
                    )
                )
                pos.update(index=j + 1, attempt=0, confirmed=0)
            pos["last_step_s"] = clock.elapsed() - t0
            if total % 8 == 0 or last or interrupt == total:
                restart()
            if interrupt == total:
                return
            if last:
                break
        if reason in ("time_limit", "numerical_failure"):
            break
    if reason != "numerical_failure":
        if clock.elapsed() >= budget:
            reason = "time_limit"
        elif not nes and reason != "time_limit":
            reason = "path_end"
    points = [read(output / f"point-{i:04d}.json") for i in range(pos["checkpoint"])]
    last_point = max((q["checkpoint"] for q in points if q["elapsed"] <= budget), default=0)
    sealed = {
        f.name: sha(f.read_bytes())
        for i in range(pos["checkpoint"])
        for f in [output / f"theta-{i:04d}.npy", output / f"point-{i:04d}.json"]
    }
    finish = dict(
        metadata,
        **pos,
        reason=reason,
        last_point=last_point,
        elapsed=clock.elapsed(),
        gpu_elapsed=clock.gpu(),
        checkpoints=sealed,
    )
    write(output / "sealed.json", finish)
    print("seal", case, last_point, reason, finish["elapsed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--interrupt", type=int)
    opts = parser.parse_args()
    run(
        Path(os.environ["IPI_RUN"]),
        opts.case,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        debug=opts.debug,
        interrupt=opts.interrupt,
    )
