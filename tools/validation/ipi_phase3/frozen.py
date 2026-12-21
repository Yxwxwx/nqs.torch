"""Cold, paired one-step probes. No update is carried from one row into another."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from nqs_torch.driver import IPIPolicy
from nqs_torch.driver._ipi_paired import PairedTransport
from nqs_torch.driver._ipi_path import stream_key
from nqs_torch.driver._ipi_trial import PhysicalPanel, physical_frame
from tools.validation.ipi_phase1.common import fingerprint, json_line

from .problem import build, prepare


def now():
    torch.cuda.synchronize()
    return perf_counter()


def observe(panel, model, path, lam):
    final = panel(model)
    diagonal = path.diagonal(panel.x)[:, None]
    trial = physical_frame(
        final.x, lam * final.hx + (1 - lam) * diagonal * final.x, lam * final.constant
    )
    return trial, final


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("case")
    cli.add_argument("--frame", type=Path)
    cli.add_argument("--lam", type=float, default=1 / 16)
    cli.add_argument("--n", type=int, default=16)
    cli.add_argument("--guard", type=int, default=512)
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--pairs", type=int, default=8)
    cli.add_argument("--completed", type=Path)
    a = cli.parse_args()
    completed = set()
    if a.completed:
        for line in a.completed.read_text().splitlines():
            item = json.loads(line)
            if item["case"] != a.case or item["lam"] != a.lam or item["frame"] != str(a.frame):
                raise ValueError("wrong frozen probe")
            completed.add((item["pair"], item["arm"]))
    root = a.out / os.environ["SLURM_JOB_ID"]
    root.mkdir(parents=True, exist_ok=True)
    seed = 63101
    s, spec = prepare(a.inputs, a.case)
    checkpoint = None
    if a.frame is not None:
        seal = json.loads((a.frame.parent / "sealed.json").read_text())
        if seal["files"][a.frame.name] != fingerprint(a.frame):
            raise ValueError("damaged frozen frame")
        checkpoint = torch.load(a.frame, weights_only=True, map_location="cpu")
    models = {}
    arms = [None, 0, 8, 32]
    for groups in arms:
        driver = build(s, spec, seed, a.n, "cuda", a.guard, groups=groups)
        if checkpoint is not None:
            driver.state.model.load_state_dict(checkpoint["model"])
        models[groups] = driver
    for pair in range(a.pairs):
        order = arms[pair % 4 :] + arms[: pair % 4]
        for groups in order:
            if (pair, str(groups)) in completed:
                continue
            torch.cuda.reset_peak_memory_stats()
            driver = models[groups]
            events = []

            def emit(row, model):
                events.append(row)

            runner = PairedTransport(
                driver,
                s.path,
                s.target,
                IPIPolicy(segments=16, acceptance="paired"),
                None,
                1800.0,
                False,
                emit,
                0.0,
            )
            runner.p["grid"][0] = a.lam
            runner.p["attempts"] = 1000 + pair
            if checkpoint is not None:
                # Archived v1 frames lack visited rows. Use a fresh, common pilot,
                # independent of A/B/C/V. Never treat it as the original chain.
                runner.p["committed_recent"] = driver.state.sampling.audit.indices(
                    8 * a.n, stream_key(seed, "frozen-parent-pilot", pair)
                )[0]
            runner.enter()
            theta = runner.layout.pack_parameters().clone()
            runner.step()
            stop = now()
            audit = driver.state.sampling.audit
            batch = audit.draw(s.path.space, a.n, stream_key(seed, "frozen-v", pair), device="cuda")
            driver.state.plan_memory(
                s.path.final, objective=driver.objective, optimizer=driver.optimizer
            )
            panel = PhysicalPanel(s.path.final, driver.state, batch)
            new, new1 = observe(panel, runner.model, s.path, a.lam)
            moved = float((runner.layout.pack_parameters() - theta).norm())
            with torch.no_grad():
                for p, z in zip(
                    runner.layout.parameters, runner.layout.unflatten(theta), strict=True
                ):
                    p.copy_(z)
            driver.iteration = 0
            old, old1 = observe(panel, runner.model, s.path, a.lam)
            step = events[-1]
            result = dict(
                case=a.case,
                frame=str(a.frame),
                parent_source="anchor" if checkpoint is None else "independent_pilot",
                coordinate=0.0 if checkpoint is None else checkpoint["coordinate"],
                lam=a.lam,
                pair=pair,
                arm=str(groups),
                moved=moved,
                outcome=step["outcome"],
                seconds=step["seconds"],
                proposal=events[-2],
                peak=torch.cuda.max_memory_allocated(),
                reserve=torch.cuda.max_memory_reserved(),
                events=events,
                v_old=old.summary(),
                v_new=new.summary(),
                v1_old=old1.summary(),
                v1_new=new1.summary(),
                retained=old.retained(new),
                v_work=panel.cost(),
                audit_s=now() - stop,
                delta=float(new.norm.square() - old.norm.square()),
                delta1=float(new1.norm.square() - old1.norm.square()),
            )
            with (root / "frozen.jsonl").open("a") as f:
                f.write(json_line(result) + "\n")
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in (
                            "case",
                            "pair",
                            "arm",
                            "outcome",
                            "moved",
                            "delta",
                            "delta1",
                            "seconds",
                            "audit_s",
                        )
                    }
                )
            )
            del runner, step, result, panel


if __name__ == "__main__":
    main()
