"""ExactSum shift ablations. Only D5 may consume the separately sealed diagnostic oracle."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from _shifted_steps import MonotoneSGD, ObservedShift, RefinedMinSR
from _spectral import digest, prepared, save, states
from _st_policy import Guard, decide, schedule
from _st_prior import PriorBudget, TargetRequest, resolve, seeds, tensor
from _st_tracking import compete, ritz
from _st_training import fingerprint
from shifted_molecules import columns, fit_prior, model

from nqs_torch._precision.failure import NumericalFailure
from nqs_torch.driver import ExcitedVMC
from nqs_torch.estimator._shifted import shifted_rows
from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import ExactSum
from nqs_torch.vqs import MultiState


def inputs(cfg, index):
    task = cfg["tasks"][index]
    i, k = task[:2]
    meta = Path(cfg["inputs"])
    base, name = json.loads(meta.read_text())["inputs"][i]
    path = Path(cfg["prior_archive"]) / str(i)
    archive = json.loads((path / "frozen.json").read_text())
    data, h, info = prepared(Path(base) / name, digest(Path(base) / "manifest.json"), 1000)
    if (
        archive["manifest"] != digest(meta)
        or archive["integrals"] != info["integrals"]
        or archive["payload"] != digest(path / "prior.npz")
    ):
        raise ValueError("prior provenance mismatch")

    def find(method, mode):
        return next(
            r
            for r in archive["runs"]
            if r["mode"] == mode and r["method"] == method and r["k"] == k and r["seconds"] == 18
        )

    prior = find("pair", "time")
    check = find("pair", "extend")
    other = find("diag_pair", "time")

    def vector(entry):
        key = entry["tag"]
        with np.load(path / "prior.npz") as arrays:
            y = np.zeros((h.index.dimension, 3))
            y[h.index.rank(torch.from_numpy(arrays[key + "x"])).numpy()] = arrays[key + "y"]
            return y

    return data, h, info, k, prior, check, other, vector


def trial(cfg, i, seed, arm, path, oracle=None):
    if (arm == "D5") != (oracle is not None):
        raise ValueError("isolate oracle diagnostics")
    start = perf_counter()
    data, h, info, k, p, check, other, vector = inputs(cfg, i)
    special = len(cfg["tasks"][i]) == 3
    tracking = arm in ("D1", "D4")
    charge = info["seconds"] + p["costs"]["seconds"]
    result: dict = dict(
        job=os.getenv("SLURM_JOB_ID"), arm=arm, task=i, seed=seed, k=k, integrals=info["integrals"]
    )
    if p["omega"] is None and oracle is None:
        return dict(**result, status="prior_unresolved", seconds=charge + perf_counter() - start)
    row = p["history"][-1]
    levels = row["levels"]
    gap = levels[k] - levels[k - 1]
    initial = oracle if oracle is not None else p["history"][0]["mid"] if special else row["mid"]
    guard = Guard(levels[k - 1], levels[k] - row["drift"], max(0.05 * gap, 1e-8))
    x = states(h)
    primary = vector(p)
    trusted = False
    anchor = verify = primary
    conf = row
    if tracking:
        charge += check["costs"]["seconds"] + other["costs"]["seconds"]
        anchor = vector(check)
        verify = vector(other)
        if (
            max(check["history"][-1]["sigma"][k], other["history"][-1]["sigma"][k]) >= gap / 2
            or other["omega"] is None
        ):
            # An independent preconditioned five-round check for weak anchors.
            start_rows = seeds(
                h, data["mo"], active=6 if int(data["ne"]) == 2 else len(data["mo"]) - 1
            )
            confirm = resolve(
                h, TargetRequest(root=k), start_rows, PriorBudget(), method="diag_pair", early=False
            )
            if confirm.ready and confirm.vectors is not None:
                verify = np.zeros_like(anchor)
                verify[h.index.rank(tensor(confirm.configurations)).numpy()] = confirm.vectors[
                    :, k - 1 : k + 2
                ]
                other = dict(history=confirm.history, omega=confirm.omega)
                result["independent"] = confirm.history[-1]
        a = compete(anchor[:, 1:2], verify, [True] * 3, ordinal=1)
        conf = check["history"][-1]
        trusted = bool(
            a.status == "consistent"
            and a.scores[1] >= 0.9
            and max(conf["sigma"][k], other["history"][-1]["sigma"][k]) < gap / 2
            and other["omega"] is not None
        )
        result.update(prior_agreement=asdict(a), trusted=trusted)
    head = model(h, seed, cfg["width"])
    state = MultiState(h.space, model=head, sampling=ExactSum())

    def build(omega):
        obj = ObservedShift(ShiftedTarget(omega))
        opt = MonotoneSGD(h, state, obj, 0.18 * max(1e-8, abs(levels[k] - omega)), adaptive=True)
        return ExcitedVMC(
            h, state=state, objective=obj, optimizer=opt, preconditioner=RefinedMinSR(cfg["ridge"])
        )

    omega = initial
    driver = build(omega)
    cold = driver._snapshot_transaction()
    epoch = accepted = consecutive = trials = last_change = bad = relocations = recoveries = 0
    snapshot = None
    status = "budget_exhausted"
    previous = None
    records = []
    for attempt in range(1, cfg["attempts"] + 1):
        if charge + perf_counter() - start >= cfg["budget_s"]:
            break
        event = dict(attempt=attempt, epoch=epoch, omega=omega, before=fingerprint(head))
        records.append(event)
        try:
            result_step = driver.step(monitor_update=True)
        except (ArithmeticError, NumericalFailure) as exc:
            event.update(error=str(exc), failure=driver.last_failure_info)
            if snapshot is None:
                status = "solver_or_step_failure"
                break
            bad = 2
        else:
            accepted += 1
            event.update(
                accepted=accepted,
                step=asdict(result_step),
                probes=getattr(driver.optimizer, "history")[-1],
                after=fingerprint(head),
            )
            if accepted % 5:
                continue
        with torch.no_grad():
            data = shifted_rows(h, state, omega, 0.0)
            y = columns(state.model, x)[:, 0]
            energy = omega - float(data.z.real)
            sigma = data.diagnostics["variance_phys"] ** 0.5
            event.update(
                energy=energy,
                sigma=sigma,
                seconds=charge + perf_counter() - start,
                primary=float(abs(np.vdot(primary[:, 1], y)) ** 2),
            )
            consistent = wrong = False
            if tracking:
                scores = abs(anchor.T @ y) ** 2
                scores2 = abs(verify.T @ y) ** 2
                consistent = bool(trusted and min(scores[1], scores2[1]) >= 0.9)
                different = (
                    scores.argmax() == scores2.argmax() != 1
                    and min(max(scores), max(scores2)) >= 0.9
                )
                # A converged state can lie beyond all three protected candidates.
                separated = all(
                    abs(energy - r["levels"][k]) > 4 * (sigma + r["sigma"][k])
                    for r in (conf, other["history"][-1])
                )
                wrong = bool(
                    trusted and (different or (separated and max(scores[1], scores2[1]) < 0.1))
                )
                consecutive = consecutive + 1 if consistent and sigma <= 0.25 * gap else 0
                event.update(
                    anchor=scores.tolist(),
                    other=scores2.tolist(),
                    consistent=consistent,
                    wrong=wrong,
                )
        if snapshot is not None:
            old, backup, w, baseline, old_accepted, old_previous = snapshot
            bad = bad + 1 if sigma > 1.5 * baseline or "error" in event else 0
            if bad >= 2 or wrong:
                driver = old
                driver._restore_transaction(backup)
                omega = w
                accepted = last_change = old_accepted
                previous = old_previous
                epoch += 1
                consecutive = bad = 0
                snapshot = None
                event.update(action="rollback", restored=fingerprint(head))
                continue
        if tracking and wrong and sigma <= 0.25 * gap:
            if relocations or recoveries:
                status = "wrong_root_suspected"
                break
            # Re-estimate on a frozen enlarged subspace without rotating parameters.
            from _spectral import apply_columns

            basis = np.column_stack(
                (anchor, verify, y, previous if previous is not None else primary[:, 1])
            )
            yy = np.real_if_close(basis)
            e, u, r, skew = ritz(yy, apply_columns(h, x, yy), rtol=1e-7)
            candidates = compete(anchor[:, 1:2], u, np.ones(len(e), bool))
            j = candidates.selected
            event.update(
                ritz=e.tolist(), residual=r.tolist(), skew=skew, competition=asdict(candidates)
            )
            if (
                j is None
                or abs(verify[:, 1] @ u[:, j]) ** 2 < 0.9
                or abs(e[j] - conf["levels"][k]) > 0.25 * gap
            ):
                status = "identity_unresolved"
                break
            new = conf["mid"]
            if not other["history"][-1]["levels"][k - 1] < new < other["history"][-1]["levels"][k]:
                status = "prior_unresolved"
                break
            driver._restore_transaction(cold)
            relocations += 1
            recoveries += 1
            event.update(action="relocate", restored=fingerprint(head), new=new)
            omega = new
            event["fit"] = fit_prior(head, x, anchor[:, 1], action=(h, new, gap / 2))
            driver = build(new)
            snapshot = previous = None
            epoch += 1
            consecutive = accepted = last_change = 0
            continue
        if sigma <= cfg["sigma"]:
            status = "stopped_candidate" if not tracking or consistent else "identity_unresolved"
            break
        previous = y
        if arm in ("D0", "D1", "D5"):
            continue
        if arm == "D4":
            decision = decide(
                omega,
                guard,
                accepted=accepted,
                attempts=trials,
                last_change=last_change,
                consecutive=consecutive,
                identity="consistent" if consistent else "suspect",
                energy=energy,
                sigma_hi=sigma,
                radius=0.0,
                gap=gap,
            )
            event["decision"] = asdict(decision)
            if decision.omega is None:
                continue
            new = decision.omega
            snapshot = driver, driver._snapshot_transaction(), omega, sigma, accepted, previous
        else:
            new = schedule(arm, accepted, initial, energy, sigma, gap)
            if new == omega:
                continue
        # Baseline at the same parameters and the new shift, via frozen rows.
        action = data.a + (new - omega) * data.f
        denominator = action.abs().square().sum()
        if denominator <= 0:
            status = "pole"
            break
        event.update(
            action="trial", new=new, new_baseline=float((data.f.conj() @ action).real / denominator)
        )
        driver = build(new)
        omega = new
        trials += 1
        epoch += 1
        last_change = accepted
        consecutive = 0
    with (path / "events.jsonl").open("x") as fh:
        for event in records:
            fh.write(json.dumps(event, allow_nan=False) + "\n")
    torch.save(head.state_dict(), path / "model.pt")
    return dict(
        **result,
        initial=initial,
        omega=omega,
        status=status,
        seconds=charge + perf_counter() - start,
        prior_s=charge,
        trials=trials,
        relocations=relocations,
        accepted=accepted,
        attempts=len(records),
        model=digest(path / "model.pt"),
        events=digest(path / "events.jsonl"),
    )


def run(manifest, out, index):
    cfg = json.loads(manifest.read_text())
    i, j = divmod(index, len(cfg["seeds"]))
    seed = cfg["seeds"][j]
    for off in range(len(cfg["arms"])):
        arm = cfg["arms"][(j + off) % len(cfg["arms"])]
        path = out / str(index) / arm
        path.mkdir(parents=True)
        result = trial(cfg, i, seed, arm, path)
        save(path / "trained.json", dict(**result, manifest=digest(manifest)))
        print(i, seed, arm, result["status"], result["seconds"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
