"""Bounded IID training for fixed shifts, with only B deciding actual updates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from time import perf_counter

import torch
from _shifted_steps import ObservedShift, RefinedMinSR
from _st_paired import compressed, draw, monitor, paired, rows
from _st_policy import Guard, decide, schedule
from _st_prior import keys

from nqs_torch._precision.failure import NumericalSolverError, NumericalValueError
from nqs_torch.driver import ExcitedVMC
from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


class Reject(ArithmeticError):
    pass


def fingerprint(model):
    hasher = hashlib.sha256()
    for tensor in model.state_dict().values():
        hasher.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
            if torch.is_tensor(tensor)
            else repr(tensor).encode()
        )
    return hasher.hexdigest()


class ConfirmedSGD(torch.optim.SGD):
    """Stateless SGD proposals inside the driver's atomic transaction."""

    def __init__(self, h, state, obj, lr, guide, seed, config, arm):
        super().__init__(state.model.parameters(), lr=lr)
        self.h, self.vstate, self.obj = h, state, obj
        self.base = lr
        self.guide, self.seed, self.config = guide, seed, config
        self.strategy, _, self.beta, self.looks = arm
        self.event = {}
        self.epoch = 0
        self.cap: float | None = None

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or len(self.param_groups) != 1:
            raise ValueError("plain SGD only")
        group = self.param_groups[0]
        params = group["params"]
        before = [p.clone() for p in params]
        start = perf_counter()
        old = float(self.obj.initial)
        omega = self.obj.target.omega
        top = self.base
        if self.strategy == "adaptive":
            ceiling = max(self.base, 0.18 / max(abs(old), 1e-12))
            top = min(ceiling, group["lr"] * (2 if group.get("accepted") else 32))
        if self.cap is not None:
            top = min(top, self.cap)

        def set_step(lr):
            for p, b in zip(params, before, strict=True):
                p.copy_(b - lr * p.grad)

        trials = []
        for factor in (1, 0.5, 0.25):
            lr = top * factor
            set_step(lr)
            probe = rows(self.h, self.vstate, self.obj.batch, omega)
            trials.append(dict(lr=lr, loss=float(probe.z.real / probe.d), stats=probe.diagnostics))
            if not self.config.get("screen_all") and trials[-1]["loss"] < old:
                break
        choice = min(trials, key=lambda t: t["loss"])
        lr = choice["lr"]
        self.event.update(old=old, lr=lr, probes=trials, screen_s=perf_counter() - start, checks=[])
        for j in range(self.looks):
            tic = perf_counter()
            batch = draw(
                self.guide,
                self.config["B"][j],
                self.seed,
                self.epoch,
                self.event["attempt"],
                f"B{j + 1}",
            )
            set_step(0.0)
            first = rows(self.h, self.vstate, batch, omega)
            set_step(lr)
            second = rows(self.h, self.vstate, batch, omega)
            check = paired(first, second, self.beta, 2.13145 if self.looks == 1 else 2.48988)
            check["seconds"] = perf_counter() - tic
            self.event["checks"].append(check)
            if check["decision"] == "accept":
                group.update(lr=lr, accepted=True)
                return
            if check["decision"] != "unresolved":
                break
        raise Reject(self.event["checks"][-1]["decision"])


def train_mc(
    h, head, guide, seed, config, arm, omega, lr, out, deadline, *, reference=None, method="D0"
):
    """Attempt IDs are external to rollback. Each retry draws a new direction."""
    state = MultiState(
        h.space,
        model=head,
        sampling=GuidedMixture(mode="importance", guide=guide),
        n_samples=arm[1],
        seed=seed,
        memory=None,
    )
    obj = ObservedShift(ShiftedTarget(omega))
    opt = ConfirmedSGD(h, state, obj, lr, guide, seed, config, arm)
    driver = ExcitedVMC(
        h, state=state, objective=obj, optimizer=opt, preconditioner=RefinedMinSR(config["ridge"])
    )
    same = passing = attempt = 0
    status = "budget_exhausted"
    moving = reference is not None and reference.dynamic
    progress = last = shifts = bad = conflicts = 0
    initial = omega
    cold = driver._snapshot_transaction()
    recovered = 0
    checkpoint = None

    def reset(w, base):
        opt.base = base
        opt.cap = None
        opt.param_groups[0].update(lr=base, accepted=False)
        opt.epoch += 1
        opt.obj = ObservedShift(ShiftedTarget(w))
        driver.objective = opt.obj
        driver.preconditioner = RefinedMinSR(config["ridge"])

    with (out / "events.jsonl").open("x") as file:
        for attempt in range(1, config["attempts"] + 1):
            start = perf_counter()
            if start >= deadline:
                attempt -= 1
                break
            count = arm[1] if same < 3 else max(arm[1], config["T_retry"])
            event: dict = dict(
                attempt=attempt,
                epoch=opt.epoch,
                omega=omega,
                T=count,
                before=fingerprint(head),
                seed=seed,
            )
            opt.event = event
            train = draw(guide, count, seed, opt.epoch, attempt, "T")
            batch, _ = compressed(train)
            state.n_samples = count
            state.set_fixed_batch(batch)
            event.update(centers=len(batch.configurations), sampling_s=perf_counter() - start)
            try:
                result = driver.step(monitor_update=True)
                event.update(result=asdict(result), decision="accept")
                same = 0
                opt.cap = None
            except (Reject, NumericalSolverError, NumericalValueError) as exc:
                if fingerprint(head) != event["before"]:
                    raise RuntimeError("failed atomic rollback") from exc
                same += 1
                decision = (
                    str(exc)
                    if isinstance(exc, Reject)
                    else "solver_failure"
                    if isinstance(exc, NumericalSolverError)
                    else "invalid_measure"
                )
                event.update(decision=decision, exception=str(exc))
                if decision == "rise":
                    opt.cap = event["lr"] * 0.5
            event.update(after=fingerprint(head), accepted=driver.iteration)
            if (not same and driver.iteration % 5 == 0) or (same and event["decision"] != "rise"):
                tic = perf_counter()
                v = draw(guide, config["V"], seed, opt.epoch, attempt, "V")
                try:
                    measured = rows(h, state, v, omega)
                    evidence = monitor(measured, omega, None if reference is None else reference(v))
                    event["V"] = evidence
                    good = (
                        evidence["healthy"]
                        and evidence["sigma"] + evidence["sigma_radius"] <= config["stop_sigma"]
                    )
                    stable = (
                        reference is None
                        or not reference.trusted
                        or evidence["overlap"] - evidence["overlap_radius"] >= 0.90
                    )
                    passing = passing + 1 if good and stable else 0
                    conflicts = (
                        conflicts + 1
                        if good
                        and not stable
                        and evidence["overlap"] + evidence["overlap_radius"] < 0.10
                        else 0
                    )
                    if conflicts and reference is not None:
                        other = torch.tensor(
                            [reference.second.get(key, 0.0) for key in keys(v.configurations)],
                            dtype=torch.float64,
                        ) * torch.exp(-0.5 * v.log_measure)
                        proof = monitor(measured, omega, other)
                        event["recheck"] = proof
                        separated = all(
                            abs(evidence["energy"] - e)
                            > 4 * (evidence["sigma"] + evidence["sigma_radius"] + s)
                            + evidence["energy_radius"]
                            for _, e, s in reference.checks
                        )
                        if not separated or proof["overlap"] + proof["overlap_radius"] >= 0.10:
                            conflicts = 0
                    if (
                        reference is not None
                        and conflicts >= 2
                        and checkpoint is None
                        and not recovered
                    ):
                        # Independently bracket with both deeper projections before a single cold restart.
                        left = max(a for a, _, _ in reference.checks)
                        right = min(e - 2 * s for _, e, s in reference.checks)
                        if right - left > max(0.1 * reference.gap, 1e-8):
                            torch.save(head.state_dict(), out / "wrong.pt")
                            driver._restore_transaction(cold)
                            omega = 0.5 * (left + right)
                            reset(omega, 0.09 * (right - left))
                            recovered = 1
                            last = progress = conflicts = passing = same = 0
                            event.update(
                                action="cold_relocation",
                                bracket=[left, right],
                                restored=fingerprint(head),
                            )
                            measured = None
                    if method in ("D2", "D3") and not same and passing < 2 and evidence["healthy"]:
                        proposed = schedule(
                            method,
                            driver.iteration,
                            initial,
                            evidence["energy"],
                            evidence["sigma"],
                            lr / 0.09,
                        )
                        if abs(proposed - omega) > 1e-10:
                            event["shift"] = dict(action="unprotected", omega=proposed)
                            omega = proposed
                            reset(omega, lr)
                            shifts += 1
                            passing = 0
                    if (
                        moving
                        and reference is not None
                        and measured is not None
                        and passing < 2
                        and (not same or checkpoint is not None)
                    ):
                        radius = evidence["energy_radius"]
                        sigma = evidence["sigma"] + evidence["sigma_radius"]
                        gap = reference.gap
                        valid = (
                            not same
                            and reference.trusted
                            and stable
                            and sigma <= 0.25 * gap
                            and radius <= 0.05 * gap
                            and evidence["healthy"]
                        )
                        progress = progress + 1 if valid else 0
                        if checkpoint is not None:
                            snap, old, base, bound, old_cap = checkpoint
                            bad = (
                                bad + 1
                                if evidence["healthy"]
                                and sigma - 2 * evidence["sigma_radius"] > 1.5 * bound
                                else 0
                            )
                            if bad >= 2 or conflicts >= 2:
                                driver._restore_transaction(snap)
                                opt.epoch += 1
                                opt.cap = old_cap
                                opt.base = base
                                omega = old
                                opt.obj = ObservedShift(ShiftedTarget(old))
                                driver.objective = opt.obj
                                driver.preconditioner = RefinedMinSR(config["ridge"])
                                event.update(action="rollback", restored=fingerprint(head))
                                last = driver.iteration
                                bad = conflicts = progress = passing = 0
                                checkpoint = None
                        guard = Guard(
                            reference.guard.below_upper,
                            reference.guard.target_lower,
                            max(reference.guard.pad, 2 * radius),
                        )
                        decision = decide(
                            omega,
                            guard,
                            accepted=driver.iteration,
                            attempts=shifts,
                            last_change=last,
                            consecutive=progress,
                            identity="consistent" if valid else "suspect",
                            energy=evidence["energy"],
                            sigma_hi=sigma,
                            radius=radius,
                            gap=gap,
                            healthy=evidence["healthy"],
                        )
                        event["shift"] = asdict(decision)
                        if decision.omega is not None:
                            torch.save(
                                dict(
                                    model=head.state_dict(),
                                    optimizer=opt.state_dict(),
                                    iteration=driver.iteration,
                                    attempt=attempt,
                                    omega=omega,
                                    epoch=opt.epoch,
                                    base=opt.base,
                                    cap=opt.cap,
                                    shifts=shifts,
                                    sampler=state.sampler_rng.get_state(),
                                    estimator=state.estimator_rng.get_state(),
                                    rng=torch.get_rng_state(),
                                ),
                                out / f"epoch-{opt.epoch}.pt",
                            )
                            checkpoint = (
                                driver._snapshot_transaction(),
                                omega,
                                opt.base,
                                sigma,
                                opt.cap,
                            )
                            action = measured.a + (decision.omega - omega) * measured.f
                            event["new_baseline"] = float(
                                (measured.f.conj() @ action).real / action.abs().square().sum()
                            )
                            omega = decision.omega
                            reset(omega, 0.18 * abs(reference.estimate - omega))
                            last = driver.iteration
                            progress = passing = bad = 0
                            shifts += 1
                except (NumericalValueError, ArithmeticError) as exc:
                    event["invalid_V"] = str(exc)
                    passing = progress = conflicts = 0
                event["monitor_s"] = perf_counter() - tic
            event["seconds"] = perf_counter() - start
            file.write(json.dumps(event, allow_nan=False) + "\n")
            file.flush()
            if passing >= 2:
                status = "stopped_candidate"
                break
            if conflicts >= 2:
                status = "wrong_root_suspected"
                break
            if same >= 6:
                status = event["decision"]
                break
    if config.get("persist"):
        from nqs_torch.checkpoint import save_checkpoint

        identity = hashlib.sha256(
            json.dumps([config, seed, method, guide.fingerprint(), omega], sort_keys=True).encode()
        ).hexdigest()
        save_checkpoint(driver, out / "last.chk", fingerprint=identity)
        with (out / "controller.json").open("x") as file:
            json.dump(
                dict(
                    identity=identity,
                    attempt=attempt,
                    epoch=opt.epoch,
                    base=opt.base,
                    cap=opt.cap,
                    same=same,
                    passing=passing,
                    last=last,
                    progress=progress,
                    conflicts=conflicts,
                    bad=bad,
                    shifts=shifts,
                    recovered=recovered,
                    omega=omega,
                    seed=seed,
                ),
                file,
            )
    return dict(
        status=status,
        recovered=recovered,
        accepted=driver.iteration,
        attempts=attempt,
        guide=guide.fingerprint(),
        final_omega=omega,
        shifts=shifts,
        epoch=opt.epoch,
    )
