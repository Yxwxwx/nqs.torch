"""Bounded IID training for fixed shifts, with only B deciding actual updates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from time import perf_counter

import torch
from _shifted_steps import ObservedShift, RefinedMinSR
from _st_paired import make_guide, monitor, paired, proposal_record, rows, training_batch
from _st_paired import ordered_draw as draw
from _st_policy import Guard, decide, schedule
from _st_prior import keys

from nqs_torch._precision.failure import NumericalSolverError, NumericalValueError
from nqs_torch.driver import ExcitedVMC
from nqs_torch.memory import MemoryPolicy
from nqs_torch.objective import ShiftedTarget
from nqs_torch.sampler import GuidedMixture
from nqs_torch.vqs import MultiState


def _competitors(reference, measured, omega):
    x = keys(measured.batch.configurations.cpu())
    weight = torch.exp(-0.5 * measured.batch.log_measure)
    for col in reference.competitors:
        values = weight.new_tensor([col.get(row, 0.0) for row in x])
        yield monitor(measured, omega, values * weight)


def online_identity(reference, measured, omega, evidence):
    """An independent V draw tests the ordinal against both adjacent candidates."""
    if reference is None or not reference.trusted:
        return "weak_anchor"
    if len(reference.competitors) != 2 or len(reference.checks) != 2:
        return "missing_guard"
    if not all(a < omega < b and 0 <= s < (b - a) / 2 for a, b, s in reference.checks):
        return "edge_or_conflict"
    if not evidence["healthy"]:
        return "invalid_measure"
    bounds = reference.guard.interval()
    if bounds is None or not bounds[0] < omega < bounds[1]:
        return "edge_or_conflict"
    if evidence["overlap"] - evidence["overlap_radius"] < 0.9:
        return "weak_overlap"
    competitors = []
    for proof in _competitors(reference, measured, omega):
        if not proof["healthy"]:
            return "invalid_measure"
        competitors.append(proof["overlap"] + proof["overlap_radius"])
    evidence["competitor_upper"] = competitors
    if max(competitors) >= evidence["overlap"] - evidence["overlap_radius"]:
        return "competing_overlap"
    return "identity_supported"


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
        self.confirmations = [guide, guide]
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
        factors = (1, 0.5, 0.25)
        if self.event.get("extended_grid"):
            factors += (0.125, 0.0625)
        for factor in factors:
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
                self.confirmations[j],
                self.config["B"][j],
                self.seed,
                self.epoch,
                self.event["attempt"],
                f"B{j + 1}",
                self.vstate.device,
            )
            set_step(0.0)
            first = rows(self.h, self.vstate, batch, omega)
            set_step(lr)
            second = rows(self.h, self.vstate, batch, omega)
            check = paired(first, second, self.beta, 2.13145 if self.looks == 1 else 2.48988)
            check["draw"] = proposal_record(
                batch, self.seed, self.epoch, self.event["attempt"], f"B{j + 1}"
            )
            check["seconds"] = perf_counter() - tic
            self.event["checks"].append(check)
            if check["decision"] == "accept":
                group.update(lr=lr, accepted=True)
                return
            if check["decision"] != "unresolved":
                break
        raise Reject(self.event["checks"][-1]["decision"])


def training_memory(config):
    """Use the same serialized policy for the optimizer and independent probes."""
    value = config.get("memory")
    return MemoryPolicy(value) if isinstance(value, int) else value


def training_solver(config):
    """Keep solver and cap identical across cold starts, relocations and rollbacks."""
    from nqs_torch.optimizer import MatrixFreeSR

    kind = config.get("solver", "explicit")
    if kind == "implicit":
        return MatrixFreeSR(
            config["ridge"],
            tolerance=1e-9,
            max_steps=512,
            linearization_budget_bytes=config.get("solver_bytes", 128 << 20),
        )
    if kind != "explicit":
        raise ValueError("unknown shifted solver")
    return RefinedMinSR(config["ridge"], memory_budget_bytes=config.get("solver_bytes", 1 << 28))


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
        memory=training_memory(config),
    )
    obj = ObservedShift(ShiftedTarget(omega))
    opt = ConfirmedSGD(h, state, obj, lr, guide, seed, config, arm)
    validation = guide
    if config.get("proposals"):
        source = getattr(reference, "coefficients", None)
        opt.confirmations = [
            make_guide(h.space, config, source, stream=stream) for stream in ("B1", "B2")
        ]
        validation = make_guide(h.space, config, source, stream="V")
    driver = ExcitedVMC(
        h, state=state, objective=obj, optimizer=opt, preconditioner=training_solver(config)
    )
    same = passing = attempt = supported = 0
    status = "budget_exhausted"
    moving = reference is not None and reference.dynamic
    progress = last = shifts = bad = conflicts = 0
    initial = omega
    cold = driver._snapshot_transaction()
    recovered = 0
    checkpoint = None
    reproposed = False

    def reset(w, base):
        opt.base = base
        opt.cap = None
        opt.param_groups[0].update(lr=base, accepted=False)
        opt.epoch += 1
        opt.obj = ObservedShift(ShiftedTarget(w))
        driver.objective = opt.obj
        driver.preconditioner = training_solver(config)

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
                extended_grid=bool(config.get("retry_grid") and same >= 3),
                before=fingerprint(head),
                seed=seed,
            )
            opt.event = event
            train = draw(guide, count, seed, opt.epoch, attempt, "T", state.device)
            event["draw"] = proposal_record(train, seed, opt.epoch, attempt, "T")
            batch = training_batch(train, compress_tail=config.get("compress_tail", False))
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
            if (
                same == 6
                and not reproposed
                and config.get("repropose")
                and event["decision"] in {"rise", "unresolved"}
            ):
                # One extra direction at the same frozen parameters, with fresh T and B keys.
                reproposed = True
                event["repropose"] = True
            event.update(after=fingerprint(head), accepted=driver.iteration)
            if (not same and driver.iteration % 5 == 0) or (same and event["decision"] != "rise"):
                tic = perf_counter()
                v = draw(validation, config["V"], seed, opt.epoch, attempt, "V", state.device)
                event["V_draw"] = proposal_record(v, seed, opt.epoch, attempt, "V")
                try:
                    measured = rows(h, state, v, omega)
                    evidence = monitor(measured, omega, None if reference is None else reference(v))
                    event["V"] = evidence
                    good = (
                        evidence["healthy"]
                        and evidence["sigma"] + evidence["sigma_radius"] <= config["stop_sigma"]
                    )
                    no_trusted_conflict = (
                        reference is None
                        or not reference.trusted
                        or evidence["overlap"] - evidence["overlap_radius"] >= 0.90
                    )
                    # Numerical stopping preserves the old comparison. Identity is a separate gate.
                    event["numerical_pass"] = good
                    if good and config.get("strict_identity"):
                        event["identity_check"] = online_identity(
                            reference, measured, omega, evidence
                        )
                    supported = (
                        supported + 1 if event.get("identity_check") == "identity_supported" else 0
                    )
                    passing = passing + 1 if good and no_trusted_conflict else 0
                    conflicts = (
                        conflicts + 1
                        if good
                        and not no_trusted_conflict
                        and evidence["overlap"] + evidence["overlap_radius"] < 0.10
                        else 0
                    )
                    if conflicts and reference is not None:
                        other = torch.tensor(
                            [
                                reference.second.get(key, 0.0)
                                for key in keys(v.configurations.cpu())
                            ],
                            dtype=torch.float64,
                            device=v.configurations.device,
                        ) * torch.exp(-0.5 * v.log_measure)
                        proof = monitor(measured, omega, other)
                        event["recheck"] = proof
                        rivals = list(_competitors(reference, measured, omega))
                        lower = [r["overlap"] - r["overlap_radius"] for r in rivals if r["healthy"]]
                        event["competitor_lower"] = lower
                        separated = all(
                            abs(evidence["energy"] - e)
                            > 4 * (evidence["sigma"] + evidence["sigma_radius"] + s)
                            + evidence["energy_radius"]
                            for _, e, s in reference.checks
                        )
                        if (
                            not reference.trusted
                            or len(reference.checks) != 2
                            or len(lower) != 2
                            or max(lower) < 0.9
                            or not proof["healthy"]
                            or not separated
                            or proof["overlap"] + proof["overlap_radius"] >= 0.10
                        ):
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
                            last = progress = conflicts = passing = supported = same = 0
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
                            passing = supported = 0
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
                            and no_trusted_conflict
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
                                driver.preconditioner = training_solver(config)
                                event.update(action="rollback", restored=fingerprint(head))
                                last = driver.iteration
                                bad = conflicts = progress = passing = supported = 0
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
                            progress = passing = supported = bad = 0
                            shifts += 1
                except (NumericalValueError, ArithmeticError) as exc:
                    event["invalid_V"] = str(exc)
                    supported = passing = progress = conflicts = 0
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
            if same >= 6 and not event.get("repropose"):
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
                    reproposed=reproposed,
                    passing=passing,
                    identity_passes=supported,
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
        numerical_stop=passing >= 2,
        online_identity="identity_supported"
        if supported >= 2 and passing >= 2
        else "identity_unresolved",
        recovered=recovered,
        accepted=driver.iteration,
        attempts=attempt,
        guide=guide.fingerprint(),
        final_omega=omega,
        shifts=shifts,
        epoch=opt.epoch,
    )
