"""Bounded shift-and-invert transport. Training never receives target spectral data."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil, cos, isfinite, pi
from time import perf_counter

import torch

from nqs_torch._precision.failure import NumericalFailure, before_collective, coordination_scope
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.gradient._amplitude import RealParameterLayout, call_functional
from nqs_torch.objective import BlockIPI
from nqs_torch.sampler import StratifiedMeasure

from ._ipi_path import stream_key
from ._ipi_trial import PhysicalPanel, RejectedStep, Trial


@dataclass(frozen=True)
class IPIPolicy:
    """A fixed transport grid, with optional controlled interval refinement."""

    segments: int = 4
    controlled: bool = True
    cosine: bool = False
    predict_shift: bool = False
    refit: bool = False
    groups: tuple[int, ...] = ()
    acceptance: str = field(default="legacy", repr=False)
    start: str = field(default="anchor", repr=False)

    @property
    def version(self):
        return 3 if self.acceptance == "paired" else 2

    def __post_init__(self):
        if self.acceptance not in ("legacy", "paired") or self.start not in ("anchor", "predictor"):
            raise ValueError("unknown IPI policy")
        if self.acceptance == "paired" and (not self.controlled or self.refit or self.cosine):
            raise ValueError("paired acceptance requires adaptive controlled steps")
        if self.version == 2 and self.start != "anchor":
            raise ValueError("prediction requires paired acceptance")
        if not isinstance(self.segments, int) or self.segments < 1:
            raise ValueError("positive integer segment count required")
        if any(not isinstance(n, int) or n < 1 for n in self.groups):
            raise ValueError("empty IPI group")

    @property
    def segment_steps(self):
        return max(8, ceil(128 / self.segments)) if self.controlled else 32

    def rate(self, i):
        if not self.cosine:
            return 1.0
        t = min(1.0, i / (self.segment_steps - 1))
        return 0.1 + 0.9 * cos(0.5 * pi * t) ** 2


@dataclass(frozen=True)
class IPIResult:
    """Final committed state. A candidate has passed empirical checks only."""

    status: str
    reason: str
    roots: tuple[int, ...]
    coordinate: float
    attempts: int
    accepted: int
    elapsed: float
    estimates: dict
    rotation: torch.Tensor | None
    model: torch.nn.Module
    costs: dict


def _bind(driver, path, target, policy):
    state = driver.state
    sampler = state.sampling
    model = state.model
    if driver.H is not path.final or state.space is not path.space:
        raise ValueError("the endpoint operator and state must belong to the requested path")
    if not isinstance(sampler, StratifiedMeasure) or sampler.n_samples != state.n_samples:
        raise TypeError("transport requires a global StratifiedMeasure panel")
    if state._fixed_measure_batch is not None or state._fixed_tuple_batch is not None:
        raise ValueError("transport draws independent panels")
    if not isinstance(driver.objective, BlockIPI) or driver.max_retries or not driver.atomic_step:
        raise TypeError("transport needs atomic BlockIPI with no step retries")
    driver._validate_pair()
    if any(group["lr"] != 1 for group in driver.optimizer.param_groups):
        raise ValueError("set the SGD learning rate to one, transport applies the multiplier once")
    if model.n_states != len(target.roots) or (policy.predict_shift and model.n_states != 1):
        raise ValueError("wrong target count or non-scalar predictor")
    core = torch.tensor(target.anchors, dtype=torch.long)
    if tuple(sorted(path.space.index.rank(core).tolist())) != sampler.core:
        raise ValueError("sampling and target shells differ")
    net = getattr(model, "module", model)
    if getattr(net, "transport_identity", None) != (path.fingerprint, target, state.seed):
        raise ValueError("model, target and path identities differ")
    if policy.groups:
        if sum(policy.groups) != model.n_states:
            raise ValueError("group sizes must cover all states")
        for cut in torch.tensor(policy.groups).cumsum(0).tolist()[:-1]:
            i = target.roots[cut] - net.lower
            if net.slopes[i] - net.slopes[i - 1] <= 1e-8:
                raise ValueError("anchor_unresolved: cannot split a degenerate slope")
    layout = RealParameterLayout(model)
    if not layout.parameters or any(p.dtype != torch.float64 for p in layout.parameters):
        raise TypeError("transport requires real FP64 parameters")
    config = (
        policy.version,
        policy,
        path.fingerprint,
        target,
        net.support_identity,
        net.floor,
        state.seed,
        sampler.checkpoint_metadata(),
        layout.names,
        layout.shapes,
        driver.preconditioner,
        driver.objective.shift,
    )
    if policy.version == 3:
        config += (
            policy.start,
            policy.acceptance,
            driver.preconditioner.checkpoint_metadata(),
            state.parallel.size,
        )
    return sha256(repr(config).encode()).hexdigest(), layout


def _statistics(values):
    data = torch.stack(values)
    return data.mean(0), data.std(dim=0) / len(data) ** 0.5


def _screen(frames, keeps, crosses, *, observable=True):
    """Empirical screen only. An unobserved known bridge must not certify a phase."""
    if len(frames) != 8 or len(keeps) != 8 or len(crosses) != 8:
        raise ValueError("a complete screen needs eight independent panels")
    energies, err = _statistics([x.energies for x in frames])
    residuals, rerr = _statistics([x.residuals for x in frames])
    peak, sem = _statistics([x.residuals.max() for x in frames])
    overlap, uncertainty = _statistics(crosses)
    _, action_error = _statistics([x.coherence for x in frames])
    flags = []
    if min(keeps) < 0.5:
        flags.append("branch_unresolved")
    if (
        not observable
        or any(x.node_residual > 1e-3 for x in frames)
        or 2 * uncertainty.norm() >= overlap.norm()
    ):
        flags.append("phase_unresolved")
    if peak + 2 * sem > 1e-3 or (2 * err > 8e-4).any():
        flags.append("residual_unresolved")
    return dict(
        energies=energies.tolist(),
        errors=err.tolist(),
        residuals=residuals.tolist(),
        residual_errors=rerr.tolist(),
        maximum_upper=float(peak + 2 * sem),
        retained=min(keeps),
        cross_norm=float(overlap.norm()),
        cross_error=float(uncertainty.norm()),
        action_error=float(action_error.norm()),
        singular=frames[-1].singular.tolist(),
        nodes=sum(x.nodes for x in frames),
        max_node_residual=max(x.node_residual for x in frames),
        max_rare_mass=max(x.rare_mass for x in frames),
        flags=flags,
    )


def _new_progress(policy, budget) -> dict:
    return dict(
        budget=budget,
        elapsed=0.0,
        attempts=0,
        accepted=0,
        confirmed=0,
        insertions=0,
        grid=[j / policy.segments for j in range(1, policy.segments + 1)],
        previous=0.0,
        coordinate=0.0,
        segment=None,
        streams={},
        reason="running",
        reports=0,
        diagnostics={},
        rotation=None,
        consecutive=0,
        monitor_bound=0.1,
        step_bound=0.1,
        save_bound=0.1,
        shadow=0.0,
        costs=dict(
            edges=0,
            kets=0,
            centers=0,
            h_actions=0,
            hj_rows=0,
            forward_rows=0,
            rejected=0,
            discarded=0,
            peak_bytes=0,
            monitor=0.0,
            saving=0.0,
            stages={},
        ),
    )


class _Transport:
    def __init__(self, driver, path, target, policy, checkpoint, budget, resume, callback, initial):
        self.start = perf_counter()
        self.driver, self.state = driver, driver.state
        self.path, self.target, self.policy = path, target, policy
        self.checkpoint, self.callback = checkpoint, callback
        self.device, self.parallel = self.state.device, self.state.parallel
        self.model = self.state.model
        self.base = driver.objective
        config, self.layout = before_collective(_bind, driver, path, target, policy)
        self.identity = sha256(repr((config, budget)).encode()).hexdigest()
        mismatch = self.parallel.broadcast_object(self.identity) != self.identity
        if self.parallel.max_(torch.tensor(int(mismatch), device=self.device)):
            raise ValueError("different transport identities across ranks")
        self.offset = initial
        if resume:
            if checkpoint is None:
                raise ValueError("resume requires a checkpoint")
            load_checkpoint(driver, checkpoint, fingerprint=self.identity)
            self.p = driver._ipi_progress
            if self.p is None or self.p["budget"] != budget:
                raise ValueError("incompatible transport budget")
            self.offset += self.p["elapsed"]
            for obj in (self.p, self.p["segment"]):
                if obj is not None:
                    for k, v in obj.items():
                        if isinstance(v, torch.Tensor):
                            obj[k] = v.to(self.device)
        else:
            self.p = _new_progress(policy, budget)
            if driver.iteration:
                raise ValueError("resume an existing transport from its checkpoint")
        self.costs = self.p["costs"]
        self.h = None

    def time(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        value = self.offset + perf_counter() - self.start
        if self.parallel.size > 1:
            return float(
                self.parallel.max_(torch.tensor(value, dtype=torch.float64, device=self.device))
            )
        return value

    def emit(self, event, **record):
        if self.callback is not None:
            before_collective(
                self.callback,
                dict(
                    event=event,
                    elapsed=self.time(),
                    coordinate=self.p["coordinate"],
                    attempt=self.p["attempts"],
                    accepted=self.p["accepted"],
                    **record,
                ),
                self.model,
            )

    def draw(self, stream):
        streams = self.p["streams"]
        i = streams.get(stream, 0)
        streams[stream] = i + 1
        key = stream_key(self.state.seed, stream, i)
        return before_collective(
            self.state.sampling.draw,
            self.path.space,
            key,
            device=self.device,
            parallel=self.parallel,
        )

    def panel(self, stream, *, joint=False):
        if self.state.memory is not None and self.state._memory_plan is None:
            self.state.plan_memory(self.h, objective=self.base, optimizer=self.driver.optimizer)
        return PhysicalPanel(
            self.h, self.state, self.draw(stream), () if joint else self.policy.groups
        )

    def account(self, panel):
        cost = panel.cost()
        calls = cost["calls"]
        self.costs["h_actions"] += calls
        self.costs["centers"] += calls * cost["centers"]
        for key in ("edges", "kets"):
            self.costs[key] += cost[key]
        self.costs["forward_rows"] += calls * cost["kets"]
        return cost

    def old(self, panel):
        segment = self.p["segment"]
        params = dict(zip(self.layout.names, self.layout.unflatten(segment["theta"]), strict=True))
        return call_functional(self.model, params, panel)

    def enter(self):
        p = self.p
        lam = p["grid"][0]
        self.h = self.path(lam)
        if p["segment"] is not None:
            return
        now = self.time()
        policy = self.policy
        end = now + p["budget"] * (0.60 / policy.segments if policy.controlled else 0.15)
        initial = self.panel("start")
        frame = initial(self.model)
        self.account(initial)
        shift = self.base.shift
        if policy.predict_shift:
            # The old state at H(next) gives the first-order prediction on a linear path.
            shift = float(frame.energies[0])
        p["segment"] = dict(
            lam=lam,
            end=end,
            tries=0,
            hits=0,
            worse=0,
            shift=shift,
            theta=self.layout.pack_parameters(),
            initial=frame.summary(),
        )
        p["confirmed"] = 0
        self.emit("segment_start", lam=lam, initial=frame.summary(), shift=shift)

    def step(self):
        p = self.p
        seg = p["segment"]
        start = self.time()
        fitting = self.draw("A")
        panel = self.panel("B")
        rate = self.policy.rate(seg["tries"])
        paired = self.policy.version == 3
        confirmation = self.panel("C") if paired else None
        trial = Trial(
            confirmation=confirmation,
            guard_rows=getattr(self.driver.preconditioner, "guard_rows", None),
            guard_seed=stream_key(self.state.seed, "guard", p["attempts"]),
            shift=seg["shift"],
            panel=panel,
            groups=self.policy.groups,
            multiplier=rate,
            refit=self.policy.refit,
        )
        self.driver.H, self.driver.objective = self.h, trial
        self.state.set_fixed_batch(fitting)
        reason = "accepted"
        stages = {}
        try:
            result = self.driver.step(monitor_update=True)
            stages = result.stage_seconds or {}
            self.costs["peak_bytes"] = max(self.costs["peak_bytes"], result.peak_gpu_bytes or 0)
        except RejectedStep as e:
            reason = str(e)
            self.costs["rejected"] += 1
            stages = (self.driver.last_failure_info or {}).get("stage_seconds", {})
        finally:
            self.driver.H, self.driver.objective = self.path.final, self.base
            self.state.set_fixed_batch(None)
        accepted = reason == "accepted"
        t = self.time()
        if self.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(self.device)
            self.costs["peak_bytes"] = max(self.costs["peak_bytes"], peak)
        if not accepted:
            stages["candidate_and_rollback"] = max(0.0, t - start - sum(stages.values()))
        for key, value in stages.items():
            self.costs["stages"][key] = self.costs["stages"].get(key, 0.0) + value
        if not accepted:
            self.costs["rollback_attempts_s"] = (
                self.costs.get("rollback_attempts_s", 0.0) + t - start
            )
        stats = trial.log["design"]
        keys = ("edges", "kets", "forward_rows", "jvp_rows")
        if self.parallel.size > 1:
            local = torch.tensor([stats[k] for k in keys], device=self.device)
            stats.update(zip(keys, self.parallel.sum_(local).tolist(), strict=True))
        for key in ("edges", "kets", "forward_rows"):
            self.costs[key] += stats[key]
        self.costs["centers"] += stats["observations"]
        if paired:
            extra = trial.log["solve"].get("guard_extra_rows", 0)
            self.costs["guard_jacobian_rows"] = self.costs.get("guard_jacobian_rows", 0) + extra
        self.costs["h_actions"] += 1
        self.costs["hj_rows"] += stats["jvp_rows"]
        p["attempts"] += 1
        seg["tries"] += 1
        if accepted:
            p["reports"] = 0
            seg["hits"] += 1
            p["accepted"] += 1
            if not paired:
                p["coordinate"] = seg["lam"]
            p["consecutive"] = 0
            before = trial.log["before"]["worst"]
            worse = trial.log["trials"][-1]["worst"] > 1.2 * before
            seg["worse"] = seg["worse"] + 1 if worse else 0
        else:
            p["consecutive"] += 1
        confirm = self.panel("C") if confirmation is None else confirmation
        current = trial.log.get("c_accepted" if accepted else "c_before")
        if current is None:
            current = confirm(self.model)
        if paired:
            # Track known connected nodes on the current frozen state. Each
            # change of parameters invalidates evidence on the preceding state.
            if accepted:
                seg.pop("bridges", None)
            if current.nodes:
                from nqs_torch.objective._ipi import _collect

                x = _collect(confirm.x, confirm.counts, confirm.parallel)
                mask = (current.x.abs().sum(1) == 0) & (current.hx.abs().sum(1) > 1e-12)
                seen = x[mask]
                seg["bridges"] = torch.unique(
                    torch.cat((seg.get("bridges", seen[:0]), seen)), dim=0
                )
        p["confirmed"] = p["confirmed"] + 1 if current.norm < 1e-5 else 0
        p["diagnostics"] = dict(current.summary(), evaluated_at=seg["lam"])
        p["rotation"] = current.rotation
        solve = trial.log["solve"]
        check_cost = self.account(panel)
        self.emit(
            "step",
            lam=seg["lam"],
            index=seg["tries"],
            eta=rate,
            shift=seg["shift"],
            outcome=reason,
            design={
                k: stats[k]
                for k in (
                    "observations",
                    "edges",
                    "kets",
                    "jvp_rows",
                    "hj_columns",
                    "exact_sum",
                    "ritz_energies",
                )
            },
            solve={k: v for k, v in solve.items() if k not in ("tangent_spectrum", "spectrum")},
            trials=trial.log["trials"],
            selection=trial.log.get("before"),
            check=check_cost,
            confirmation=current.summary(),
            c_before=trial.log["c_before"].summary() if "c_before" in trial.log else None,
            c_cost=self.account(confirm),
            seconds=self.time() - start,
            stages=stages,
            smin=float(solve["tangent_spectrum"][-1]),
            smax=float(solve["tangent_spectrum"][0]),
        )
        p["step_bound"] = max(0.85 * p["step_bound"], self.time() - start)
        return current

    def monitor(self, final=False):
        p = self.p
        start = self.time()
        frames = []
        keeps = []
        crosses = []
        for i in range(8):
            panel = self.panel("E", joint=True)
            f = panel(self.model)
            reference = self.old(panel)
            keeps.append(reference.retained(f))
            crosses.append(reference.normalized.mH @ f.normalized)
            frames.append(f)
            self.account(panel)
            if i == 0 and not final and f.residuals.max() > 0.001:
                p["reports"] = 0
                break
        if len(frames) == 8:
            p["diagnostics"] = _screen(frames, keeps, crosses)
            p["diagnostics"]["evaluated_at"] = p["segment"]["lam"]
            p["reports"] = p["reports"] + 1 if not p["diagnostics"]["flags"] else 0
            p["rotation"] = frames[-1].rotation
        dt = self.time() - start
        self.costs["monitor"] += dt
        if not self.policy.controlled:
            p["shadow"] += dt
        p["monitor_bound"] = max(p["monitor_bound"] * 0.9, dt * 8 / len(frames))
        self.emit(
            "monitor",
            panels=[f.summary() for f in frames],
            keeps=keeps,
            seconds=dt,
            reports=p["reports"],
            final=final,
            summary=p["diagnostics"] if len(frames) == 8 else None,
        )

    def advance(self):
        p = self.p
        seg = p["segment"]
        valid = True
        panel = self.panel("advance")
        first, last = self.old(panel), panel(self.model)
        self.account(panel)
        if self.policy.controlled:
            valid = p["confirmed"] >= 3 or (seg["hits"] > 0 and last.norm < first.norm)
            valid = bool(valid and seg["worse"] < 2)
        self.emit(
            "segment_end",
            lam=seg["lam"],
            valid=valid,
            initial=first.summary(),
            end=last.summary(),
            retained=first.retained(last, self.policy.groups),
        )
        if valid:
            completed = p["grid"].pop(0)
            if seg["hits"] or p["confirmed"] >= 3:
                p["previous"] = p["coordinate"] = completed
        else:
            if p["insertions"] >= 2 or seg.get("bisected"):
                p["reason"] = "transport_unresolved"
                return
            with torch.no_grad():
                for param, value in zip(
                    self.layout.parameters, self.layout.unflatten(seg["theta"]), strict=True
                ):
                    param.copy_(value)
            self.costs["discarded"] += seg["hits"]
            p["diagnostics"] = dict(first.summary(), evaluated_at=seg["lam"])
            p["rotation"] = first.rotation
            p["coordinate"] = p["previous"]
            p["grid"].insert(0, (p["previous"] + seg["lam"]) / 2)
            p["insertions"] += 1
            p["retry"] = seg["lam"]
            self.emit("bisect", failed=seg["lam"], midpoint=p["grid"][0])
        p["segment"] = None
        self.h = None

    def save(self):
        if self.checkpoint is None:
            return
        start = self.time()
        self.p["elapsed"] = start
        self.driver._ipi_progress = self.p
        save_checkpoint(self.driver, self.checkpoint, fingerprint=self.identity)
        duration = self.time() - start
        self.p["save_bound"] = max(self.p["save_bound"], duration)
        self.costs["saving"] += duration

    def fail(self):
        """Legacy mode retains all accepted individual steps."""

    def run(self, max_attempts):
        p = self.p
        first = p["attempts"]
        while p["reason"] == "running":
            if max_attempts is not None and p["attempts"] - first >= max_attempts:
                break
            now = self.time()
            reserve = 1.3 * (p["step_bound"] + p["save_bound"] + 2 * p["monitor_bound"])
            if now + reserve >= p["budget"]:
                p["reason"] = "budget_exhausted"
                break
            if self.h is None:
                self.enter()
            seg = p["segment"]
            if p.get("retry") is not None:
                seg["bisected"] = True
                if p["retry"] == seg["lam"]:
                    p.pop("retry")
            self.step()
            if seg["lam"] == 1.0:
                if p["confirmed"] >= 3:
                    # Three independent measurements can commit a stationary eigenstate.
                    p["coordinate"] = 1.0
                if p["attempts"] % 8 == 0 or p["confirmed"] == 3:
                    self.monitor()
                    if p["reports"] == 1:
                        self.monitor(final=True)
                if self.policy.controlled and p["reports"] >= 2 and p["coordinate"] == 1.0:
                    p["reason"] = "screened"
                elif not self.policy.controlled and p["confirmed"] == 3:
                    p["reason"] = "confirmed"
                elif self.policy.controlled and seg["worse"] >= 2:
                    p["reason"] = "growing_residual"
            elif (
                seg["tries"] >= self.policy.segment_steps
                or self.time() >= seg["end"]
                or p["confirmed"] == 3
                or (self.policy.controlled and seg["worse"] >= 2)
            ):
                self.advance()
                self.save()
                continue
            if p["attempts"] % 8 == 0 and p["reason"] == "running":
                self.save()
        if p["reason"] != "running" and p["segment"] is not None and self.h is not None:
            if p["segment"]["lam"] == 1.0:
                if p["reason"] != "screened":
                    self.monitor(final=True)
                if p["reports"] == 1:
                    self.monitor(final=True)
                if (
                    p["reports"] >= 2
                    and p["coordinate"] == 1.0
                    and p["reason"] != "growing_residual"
                ):
                    p["reason"] = "screened"
            self.emit("endpoint", reason=p["reason"], summary=p["diagnostics"])
        self.save()


def transport(
    driver,
    path,
    target,
    policy,
    checkpoint,
    budget,
    resume,
    max_attempts,
    callback,
    initial_seconds,
):
    if not isfinite(budget) or budget <= 0 or not 0 <= initial_seconds < budget:
        raise ValueError("positive finite budget required")
    if max_attempts is not None and (not isinstance(max_attempts, int) or max_attempts < 1):
        raise ValueError("max_attempts must be a positive integer")
    with coordination_scope(driver.state.parallel, driver.state.device):
        runner_type = _Transport
        if policy is not None and policy.version == 3:
            from ._ipi_paired import PairedTransport

            runner_type = PairedTransport
        runner = runner_type(
            driver,
            path,
            target,
            policy or IPIPolicy(),
            checkpoint,
            float(budget),
            resume,
            callback,
            float(initial_seconds),
        )
        p = runner.p
        try:
            runner.run(max_attempts)
        except (ArithmeticError, NumericalFailure) as error:
            p["reason"] = "rank_loss" if "rank" in str(error) else "numerical_failure"
            if "guard_solve_unresolved" in str(error):
                p["reason"] = "guard_solve_unresolved"
            runner.fail()
            runner.emit("failure", error=str(error))
            runner.save()
        driver._ipi_progress = None
        elapsed = runner.time()
        status = "candidate" if p["reason"] == "screened" and p["reports"] >= 2 else "unresolved"
        if p["reason"] == "running":
            status = "paused"
        return IPIResult(
            status,
            p["reason"],
            tuple(target.roots),
            p["coordinate"],
            p["attempts"],
            p["accepted"],
            elapsed,
            p["diagnostics"],
            p["rotation"],
            runner.model,
            runner.costs,
        )
