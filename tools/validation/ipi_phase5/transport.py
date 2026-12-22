"""Single-column, transactional signed inverse iteration. No coupled spectral oracle."""

from dataclasses import dataclass

import numpy as np
import torch

from .confirm import confirm
from .path import Panel
from .step import direction, distance, measure, normed, retract, sync


@dataclass(frozen=True)
class Settings:
    controller: str = "C1"
    draws: int = 0
    proposal: str = "factor"
    limit: float = 0.004
    batches: int = 8
    inner: int = 10
    attempts: int = 64
    max_step: float = 0.5
    min_step: float = 1 / 512
    initial: float = 0.125
    exact_cut: float = 1e-5
    mc_cut: float = 0.001


class Transport:
    """No mutable optimizer or sampler state. Streams are keyed by irreversible trial IDs."""

    def __init__(self, path, net, settings, seed, log, check):
        self.path, self.net, self.cfg = path, net, settings
        self.seed, self.log, self.check = seed, log, check
        self.device = net.parameters_flat().device
        self.full = None
        self.serial = 0
        self.attempt = 0
        self.cost = dict(hq=0, hj=0, edges=0, panel_rows=0, jac_rows=0, raw_edges=0)

    def panel(self, tau, role, draws=None):
        self.check()
        if not self.cfg.draws:
            if self.full is None:
                self.full = Panel.exact(self.path, self.device)
            if getattr(self.full, "tau", None) != tau:
                self.full.connect(tau)
                self.full.tau = tau
            return self.full
        key = [self.seed, self.attempt, self.serial]
        self.serial += 1
        n = draws or self.cfg.draws
        ids, weights = self.path.draw(n, np.random.default_rng(key), self.cfg.proposal)
        p = Panel(self.path, ids, weights, self.device).connect(tau)
        self.log("draw", role=role, key=key, tau=tau, **p.stats)
        return p

    def charge(self, panel, hq=1, hj=0):
        self.cost["hq"] += hq
        self.cost["hj"] += hj
        self.cost["edges"] += (hq + hj) * panel.stats["edges"]
        self.cost["raw_edges"] += panel.stats["edges"]
        self.cost["panel_rows"] += len(panel.union)
        self.cost["jac_rows"] += int(hj > 0) * len(panel.union)

    def assess(self, p, panel):
        self.net.install(p)
        self.charge(panel)
        return measure(self.net, panel)

    def screen(self, p, start, end, predict=False, reference=None):
        cfg = self.cfg
        panel = self.panel(start if predict else end, "A")
        other = None
        if predict:
            # Independent operator object, identical integration measure.
            from copy import copy

            other = copy(panel)
            other.stats = panel.stats.copy()
            other.connect(end)
            other.delta = end - start
            self.charge(other)
        self.net.install(p)
        step = direction(
            self.net,
            panel,
            mc=bool(cfg.draws),
            predict=other,
            cutoff=cfg.mc_cut if cfg.draws else cfg.exact_cut,
        )
        self.charge(panel, hj=step.info["hj"])
        self.log("predict" if predict else "correct", tau=end, **step.info)
        if step.info["move"] < 1e-12:
            return None
        alpha = min(
            end - start if predict else 1.0,
            (0.25 if cfg.controller == "C0" else 0.15) / step.info["move"],
        )
        b = self.panel(end, "B")
        q, _, _, before = self.assess(p, b)
        for index in range(15 if cfg.controller == "C0" else 8):
            self.check()
            tic = sync(p)
            z, _, e, direct = self.assess(p + alpha * step.direct, b)
            direct_time = sync(p) - tic
            if cfg.controller == "C0":
                candidate = p + alpha * step.direct
                stats = dict(ratio=0.0)
                after = direct
            else:
                candidate, stats = retract(self.net, panel, step, alpha)
                z, _, e, after = self.assess(candidate, b)
            origin = q if reference is None else reference
            overlap = float((origin @ z).square())
            ok = after < before and overlap > 0.9 and stats["ratio"] <= 0.10
            self.log(
                "screen",
                tau=end,
                predict=predict,
                trial=index,
                alpha=alpha,
                before=before,
                direct=direct,
                direct_time=direct_time,
                phase=float(origin @ z),
                after=after,
                overlap=overlap,
                ok=ok,
                fit=stats,
            )
            if ok:
                return candidate, e, after
            alpha *= 0.5
        self.net.install(p)
        return None

    def confirm(self, old, p, end, e):
        mc = self.cfg.draws
        status: dict = {}
        for look in range(2 if mc else 1):

            def checks(look=look):
                for _ in range(self.cfg.batches if mc else 1):
                    c = self.panel(end, "C", max(1, mc // self.cfg.batches) * (1 << look))
                    self.charge(c, 2 + self.path.witness.shape[1])
                    yield c

            tic = sync(p)
            status = confirm(self.net, old, p, e, checks(), self.cfg.limit)
            self.log("confirm", tau=end, look=look, seconds=sync(p) - tic, **status)
            if status["ok"] or status["mean"] - 3 * status["se"] > self.cfg.limit**2:
                return status
        return status

    def segment(self, old, start, end) -> tuple[torch.Tensor, dict]:
        self.log("segment", start=start, end=end)
        cfg = self.cfg
        p = old
        b = self.panel(end, "B0")
        q0, _, e, rho = self.assess(p, b)
        moved = 0
        pred = None
        if cfg.controller == "C2" and rho > cfg.limit:
            pred = self.screen(p, start, end, True)
            if pred is not None:
                p, e, rho = pred
                moved += 1
        for _ in range(6 if cfg.controller == "C0" else cfg.inner):
            if rho <= (1e-9 if cfg.controller == "C0" else cfg.limit):
                break
            trial = self.screen(p, start, end, reference=q0 if cfg.controller == "C0" else None)
            if trial is None:
                break
            p, e, rho = trial
            moved += 1
        if cfg.controller == "C0":
            return p, dict(ok=bool(moved or rho <= 1e-9), rho=rho, moved=moved, overlap=1.0)
        if rho > cfg.limit:
            return p, dict(ok=False, reason="screen", rho=rho, moved=moved)
        status = self.confirm(old, p, end, e)
        return p, dict(
            ok=status["ok"],
            rho=status["upper"] ** 0.5,
            moved=moved,
            overlap=status["overlap"],
            reason=status["reasons"],
            negative=status["panels"][0]["witness"].get("negative"),
        )

    def attempt_segment(self, old, start, end, risk) -> tuple[torch.Tensor, dict]:
        full, result = self.segment(old, start, end)
        if not result["ok"] or self.cfg.controller == "C0":
            return full, result
        if not risk and result["overlap"] >= 0.97:
            return full, result
        mid = 0.5 * (start + end)
        half, r1 = self.segment(old, start, mid)
        if not r1["ok"]:
            return half, r1
        fine, r2 = self.segment(half, mid, end)
        if not r2["ok"]:
            return fine, r2
        c = self.panel(end, "paired")

        def state(p):
            self.net.install(p)
            return normed(self.net.evaluate(c.ids)[0] * c.weight.sqrt())

        final = state(fine)
        post = float(distance(final, state(full)))
        overlap = float((final @ state(old)).square())
        self.net.install(fine)
        ok = post <= 0.01 and overlap >= 0.9
        self.log("paired", post=post, overlap=overlap, ok=ok)
        return fine, dict(
            ok=ok,
            rho=max(r1["rho"], r2["rho"]),
            moved=r1["moved"] + r2["moved"],
            overlap=overlap,
            post=post,
            half=half,
            mid=mid,
        )

    @torch.no_grad()
    def run(self, state, save):
        cfg = self.cfg
        legacy = cfg.controller == "C0"
        while (
            state["tau"] < 1
            and state["attempt"] < cfg.attempts
            and state["h"] >= (1 / 128 if legacy else cfg.min_step)
        ):
            self.check()
            self.attempt = state["attempt"]
            self.serial = 0
            start, h, p = state["tau"], state["h"], state["p"]
            end = min(1.0, start + h)
            old = state.copy()
            tic = sync(p)
            try:
                self.log("attempt", index=self.attempt, tau=start, dest=end, risk=state["risk"])
                trial, res = self.attempt_segment(p, start, end, state["risk"])
                self.check()
                accepted = res["ok"]
                half = res.pop("half", None)
                doubled = False
                if accepted:
                    streak = (
                        state["streak"] + 1
                        if res["rho"] < 0.5 * cfg.limit and res["moved"] <= 3
                        else 0
                    )
                    doubled = not legacy and streak >= 2 and h < cfg.max_step
                    state = dict(
                        p=trial,
                        tau=end,
                        h=min(2 * h, 0.125) if legacy else (2 * h if doubled else h),
                        streak=0 if doubled else streak,
                        risk=doubled,
                        attempt=self.attempt + 1,
                        last_move=end if res["moved"] else state.get("last_move", 0.0),
                    )
                else:
                    state = dict(old, h=0.5 * h, risk=True, streak=0, attempt=self.attempt + 1)
                self.net.install(state["p"])
                self.log(
                    "commit" if accepted else "rollback",
                    seconds=sync(p) - tic,
                    index=self.attempt,
                    tau=state["tau"],
                    cost=self.cost.copy(),
                    since_move=state["tau"] - state.get("last_move", 0.0),
                    **res,
                )
                save(state, trial, half, res)
            except BaseException:
                self.net.install(p)
                raise
        return state
