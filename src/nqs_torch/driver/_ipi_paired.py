"""Paired physical acceptance, segment transactions and pooled endpoint estimates."""

from __future__ import annotations

import torch

from nqs_torch._precision.failure import before_collective
from nqs_torch.objective._ipi import _collect

from ._ipi_path import stream_key
from ._ipi_transport import _screen, _Transport
from ._ipi_trial import physical_frame


def pool(frames):
    """Panels contain raw, unscaled amplitudes with inverse inclusion weights."""
    factor = len(frames) ** -0.5
    return physical_frame(
        torch.cat([f.x for f in frames]) * factor,
        torch.cat([f.hx for f in frames]) * factor,
        frames[0].constant,
    )


def _jackknife(values):
    a = torch.stack(values)
    return ((len(a) - 1) * ((a - a.mean(0)).square().mean(0))).sqrt()


def assess(frames, keeps, crosses, observable):
    result = _screen(frames, keeps, crosses, observable=observable)
    joint = pool(frames)
    leave = [pool(frames[:i] + frames[i + 1 :]) for i in range(len(frames))]
    se = _jackknife([f.energies for f in leave])
    peak = _jackknife([f.worst for f in leave])
    upper = float(joint.worst + 2 * peak)
    flags = result["flags"]
    if (upper > 1e-3 or (2 * se > 8e-4).any()) and "residual_unresolved" not in flags:
        flags.append("residual_unresolved")
    result.update(
        energies=joint.energies.tolist(),
        errors=se.tolist(),
        residuals=joint.residuals.tolist(),
        residual_errors=_jackknife([f.residuals for f in leave]).tolist(),
        singular=joint.singular.tolist(),
        maximum_upper=max(upper, result["maximum_upper"]),
        worst=float(joint.worst),
        worst_error=float(peak),
        observable=observable,
    )
    return result, joint.rotation


class PairedTransport(_Transport):
    """Trial parameters live only inside the active segment until a paired commit."""

    def draw(self, stream):
        p = self.p
        name = f"paired/{self.path.fingerprint}/{p['grid'][0]}/{p['attempts']}/{stream}"
        count = p["streams"].get(stream, 0)
        # Extra screens and bisect checks never change the A/B/C draw indices.
        p["streams"][stream] = count + 1
        index = 0 if stream in ("A", "B", "C") else count
        key = stream_key(self.state.seed, name, index)
        fit = getattr(self.state.sampling, "draw_fit", None)
        if stream == "A" and fit is not None:
            tic = self.time()
            batch, info = before_collective(
                fit, self.path, self.model, p["segment"], key, self.device, self.parallel
            )
            dt = self.time() - tic
            self.costs["proposal_s"] = self.costs.get("proposal_s", 0.0) + dt
            self.costs["table_edges"] = self.costs.get("table_edges", 0) + info.get(
                "table_edges", 0
            )
            self.emit("fit_panel", seconds=dt, **info)
            return batch
        return before_collective(
            self.state.sampling.draw,
            self.path.space,
            key,
            device=self.device,
            parallel=self.parallel,
        )

    def emit(self, event, **record):
        p = self.p
        seg = p["segment"]
        super().emit(
            event,
            trusted_lambda=p["coordinate"],
            trial_lambda=None if seg is None else seg["lam"],
            **record,
        )

    def enter(self):
        p = self.p
        fresh = p["segment"] is None
        p.setdefault("depth", [0] * len(p["grid"]))
        super().enter()
        if not fresh:
            return
        seg = p["segment"]
        if "committed_recent" in p:
            seg["recent"] = p["committed_recent"]
        seg.update(
            iteration=self.driver.iteration,
            saved=p["diagnostics"],
            rotation=p["rotation"],
            limit=self.policy.segment_steps,
            depth=p["depth"][0],
        )
        p["reports"] = 0
        if not p["coordinate"] and self.policy.start == "predictor":
            from ._ipi_predict import initialize

            initialize(self)

    def fail(self):
        p = self.p
        seg = p["segment"]
        if seg is None or "iteration" not in seg:
            return
        # _bind permits only momentum-free, decay-free SGD. Physical panels
        # have no persistent walkers. No RNG or accounting counter is rewound.
        with torch.no_grad():
            for param, value in zip(
                self.layout.parameters, self.layout.unflatten(seg["theta"]), strict=True
            ):
                param.copy_(value)
                param.grad = None
        self.driver.iteration = seg["iteration"]
        self.state.set_fixed_batch(None)
        self.costs["discarded"] += seg["hits"]
        p["rotation"], p["diagnostics"] = seg["rotation"], seg["saved"]
        p["reports"] = p["confirmed"] = 0
        self.emit("rollback", failed=seg["lam"], discarded=seg["hits"], depth=seg["depth"])
        p["segment"] = None
        self.h = None

    def paired_frames(self, stream, count):
        old = []
        new = []
        seen = []
        for _ in range(count):
            panel = self.panel(stream, joint=True)
            old.append(self.old(panel))
            new.append(panel(self.model))
            seen.append(_collect(panel.x, panel.counts, panel.parallel))
            self.account(panel)
        return old, new, torch.cat(seen)

    def monitor(self, final=False):
        start = self.time()
        p = self.p
        prior, frames, seen = self.paired_frames("E", 8)
        keeps = [a.retained(b) for a, b in zip(prior, frames, strict=True)]
        crosses = [a.normalized.mH @ b.normalized for a, b in zip(prior, frames, strict=True)]
        bridges = p["segment"].get("bridges")
        missing = 0
        if bridges is not None:
            covered = (bridges[:, None] == seen).all(-1).any(1)
            missing = int((~covered).sum())
        missing = int(self.parallel.max_(seen.new_tensor(missing)))
        report, rotation = assess(frames, keeps, crosses, observable=missing == 0)
        lam = p["segment"]["lam"]
        report.update(evaluated_at=lam, missing_bridges=missing)
        p["diagnostics"] = report
        p["rotation"] = rotation
        p["reports"] = p["reports"] + 1 if not report["flags"] else 0
        dt = self.time() - start
        self.costs["monitor"] += dt
        p["monitor_bound"] = max(p["monitor_bound"] * 0.9, dt)
        self.emit("monitor", lam=lam, reports=p["reports"], final=final, summary=report, seconds=dt)

    def advance(self):
        p = self.p
        seg = p["segment"]
        old, new, seen = self.paired_frames("advance", 4)
        keep = [a.retained(b) for a, b in zip(old, new, strict=True)]
        first, last = pool(old), pool(new)
        wins = sum(int(b.norm < a.norm) for a, b in zip(old, new, strict=True))
        continuous = min(keep) >= 0.5 and first.retained(last) >= 0.5
        bridges = seg.get("bridges")
        if bridges is not None and not (bridges[:, None] == seen).all(-1).any(1).all():
            continuous = False
        improved = bool(wins >= 3 and last.norm < first.norm and last.worst <= 1.2 * first.worst)
        stationary = p["confirmed"] >= 3 and all(x.norm < 1.0e-5 for x in new)
        valid = continuous and (improved if seg["hits"] else stationary)
        lam = seg["lam"]
        # Finish the panel checks before changing the trusted coordinate.
        self.monitor()
        if valid:
            p["coordinate"] = lam
            if "recent" in seg:
                p["committed_recent"] = seg["recent"]
        self.emit(
            "segment_end",
            lam=lam,
            initial=first.summary(),
            end=last.summary(),
            valid=valid,
            retained=min(keep),
            wins=wins,
            hits=seg["hits"],
            depth=seg["depth"],
        )
        if valid:
            if lam < 1:
                p["grid"].pop(0)
                p["depth"].pop(0)
                p["segment"] = None
                self.h = None
            else:
                # Start a new transaction for refinement. A failed refinement
                # can never replace the last trusted endpoint.
                seg.pop("parent_epoch", None)
                seg.update(
                    theta=self.layout.pack_parameters(),
                    hits=0,
                    tries=0,
                    iteration=self.driver.iteration,
                    refining=True,
                    limit=8,
                    saved=p["diagnostics"],
                    rotation=p["rotation"],
                )
            return
        if seg.get("refining"):
            self.fail()
            seg.pop("bridges", None)
            seg.pop("parent_epoch", None)
            if "committed_recent" in p:
                seg["recent"] = p["committed_recent"]
            else:
                seg.pop("recent", None)
            p["segment"] = seg
            seg.update(hits=0, tries=0)
            self.h = self.path.final
            return
        if continuous and wins and seg["hits"] and seg["limit"] < 4 * self.policy.segment_steps:
            seg["limit"] += self.policy.segment_steps
            self.emit("extend", lam=lam, limit=seg["limit"])
            return
        self.fail()
        if seg["depth"] >= 3:
            p["reason"] = "transport_unresolved"
            return
        midpoint = (p["coordinate"] + lam) / 2
        p["grid"].insert(0, midpoint)
        p["depth"][:1] = [seg["depth"] + 1] * 2
        p["insertions"] += 1
        self.emit("bisect", failed=lam, midpoint=midpoint)

    def run(self, max_attempts):
        p = self.p
        first = p["attempts"]
        while p["reason"] == "running":
            if max_attempts is not None and p["attempts"] - first >= max_attempts:
                break
            reserve = 1.4 * (p["step_bound"] + p["save_bound"] + 2 * p["monitor_bound"])
            if self.time() + reserve >= p["budget"]:
                self.fail()
                p["reason"] = "budget_exhausted"
                break
            if self.h is None:
                self.enter()
            seg = p["segment"]
            self.step()
            due = p["attempts"] % 8 == 0
            boundary = seg["tries"] >= seg["limit"] or p["confirmed"] >= 3
            if boundary:
                self.advance()
                if p["coordinate"] == 1 and p["reports"] and not seg["tries"]:
                    self.monitor(final=True)
                    if p["reports"] >= 2:
                        p["reason"] = "screened"
            elif due:
                self.monitor()
            if boundary or due:
                self.save()
        if p["reason"] != "running":
            self.emit("endpoint", reason=p["reason"], summary=p["diagnostics"])
        self.save()
