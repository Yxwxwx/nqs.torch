"""Single-card recovery experiments. Inputs contain no reference labels."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import _st11_recovery as r
import shifted_campaign as w
import torch
from _st11_balance import balanced
from _st11_fast import development_control

from nqs_torch.checkpoint import load_tuple_configurations
from nqs_torch.sampler import MeasureBatch, MeasureSamplerState


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("seed", type=int)
    p.add_argument("inputs", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--scheme", choices=["original", "long", "fixed", "pool"], default="long")
    p.add_argument("--source", type=Path)
    p.add_argument("--rows", type=int, default=108)
    p.add_argument("--until", type=int, default=512)
    p.add_argument("--rate", type=float, default=0.01)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--cap", type=float, default=0.12)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--warp", action="store_true")
    o = p.parse_args()
    if min(o.ridge, o.rate, o.cap) <= 0 or not 1 <= o.until <= 4000:
        p.error("invalid update limits")
    return o


def held(h, m, a, seed):
    b, stats = r.Centers(h, m, "long", 144 if a.full else 36, seed).draw(0)
    j = r.Panel(h, m, b, a.omega, threshold=a.threshold)
    op = j.draw(0, seed, "full")
    return j, op, stats


def warm_readout(h, m, a, bank):
    # Separate unlabelled measurement. The fixed mix is applied to every source
    # head in both the action and the amplitude Jacobian during continuation.
    raw = balanced(h, m, 13000000 + a.seed, bank, chains=8, sweeps=8, burn=128, device=a.device)
    assert isinstance(raw["x"], torch.Tensor) and isinstance(raw["log_u"], torch.Tensor)
    batch = MeasureBatch(raw["x"], raw["log_u"])
    values = []
    logw = -batch.log_measure
    weight = ((logw - logw.max()) * 0.5).exp()
    from nqs_torch.local_energy._one_hop import OneHop

    states, reverse = batch.configurations.unique(dim=0, return_inverse=True)
    work = dict(kets=0, edges=0)
    for rows in states.split(24):
        op = OneHop.build(h, rows, torch.ones(len(rows), device=rows.device, dtype=torch.float64))
        work["kets"] += len(op.states)
        work["edges"] += len(op.values)
        f = torch.cat([m.amplitude(chunk) for chunk in op.states.split(8192)])
        values.append(op.apply(f, a.omega))
    x, y = torch.cat(values, dim=1)[:, reverse] * weight[None, :, None]
    stats = dict(
        support=len(states),
        pilot_ess=raw["pilot_ess"],
        scales=raw["anchors"],
        weights=raw["mixture"],
        accept=raw["acceptance"],
    )
    (theta, v), z = r.frame(x, y)
    # The extra NES column represents the lower guard. Do not pick by reference overlap.
    return z @ v[:, 1:], dict(ritz=theta + a.omega, measure=stats, work=work)


def look(h, m, a, mix, step):
    panels = []
    for k in range(2):
        tic = clock()
        j, op, stats = held(h, m, a, 4200000000 + a.seed * 10000 + 2 * step + k)
        x, y = j.values(op)
        if mix is not None:
            x, y = x @ mix, y @ mix
        diag = j.diagnostics(x, y)
        panels.append(dict(diagnostics=diag, work=j.stats, measure=stats, seconds=clock() - tic))
    return panels


class Trial:
    def __init__(self, o, root):
        self.o, self.root = o, root
        a = w.options(
            [
                "--arm",
                "a2",
                "--case",
                o.case,
                "--inputs",
                str(o.inputs),
                "--root",
                str(root),
                "--seed",
                str(o.seed),
                "--rows",
                str(o.rows),
                "--device",
                "cpu" if o.cpu else "cuda",
            ]
        )
        self.a = a
        self.h, _, _ = w.inputs(a)
        guard = o.source is not None
        self.m = r.matched(self.h, a, o.source, guard=guard)
        self.initial = w.param_sha(self.m)
        self.job = os.environ["SLURM_JOB_ID"]
        files = [
            "_st11_recovery.py",
            "_st11_fast.py",
            "_st11_balance.py",
            "st11_cofactor.cu",
            "_st_direct.py",
            "_st11_sampled.py",
            "shifted_recovery.py",
            "shifted_campaign.py",
            "_st_step.py",
            "_st_pool.py",
            "shifted_full.py",
        ]
        conf = {k: str(v) if isinstance(v, Path) else v for k, v in vars(o).items() if k != "until"}
        conf.update(
            heads=self.m.n_states,
            shift=a.omega,
            initial=self.initial,
            threshold=a.threshold,
            draws=a.draws,
            pilot=a.pilot,
            integral_sha=a.integral_sha,
            sector_sha=a.sector_sha,
            orbital_order_sha=getattr(a, "orbital_order_sha", None),
            source_sha=w.sha(o.source) if o.source else None,
            code={f: w.sha(Path(__file__).with_name(f)) for f in files},
        )
        self.key = hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
        if (root / "config.json").exists():
            if json.loads((root / "config.json").read_text()) != conf:
                raise ValueError("immutable study settings changed")
        else:
            w.put(root / "config.json", conf)
        bank = load_tuple_configurations(o.source).flatten(0, 1).to(a.device) if o.source else None
        self.centers = r.Centers(self.h, self.m, o.scheme, o.rows, o.seed, initial=bank)
        self.mix = None
        self.start = 0
        self.ledger = root / "steps.jsonl"
        if (root / "sealed.json").exists():
            self.resume()
        elif self.ledger.exists() and self.ledger.stat().st_size:
            raise ValueError("unsealed ledger present")
        elif o.source:
            self.mix, metadata = warm_readout(self.h, self.m, a, bank)
            w.put(root / "transfer.json", r.plain(dict(mix=self.mix, **metadata)))

    def resume(self):
        s = json.loads((self.root / "sealed.json").read_text())
        self.start = s["step"]
        path = self.root / f"state-{self.start}.pt"
        if s["key"] != self.key or s["sha"] != w.sha(path):
            raise ValueError("bad resume key or checkpoint")
        prefix = b"".join(self.ledger.read_bytes().splitlines(keepends=True)[: self.start])
        if hashlib.sha256(prefix).hexdigest() != s["steps_sha"]:
            raise ValueError("step history corrupted")
        t = torch.load(path, map_location=self.a.device, weights_only=True)
        self.m.load_state_dict(t["model"])
        if w.param_sha(self.m) != s["parameter_sha"]:
            raise ValueError("parameter hash changed")
        self.mix = t["mix"]
        c = self.centers
        c.rng.set_state(t["rng"].cpu())
        c.pilot_rng.set_state(t["pilot_rng"].cpu())
        if t["x"] is not None:
            c.state = MeasureSamplerState(configurations=t["x"])
        c.weights, c.scales, c.ess, c.refreshes = t["pilot"]
        if len(prefix) != self.ledger.stat().st_size:
            self.ledger.rename(self.root / f"orphan-{self.job}.jsonl")
            self.ledger.write_bytes(prefix)

    def seal(self, i):
        path = self.root / f"state-{i}.pt"
        tmp = path.with_suffix(".tmp")
        c = self.centers
        torch.save(
            dict(
                model=self.m.state_dict(),
                mix=self.mix,
                x=None if c.state is None else c.state.configurations,
                rng=c.rng.get_state(),
                pilot_rng=c.pilot_rng.get_state(),
                pilot=(c.weights, c.scales, c.ess, c.refreshes),
            ),
            tmp,
        )
        tmp.replace(path)
        rec = dict(
            step=i,
            key=self.key,
            sha=w.sha(path),
            parameter_sha=w.param_sha(self.m),
            steps_sha=w.sha(self.ledger),
            job=self.job,
        )
        w.put(self.root / f"seal-{i}.json", rec)
        w.put(self.root / "sealed.json", rec)

    def update(self, i):
        o, a = self.o, self.a
        tic = clock()
        b, stats = self.centers.draw(i)
        t1 = clock()
        j = r.Panel(self.h, self.m, b, a.omega, threshold=a.threshold)
        seed = 2100000000 + a.seed * 10000 + 2 * i
        f = j.draw(a.pilot, seed, "pilot")
        t2 = clock()
        x, y = j.values(f)
        t3 = clock()
        extra = {}
        deriv = j.draw(a.draws, (1 << 31) + seed, "derivative")
        raw = r.mix_jacobian(j.jacobian(deriv), self.mix)
        if self.mix is not None:
            x, y = x @ self.mix, y @ self.mix
        t4 = clock()
        g, d, info = r.direct(x, y, raw, ridge=o.ridge)
        rate, limits = r.limited(d, o.rate, o.cap, info["poles"])
        del raw
        t5 = clock()
        meta = j.diagnostics(x, y)
        params = j.layout.parameters
        old = [p.clone() for p in params]
        layer = [v.norm() for v in j.layout.unflatten(d)]
        if i in (0, 1, 15, 127, 511) or (i + 1) % 200 == 0:
            started = clock()
            panels = look(self.h, self.m, self.a, self.mix, i)
            extra["pre_update_panels"] = panels
            extra["probe_seconds"] = clock() - started
        r.change(j.layout, old, -rate * d)
        delta = torch.stack([(p - u).norm() for p, u in zip(params, old, strict=True)])
        if not 0 < float(delta.norm()) < float("inf"):
            raise ArithmeticError("no valid parameter displacement")
        x1 = self.m.amplitude(b.configurations) * j.weights[:, None]
        if self.mix is not None:
            x1 = x1 @ self.mix
        extra["physical_motion"] = r.subspace(x, x1)
        row = r.plain(
            dict(
                step=i + 1,
                applied=True,
                job=self.job,
                work=j.stats,
                centers=stats,
                solve=info,
                limits=limits,
                direction_layers=layer,
                delta_layers=delta,
                actual=delta.norm(),
                diagnostics=meta,
                centers_seconds=t1 - tic,
                table_seconds=t2 - t1,
                forward_seconds=t3 - t2,
                factors_seconds=t4 - t3,
                solve_seconds=t5 - t4,
                pilot_seed=seed,
                extra=extra,
            )
        )
        if a.device == "cuda":
            row["peak"] = torch.cuda.max_memory_allocated()
        row["seconds"] = clock() - tic - extra.get("probe_seconds", 0.0)
        return row

    def run(self):
        if self.a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with self.ledger.open("a") as f:
            for i in range(self.start, self.o.until):
                row = self.update(i)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                step = i + 1
                if step in w.MILESTONES or step % 200 == 0 or step == self.o.until:
                    os.fsync(f.fileno())
                    self.seal(step)
                    w.put(
                        self.root / f"probe-{step}.json",
                        r.plain(look(self.h, self.m, self.a, self.mix, step)),
                    )
                    print(self.root, step, row["actual"], row["seconds"], flush=True)


@torch.no_grad()
def main():
    tic = clock()
    torch.set_default_dtype(torch.float64)
    o = options()
    root = o.root / o.case / o.name / str(o.seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("w") as lock, development_control(o.warp, False) as counters:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial = Trial(o, root)
        setup = clock() - tic
        trial.run()
        w.put(
            root / f"job-{trial.job}.json",
            dict(
                start=trial.start,
                until=o.until,
                setup=setup,
                seconds=clock() - tic,
                hardware=torch.cuda.get_device_name() if not o.cpu else "cpu",
                work=counters,
            ),
        )


if __name__ == "__main__":
    main()
