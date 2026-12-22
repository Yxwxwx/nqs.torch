"""Independent segment guards for the original dimer and avoided-crossing charts."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.linalg import norm

from ..ipi_phase4 import dimer, pyrazine
from ..ipi_phase4.common import Record, digest, measure, reference, solve


def bedt(rec, seed, sign, cut, cap):
    cfg = dimer.CFG
    dims = (24, 24)
    params = np.array([reference("bedt").MODES[m] for m in "39"]).T
    model = dimer.Anchored(dims, 10, seed, [0, 0], 0.37)
    p = model.theta.detach().numpy().copy()
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, sign + 1, 0]).spawn(4)
    ]

    def sample(index: int, end: float, hop: float) -> dimer.Panel:
        ids, weight = dimer.draw(dims, cut, 64, streams[index])
        return dimer.Panel(dims, params, sign, end, hop, ids, weight)

    tau, delta = 0.0, 1 / cfg["segments"]
    rec.snapshot(tau=0.0, hop=0.37, parameters=p)
    calls = hj = 0
    for attempt in range(64):
        if tau >= 1 or delta < 1 / 512 or perf_counter() - rec.start >= cap:
            break
        end = min(1.0, tau + delta)
        hop = 0.37 - 0.07 * end
        old = p.copy()

        for i in range(cfg["inner"]):
            fit, trial, hold = [sample(j, end, hop) for j in range(3)]
            t, b, r = fit.state(model, p, True)
            q, base = trial.state(model, p)
            v, pre = hold.state(model, p)
            if max(base, pre, norm(r)) < 1e-10:
                calls += 3
                hj += 1
                break
            step, info = solve(t, b, r, 1e-6, False)
            alpha = min(1.0, 0.4 / max(info["displacement"], 1e-15))
            tests = []
            for _ in range(cfg["backtracks"]):
                y, rho = trial.state(model, p + alpha * step)
                tests.append((alpha, rho, (q @ y) ** 2))
                if rho < base and (q @ y) ** 2 >= 0.9:
                    break
                alpha /= 2
            else:
                alpha = 0.0
            z, after = hold.state(model, p + alpha * step)
            ok = bool(alpha and after < pre and (z @ v) ** 2 >= 0.90)
            calls += fit.calls + trial.calls + hold.calls
            hj += 1
            rec.log(
                event="micro",
                attempt=attempt,
                i=i,
                pre=pre,
                post=after,
                accepted=ok,
                alpha=alpha,
                tests=tests,
                panels=[a.ids for a in (fit, trial, hold)],
                **info,
            )
            if not ok:
                break
            p = p + alpha * step
        # Fresh confirmation after adaptation. Never recycle hold for this decision.
        c = sample(3, end, hop)
        x, before = c.state(model, old)
        y, rho = c.state(model, p)
        calls += c.calls
        overlap = (x @ y) ** 2
        commit = bool(
            rho <= 5e-5
            and overlap >= 0.9
            and calls <= cfg["max_action_panels"]
            and perf_counter() - rec.start < cap
        )
        rec.log(
            event="segment",
            attempt=attempt,
            start=tau,
            end=end,
            accepted=commit,
            previous=before,
            rho=rho,
            overlap=overlap,
            ids=c.ids,
            proposed=p.copy(),
        )
        if commit:
            tau = end
            delta = min(1 / cfg["segments"], 2 * delta)
            rec.snapshot(tau=tau, hop=hop, parameters=p)
        else:
            p = old
            delta *= 0.5
        if calls >= cfg["max_action_panels"]:
            break
    rec.finish(
        tau,
        sign=sign,
        start=0,
        t0=0.37,
        mode="39",
        cut=cut,
        tail=64,
        h_actions=calls,
        hj_actions=hj,
    )


def pyra(rec, seed, k, cap):
    cfg = pyrazine.CFG
    ref = reference("pyra4")
    n, h, v = ref.operators(cfg["cut"])
    core, p, evaluate = pyrazine.coordinates(n, h, k, seed, "sketch")
    q = np.zeros(len(n))
    q[core] = evaluate(p)[0]
    rec.snapshot(q=q, tau=0.0, parameters=p)
    tau, delta = 0.0, 1 / 12
    converged = False
    for attempt in range(cfg["max_attempts"]):
        if perf_counter() - rec.start >= cap or delta < 1e-7:
            break
        end = min(1.0, tau + delta)
        H = h + end * v
        shift = q @ (H @ q)
        W = ref.embed(H, core, shift, cfg["layers"])
        a, c = [
            np.random.default_rng(key)
            for key in np.random.SeedSequence([seed, 4178, attempt]).spawn(2)
        ]
        L, F, stats = pyrazine.integrate(H, W, core, shift, a, 0)
        geometry = pyrazine.Geometry(evaluate, L, F)
        steps = []
        trial = pyrazine.correct(p.copy(), geometry, True, steps)
        x, _, e, r = geometry(trial)
        index, margin = pyrazine.inertia(x, F, e)
        # Same embedding, independent projected integration. Full action is available.
        U, G, control = pyrazine.integrate(H, W, core, shift, c, 0)
        z, _, en, res = pyrazine.state(trial, evaluate, U, G)
        nneg, gap = pyrazine.inertia(z, G, en)
        psi = W @ evaluate(trial)[0]
        psi /= norm(psi)
        current = measure(psi, H @ psi)
        overlap = (q @ psi) ** 2
        ok = bool(
            index == k == nneg
            and min(margin, gap) > 1e-12
            and norm(r) < 1e-8
            and overlap >= 0.75
            and current["rho_meV"] <= 0.1
            and perf_counter() - rec.start < cap
        )
        rec.log(
            attempt=attempt,
            tau=tau,
            end=end,
            accepted=ok,
            shift=shift,
            overlap=overlap,
            proposed=trial,
            steps=steps,
            current=current,
            inertia=index,
            margin=margin,
            confirm_inertia=nneg,
            confirm_margin=gap,
            confirm_projected=norm(res),
            frozen_measure=control,
            **stats,
        )
        if ok:
            tau, p, q = end, trial, psi
            rec.snapshot(q=q, tau=tau, parameters=p)
            delta = min(1 / 12, delta * 2)
            converged = tau == 1 and abs(shift - e) < 1e-9
        else:
            delta *= 0.5
        if converged or (not ok and tau == 1):
            break
    rec.finish(
        tau,
        converged=converged,
        k=k,
        propagation_matmuls=(cfg["layers"] - 1) * len(rec.events),
        full_actions=2 * len(rec.events),
        projected_panels=2 * len(rec.events),
    )


def execute(matrix, out, ids, formal=False):
    with matrix.open() as f:
        rows = {row["id"]: row for row in csv.DictReader(f)}
    for idx in ids:
        row = rows[idx]
        if row["system"] not in ("bedt", "pyra") or (row["split"] == "formal") != formal:
            raise ValueError(idx)
        seed = int(row["seed"])
        target = row["target"]
        folder = out / idx
        if row["system"] == "pyra" and not formal:
            pyrazine.train(folder, seed, row["controller"], int(target))
        else:
            rec = Record(folder, row["system"], seed, row["controller"], target)
            rec.meta.update(row=row, phase5=digest(Path(__file__)))
            cap = int(row["state_cap_s"])
            if row["system"] == "pyra":
                pyra(rec, seed, int(target), cap)
            else:
                bedt(
                    rec,
                    seed,
                    1 if target == "gs" else -1,
                    12 if row["integration"] == "91+64" else 21,
                    cap,
                )
        print(idx, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    execute(args.matrix, args.out, args.ids)
