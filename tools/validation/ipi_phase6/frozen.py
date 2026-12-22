"""Offline r01 mechanism audit. Full factors, never a streaming result."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from numpy.linalg import norm

from nqs_torch.optimizer._projected_correction import signed_step

from ..ipi_repair.factors import FACTORIES
from ..ipi_repair.stochastic import Chart, Panel, Sampled, dictionary
from ..ipi_repair.tangent import Compressed, Tangent, correction, dense_step


def load(name):
    tag = {"bedt": "16", "pyra": "9", "ppp": "opt1"}[name]
    folder = Path("logs/ipi_phase5_repair/r01/mc1/balanced-93207") / f"{name}-{tag}"
    for file, digest in json.loads((folder / "seal.json").read_text()).items():
        assert sha256((folder / file).read_bytes()).hexdigest() == digest
    system = FACTORIES[name](tag)
    calc = Sampled(system, 93207, "balanced", 8192)
    f = sorted(folder.glob("point-*.npz"))[-2 if name == "ppp" else -1]
    z = np.load(f)
    frame = z["V"] if "V" in z else np.load(folder / "frame.npy")[:, : int(z["columns"])]
    state = calc.net.decode(list(z["params"]), z["signs"], z["v"])
    assert norm(state.u - z["u"]) < 1.0e-9 and norm(frame @ (frame.T @ state.v) - state.v) < 1.0e-8
    print(f, float(z["tau"]), frame.shape, flush=True)
    return calc, frame, state, float(z["tau"])


def run(name, output, nrep=16):
    calc, V, initial, start = load(name)
    system, path = calc.sys, calc.rows
    labels = np.where(norm(system.parity(V, 1), axis=0) > 0.5, 1, -1)
    calc.serial = 500000
    out = output.open("x")

    def solve(state, tau, m, iteration, arm, rep=-1, count=8192, stage="single"):
        energy, rho, a, b = system.observe(state.u, state.v, tau)
        op = Compressed(system, V, tau)
        r = a @ (b.T @ V)
        p = Tangent(system, calc.net, state, V, labels, r)
        skew = 0.0
        scale = 1.0
        if not m:
            if name == "ppp":

                def pre(z):
                    return z

                d = correction(p, op, r, energy, pre)[0]
            else:
                d = dense_step(p, op, labels, system)[0]
        else:
            cols = dictionary(p, op, r, energy, path.sector, V, m)
            if not cols:
                print(
                    json.dumps(
                        dict(
                            name=name,
                            tau=tau,
                            m=m,
                            arm=arm,
                            stage=stage,
                            it=iteration,
                            repeat=rep,
                            before=1000 * rho,
                            stop="empty_reachable_space",
                        )
                    ),
                    file=out,
                    flush=True,
                )
                return state, rho
            if arm == "exact":
                flat = np.stack([p.q, *cols]).reshape(len(cols) + 1, -1)
                hflat = np.stack([op(x) for x in [p.q, *cols]]).reshape(len(cols) + 1, -1)
                s = torch.from_numpy(flat @ flat.T)
                k = torch.from_numpy(flat @ hflat.T)
            else:
                calc.n = count
                parts, *_ = calc.pilot(state, tau)
                z = calc.sample(parts)
                panel = Panel(path, z.i * path.n + z.j, z.w, "cpu").connect(tau)
                q, j, _ = Chart(path, state, V, cols).evaluate(panel.union, True)
                f = torch.column_stack((q, j))
                left = f[panel.index].T * panel.weight
                s = left @ f[panel.index]
                k = left @ panel.action(f)
            step = signed_step(s, k, hermitian=arm == "sym", energy=energy, rtol=1.0e-6)
            skew = float(step.skew)
            # Convert the sampled horizontal target back to the original frame,
            # including the longitudinal component removed by centering.
            base = float(step.base[0])
            scale = 1 + float(step.displacement[0]) / base
            d = sum(w * x for w, x in zip(step.displacement[1:].numpy() / base, cols, strict=True))
        alpha = min(1.0, 0.15 / max(norm(d), 1.0e-30))
        q0 = p.q
        raw = q0 + d
        target = (1 + alpha * (scale - 1)) * q0 + alpha * d
        target /= norm(target)
        fit = calc.net.fit(state, target, V, labels)
        final = system.observe(fit.u, fit.v, tau)[1]

        def physical(x):
            return system.observe(x / norm(x), V, tau)[1] * 1.0e3

        g = p.project(r)
        miss = p.project(r + op(d) - energy * d)
        record = dict(
            name=name,
            tau=tau,
            start=start,
            m=m,
            arm=arm,
            it=iteration,
            stage=stage,
            repeat=rep,
            n=count if rep >= 0 else None,
            before=1000 * rho,
            energy=energy,
            skew=skew,
            step=float(norm(d)),
            longitudinal=float(scale - 1),
            outer_defect=norm(miss) / max(norm(g), 1.0e-30),
            raw=physical(raw),
            capped=physical(target),
            realized=1000 * final,
            fit=norm(target - fit.coeff(V)) / max(1.0e-14, norm(target - q0)),
            threshold=1000 * system.tolerance,
        )
        print(json.dumps(record, allow_nan=False), file=out, flush=True)
        return fit, final

    end = 1.0 if name == "ppp" else start + 1 / 256
    times = [end]
    if name == "pyra":
        times.extend([start + 1 / 512, start + 1 / 1024, 0.34])
    for tau in times:
        choice = None
        for m in (0, 12, 24, 48, 96):
            y, rho = solve(initial, tau, m, 0, "exact")
            print(name, tau, m, rho * 1000, flush=True)
            if m and choice is None and rho <= system.tolerance:
                choice = m
        width = choice or 96
        if tau == end:
            for n in (2048, 8192, 32768):
                for rep in range(nrep):
                    serial = calc.serial
                    for arm in ("raw", "sym"):
                        calc.serial = serial
                        solve(initial, tau, width, 0, arm, rep, n)
        for m in dict.fromkeys((0, 12, width)):
            for arm in ("exact", "raw", "sym") if m else ("exact",):
                for rep in [-1] if arm == "exact" else [0, 1]:
                    y = initial
                    for it in range(12):
                        y, rho = solve(y, tau, m, it, arm, rep, stage="iter")
                        if rho < 0.25 * system.tolerance or not np.isfinite(rho):
                            break
    if name == "pyra":
        for m in (0, 12, 48):
            y = initial
            for t in (start + 1 / 512, end):
                for it in range(12):
                    y, rho = solve(y, t, m, it, "exact", stage="halves")
                    if rho < 0.25 * system.tolerance or not np.isfinite(rho):
                        break
    out.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("system")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.system, args.output)
