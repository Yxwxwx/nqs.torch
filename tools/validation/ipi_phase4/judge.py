"""Read-only post-seal scoring. Each physical transition uses its own arm's ground state."""

import argparse
import csv
import json
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import eigsh

from .common import SPEC, dump, measure, reference, verify


def table(path, rows):
    with path.open("x") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def compare(q, hq, E, U, k) -> dict:
    overlaps = (q @ U) ** 2
    data = measure(q, hq)
    return dict(
        **data,
        ED_eV=E[k],
        delta_meV=1000 * (data["E_eV"] - E[k]),
        F=overlaps[k],
        dominant=int(np.argmax(overlaps)),
        k=k,
    )


def bedt():
    ref = reference("bedt")

    @lru_cache(None)
    def levels(mode, hop, tau, sign):
        data = ref.basis(mode, SPEC["bedt"]["levels"])
        d, p, v = data
        h = np.diag(d - sign * hop * p) + tau * v
        e, u = ref.levels(data, hop, tau, sign, len(d))
        return h, e, u

    def score(meta, state, baseline):
        mode, sign = meta["mode"], meta["sign"]
        h0, _, _ = levels(mode, meta["t0"], 0.0, sign)
        diag = h0.diagonal()
        k = int(sum(diag < diag[meta["start"]]))
        scores = []
        for hop, tau, q in zip(state["hop"], state["tau"], state["q"], strict=True):
            h, e, u = levels(mode, hop, tau, sign)
            scores.append(dict(tau=tau, **compare(q, h @ q, e, u, k)))
        h, e, u = levels(mode, 0.30, 1.0, sign)
        _, _, g = levels(mode, 0.30, 1.0, 1)
        bright = (g[:, 0] @ u) ** 2
        if abs(bright.sum() - 1.0) > 1e-10:
            raise ArithmeticError("charge sum rule")
        q = state["q"][-1]
        row = compare(q, h @ q, e, u, k)
        row.update(
            path_min_F=min(z["F"] for z in scores),
            brightest=int(np.argmax(bright)),
            strength=(baseline @ q) ** 2 if sign < 0 else 0.0,
            reference_strength=bright[k] if sign < 0 else 0.0,
        )
        return row, scores

    return score


def pyra():
    orig = reference("pyrazine")
    shifted = reference("pyra4")
    cut = SPEC["pyra"]["judge"]
    n = shifted.occ(SPEC["pyra"]["cut"])
    nr = shifted.occ(cut)
    h, v, s = orig.setup(cut)
    H = h + v
    e, u = eigsh(H, k=25, which="SA", tol=1e-13, v0=np.random.default_rng(9827).normal(size=len(s)))  # pyright: ignore[reportArgumentType]
    if np.max(norm(H @ u - u * e, axis=0)) > 1e-10:
        raise ArithmeticError("ED residual")

    def score(meta, state, baseline):
        k = meta["k"]
        y, loss = shifted.original_frame(state["q"][-1], n, nr)
        row = compare(y, H @ y, e, u, k)
        row.update(
            S2=(y[s == 0] ** 2).sum(),
            ref_S2=(u[s == 0, k] ** 2).sum(),
            strength=y[0] ** 2,
            reference_strength=u[0, k] ** 2,
            discarded_norm2=loss,
        )
        return row, []

    return score


def ppp(out, frames):
    poly = reference("polyene")
    model = reference("ppp4")
    spectra = {1: [], -1: []}

    def save(m, sign, k, val, psi, *_):
        spectra[sign].append((val, psi.ravel()))

    _, m0 = poly.calc(0)
    lines, m2 = poly.calc(2, save)
    dump(out / "ed.json", dict(nmax0=m0, nmax2=m2, lines=lines))
    he, ops, ph, _, dip = poly.electrons()
    hp, vib, rp, phase = model.vibrations(2)
    spin = poly.spin_raising()
    sectors = {sign: model.Sector(2, sign) for sign in (1, -1)}

    def score(meta, state, baseline):
        k, sign = meta["k"], meta["sign"]
        sec = sectors[sign]
        frame = frames[meta["seed"], meta["arm"], meta["target"]]
        q = frame @ state["q"][-1].reshape(sec.shape)
        ground = frames[meta["seed"], meta["arm"], "gs"] @ baseline.reshape(sectors[1].shape)
        hq = he @ q + (hp @ q.T).T
        for a, b in zip(ops, vib, strict=True):
            hq += (b @ (a @ q).T).T
        e, u = zip(*spectra[sign], strict=True)
        row = compare(q.ravel(), hq.ravel(), np.array(e), np.column_stack(u), k)
        row.update(
            strength=np.sum(ground * dip[:, None] * q) ** 2,
            reference_strength=lines[k]["x_charge_sq_A2"] if sign == -1 else 0.0,
            S2=norm(spin @ q) ** 2,
            particle_hole=norm(q[ph] - sign * q),
            inversion=norm(q[sec.rev][:, rp] * phase - sign * q),
            norm_error=abs(norm(q) - 1),
        )
        return row, []

    return score


def main(folder, system):
    start = perf_counter()
    root = folder / "train" / system
    runs = {p.parent: verify(p.parent) for p in sorted(root.glob("*/*/*/seal.json"))}
    n = {"bedt": 60, "pyra": 72, "ppp": 63}[system]
    if len(runs) != n:
        raise RuntimeError(f"need {n} seals, found {len(runs)}")
    out = folder / "judge" / system
    out.mkdir(parents=True, exist_ok=False)
    gate = SPEC[system]["gate"]
    if system == "ppp":
        frames = {}
        for path, meta in runs.items():
            name = meta["seed"], meta["arm"], meta["target"]
            if (path / "frame.npy").exists():
                if "frame.npy" not in json.loads((path / "seal.json").read_text()):
                    raise ValueError("unsealed CSF basis")
                frame = np.load(path / "frame.npy")
            else:
                # Legacy runs have coordinates only. Require the originating basis.
                with np.load(folder / f"frame-{meta['host']}.npz") as data:
                    frame = data[str(meta["sign"])]
            if name in frames:
                raise ValueError("duplicate trajectory")
            frames[name] = frame
        judge = ppp(out, frames)
    else:
        judge = pyra() if system == "pyra" else bedt()
    ed = perf_counter() - start
    results = []
    paths = []
    base = "0" if system == "pyra" else "gs"
    for path, meta in runs.items():
        tick = perf_counter()
        target = meta["target"]
        gs = path.parent / base
        have = gs in runs
        with np.load(path / "state.npz") as a:
            with np.load((gs if have else path) / "state.npz") as b:
                row, series = judge(meta, a, b["q"][-1])
        events = json.loads((path / "steps.json").read_text())
        if system == "ppp":
            physical = events[-1]["physical"]
            if max(abs(row[key] - physical[key]) for key in ("E_eV", "rho_meV")) > 1.0e-7:
                raise ArithmeticError(f"frame mismatch at {path}")
        extra = {
            k: meta[k]
            for k in (
                "system",
                "seed",
                "arm",
                "target",
                "job",
                "host",
                "tau",
                "endpoint",
                "seconds",
                "peak_process_KiB",
                "converged",
                "solver_calls",
                "full_actions",
                "reduced_actions",
                "h_actions",
                "hj_actions",
                "propagation_matmuls",
                "projected_actions",
            )
            if k in meta
        }
        for name in (
            "rank",
            "ess",
            "kets",
            "fit_rows",
            "rows",
            "neighbors",
            "edges",
            "fit_unique",
            "fit_ess",
            "hj_rows",
            "fit_seconds",
            "embedding_s",
        ):
            values = [z[name] for z in events if name in z]
            if values:
                extra["avg_" + name] = np.mean(values)
        row.update(extra, judge_s=perf_counter() - tick)
        row["strength_error"] = abs(row["strength"] - row["reference_strength"])
        ok = meta["endpoint"] and meta.get("converged", True) and row["dominant"] == row["k"]
        ok = ok and row["F"] >= gate["F"] and row["rho_meV"] <= gate["rho_meV"]
        ok = ok and row["strength_error"] <= gate.get("strength", gate.get("condon"))
        if system == "ppp":
            ok = (
                ok
                and abs(row["delta_meV"]) <= gate["absolute_meV"]
                and max(row[z] for z in ("S2", "particle_hole", "inversion", "norm_error")) <= 1e-8
            )
        if system == "pyra":
            ok = ok and abs(row["S2"] - row["ref_S2"]) <= gate["S2"]
        row["state_ok"] = bool(ok)
        results.append(row)
        paths.extend(dict(seed=meta["seed"], arm=meta["arm"], target=target, **s) for s in series)
    for row in results:
        gs = next(
            (
                z
                for z in results
                if z["arm"] == row["arm"] and z["seed"] == row["seed"] and z["target"] == base
            ),
            None,
        )
        ok = row["state_ok"]
        if gs is not None and row["endpoint"] and gs["endpoint"]:
            row["gap_eV"] = row["E_eV"] - gs["E_eV"]
            row["gap_error_meV"] = row["delta_meV"] - gs["delta_meV"]
            ok = ok and gs["state_ok"]
            if system == "ppp" and row["target"] == "opt0":
                ok = ok and round(row["gap_eV"], 4) == gate["main_eV_4dp"]
            if system != "ppp":
                ok = ok and abs(row["gap_error_meV"]) <= gate["gap_meV"]
            if row["target"] == "ir":
                row["frequency_cm"] = row["gap_eV"] * reference("bedt").CM_PER_EV
        elif row["target"] != base:
            ok = False
        row["passed"] = bool(ok)
        print(
            row["arm"],
            row["seed"],
            row["target"],
            row["dominant"],
            row["F"],
            row["rho_meV"],
            row["passed"],
        )
    table(out / "states.csv", results)
    if paths:
        table(out / "path.csv", paths)
    dump(
        out / "cost.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            preparation_s=ed,
            total_s=perf_counter() - start,
            seals=len(runs),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("system", choices=["bedt", "pyra", "ppp"])
    args = parser.parse_args()
    main(args.folder, args.system)
