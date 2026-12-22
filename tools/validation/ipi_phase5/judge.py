"""Read-only independent PPP scoring after verifying every input seal."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import scipy.sparse as sp
import torch
from numpy.linalg import norm
from scipy.sparse.linalg import eigsh

from ..ipi_phase4.common import reference
from ..ipi_phase4.judge import compare, table
from .model import Legacy, Vibronic
from .path import Path as PhysicalPath
from .run import sha, write


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def verify(folder):
    seal = json.loads((folder / "seal.json").read_text())
    if not {
        "model.pt",
        "initial.pt",
        "basis.npz",
        "config.json",
        "result.json",
        "events.jsonl",
    } <= set(seal):
        raise ValueError("incomplete seal")
    if {p.name: sha(p) for p in folder.iterdir() if p.name != "seal.json"} != seal:
        raise ValueError("seal mismatch")
    return json.loads((folder / "config.json").read_text())["row"]


class Reference:
    def __init__(self):
        p = reference("polyene")
        self.spin = p.spin_raising()
        self.he, self.ops, self.ph, _, self.dx = p.electrons()
        self.hp, self.vib, self.rp, self.phase = reference("ppp4").vibrations(2)
        self.roots = {-1: [], 1: []}

        def collect(_, sign, k, e, q, *args):
            self.roots[sign].append((e, q.ravel()))

        self.lines, self.info = p.calc(2, collect)

    def act(self, x):
        y = self.he @ x + (self.hp @ x.T).T
        for a, b in zip(self.ops, self.vib, strict=True):
            y += (b @ (a @ x).T).T
        return y

    @lru_cache(96)
    def intermediate(self, sign, centered, tau):
        # Independent diagonalization in the symmetry-adapted sector, no model.
        s = PhysicalPath("gs" if sign == 1 else "opt0", centered).sector
        identity = sp.eye(s.shape[0])
        h = sp.kron(s.h, sp.eye(s.shape[1]), format="csr") + sp.kron(identity, s.hp, format="csr")
        for a, b in zip(s.bonds, s.vib, strict=True):
            h += tau * sp.kron(a, b, format="csr")
        rev = sp.csr_matrix((s.phase, (np.arange(len(s.rp)), s.rp)), shape=s.hp.shape)
        h += 30 * (sp.eye(int(np.prod(s.shape))) - sign * sp.kron(s.J, rev, format="csr"))
        solve: Callable = eigsh
        e, v = solve(
            h, k=3, which="SA", tol=1e-12, v0=np.random.default_rng(451).normal(size=h.shape[0])
        )
        if max(norm(h @ v - v * e, axis=0)) > 1e-8:
            raise ArithmeticError("unresolved path ED")
        return e, v, s

    def physical(self, x, path):
        e, u = zip(*self.roots[path.sign], strict=True)
        res = compare(x.ravel(), self.act(x).ravel(), np.array(e), np.column_stack(u), path.k)
        res.update(
            S2=norm(self.spin @ x) ** 2,
            norm_error=abs(norm(x) - 1),
            ph_error=norm(x[self.ph] - path.sign * x),
            inversion=norm(x[path.rev][:, self.rp] * self.phase - path.sign * x),
        )
        return res

    def inspect(self, x, path, centered, tau):
        if tau == 1:
            return self.physical(x, path)
        e, v, s = self.intermediate(path.sign, centered, tau)
        q = (s.Z.T @ x).ravel()
        return compare(q, s.action(q, tau), e, v, path.k)


class Reconstruction:
    def __init__(self, folder, row):
        self.path = path = PhysicalPath(row["target"], row["path"] == "centered")
        frozen = load(folder / "model.pt")
        self.basis = np.load(folder / "basis.npz")
        seed = int(row["seed"])
        if row["model"] == "joint53":
            self.net = Legacy(path, seed, "cpu")
            for key, val in frozen.items():
                setattr(self.net.net, key, val)
            self.net.z = torch.as_tensor(self.basis["Z"])
        else:
            self.net = Vibronic(path, seed, row["model"])
            self.net.load_state_dict(frozen)
        self.rep, self.phase = path.canonical(np.arange(path.width))
        self.ids, self.lookup = np.unique(self.rep, return_inverse=True)

    def __call__(self, p):
        self.net.install(p)
        x = self.net.evaluate(self.ids)[0].numpy()[self.lookup] * self.phase
        return (x / norm(x)).reshape(400, -1)


def score(folder, row, ref):
    model = Reconstruction(folder, row)
    path = model.path
    result = json.loads((folder / "result.json").read_text())
    result["id"] = row["id"]
    records = []
    tau = 0.0
    p = load(folder / "initial.pt")["p"]
    x = model(p)

    def point(t, y, wall, index):
        res = ref.inspect(y, path, row["path"] == "centered", t)
        records.append(dict(id=row["id"], tau=t, wall=wall, index=index, **res))

    for f in sorted(folder.glob("trial-*.pt")):
        item = load(f)
        state = item["state"]
        if state["tau"] > tau:
            if item["midpoint"] is not None:
                point(
                    item["metrics"]["mid"],
                    model(item["midpoint"]),
                    item["elapsed"],
                    state["attempt"],
                )
            tau, p = state["tau"], state["p"]
            x = model(p)
            point(tau, x, item["elapsed"], state["attempt"])
        elif not torch.equal(p, state["p"]):
            raise ArithmeticError("non-atomic rollback")
    if tau != result["tau"]:
        raise ArithmeticError("missing commit")
    result.update(ref.physical(x, path))
    result.update(
        identity=all(r["dominant"] == r["k"] and r["F"] > 0.5 for r in records),
        max_segment=max((r["rho_meV"] for r in records), default=0),
        over_limit=sum(r["rho_meV"] > 4 for r in records),
        commits=len(records),
    )
    result["physical_ok"] = bool(
        tau == 1
        and result["dominant"] == path.k
        and result["F"] >= 0.999
        and abs(result["delta_meV"]) <= 0.05
        and result["rho_meV"] <= 5
        and max(result[k] for k in ("S2", "norm_error", "ph_error", "inversion")) <= 1e-8
    )
    return result, records, x


@torch.no_grad()
def main(out, folders):
    tic = perf_counter()
    inputs = [(f, verify(f)) for f in folders]
    if len(inputs) != 3 or {r["target"] for _, r in inputs} != set(("gs", "opt0", "opt1")):
        raise ValueError("expected one matched triplet")
    for key in ("seed", "path", "controller", "integration", "model", "split"):
        if len({r[key] for _, r in inputs}) != 1:
            raise ValueError(f"unmatched {key}")
    out.mkdir(parents=True, exist_ok=False)
    ref = Reference()
    results = {}
    paths = []
    states = {}
    for f, row in inputs:
        target = row["target"]
        res, records, x = score(f, row, ref)
        results[target] = res
        paths.extend(records)
        states[target] = x
        print(row["id"], target, res["tau"], res["rho_meV"], res["F"], flush=True)
    gs = results["gs"]
    for key, res in results.items():
        ok = res["physical_ok"] and res["identity"]
        if key != "gs":
            gap = res["E_eV"] - gs["E_eV"]
            strength = np.sum(states["gs"] * ref.dx[:, None] * states[key]) ** 2
            error = abs(strength - ref.lines[res["k"]]["x_charge_sq_A2"])
            res.update(
                gap=gap,
                gap_error_meV=res["delta_meV"] - gs["delta_meV"],
                strength=strength,
                strength_error=error,
            )
            ok = (
                ok
                and gs["physical_ok"]
                and gs["identity"]
                and error <= 0.001
                and (key != "opt0" or round(gap, 4) == 4.6083)
            )
        res["passed"] = bool(ok)
    table(out / "scores.csv", list(results.values()))
    if paths:
        table(out / "path.csv", paths)
    write(
        out / "cost.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            seconds=perf_counter() - tic,
            passed=all(r["passed"] for r in results.values()),
            seals={r["id"]: sha(f / "seal.json") for f, r in inputs},
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("folders", nargs="+", type=Path)
    args = ap.parse_args()
    main(args.out, args.folders)
