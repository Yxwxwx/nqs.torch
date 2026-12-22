"""Independent six-site free-linear ED. Only sealed checkpoints enter this process."""

import os
import sys
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from numpy.linalg import norm
from scipy.sparse.linalg import eigsh

from ..ipi_phase4.common import dump, reference
from ..ipi_phase4.judge import compare, table
from .surface_judge import replay


class Oracle:
    """Exact S=0 and particle-hole projection, with inversion checked in full coordinates."""

    def __init__(self, sign):
        p = reference("polyene")
        aux = reference("ppp4")
        self.sign = sign
        self.spin = p.spin_raising()
        self.he, self.ops, self.ph, _, self.dx = p.electrons()
        self.z, j, h, bonds, self.rev, _ = aux.csf(sign)
        hp, self.vib, self.rp, self.phase = aux.vibrations(2)
        self.hp = hp
        self.hop = -p.t * sum(self.ops)
        self.osc = hp.diagonal()
        ie = sp.eye(h.shape[0])
        iv = sp.eye(hp.shape[0])
        rev = sp.csr_matrix((self.phase, (np.arange(len(self.rp)), self.rp)), shape=hp.shape)
        self.inv = sp.kron(j, rev, format="csr")
        self.h0 = sp.kron(-p.t * sum(bonds), iv, format="csr") + sp.kron(
            ie, sp.diags(self.osc), format="csr"
        )
        full = sp.kron(h, iv, format="csr") + sp.kron(ie, hp, format="csr")
        for a, b in zip(bonds, self.vib, strict=True):
            full += sp.kron(a, b, format="csr")
        self.change = full - self.h0
        self.penalty = 30 * (sp.eye(full.shape[0]) - sign * self.inv)

    def action(self, x, tau):
        free = self.hop @ x + x * self.osc
        hq = self.he @ x + (self.hp @ x.T).T
        for a, b in zip(self.ops, self.vib, strict=True):
            hq += (b @ (a @ x).T).T
        return free + tau * (hq - free)

    def roots(self, tau):
        h = self.h0 + tau * self.change
        solve: Callable = eigsh
        e, v = solve(
            h + self.penalty,
            k=3,
            which="SA",
            tol=1e-12,
            v0=np.random.default_rng(451).normal(size=h.shape[0]),
        )
        if max(norm(h @ v - v * e, axis=0)) > 1e-8 or norm(self.inv @ v - self.sign * v) > 1e-8:
            raise ArithmeticError("unresolved path ED")
        return e, np.column_stack([(self.z @ a.reshape(-1, len(self.rp))).ravel() for a in v.T])

    def check(self, x, tau, k):
        e, v = self.roots(tau)
        hq = self.action(x, tau)
        row = compare(x.ravel(), hq.ravel(), e, v, k)
        row.update(
            tau=tau,
            separation_meV=1e3 * min(abs(np.delete(e, k) - e[k])),
            S2=norm(self.spin @ x) ** 2,
            norm_error=abs(norm(x) - 1),
            ph_error=norm(x[self.ph] - self.sign * x),
            inversion=norm(x[self.rev][:, self.rp] * self.phase - self.sign * x),
        )
        return row


@torch.no_grad()
def physical(model, theta):
    occ = torch.tensor([[int(i in c) for i in range(6)] for c in combinations(range(6), 3)])
    d = torch.cat((occ.repeat_interleave(len(occ), 0), occ.repeat(len(occ), 1)), 1)
    y = torch.tensor(np.indices((3,) * 6).reshape(6, -1).T.copy())
    x = model._factors(d, True, theta)[0] @ model._factors(y, False, theta)[0].T
    # Check the fast reconstruction against actual forward amplitudes on off-grid pairs.
    idx = torch.arange(len(d))
    col = (idx * 31 + 27) % len(y)
    torch.testing.assert_close(x[idx, col], model.amplitude(torch.cat((d, y[col]), 1), theta))
    return (x / x.norm()).numpy()


def score(out, ed, paths):
    tic = perf_counter()
    info = [replay(p) for p in paths]
    targets = {a["target"] for a, *_ in info}
    if len(targets) != len(paths) or not targets <= {"gs", "opt0", "opt1"}:
        raise ValueError("incorrect or duplicate targets")
    if (
        len(
            {
                tuple(sorted((k, v) for k, v in a.items() if k not in ("target", "seconds")))
                for a, *_ in info
            }
        )
        != 1
    ):
        raise ValueError("unmatched protocols")
    dx = reference("polyene").electrons()[-1]
    points = []
    scores = {}
    states = {}
    refs = {}
    for cfg, s, seal, model, times, params in info:
        if (cfg["family"], cfg["n"], cfg["levels"]) != ("ppp", 6, 3):
            raise ValueError("expected six-site PPP with nmax=2")
        target = cfg["target"]
        sign = 1 if target == "gs" else -1
        k = int(target == "opt1")
        ref = Oracle(sign)
        series = []
        for tau, theta in zip(times, params, strict=True):
            x = physical(model, theta)
            row = ref.check(x, tau, k)
            series.append(row)
            points.append(dict(target=target, **row))
            states[target] = x
            print(
                target,
                tau,
                row["dominant"],
                row["F"],
                row["rho_meV"],
                row["separation_meV"],
                flush=True,
            )
        # Cross-check this singlet solver against the independently projected endpoint.
        with np.load(ed / f"2-{sign}-{k}.npz") as f:
            refs[target] = f["q"]
            e, v = ref.roots(1.0)
            if abs(e[k] - float(f["e"])) > 1e-8 or abs(v[:, k] @ f["q"].ravel()) < 1 - 1e-7:
                raise ArithmeticError("endpoint root differs between ED projections")
        identity = all(
            a["dominant"] == k and a["F"] > 0.5 and a["separation_meV"] > 1e-5 for a in series
        )
        sym = max(a[f] for a in series for f in ("norm_error", "ph_error", "S2", "inversion"))
        rho = max(a["rho_meV"] for a in series)
        row = dict(
            series[-1],
            target=target,
            seed=cfg["seed"],
            job=s["job"],
            seal=seal,
            identity=identity,
            maxrho=rho,
            minF=min(a["F"] for a in series),
            worst_symmetry=sym,
            train_seconds=s["wall"],
        )
        row["state_ok"] = bool(
            times[-1] == 1
            and identity
            and sym <= 1e-8
            and series[-1]["F"] >= 0.999
            and rho <= 4
            and abs(series[-1]["delta_meV"]) <= 0.05
        )
        row["passed"] = False
        scores[target] = row
    if "gs" in scores and scores["gs"]["tau"] == 1:
        gs = scores["gs"]
        for key, row in scores.items():
            if row["tau"] != 1:
                continue
            gap = row["E_eV"] - gs["E_eV"]
            strength = np.sum(states["gs"] * dx[:, None] * states[key]) ** 2
            exact = np.sum(refs["gs"] * dx[:, None] * refs[key]) ** 2
            row.update(
                gap_eV=gap,
                gap_error_meV=row["delta_meV"] - gs["delta_meV"],
                strength=strength,
                reference_strength=exact,
                strength_error=abs(strength - exact),
                passed=bool(
                    gs["state_ok"]
                    and row["state_ok"]
                    and abs(strength - exact) <= 0.001
                    and (key != "opt0" or round(gap, 4) == 4.6083)
                ),
            )
    out.mkdir(parents=True, exist_ok=False)
    table(out / "path.csv", points)
    table(out / "scores.csv", list(scores.values()))
    dump(
        out / "judge.json",
        dict(
            job=os.getenv("SLURM_JOB_ID"),
            seconds=perf_counter() - tic,
            scores=list(scores.values()),
        ),
    )


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
