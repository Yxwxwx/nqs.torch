"""Sampled signed iteration with a factored operator dictionary and frozen trial panels."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.linalg import norm

from ..ipi_phase5.path import Panel
from ..ipi_phase5.step import direction
from .factors import FACTORIES
from .frame import enrich
from .iterate import Controller, inertia, overlap
from .sampling import action, draw, entries, mixture
from .surfaces import SurfaceRows
from .tangent import Compressed, Tangent


def dictionary(P, op, r, e, sector, V, depth):
    """Preconditioned product Krylov features only. No solve or Ritz extraction here."""
    denom = (
        0.16
        + (sector.ee - sector.ee[0])[:, None]
        + np.maximum(0, (V * (sector.hp @ V)).sum(0) - sector.ep[0])[None, :]
    )
    y = P.project(r)
    cols = []
    for _ in range(depth):
        y = P.project(sector.U @ ((sector.U.T @ y) / denom))
        for _ in range(2):
            for w in cols:
                y -= w * np.vdot(w, y)
        if norm(y) < 1e-12:
            break
        y /= norm(y)
        cols.append(y)
        y = P.project(op(y) - e * y)
    return cols


class Chart:
    def __init__(self, path, state, V, cols):
        self.path = path
        self.x = (path.Z @ state.u, state.v)
        self.V = V
        self.cols = cols

    def parameters_flat(self):
        return torch.zeros(len(self.cols), dtype=torch.float64)

    def evaluate(self, ids, jac):
        i, j = divmod(ids, self.path.n)
        q = entries(*self.x, i, j)
        # Group by the smaller determinant coordinate. No joint amplitude table.
        z = self.path.Z
        k, n = np.unique(i, return_inverse=True)
        matrix = np.column_stack([entries(z[k] @ a, self.V, n, j) for a in self.cols])
        return (
            torch.from_numpy(q),
            torch.from_numpy(matrix),
            torch.empty((0, 0), dtype=torch.float64),
        )


def guard(system, path, old, state, t, check, e, V, signs):
    U = path.Z @ state.u
    a, b = action(system, state.u, state.v, t)
    h = path.Z @ a, b
    x = U, state.v
    metrics = check.check(x, h, e)
    i, j = check.i, check.j
    sw = np.sqrt(check.w)
    prev = sw * entries(path.Z @ old.u, old.v, i, j)
    prev /= norm(prev)
    q = sw * entries(*x, i, j)
    y = sw * entries(*h, i, j) / norm(q)
    q /= norm(q)
    if isinstance(path, SurfaceRows):
        neg, gap, _ = inertia(system, state, t, e, V, signs, Compressed(system, V, t))
        ov = (prev @ q) ** 2
        return dict(
            **metrics,
            negative=neg,
            overlap=ov,
            gap=gap,
            ok=bool(
                metrics["upper"] <= system.tolerance
                and neg == system.index
                and gap > 1e-5
                and ov >= 0.9
            ),
        )
    w = np.delete(path.witness, system.index, axis=1)
    test = path.u[i, None] * w[j] * sw[:, None]
    htest = np.zeros_like(test)
    for op, right, m in system.operators(t):
        htest += m * (path.Z @ (op @ system.u))[i, None] * (right @ w)[j] * sw[:, None]
    wt = q @ test
    test -= np.outer(q, wt)
    htest -= np.outer(y, wt)
    orth, r = np.linalg.qr(test)
    if np.linalg.svd(r, compute_uv=False)[-1] < 1e-7:
        return dict(**metrics, ok=False, negative=-1, overlap=0.0)
    projected = orth.T @ (htest - e * test) @ np.linalg.inv(r)
    eig = np.linalg.eigvalsh((projected + projected.T) / 2)
    neg = int(sum(eig < 0))
    gap = min(abs(eig))
    ov = (prev @ q) ** 2
    ok = metrics["upper"] <= system.tolerance and neg == system.index and gap > 1e-5 and ov >= 0.9
    return dict(**metrics, negative=neg, overlap=ov, gap=gap, ok=bool(ok))


class Sampled(Controller):
    def __init__(self, system, seed, kind, n, depth=12):
        if n < 8 or n % 8 or depth <= 0 or kind not in ("balanced", "factor"):
            raise ValueError(
                "expected eight equal draw groups, positive depth and a known proposal"
            )
        super().__init__(system, seed)
        self.rows = system.path if system.path is not None else SurfaceRows(system)
        self.seed = seed
        self.n = n
        self.kind = kind
        self.depth = depth
        self.cost.update(krylov=0, train_rows=0, edges=0, draws=0, checks=0)
        self.serial = 0

    def sample(self, parts):
        self.serial += 1
        self.cost["draws"] += self.n
        return draw(parts, self.n, np.random.default_rng([self.seed, self.serial, 601]))

    def data(self, state, t):
        self.cost["hq"] += 1
        a, b = action(self.sys, state.u, state.v, t)
        z = self.rows.Z
        return (z @ state.u, state.v), (z @ a, b)

    def pilot(self, x, t):
        path = self.rows
        q, h = self.data(x, t)
        rng = np.random.default_rng([self.seed, self.serial, 403])
        e, _ = self.sample(mixture(path, *q, rng, "factor")).measure(q, h)
        A, B = np.column_stack([h[0], -e * q[0]]), np.column_stack([h[1], q[1]])
        return mixture(path, A, B, rng, self.kind), q, h, e, path.Z.T @ A, B

    def segment(self, old, V, signs, t):
        s = self.sys
        path = self.rows
        x = old
        events = []
        self.logs.append(dict(end=t, events=events))
        for it in range(10):
            tic = perf_counter()
            parts, q, h, ep, A, B = self.pilot(x, t)
            train = self.sample(parts)
            screen = self.sample(parts)
            _, rho = screen.measure(q, h)
            event: dict = dict(
                it=it,
                pilot_key=self.serial - 2,
                train_key=self.serial - 1,
                trial_key=self.serial,
                pre=rho,
                trials=[],
            )
            events.append(event)
            if rho < 0.8 * s.tolerance:
                break
            old_width = len(signs)
            V, signs = enrich(s, V, signs, x, A, B, self.budget)
            self.cost["peak_columns"] = max(self.cost["peak_columns"], len(signs))
            self.cost["expansions"] += int(len(signs) > old_width)
            op = Compressed(s, V, t)
            r = A @ (B.T @ V)
            P = Tangent(s, self.net, x, V, signs, r)
            cols = dictionary(P, op, r, ep, path.sector, V, self.depth)
            if not cols:
                break
            self.cost["krylov"] += op.calls
            panel = Panel(path, train.i * path.n + train.j, train.w, "cpu").connect(t)
            step = direction(Chart(path, x, V, cols), panel, mc=True, cutoff=1e-3)
            self.cost["hq"] += 1
            self.cost["hj"] += len(cols)
            self.cost["train_rows"] += len(panel.union)
            self.cost["edges"] += (1 + len(cols)) * int(panel.stats["edges"])
            d = sum(a * w for a, w in zip(step.direct.numpy(), cols, strict=True))
            event.update(
                details=step.info,
                active=P.active_rank,
                rank=P.rank,
                full=P.full,
                peak_cache=V.nbytes
                + sum(c.nbytes for c in cols)
                + sum(b.nbytes for a, b in op.blocks),
                operator_bytes=sum(
                    x.numel() * x.element_size()
                    for x in (
                        panel.operator.values(),
                        panel.operator.crow_indices(),
                        panel.operator.col_indices(),
                    )
                ),
                growth=P.growth,
                columns=len(signs),
                directions=len(cols),
                assembly=perf_counter() - tic,
            )
            if norm(d) < 1e-12 or not np.isfinite(norm(d)):
                break
            for ia in range(8):
                tic = perf_counter()
                alpha = min(1.0, 0.15 / norm(d)) * 2**-ia
                target = P.q + alpha * d
                target /= norm(target)
                y = self.net.fit(x, target, V, signs)
                fit = perf_counter() - tic
                yy = y.coeff(V)
                ratio = norm(yy - np.vdot(yy, target) * target) / norm(
                    P.q - np.vdot(P.q, target) * target
                )
                trial, hy = self.data(y, t)
                _, rhon = screen.measure(trial, hy)
                ov = overlap(x, y) ** 2
                ok = rhon < rho and ov > 0.9 and ratio <= 0.1
                event["trials"].append(
                    dict(after=rhon, ratio=ratio, alpha=alpha, overlap=ov, ok=ok, fit_seconds=fit)
                )
                if ok:
                    x = y
                    break
                self.cost["backtracks"] += 1
            else:
                break
        parts, q, h, *_ = self.pilot(x, t)
        energy, _ = self.sample(parts).measure(q, h)
        metrics = guard(s, path, old, x, t, self.sample(parts), energy, V, signs)
        self.cost["hq"] += 1 if isinstance(path, SurfaceRows) else s.witnesses.shape[1]
        self.cost["checks"] += 1
        self.logs[-1].update(
            **metrics, check_key=self.serial, energy=energy, elapsed=perf_counter() - self.start
        )
        return x, V, signs, metrics["ok"], metrics["upper"], metrics["overlap"], len(events)


def run(folder, tag, kind, seed, draws, name="ppp"):
    from .trial import record

    tic = perf_counter()
    out = Path(folder) / f"{kind}-{seed}" / f"{name}-{tag}"
    out.mkdir(exist_ok=False, parents=True)
    system = FACTORIES[name](tag)
    calc = Sampled(system, int(seed), kind, int(draws))
    record(calc, out, name, tag, kind, seed, tic, draws=calc.n, depth=calc.depth)


if __name__ == "__main__":
    run(*sys.argv[1:])
